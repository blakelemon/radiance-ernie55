/* tests/r4d_emu: the tiered-int8 all-reduce wire's eight-summand fold (r4d_ar_ti8.h codec, the
 * arithmetic of r4d_ar_twoshot_8rank_ti8's reduce) on the host SIMT emulator.
 *
 * A true eight-rank launch of r4d_ar_twoshot_8rank_ti8 cannot run on this emulator: it is a
 * single-launch cooperative scheduler (one grid at a time, atomics non-atomic, fences no-ops), and
 * the two-shot's per-block handshake busy-spins on a peer's flag word that a second launch would
 * set -- with one launch there is no second, so the spin never clears. That is why the tree carries
 * no all-reduce emulator test to model on. What the emulator can do is run the codec the reduce is
 * built from, over eight contributions, exactly as the kernel does: the shard owner's own
 * contribution is read exact from the input at fold time (r == rank), the seven peers' 8-element lane
 * vectors are phase-1 encoded and decoded (what crosses the wire), the eight are fp32-folded in
 * ascending rank order, and the fold is phase-2 re-encoded and decoded (what the owner stores and
 * every rank assembles). The fold is a pure function of the eight inputs, so the stored words -- and
 * the assembled output -- are identical on every rank; this test holds that output to the exact sum
 * and to the format's documented error bound.
 *
 * The bound (r4d_ar_ti8.h): a group's scale is amax/127, so a decoded element is within amax/254 of
 * its input (half a quant step; Tiers 2 and 3 are exact for their elements). The owner's term is
 * exact; summing the seven decoded peers in fp32 adds at most sum_r(amax_r)/254, and the phase-2
 * encode of that fold (amax_fold <= sum_r amax_r) adds at most amax_fold/254 <= sum_r(amax_r)/254
 * more, and the final bf16 store a rounding. So the per-element error is at most sum_r(amax_r)/127
 * plus bf16 rounding -- the same 1/127-of-the-group-max the format documents, with the group max
 * taken over the eight contributions (the bound counts all eight, so it still holds with one exact).
 * fp32 has ample headroom for eight summands (each <= its group amax), exactly as the exact
 * eight-rank two-shot's accumulator does, so the fold adds no overflow beyond the exact wire's.
 *
 * Two regimes the bound above does not cover, both reachable at eight ranks where a single rank's
 * values are not (r4d_ar_ti8.h saturates the fp16 scale at 65504 and refuses a Tier 2 record the
 * payload dtype cannot hold):
 *  * a fold whose amax/127 passes 65504 -- the scale saturates, the codes clamp, and the group is
 *    decodable but coarse: the output must stay FINITE (0 * Inf = NaN was the bug) and within two
 *    saturated steps (one a phase) of the exact sum;
 *  * an fp16 payload whose finite contributions fold beyond 65504 -- the Tier 2 record would be
 *    +-Inf, so the group must take Tier 3. The exact fp16 store may also overflow; the test requires
 *    the codec's overflow to match it, rather than demanding a finite value outside fp16's range.
 * A NaN compares false against every bound, so each check states finiteness separately: a codec
 * regression that produces deterministic NaNs fails here rather than passing silently.
 *
 * Sizes 16384, 262144 and 2048*4096 elements (all whole 32-groups, all tile 8*32 = 256), in bf16 at
 * ordinary amplitude and at an amplitude that saturates the scale, and in fp16 at an amplitude whose
 * finite fold overflows the payload dtype. Reports the max absolute and relative error against the
 * exact sum and asserts the bound. Two runs check repeatability only; this host codec test does not
 * launch the production multi-rank transport. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d.h"
#include "r4d_ar_ti8.h"
#include "ref_host.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

/* One (group, lane) per thread: 4 consecutive threads are a group's 4 lanes (lig = tid & 3), the
 * codec's shuffles stay inside that 4-lane cluster. nt is a multiple of 4 and 4*n_groups a multiple
 * of nt, so every thread runs the same iteration count and a wave never diverges at a shuffle.
 * T is the payload dtype: bf16 (the plugin's wire) or fp16, whose fold can leave the dtype's range
 * and exercise the Tier 2 record refusal. */
template <typename T>
__global__ void ti8_8fold_kernel(const T* r0, const T* r1, const T* r2, const T* r3, const T* r4,
                                 const T* r5, const T* r6, const T* r7, T* out, int n_groups,
                                 int mode) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const T* in[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
  for (int k = tid; k < 4 * n_groups; k += nt) {
    const int lig = k & 3, g = k >> 2;
    float acc[TI8_EPL];
#pragma unroll
    for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.f;
    for (int r = 0; r < 8; ++r) {   /* ascending source order; the owner's own term stays exact */
      float v[TI8_EPL];
      if (r == 0) {
        /* The shard owner reads its own contribution exact from the input at fold time (the
         * kernel's r == rank branch); only the seven peers cross the wire. */
        ti8_load8(in[r] + g * TI8_GROUP + lig * TI8_EPL, v);
      } else {
        ti8_load8(in[r] + g * TI8_GROUP + lig * TI8_EPL, v);
        uint2 codes; unsigned int rec; __half scale;
        ti8_encode_group_v<T>(v, lig, &codes, &rec, &scale, mode);   /* phase 1 */
        ti8_decode_group<T>(codes, rec, __half2float(scale), lig, v);
      }
#pragma unroll
      for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
    }
    uint2 c2; unsigned int r2; __half s2;
    ti8_encode_group_v<T>(acc, lig, &c2, &r2, &s2, mode);          /* phase 2 */
    float o[TI8_EPL];
    ti8_decode_group<T>(c2, r2, __half2float(s2), lig, o);
    ti8_store8(out + g * TI8_GROUP + lig * TI8_EPL, o);
  }
}

/* One group, four lanes (block = 4): encode the group's 32 elements and decode them straight back,
 * the codec's single-group round trip. Lane 0 also publishes the record so the test can read the
 * tier (rec & 3) the classifier chose. Used by the crafted-group cases below. */
template <typename T>
__global__ void ti8_roundtrip_kernel(const T* in, T* out, unsigned int* rec_out, int mode) {
  const int lig = threadIdx.x;   /* 0..3 */
  float v[TI8_EPL];
  ti8_load8(in + lig * TI8_EPL, v);
  uint2 codes; unsigned int rec; __half scale;
  ti8_encode_group_v<T>(v, lig, &codes, &rec, &scale, mode);
  if (lig == 0) *rec_out = rec;
  float o[TI8_EPL];
  ti8_decode_group<T>(codes, rec, __half2float(scale), lig, o);
  ti8_store8(out + lig * TI8_EPL, o);
}

template <typename T>
T* alloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 16, n * sizeof(T)) != 0) return nullptr;
  return (T*)p;
}

std::mt19937 rng(20241128);
/* A mix of ordinary values and the occasional large outlier, so all three tiers are exercised.
 * `amp` scales the whole contribution: 1 is the ordinary wire, 1e5 puts an eight-rank fold past the
 * fp16 scale's 65504 and (in fp16) past the payload dtype's range. */
float rnd_contrib(double amp) {
  float x = (float)((int)(rng() & 0xFF) - 128) / 128.0f;
  if ((rng() & 0x3F) == 0) x *= 40.0f;   /* ~1.5% outliers: Tier 2 / Tier 3 groups */
  return (float)(x * amp);
}

int fails = 0;
void check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}

/* `tight`: hold the output to the format's 1/127-of-group-max bound (the scale did not saturate).
 * Otherwise hold it to two saturated steps, one a phase, which is what a group whose scale clamped
 * at 65504 can lose. Either way the output must be finite -- a NaN fails every comparison. */
void run_size(int64_t n_elem, double amp, bool tight, int mode) {
  const int64_t n_groups = n_elem / TI8_GROUP;
  const size_t n = (size_t)n_elem;
  std::vector<__hip_bfloat16*> in(8, nullptr);
  __hip_bfloat16* out = alloc<__hip_bfloat16>(n);
  __hip_bfloat16* out2 = alloc<__hip_bfloat16>(n);
  for (int r = 0; r < 8; ++r) {
    in[r] = alloc<__hip_bfloat16>(n);
    for (size_t i = 0; i < n; ++i) in[r][i] = (float)rnd_contrib(amp);
  }
  check(out && out2, "alloc out");
  for (int r = 0; r < 8; ++r) check(in[r] != nullptr, "alloc in");

  const dim3 grid(1), block(128);
  R4D_EMIT(nullptr, (ti8_8fold_kernel<__hip_bfloat16>), grid, block, 0, in[0], in[1], in[2], in[3],
           in[4], in[5], in[6], in[7], out, (int)n_groups, mode);
  R4D_EMIT(nullptr, (ti8_8fold_kernel<__hip_bfloat16>), grid, block, 0, in[0], in[1], in[2], in[3],
           in[4], in[5], in[6], in[7], out2, (int)n_groups, mode);

  /* Repeatability: the codec is a pure function of the inputs. This is not a transport test. */
  check(std::memcmp(out, out2, n * sizeof(__hip_bfloat16)) == 0, "two codec runs differ");

  double max_abs = 0.0, max_rel = 0.0, max_ratio = 0.0;
  bool bound_ok = true, finite_ok = true;
  for (int64_t g = 0; g < n_groups; ++g) {
    /* Per-group sum of the eight contributions' amax: the error bound's scale. */
    double sum_amax = 0.0;
    for (int r = 0; r < 8; ++r) {
      float a = 0.0f;
      for (int j = 0; j < TI8_GROUP; ++j) a = std::max(a, std::fabs((float)in[r][g * TI8_GROUP + j]));
      sum_amax += a;
    }
    /* Two saturated encode steps lose at most half a clamped step each (65504/2), one a phase. */
    const double bound = tight ? sum_amax / 127.0 + 1e-6 : 65504.0 + 1e-6;
    for (int j = 0; j < TI8_GROUP; ++j) {
      const int64_t i = g * TI8_GROUP + j;
      float exact = 0.0f;                            /* the exact two-shot: fp32 fold, bf16 store */
      for (int r = 0; r < 8; ++r) exact += (float)in[r][i];
      exact = (float)__hip_bfloat16(exact);          /* round the fold to bf16, as the exact wire stores */
      const float got = (float)out[i];
      if (!std::isfinite(got) || !std::isfinite(exact)) { finite_ok = false; continue; }
      const double err = std::fabs((double)got - (double)exact);
      const double rel = err / (std::fabs((double)exact) + 1e-30);
      max_abs = std::max(max_abs, err);
      max_rel = std::max(max_rel, rel);
      max_ratio = std::max(max_ratio, err / bound);
      /* The bf16 store of the result adds at most half a bf16 ulp (~|exact|/512); allow a few. */
      if (err > bound + std::fabs((double)exact) / 128.0 + 1e-3) bound_ok = false;
    }
  }
  std::printf("ti8 8-rank fold, n_elem=%lld (%lld groups), amp %.0e, %s, mode=%s: max abs err "
              "%.3e, max rel err %.3e, worst err/bound %.3f\n",
              (long long)n_elem, (long long)n_groups, amp, tight ? "tight" : "saturated",
              mode == TI8_MODE_CREST ? "crest" : "base", max_abs, max_rel, max_ratio);
  check(finite_ok, "a non-finite value in the output or the exact sum (NaN compares false below)");
  check(bound_ok, tight ? "error exceeds the documented 1/127-of-group-max bound (+ bf16 rounding)"
                        : "error exceeds two saturated fp16-scale steps (+ bf16 rounding)");

  for (int r = 0; r < 8; ++r) std::free(in[r]);
  std::free(out);
  std::free(out2);
}

/* The same fold in fp16 with finite inputs. The eight-summand sum can still leave the payload
 * dtype's range: the Tier 2 record is the payload dtype's 16 bits, so a group whose outlier passed
 * 65504 must take Tier 3 (ti8_rec_ok) rather than ship +-Inf. The exact fp32 sum is rounded to fp16
 * as the exact wire stores it; overflow is allowed only when that reference also overflows. */
void run_fp16(int64_t n_elem, int mode) {
  const int64_t n_groups = n_elem / TI8_GROUP;
  const size_t n = (size_t)n_elem;
  std::vector<__half*> in(8, nullptr);
  __half* out = alloc<__half>(n);
  for (int r = 0; r < 8; ++r) {
    in[r] = alloc<__half>(n);
    for (size_t i = 0; i < n; ++i) {
      /* rnd_contrib(1e4) can exceed fp16's finite range. Clamp BEFORE the 16-bit conversion so
       * every contribution is finite and any overflow is in the eight-summand fold, not the input. */
      const float x = std::max(-65504.0f, std::min(65504.0f, rnd_contrib(1e4)));
      in[r][i] = (float)__half(x);
    }
  }
  check(out != nullptr, "alloc out (fp16)");
  for (int r = 0; r < 8; ++r) check(in[r] != nullptr, "alloc in (fp16)");

  const dim3 grid(1), block(128);
  R4D_EMIT(nullptr, (ti8_8fold_kernel<__half>), grid, block, 0, in[0], in[1], in[2], in[3], in[4],
           in[5], in[6], in[7], out, (int)n_groups, mode);

  bool value_ok = true, bound_ok = true, exercised_overflow = false;
  double max_abs = 0.0;
  for (int64_t g = 0; g < n_groups; ++g) {
    for (int j = 0; j < TI8_GROUP; ++j) {
      const int64_t i = g * TI8_GROUP + j;
      float exact_sum = 0.0f;
      for (int r = 0; r < 8; ++r) exact_sum += (float)in[r][i];
      /* The exact wire's fp16 store is the reference, including its overflow behaviour. */
      const float exact = (float)__half(exact_sum);
      const float got = (float)out[i];
      if (std::fabs(exact_sum) > 65504.0f) exercised_overflow = true;
      /* An infinity must match the reference's SIGN, not just its class: +Inf against -Inf is the
       * same overflow regression with the fold's sign flipped, and comparing only the class would
       * pass it. The exact store is the reference, so an infinite reference requires got == exact. */
      if (std::isnan(got) || std::isinf(got) != std::isinf(exact) ||
          (std::isinf(got) && got != exact) ||
          std::isfinite(got) != std::isfinite(exact)) {
        value_ok = false;
        continue;
      }
      if (!std::isfinite(got)) continue;
      const double err = std::fabs((double)got - (double)exact);
      max_abs = std::max(max_abs, err);
      if (err > 65504.0 + std::fabs((double)exact) / 128.0 + 1e-3) bound_ok = false;
    }
  }
  std::printf("ti8 8-rank fold, n_elem=%lld (%lld groups), fp16 payload, amp 1e4, mode=%s: max "
              "abs err %.3e%s\n",
              (long long)n_elem, (long long)n_groups, mode == TI8_MODE_CREST ? "crest" : "base",
              max_abs, exercised_overflow ? ", fold overflow exercised" : "");
  check(exercised_overflow, "the fp16 test did not exercise fold/record overflow");
  check(value_ok, "fp16 output disagrees with the exact fp16 store (NaN or mismatched overflow?)");
  check(bound_ok, "finite fp16 error exceeds two saturated steps (+ fp16 rounding)");

  for (int r = 0; r < 8; ++r) std::free(in[r]);
  std::free(out);
}

/* A crafted 32-element group and the tier each mode's classifier must choose for it. The base
 * column pins today's classifier (so a regression that changes base output fails here); the crest
 * column pins advice V1. */
struct Craft {
  const char* name;
  float v[TI8_GROUP];
  int base_tier;    // Ti8Tier
  int crest_tier;   // Ti8Tier
};

std::vector<Craft> crafted_groups() {
  std::vector<Craft> cs;
  {   // all-equal: ties across every lane. base keeps Tier 1 (m1 <= 253*mn); crest lifts the max
    // (Tier 2) and the deterministic tie-break must pick group index 0.
    Craft c; c.name = "all-equal"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER2;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 3.0f;
    cs.push_back(c);
  }
  {   // single huge outlier (100 among ~1): base keeps Tier 1 and crushes the rest (the defect);
    // crest lifts 100 exactly (Tier 2) and scales the rest from the second largest.
    Craft c; c.name = "single-outlier"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER2;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 0.5f + 0.05f * (i % 7);
    c.v[5] = 100.0f;
    cs.push_back(c);
  }
  {   // two comparable outliers (20, 20 among ~1): crest rotates (Tier 3); base keeps Tier 1.
    Craft c; c.name = "two-outliers"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER3;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 0.5f + 0.05f * (i % 5);
    c.v[3] = 20.0f; c.v[17] = 20.0f;
    cs.push_back(c);
  }
  {   // four comparable outliers: with 3+ large elements the OTHER outliers inflate rms_rest, so
    // m2 !> 3.5*rms_rest and crest lifts one (Tier 2) rather than rotating; base keeps Tier 1.
    Craft c; c.name = "four-outliers"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER2;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 0.5f + 0.05f * (i % 5);
    c.v[1] = 15.0f; c.v[9] = 15.0f; c.v[20] = 15.0f; c.v[30] = 15.0f;
    cs.push_back(c);
  }
  {   // cross-lane tie that crest keeps in Tier 2 (rest large enough that m2 !> 3.5*rms_rest): the
    // tied maxima sit at group indices 0 and 31 (different lanes); the tie-break must lift index 0.
    Craft c; c.name = "cross-lane-tie"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER2;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 4.0f;
    c.v[0] = 7.0f; c.v[31] = 7.0f;
    cs.push_back(c);
  }
  {   // all zeros: both modes Tier 1, decode exact.
    Craft c; c.name = "zeros"; c.base_tier = TI8_TIER1; c.crest_tier = TI8_TIER1;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 0.0f;
    cs.push_back(c);
  }
  {   // near the fp16 scale limits: one large (5000, scale ~39, no saturation) over a tiny rest.
    // m1 >> mn so base takes Tier 2 (lifts 5000); crest also Tier 2 (m2 tiny, not a rotation).
    Craft c; c.name = "scale-extremes"; c.base_tier = TI8_TIER2; c.crest_tier = TI8_TIER2;
    for (int i = 0; i < TI8_GROUP; ++i) c.v[i] = 1e-3f * (1.0f + (i % 4));
    c.v[11] = 5000.0f;   // the tiny rest stay well above the fp16 subnormal floor
    cs.push_back(c);
  }
  return cs;
}

/* Single-group round trip for each crafted group, in both modes: assert the tier the classifier
 * chose (rec & 3) and the per-tier decode(encode(x)) error bound. Tier 1/2 are within amax/254 of
 * the input (half a quant step; the Tier 2 lifted element is exact); Tier 3's orthonormal WHT keeps
 * the per-element error within amax_rot/254 <= sqrt(32)/254 of the group max. The bf16 store adds a
 * rounding. */
void run_crafted(int mode) {
  const bool crest = mode == TI8_MODE_CREST;
  for (const Craft& c : crafted_groups()) {
    __hip_bfloat16 in[TI8_GROUP];
    for (int i = 0; i < TI8_GROUP; ++i) in[i] = (float)__hip_bfloat16(c.v[i]);
    __hip_bfloat16* pin = alloc<__hip_bfloat16>(TI8_GROUP);
    __hip_bfloat16* pout = alloc<__hip_bfloat16>(TI8_GROUP);
    unsigned int* prec = alloc<unsigned int>(1);
    check(pin && pout && prec, "alloc crafted");
    for (int i = 0; i < TI8_GROUP; ++i) pin[i] = in[i];
    const dim3 grid(1), block(4);
    R4D_EMIT(nullptr, (ti8_roundtrip_kernel<__hip_bfloat16>), grid, block, 0, pin, pout, prec,
             mode);
    const int tier = (int)(*prec & 3u);
    const int want = crest ? c.crest_tier : c.base_tier;
    char msg[128];
    std::snprintf(msg, sizeof msg, "%s [%s]: tier %d, expected %d", c.name,
                  crest ? "crest" : "base", tier, want);
    check(tier == want, msg);
    // the crest cross-lane tie must lift the LOWEST group index (0), not lane 3's 31.
    if (crest && std::strcmp(c.name, "cross-lane-tie") == 0 && tier == TI8_TIER2)
      check(((int)((*prec >> 4) & 31u)) == 0, "cross-lane-tie: tie-break did not pick index 0");
    // error bound
    float gmax = 0.f;
    for (int i = 0; i < TI8_GROUP; ++i) gmax = std::max(gmax, std::fabs((float)in[i]));
    const double bound = (tier == TI8_TIER3 ? gmax / 40.0 : gmax / 200.0) + gmax / 256.0 + 1e-3;
    double maxerr = 0.0;
    const int lifted = (tier == TI8_TIER2) ? (int)((*prec >> 4) & 31u) : -1;
    for (int i = 0; i < TI8_GROUP; ++i) {
      const float got = (float)pout[i], exact = (float)in[i];
      if (!std::isfinite(got)) { check(false, "crafted: non-finite decode"); break; }
      maxerr = std::max(maxerr, std::fabs((double)got - (double)exact));
      // the Tier 2 lifted element decodes exact (within the bf16 store).
      if (i == lifted)
        check(std::fabs((double)got - (double)exact) <= gmax / 256.0 + 1e-3,
              "crafted: Tier 2 lifted element not exact");
    }
    std::printf("ti8 crafted %-16s [%s]: tier %d, max abs err %.3e (bound %.3e)\n", c.name,
                crest ? "crest" : "base", tier, maxerr, bound);
    check(maxerr <= bound, "crafted: error exceeds the per-tier bound");
    std::free(pin); std::free(pout); std::free(prec);
  }
}

}  // namespace

int main() {
  for (int mode : {TI8_MODE_BASE, TI8_MODE_CREST}) {
    run_size(16384, 1.0, true, mode);
    run_size(262144, 1.0, true, mode);
    run_size(2048LL * 4096LL, 1.0, true, mode);
    /* The fp16 scale saturates: an eight-rank fold past 127 * 65504. */
    run_size(262144, 1e5, false, mode);
    /* An fp16 payload whose fold leaves the dtype's range. */
    run_fp16(262144, mode);
    run_crafted(mode);
  }
  if (fails) { std::fprintf(stderr, "ar8_ti8: %d check(s) failed\n", fails); return 1; }
  std::printf("ar8_ti8: all checks passed\n");
  return 0;
}
