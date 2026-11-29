#pragma once
// r4d_ar_ti8_codec.h: the PURE tiered-int8 group arithmetic -- the tier choice a group's reduced
// scalars make -- shared by the device codec (r4d_ar_ti8.h) and the offline host meter
// (tools/ernie55/ti8_meter.cpp). No HIP types and no lane shuffles: the caller reduces a 32-element
// group to the scalars the choice needs -- m1 (largest |x|), m2 (second largest |x|), rms_rest,
// gidx (the largest's index in the group), mbits (the largest element's payload-dtype 16-bit
// pattern), rec_ok (whether that pattern round-trips) -- on the device across 4 lanes with
// __shfl_xor, on the host over a local array. ti8_pick then makes the IDENTICAL choice in both.
//
// The wire (38 B per 32 elements) and the decoder (r4d_ar_ti8.h ti8_decode_group) are
// mode-independent: the record tag (rec & 3) means the same thing whether the group was encoded in
// base or crest mode. base mode is byte-for-byte the original classifier; crest mode (advice V1)
// only changes which tier a group takes, never the wire layout or how a tier is decoded.
#include <cfloat>
#include <cmath>
#include <cstdint>

// Callable from device code under the HIP compiler, and plain host code in the meter and tests.
#if defined(__HIPCC__)
#define TI8_HD __host__ __device__
#else
#define TI8_HD
#endif

// 0 = base (today's classifier), 1 = crest (the V1 outlier classifier). A runtime value, never a
// per-rank env read inside a kernel: the host resolves it once and threads it to the launch.
enum Ti8Mode { TI8_MODE_BASE = 0, TI8_MODE_CREST = 1 };
// The three tiers, named so the meter and tests can read a group's choice without the magic 0/1/2.
enum Ti8Tier { TI8_TIER1 = 0, TI8_TIER2 = 1, TI8_TIER3 = 2 };

// base classifier thresholds (unchanged from the original codec): Tier 1 is kept while the largest
// is within TI8_RLIM of the smallest significant magnitude mn, where mn is floored at rms_rest *
// TI8_FLOOR_INV.
#ifndef TI8_RLIM
#define TI8_RLIM 253.0f
#endif
#ifndef TI8_FLOOR_INV
#define TI8_FLOOR_INV (1.0f / 96.0f)
#endif
// crest classifier thresholds (advice V1); BOTH tunable. Tier 3 (the WHT-32) fires only when the
// second largest is large both relative to the rest of the group (m2 > TI8_CREST_M2_RMS * rms_rest)
// AND to the largest (m2 > TI8_CREST_M2_M1 * m1) -- so a single dominant outlier (m1 >> m2) never
// rotates. Otherwise the largest is lifted out exactly (Tier 2, free: the record word is already on
// the wire) and the scale comes from the second largest; Tier 1 is the degenerate fallback (all
// zero, or a largest the payload dtype's record cannot hold).
#ifndef TI8_CREST_M2_RMS
#define TI8_CREST_M2_RMS 3.5f
#endif
#ifndef TI8_CREST_M2_M1
#define TI8_CREST_M2_M1 0.35f
#endif

// Choose a group's tier and, for Tiers 1 and 2, its scale amax and wire record. For Tier 3 it sets
// *tier = TI8_TIER3 and *rec_out = 2 and leaves *amax_out untouched: the caller forms amax from the
// rotated (WHT) group, exactly as both the device encoder and the meter do.
//   m1, m2    : largest and second-largest |x| in the group.
//   mn        : the base classifier's smallest significant magnitude (the device computes it with a
//               scan + 2 shuffles ONLY in base mode; crest ignores it -- pass FLT_MAX there).
//   rms_rest  : sqrt((sumsq - m1^2) / 31), the root-mean-square of the other 31 elements.
//   gidx      : index (0..31) of the largest element; mbits its payload-dtype 16-bit pattern.
//   rec_ok    : whether mbits round-trips through the payload dtype (ti8_rec_ok<T>); a bf16 payload
//               always holds a finite float, an fp16 payload's record can be +-Inf.
//   m2_rms,m2_m1 : the crest thresholds (TI8_CREST_M2_RMS / TI8_CREST_M2_M1 on the device; the
//               meter sweeps them to choose the operating point before a card run).
TI8_HD inline void ti8_pick(int mode, float m1, float m2, float mn, float rms_rest, int gidx,
                     unsigned int mbits, bool rec_ok, float m2_rms, float m2_m1, int* tier,
                     float* amax_out, unsigned int* rec_out) {
  if (mode == TI8_MODE_CREST) {
    if (m2 > m2_rms * rms_rest && m2 > m2_m1 * m1) {   // two comparable large elements -> rotate
      *tier = TI8_TIER3;
      *rec_out = 2u;
      return;
    }
    if (m1 > 0.f && rec_ok) {                           // lift the largest out exactly; scale from m2
      *tier = TI8_TIER2;
      *amax_out = m2;
      *rec_out = 1u | ((unsigned int)gidx << 4) | (mbits << 16);
      return;
    }
    if (m1 > 0.f) {                                     // nonzero but the record can't hold the max
      *tier = TI8_TIER3;                                // (fp16 fold past 65504): rotate, ship no
      *rec_out = 2u;                                    // value -- the base classifier's fallback too
      return;
    }
    *tier = TI8_TIER1;                                  // all zero
    *amax_out = m1;
    *rec_out = 0u;
    return;
  }
  // base: byte-for-byte the original classifier.
  if (m1 <= TI8_RLIM * mn) {
    *tier = TI8_TIER1;
    *amax_out = m1;
    *rec_out = 0u;
    return;
  }
  if (m2 <= TI8_RLIM * mn && rec_ok) {
    *tier = TI8_TIER2;
    *amax_out = m2;
    *rec_out = 1u | ((unsigned int)gidx << 4) | (mbits << 16);
    return;
  }
  *tier = TI8_TIER3;
  *rec_out = 2u;
}
