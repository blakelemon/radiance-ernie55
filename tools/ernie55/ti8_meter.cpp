// tools/ernie55/ti8_meter.cpp: offline host meter for the tiered-int8 all-reduce wire's outlier
// classifier (libr4d/r4d_ar_ti8.h). No HIP: it runs the SAME tier-choice arithmetic the device
// kernel runs -- r4d_ar_ti8_codec.h ti8_pick, included here -- over synthetic tensors shaped like
// the three quantized all-reduce sites, and prints, per classifier mode, the tier trigger rates and
// the signal-to-noise of the eight-shard sum. The point is to choose the crest thresholds before a
// card run: it prints base vs crest at the advice's thresholds (m2 > 3.5*rms_rest && m2 > 0.35*m1)
// and at two neighbours.
//
// The header r4d_ar_ti8.h itself cannot compile on the host (it includes <hip/hip_runtime.h>,
// <hip/hip_fp16.h>, <hip/hip_bf16.h> and uses __device__, __shfl_xor, __half, __hip_bfloat16), so
// the pure decision is factored into r4d_ar_ti8_codec.h (no HIP types, no shuffles), which both the
// device header and this meter include. The group encode/decode below is the host transcription of
// the device ti8_encode_group_v / ti8_decode_group over a local 32-element array (the device spreads
// the 32 across 4 lanes and reduces with __shfl_xor; the arithmetic -- max1/max2/sumsq, rms_rest,
// ti8_pick, the orthonormal WHT-32, the amax/127 scale with fp16 round and saturation, the int8
// round -- is identical). The eight-shard fold mirrors r4d_ar_twoshot_8rank_ti8's reduce: the owner
// (rank 0) reads its own contribution exact, the seven peers are phase-1 encoded+decoded, the eight
// are fp32-folded in ascending rank order, and the fold is phase-2 re-encoded+decoded (what the owner
// stores and every rank assembles). The reference is the exact fp32 fold rounded to bf16 (the exact
// wire's store).
#include "r4d_ar_ti8_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// ---- payload-dtype (bf16) 16-bit pattern, host ----------------------------------------------
// The wire payload is bf16, so the Tier 2 record holds a bf16 pattern and every finite float fits
// (bf16's exponent is fp32's): rec_ok is always true here. Round-to-nearest-even, as __float2bf16.
unsigned int bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x8000u + ((u >> 16) & 1u);   // round to nearest even
  return (unsigned int)(u >> 16);
}
float bf16_from_bits(unsigned int b) {
  const uint32_t u = (b & 0xFFFFu) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// fp16 round-trip of the group scale, as __half2float(__float2half(x)) on the device. _Float16 is
// the host's IEEE binary16 (g++ on x86-64 with SSE2); the meter is built host-only.
float fp16_round(float f) { return (float)(_Float16)f; }

// Orthonormal WHT-32 over a local 32-element group -- the same transform the device ti8_wht32 does
// with in-register (h=1,2,4) and cross-lane (h=8,16) butterflies, written here over a full array.
// Its own inverse (1/sqrt(32) each way).
void wht32(float* v) {
  for (int h = 1; h < 32; h <<= 1)
    for (int i = 0; i < 32; ++i)
      if ((i & h) == 0) {
        const float x = v[i], y = v[i ^ h];
        v[i] = x + y;
        v[i ^ h] = x - y;
      }
  const float nrm = 0.17677669529663687f;   // 1/sqrt(32)
  for (int i = 0; i < 32; ++i) v[i] *= nrm;
}

// Encode one 32-element group. Fills codes[32] (int8), the wire record, and the fp16 scale; returns
// the tier (Ti8Tier). mode is Ti8Mode; m2_rms/m2_m1 are the crest thresholds (unused in base).
int enc_group(const float* v, int mode, float m2_rms, float m2_m1, signed char* codes,
              unsigned int* rec, float* scale) {
  float m1 = -1.f, m2 = 0.f, sumsq = 0.f;
  int li = 0;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(v[i]);
    sumsq += v[i] * v[i];
    if (a > m1) { m2 = m1; m1 = a; li = i; }
    else if (a > m2) m2 = a;
  }
  const int gidx = li;                 // lowest index wins an intra-group tie (strict >)
  const float mval = v[li];
  const float rms_rest = std::sqrt(std::max(0.f, sumsq - m1 * m1) * (1.0f / 31.0f));
  float mn = FLT_MAX;                  // base only; crest ignores it
  if (mode == TI8_MODE_BASE) {
    const float delta = rms_rest * TI8_FLOOR_INV;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(v[i]);
      if (a >= delta && a > 0.f && a < mn) mn = a;
    }
  }
  int tier;
  float amax = 0.f;
  unsigned int rc;
  ti8_pick(mode, m1, m2, mn, rms_rest, gidx, bf16_bits(mval), /*rec_ok=*/true, m2_rms, m2_m1,
           &tier, &amax, &rc);
  float w[32];
  std::memcpy(w, v, sizeof w);
  if (tier == TI8_TIER3) {
    wht32(w);
    amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[i]));
  }
  *rec = rc;
  float s = fp16_round(amax * (1.0f / 127.0f));
  if (s > 65504.f) s = 65504.f;        // scale saturation (matches the device)
  else if (!(s > 0.f)) s = 1.0f;       // underflow / degenerate -> 1.0 (matches the device)
  const float inv = 1.0f / s;
  for (int i = 0; i < 32; ++i) {
    int qi = (int)std::rintf(w[i] * inv);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    codes[i] = (signed char)qi;
  }
  *scale = s;
  return tier;
}

// Decode one 32-element group (mode-independent: reads only the record tag), the host transcription
// of ti8_decode_group.
void dec_group(const signed char* codes, unsigned int rec, float s, float* v) {
  for (int i = 0; i < 32; ++i) v[i] = (float)codes[i] * s;
  const unsigned int tag = rec & 3u;
  if (tag == 2u) wht32(v);
  else if (tag == 1u) {
    const int oi = (int)((rec >> 4) & 31u);
    v[oi] = bf16_from_bits(rec >> 16);
  }
}

// ---- synthetic site data --------------------------------------------------------------------
struct Site {
  const char* name;
  int width;        // the all-reduce width (hidden dim) -- groups per row = width/32
  double p_out;     // per-group probability of carrying outliers
  double cancel;    // common-mode strength (fraction of the per-channel scale) that cancels in sum
};

// The three quantized all-reduce sites and their measured widths (advice section 2): vha 8192 (44.4%
// of bytes), ffn 6144 (33.3%), out 4096 (22.2%). out/ffn are the residual-stream sites with the
// heaviest SwiGLU/MoE outliers and the worst cross-rank cancellation, so they get more outliers and
// more cancellation; vha is a rank-16 attention projection whose errors smooth downstream.
const Site kSites[] = {
    {"vha", 8192, 0.03, 0.5},
    {"ffn", 6144, 0.10, 2.5},
    {"out", 4096, 0.12, 3.0},
};

// One group's 8 shard contributions (32 x 8), plus the per-channel scales, filled for group g.
// Model: a fixed per-channel lognormal-ish scale spread (channel heterogeneity inside the group);
// an iid Gaussian per (shard, element); a common-mode component added with alternating sign across
// the 8 shards so it cancels in the sum (partial cross-rank cancellation -- sum|shard| >> |sum|);
// and, at the site's outlier rate, 1/2/4 outlier elements of 5x-40x the channel scale added to every
// shard (a real large activation value, present in each partial sum).
struct GroupData {
  float shard[8][32];
  float chan[32];
};
void gen_group(const Site& s, std::mt19937& rng, GroupData& d) {
  std::normal_distribution<float> gauss(0.f, 1.f);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  for (int c = 0; c < 32; ++c)
    d.chan[c] = std::exp2(2.0 * (u01(rng) - 0.5));   // 0.5x .. 2x per-channel scale spread
  // common-mode per element (cancels across the 8 shards)
  float common[32];
  for (int i = 0; i < 32; ++i) common[i] = s.cancel * d.chan[i] * gauss(rng);
  for (int r = 0; r < 8; ++r)
    for (int i = 0; i < 32; ++i)
      d.shard[r][i] = d.chan[i] * gauss(rng) + ((r & 1) ? -common[i] : common[i]);
  // outliers: 1, 2 or 4 elements, 5x-40x the channel scale, added to every shard (a real large
  // activation value, present in each partial sum)
  if (u01(rng) < s.p_out) {
    static const int kCount[3] = {1, 2, 4};
    const int n = kCount[(int)(u01(rng) * 3) % 3];
    for (int k = 0; k < n; ++k) {
      const int pos = (int)(u01(rng) * 32) % 32;
      const float mag = d.chan[pos] * (5.0f + 35.0f * u01(rng)) * ((u01(rng) < 0.5f) ? -1.f : 1.f);
      for (int r = 0; r < 8; ++r) d.shard[r][pos] += mag;
    }
  }
}

// ---- the eight-shard fold (mirrors r4d_ar_twoshot_8rank_ti8's reduce) ------------------------
struct Meter {
  long groups = 0;
  long tier[3] = {0, 0, 0};       // T1/T2/T3 encode counts (phase-1 peers + phase-2)
  double sum_sig2 = 0.0, sum_err2 = 0.0;   // for the aggregate SNR
  double max_err_over_rms = 0.0;           // max |err| / group rms
  double worst_grp_snr = 1e30;             // min over groups of the group SNR (dB)
  std::vector<double> per_elem_snr_db;     // per-element SNR (dB), for mean and p1
};

void fold_group(const GroupData& d, int mode, float m2_rms, float m2_m1, Meter& m) {
  float acc[32];
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  for (int r = 0; r < 8; ++r) {
    float v[32];
    if (r == 0) {
      std::memcpy(v, d.shard[0], sizeof v);          // owner exact from the input
    } else {
      signed char codes[32];
      unsigned int rec;
      float scale;
      const int t = enc_group(d.shard[r], mode, m2_rms, m2_m1, codes, &rec, &scale);
      m.tier[t]++;
      dec_group(codes, rec, scale, v);
    }
    for (int i = 0; i < 32; ++i) acc[i] += v[i];
  }
  signed char codes[32];
  unsigned int rec;
  float scale;
  const int t2 = enc_group(acc, mode, m2_rms, m2_m1, codes, &rec, &scale);
  m.tier[t2]++;
  float out[32];
  dec_group(codes, rec, scale, out);

  // reference: exact fp32 fold rounded to bf16 (the exact wire's store)
  double sig2 = 0.0;
  float exact[32];
  for (int i = 0; i < 32; ++i) exact[i] = bf16_from_bits(bf16_bits(acc[i]));
  for (int i = 0; i < 32; ++i) sig2 += (double)exact[i] * exact[i];
  const double rms = std::sqrt(sig2 / 32.0);
  double err2 = 0.0;
  for (int i = 0; i < 32; ++i) {
    const double e = (double)out[i] - (double)exact[i];
    err2 += e * e;
    m.max_err_over_rms = std::max(m.max_err_over_rms, rms > 0 ? std::fabs(e) / rms : 0.0);
    // per-element SNR, clamped (err==0 -> cap); a true zero is reported at the cap.
    const double sig_e = (double)exact[i] * exact[i];
    const double snr = 10.0 * std::log10((sig_e + 1e-30) / (e * e + 1e-30));
    m.per_elem_snr_db.push_back(std::min(snr, 120.0));
  }
  m.sum_sig2 += sig2;
  m.sum_err2 += err2;
  const double grp_snr = 10.0 * std::log10((sig2 + 1e-30) / (err2 + 1e-30));
  m.worst_grp_snr = std::min(m.worst_grp_snr, std::min(grp_snr, 120.0));
  m.groups++;
}

double percentile(std::vector<double> v, double q) {   // q in [0,1]; v copied/sorted
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = q * (v.size() - 1);
  const size_t lo = (size_t)idx;
  const double frac = idx - lo;
  return lo + 1 < v.size() ? v[lo] * (1 - frac) + v[lo + 1] * frac : v[lo];
}

void run_one(const Site& s, int mode, float m2_rms, float m2_m1, int rows, Meter& m) {
  std::mt19937 rng(0x7E11u + 1009 * s.width + (mode == TI8_MODE_CREST ? 7 : 0));
  const int groups_per_row = s.width / 32;
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < groups_per_row; ++g) {
      GroupData d;
      gen_group(s, rng, d);
      fold_group(d, mode, m2_rms, m2_m1, m);
    }
}

struct Row {
  std::string label;
  double t1, t2, t3;       // fractions
  double snr_mean, snr_p1, snr_worst;
  double maxerr;
};

Row summarize(const std::string& label, const Meter& m) {
  Row r;
  r.label = label;
  const long tot = m.tier[0] + m.tier[1] + m.tier[2];
  r.t1 = tot ? 100.0 * m.tier[0] / tot : 0.0;
  r.t2 = tot ? 100.0 * m.tier[1] / tot : 0.0;
  r.t3 = tot ? 100.0 * m.tier[2] / tot : 0.0;
  r.snr_mean = 10.0 * std::log10((m.sum_sig2 + 1e-30) / (m.sum_err2 + 1e-30));
  r.snr_p1 = percentile(m.per_elem_snr_db, 0.01);
  r.snr_worst = m.worst_grp_snr;   // min group SNR (dB)
  r.maxerr = m.max_err_over_rms;
  return r;
}

void print_table(const Site& s, const std::vector<Row>& rows) {
  std::printf("\nsite %s (width %d, %d groups/row, outlier rate %.0f%%, cancel %.1f):\n", s.name,
              s.width, s.width / 32, 100.0 * s.p_out, s.cancel);
  std::printf("  %-22s %6s %6s %6s   %8s %8s %8s   %10s\n", "mode", "T1%", "T2%", "T3%",
              "SNRmean", "SNRp1", "SNRworst", "maxErr/rms");
  for (const Row& r : rows)
    std::printf("  %-22s %6.2f %6.2f %6.2f   %8.1f %8.1f %8.1f   %10.3f\n", r.label.c_str(),
                r.t1, r.t2, r.t3, r.snr_mean, r.snr_p1, r.snr_worst, r.maxerr);
}

}  // namespace

int main(int argc, char** argv) {
  int rows = 64;
  if (argc > 1) rows = std::max(1, std::atoi(argv[1]));
  std::printf("ti8 offline codec meter (host, r4d_ar_ti8_codec.h ti8_pick): %d rows/site, "
              "8-shard fold, bf16 wire\n", rows);
  std::printf("crest thresholds: advice m2_rms=3.5 m2_m1=0.35, neighbours (2.5,0.25) and "
              "(4.5,0.45)\n");

  // base at the device thresholds; crest at the advice point and the two neighbours.
  struct Cfg { const char* label; int mode; float m2_rms, m2_m1; };
  const Cfg cfgs[] = {
      {"base", TI8_MODE_BASE, 0.f, 0.f},
      {"crest 3.5 / 0.35", TI8_MODE_CREST, 3.5f, 0.35f},
      {"crest 2.5 / 0.25", TI8_MODE_CREST, 2.5f, 0.25f},
      {"crest 4.5 / 0.45", TI8_MODE_CREST, 4.5f, 0.45f},
  };

  for (const Site& s : kSites) {
    std::vector<Row> rows_out;
    for (const Cfg& c : cfgs) {
      Meter m;
      run_one(s, c.mode, c.m2_rms, c.m2_m1, rows, m);
      rows_out.push_back(summarize(c.label, m));
    }
    print_table(s, rows_out);
  }
  std::printf("\nSNR in dB (higher is better); T1/T2/T3 are tier trigger rates over all encodes "
              "(phase-1 peers + phase-2).\nmaxErr/rms is the worst |error| over the group rms of the "
              "exact 8-shard sum.\n");
  return 0;
}
