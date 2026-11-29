/* tests/r4d_emu: the fused `rmsnorm_quant_fp8` (libr4d/r4d_fused_quant.hip) against the two ops it
 * replaces -- `rmsnorm` and `quant_act_fp8` -- on an input that is a STRIDED COLUMN SLICE of a
 * wider buffer.
 *
 * That is the shape a tensor-parallel rank's input has. arch/ernie55 issues the routed FFN's norm
 * over `bcol(m.ffn_ar, hidden, Lt, T)` (arch/ernie55/ernie55.cpp, ov_ffn_tail's `comb_opd`), a
 * [T, Lt] view of a [T, world*Lt] buffer at a column offset: the row pitch is world*Lt, not Lt, and
 * the first column is not 0. A fused kernel that indexed row r by r*n would read the wrong columns
 * of every row but the first and, past the last row, bytes of the next buffer; the pair it replaces
 * reads the row pitch (r4d_model_bf16.hip's rmsnorm_body, r4d_quant_act_fp8.hip's rad_quant_act_fp8,
 * both through r4d_row_pitch / r4d_rows_pitch), so the two must agree byte for byte here.
 *
 * The pair's first op is restated in the test (chain_norm, rmsnorm_body's arithmetic at the launch's
 * own workgroup width) rather than called: r4d_model_bf16.hip, which holds the `rmsnorm` entry, also
 * holds the all-reduce's p2p copy and so links r4d_ar_oneshot_2rank_exact.hip, whose host HIP calls
 * (hipHostMalloc, hipExtMallocWithFlags, hipHostGetDevicePointer, ...) the emulator does not
 * provide. The pair's second op is the real entry, r4d_rad_quant_act_fp8, which the emulator set
 * already builds. The restatement is the one tests/r4d_emu/test_norm.cpp uses for the joins, and it
 * is exact: the sum of squares is folded in kR4dSumLanes' partition (lane v adds columns v, v+256,
 * ... in order) and the wave sums are added from the first, so the only freedom is the workgroup
 * width, which r4d_act_threads fixes and the test reads.
 *
 * Every case checks four things:
 *   1. the fused op's bf16 output, E4M3 codes and f32 scales are byte-identical to the pair's;
 *   2. the fused op on a DENSE copy of the same values gives the same three, so the strided arm is
 *      reading the slice and not a coincidence of the reference;
 *   3. every byte of the wide buffer is unchanged (the input is an input, and in particular the
 *      columns and rows outside the slice keep their sentinel);
 *   4. the launch succeeded.
 *
 * The cases vary the row count (one row, several, and one past the 32-row gate where the launch
 * widens from 1024 to 512 threads), the column offset, the row pitch, the trailing padding, the gain
 * dtype (f32 and bf16, the fused kernel's two WF32 paths) and the last scale group (whole, and a
 * partial one -- n = 448 is three whole 128-column blocks and a half one). */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_common.h"   /* r4d_act_threads: the width the launch picks, and so the sum's order */
#include "ref_host.h"     /* b2f, f2b: libr4d's bf16 conversions */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_cases = 0, g_fail = 0;

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_f(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
static RadParam pk_s(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* Tensor builders: rank 1 and 2, the strides given (a row pitch in elements, the last stride 1). */
static RadTensor t1(void* d, int dt, long long n, long long s) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = s; return t;
}
static RadTensor t2(void* d, int dt, long long r0, long long r1, long long s0, long long s1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1;
    t.stride[0] = s0; t.stride[1] = s1; return t;
}

/* ------------------------------------------------------------------ the unfused norm, restated */

/* rmsnorm_body's sum of squares (r4d_model_bf16.hip): lane v < 256 adds v, v+256, ... in column
 * order, the lanes past it add nothing, and block_sum adds the wave sums from the first. `waves` is
 * the launch's THR / 32, which r4d_act_threads picks and the caller reads; a wider block's extra
 * lanes are the zeros the kernel's `r4d_lanes_sumsq` returns for them. */
static float block_factor(const std::vector<float>& v, int n, float eps, int waves) {
    float part[1024] = {0.0f};
    for (int t = 0; t < 256; ++t) {
        float s = 0.0f;
        for (int k = 0; t + 256 * k < n; ++k) { const float x = v[(size_t)(t + 256 * k)]; s += x * x; }
        part[t] = s;
    }
    float total = 0.0f;
    for (int w = 0; w < waves; ++w) {
        float l[32];
        for (int i = 0; i < 32; ++i) l[i] = part[w * 32 + i];
        for (int d = 16; d >= 1; d >>= 1) {
            float nl[32];
            for (int i = 0; i < 32; ++i) nl[i] = l[i] + l[i ^ d];
            std::memcpy(l, nl, sizeof l);
        }
        total += l[0];
    }
    return 1.0f / std::sqrt(total / (float)n + eps);
}

/* rmsnorm_body's second pass: y = bf16(x * s * (g + wadd)), wadd 0 and mult 1 as the plugin
 * declares them. `g` is the gain as the kernel reads it (f32, or a bf16 gain widened). */
static std::vector<uint16_t> chain_norm(const std::vector<uint16_t>& x, const std::vector<float>& g,
                                        int n, float eps, int waves) {
    std::vector<float> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = b2f(x[(size_t)i]);
    const float s = block_factor(v, n, eps, waves);
    std::vector<uint16_t> y((size_t)n);
    for (int i = 0; i < n; ++i) y[(size_t)i] = f2b(b2f(x[(size_t)i]) * s * g[(size_t)i]);
    return y;
}

/* ------------------------------------------------------------------ one case */

/* `c0` is the slice's first column and `ld` its row pitch, both in elements; `extra` rows past M
 * are in the buffer and outside the slice. */
static void normq_case(int M, int n, int c0, int ld, int extra, bool w_bf16) {
    const int R = M + extra, nkb = (n + 127) / 128;
    const float eps = 1e-6f;
    const int waves = r4d_act_threads(M, n) / 32;
    std::mt19937 g(1234 + M * 7 + n * 3 + c0 + (w_bf16 ? 1 : 0));

    std::vector<uint16_t> wide((size_t)R * (size_t)ld, 0x5a5a);
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < n; ++i) wide[(size_t)r * (size_t)ld + (size_t)c0 + (size_t)i] = (uint16_t)(g() & 0xffff);
    const std::vector<uint16_t> wide_in = wide;   /* what the input buffer held before the launch */

    /* A gain away from zero: the norm's expression adds wadd (0) and multiplies, and a signed zero
     * would make the bf16 rounding of the product depend on a sign the two arms need not share. */
    std::vector<float> gf((size_t)n);
    std::vector<uint16_t> gb((size_t)n);
    for (int i = 0; i < n; ++i) {
        gf[(size_t)i] = 1.0f + (float)((int)(g() % 401) - 200) / 400.0f;   /* [0.5, 1.5] */
        gb[(size_t)i] = f2b(gf[(size_t)i]);
    }
    std::vector<float> gbf((size_t)n);
    for (int i = 0; i < n; ++i) gbf[(size_t)i] = b2f(gb[(size_t)i]);

    const size_t nq = (size_t)M * (size_t)n, ns = (size_t)M * (size_t)nkb * 4, no = (size_t)M * (size_t)n * 2;
    std::vector<uint8_t> q(nq, 0x5a), s(ns, 0x5a), ob(no, 0x5a);
    std::vector<uint8_t> qd(nq, 0x5a), sd(ns, 0x5a), obd(no, 0x5a);
    std::vector<uint8_t> q2(nq, 0x5a), s2(ns, 0x5a);
    std::vector<uint16_t> dense((size_t)M * (size_t)n);

    /* The pair's bf16 norm output, from the restated first op. */
    for (int r = 0; r < M; ++r) {
        std::vector<uint16_t> row((size_t)n);
        for (int i = 0; i < n; ++i) row[(size_t)i] = wide[(size_t)r * (size_t)ld + (size_t)c0 + (size_t)i];
        const auto y = chain_norm(row, w_bf16 ? gbf : gf, n, eps, waves);
        std::memcpy(&dense[(size_t)r * (size_t)n], y.data(), (size_t)n * 2);
    }

    /* Arm 1: the fused entry, on the strided slice. */
    RadTensor t[6]{};
    t[0] = t2(wide.data() + c0, RAD_BF16, M, n, ld, 1);
    t[2] = w_bf16 ? t1(gb.data(), RAD_BF16, n, 1) : t1(gf.data(), RAD_F32, n, 1);
    t[3] = t2(q.data(), RAD_F8E4M3, M, n, n, 1);
    t[4] = t2(s.data(), RAD_F32, M, nkb, nkb, 1);
    t[5] = t2(ob.data(), RAD_BF16, M, n, n, 1);
    RadParam p[6] = {pk_i("M", M), pk_i("n", n), pk_f("eps", eps), pk_i("group", 128),
                     pk_s("dtype", "bf16"), pk_f("wadd", 0.0)};
    RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 6;
    const int rc = r4d_rad_rmsnorm_quant_fp8(&a, nullptr);

    /* Arm 2: the fused entry again, on a dense copy of the same values (the control). */
    RadTensor td[6]{};
    td[0] = t2(dense.data(), RAD_BF16, M, n, n, 1);
    td[2] = t[2];
    td[3] = t2(qd.data(), RAD_F8E4M3, M, n, n, 1);
    td[4] = t2(sd.data(), RAD_F32, M, nkb, nkb, 1);
    td[5] = t2(obd.data(), RAD_BF16, M, n, n, 1);
    RadArgs ad{}; ad.t = td; ad.n_t = 6; ad.p = p; ad.n_p = 6;
    const int rcd = r4d_rad_rmsnorm_quant_fp8(&ad, nullptr);

    /* Arm 3: the pair's second op, the real quantiser, on the restated norm output. */
    RadTensor tq[3]{};
    tq[0] = t2(dense.data(), RAD_BF16, M, n, n, 1);
    tq[1] = t2(q2.data(), RAD_F8E4M3, M, n, n, 1);
    tq[2] = t2(s2.data(), RAD_F32, M, nkb, nkb, 1);
    RadParam pq[3] = {pk_i("n", n), pk_i("group", 128), pk_s("dtype", "bf16")};
    RadArgs aq{}; aq.t = tq; aq.n_t = 3; aq.p = pq; aq.n_p = 3;
    const int rcq = r4d_rad_quant_act_fp8(&aq, nullptr);

    char name[160];
    std::snprintf(name, sizeof name, "rmsnorm_quant_fp8 M=%d n=%d col=%d pitch=%d%s gain=%s",
                  M, n, c0, ld, extra ? " +rows" : "", w_bf16 ? "bf16" : "f32");

    int bad = 0;
    if (rc != RAD_OK || rcd != RAD_OK || rcq != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc fused %d dense %d quant %d (want %d)\n", name, rc, rcd, rcq, RAD_OK);
        return;
    }
    /* 1. the fused op against the pair. */
    if (std::memcmp(ob.data(), dense.data(), no) != 0) ++bad;
    if (std::memcmp(q.data(), q2.data(), nq) != 0) ++bad;
    if (std::memcmp(s.data(), s2.data(), ns) != 0) ++bad;
    /* 2. the strided arm against the dense one. */
    if (std::memcmp(q.data(), qd.data(), nq) != 0) ++bad;
    if (std::memcmp(s.data(), sd.data(), ns) != 0) ++bad;
    if (std::memcmp(ob.data(), obd.data(), no) != 0) ++bad;
    /* 3. the input buffer is untouched, the slice and the sentinel columns and rows alike. */
    if (std::memcmp(wide.data(), wide_in.data(), wide.size() * 2) != 0) ++bad;

    ++g_cases;
    if (bad) {
        ++g_fail;
        std::printf("FAIL %s: %d of the 7 comparisons differ (fused vs pair q/s/bf16, strided vs "
                    "dense q/s/bf16, input buffer)\n", name, bad);
        return;
    }
    std::printf("ok   %s: 7 of 7 identical (waves %d, %d scale blocks%s)\n", name, waves, nkb,
                n % 128 ? ", last partial" : "");
}

int main() {
    /* One row, and a partial last scale group (448 = 3 whole 128s and a half). */
    normq_case(1, 448, 32, 608, 1, false);
    /* Several rows, a non-zero column offset, trailing padding, a bf16 gain. */
    normq_case(3, 448, 64, 576, 2, false);
    normq_case(5, 576, 128, 768, 3, true);
    /* Whole scale groups only (512 = 4 x 128), f32 gain. */
    normq_case(2, 512, 16, 544, 1, false);
    /* Past the 32-row gate: the launch widens to 512 threads, so the sum's wave count changes and
     * the partition must not. */
    normq_case(33, 448, 16, 464, 0, true);
    std::printf("normq_strided: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
