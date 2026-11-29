/* tests/r4d_emu: the fused `gate_quant_fp8` (libr4d/r4d_fused_quant.hip, the two-operand sigmoid
 * form, mode 1) against the two ops it replaces -- `act_mul` (sigmoid) and `quant_act_fp8` -- on a
 * gate that is a STRIDED COLUMN SLICE of a wider buffer.
 *
 * That is the shape a tensor-parallel rank's gate has. arch/ernie55's HCA and MLA gate (the
 * RADIANCE_ERNIE55_FUSE_GATEQ fusion) multiplies the attention output by a column of the [q|gate]
 * projection; the fused kernel reads the gate at its own row pitch (gate_quant_fp8_body's `gr = g +
 * row * g_ld`, r4d_fused_quant.hip:357) and the up at its own (`xr = x + row * x_ld`), so a strided
 * gate and a strided up must give the pair's bytes. The pair reads the row pitch too (act_mul through
 * r4d_rows_pitch, quant_act_fp8 through r4d_row_pitch), so the two must agree byte for byte here.
 *
 * The pair's first op is restated in the test (chain_mul, act_mul_body's arithmetic: the activation
 * rounded to bf16 before the product, the product rounded to bf16 after -- r4d_encoder_bf16.hip's
 * f32_to_bf16(bf2f(f32_to_bf16(act(a))) * bf2f(b))) rather than called: r4d_encoder_bf16.hip, which
 * holds the `act_mul` entry, is not in the emulator set. The pair's second op is the real entry,
 * r4d_rad_quant_act_fp8, and the fused arm is the real r4d_rad_gate_quant_fp8; both the emulator set
 * already builds. The restatement is exact: the only arithmetic is the sigmoid, the two bf16
 * roundings and the product, in the kernel's order.
 *
 * The fused kernel's quantiser is quant_act_fp8's own (quant_groups, the same per-(row, 128) E4M3
 * amax), so arm 3 -- the real quantiser over the restated product -- is the pair's codes.
 *
 * Every case checks four things:
 *   1. the fused op's bf16 product, E4M3 codes and f32 scales are byte-identical to the pair's;
 *   2. the fused op on a DENSE copy of the same values gives the same three, so the strided arm is
 *      reading the slice and not a coincidence of the reference;
 *   3. every byte of the wide gate and up buffers is unchanged (the inputs are inputs, and in
 *      particular the columns and rows outside the slice keep their sentinel);
 *   4. the launch succeeded.
 *
 * The cases vary the row count (one row, several, and one past the row gate), the column offset and
 * row pitch of the gate (and, in one case, of the up), the trailing padding, and the last scale group
 * (whole, and a partial one -- n = 448 is three whole 128-column blocks and a half one). */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "ref_host.h"     /* b2f, f2b: libr4d's bf16 conversions */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_cases = 0, g_fail = 0;

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_s(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* Tensor builders: rank 1 and 2, the strides given (a row pitch in elements, the last stride 1). */
static RadTensor t1(void* d, int dt, long long n, long long s) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = s; return t;
}
static RadTensor t2(void* d, int dt, long long r0, long long r1, long long s0, long long s1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1;
    t.stride[0] = s0; t.stride[1] = s1; return t;
}

/* ------------------------------------------------------------------ the unfused act_mul, restated */

/* act_mul_body (r4d_encoder_bf16.hip) for the sigmoid: g = bf16(sigmoid(bf16(a))), y = bf16(g * b).
 * The activation is rounded to bf16 before the product because the unfused pair stores it; the
 * product is rounded to bf16 as the bf16 store does. */
static uint16_t chain_mul(uint16_t a, uint16_t b) {
    const float gv = b2f(a);
    const uint16_t ab = f2b(1.0f / (1.0f + expf(-gv)));
    return f2b(b2f(ab) * b2f(b));
}

/* ------------------------------------------------------------------ one case */

/* The gate is a [M, n] column slice at `c0g` of a `ldg`-wide buffer; the up at `c0x` of an `ldx`-wide
 * one; `extra` rows past M are in both buffers and outside the slices. */
static void gateq_case(int M, int n, int c0g, int ldg, int c0x, int ldx, int extra) {
    const int Rg = M + extra, Rx = M + extra, nkb = (n + 127) / 128;
    std::mt19937 g(4321 + M * 7 + n * 3 + c0g * 5 + c0x + (ldg & 7));

    std::vector<uint16_t> wgate((size_t)Rg * (size_t)ldg, 0x5a5a);
    std::vector<uint16_t> wup((size_t)Rx * (size_t)ldx, 0x6b6b);
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < n; ++i) {
            wgate[(size_t)r * (size_t)ldg + (size_t)c0g + (size_t)i] = (uint16_t)(g() & 0xffff);
            wup[(size_t)r * (size_t)ldx + (size_t)c0x + (size_t)i] = (uint16_t)(g() & 0xffff);
        }
    const std::vector<uint16_t> wgate_in = wgate, wup_in = wup;   /* the inputs before the launch */

    /* The pair's bf16 product, from the restated first op, and a dense copy for the fused control. */
    std::vector<uint16_t> dense((size_t)M * (size_t)n);
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < n; ++i) {
            const uint16_t a = wgate[(size_t)r * (size_t)ldg + (size_t)c0g + (size_t)i];
            const uint16_t b = wup[(size_t)r * (size_t)ldx + (size_t)c0x + (size_t)i];
            dense[(size_t)r * (size_t)n + (size_t)i] = chain_mul(a, b);
        }

    const size_t nq = (size_t)M * (size_t)n, ns = (size_t)M * (size_t)nkb * 4, no = (size_t)M * (size_t)n * 2;
    std::vector<uint8_t> q(nq, 0x5a), s(ns, 0x5a), ob(no, 0x5a);
    std::vector<uint8_t> qd(nq, 0x5a), sd(ns, 0x5a), obd(no, 0x5a);
    std::vector<uint8_t> q2(nq, 0x5a), s2(ns, 0x5a);

    /* Arm 1: the fused entry, on the strided slices. Operands g, x, q, s, y. */
    RadTensor t[5]{};
    t[0] = t2(wgate.data() + c0g, RAD_BF16, M, n, ldg, 1);
    t[1] = t2(wup.data() + c0x, RAD_BF16, M, n, ldx, 1);
    t[2] = t2(q.data(), RAD_F8E4M3, M, n, n, 1);
    t[3] = t2(s.data(), RAD_F32, M, nkb, nkb, 1);
    t[4] = t2(ob.data(), RAD_BF16, M, n, n, 1);
    RadParam p[3] = {pk_i("n", n), pk_i("group", 128), pk_s("act", "sigmoid")};
    RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 3;
    const int rc = r4d_rad_gate_quant_fp8(&a, nullptr);

    /* Arm 2: the fused entry again, on dense copies of the same gate and up values (the control). */
    std::vector<uint16_t> denseg((size_t)M * (size_t)n), denseu((size_t)M * (size_t)n);
    for (int r = 0; r < M; ++r)
        for (int i = 0; i < n; ++i) {
            denseg[(size_t)r * (size_t)n + (size_t)i] = wgate[(size_t)r * (size_t)ldg + (size_t)c0g + (size_t)i];
            denseu[(size_t)r * (size_t)n + (size_t)i] = wup[(size_t)r * (size_t)ldx + (size_t)c0x + (size_t)i];
        }
    RadTensor td[5]{};
    td[0] = t2(denseg.data(), RAD_BF16, M, n, n, 1);
    td[1] = t2(denseu.data(), RAD_BF16, M, n, n, 1);
    td[2] = t2(qd.data(), RAD_F8E4M3, M, n, n, 1);
    td[3] = t2(sd.data(), RAD_F32, M, nkb, nkb, 1);
    td[4] = t2(obd.data(), RAD_BF16, M, n, n, 1);
    RadArgs ad{}; ad.t = td; ad.n_t = 5; ad.p = p; ad.n_p = 3;
    const int rcd = r4d_rad_gate_quant_fp8(&ad, nullptr);

    /* Arm 3: the pair's second op, the real quantiser, on the restated product. */
    RadTensor tq[3]{};
    tq[0] = t2(dense.data(), RAD_BF16, M, n, n, 1);
    tq[1] = t2(q2.data(), RAD_F8E4M3, M, n, n, 1);
    tq[2] = t2(s2.data(), RAD_F32, M, nkb, nkb, 1);
    RadParam pq[3] = {pk_i("n", n), pk_i("group", 128), pk_s("dtype", "bf16")};
    RadArgs aq{}; aq.t = tq; aq.n_t = 3; aq.p = pq; aq.n_p = 3;
    const int rcq = r4d_rad_quant_act_fp8(&aq, nullptr);

    char name[192];
    std::snprintf(name, sizeof name,
                  "gate_quant_fp8 M=%d n=%d gate[col=%d pitch=%d] up[col=%d pitch=%d]%s",
                  M, n, c0g, ldg, c0x, ldx, extra ? " +rows" : "");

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
    /* 3. the input buffers are untouched, the slices and the sentinel columns and rows alike. */
    if (std::memcmp(wgate.data(), wgate_in.data(), wgate.size() * 2) != 0) ++bad;
    if (std::memcmp(wup.data(), wup_in.data(), wup.size() * 2) != 0) ++bad;

    ++g_cases;
    if (bad) {
        ++g_fail;
        std::printf("FAIL %s: %d of the 9 comparisons differ (fused vs pair q/s/bf16, strided vs "
                    "dense q/s/bf16, both input buffers)\n", name, bad);
        return;
    }
    std::printf("ok   %s: 9 of 9 identical (%d scale blocks%s)\n", name, nkb,
                n % 128 ? ", last partial" : "");
}

int main() {
    /* One row, a strided gate, a partial last scale group (448 = 3 whole 128s and a half). */
    gateq_case(1, 448, 32, 608, 0, 448, 1);
    /* Several rows, non-zero column offsets on both, trailing padding. */
    gateq_case(3, 448, 64, 576, 16, 464, 2);
    /* Both gate and up strided, a different pitch each, bf16-ish values, extra rows. */
    gateq_case(5, 576, 128, 768, 64, 640, 3);
    /* Whole scale groups only (512 = 4 x 128), dense up. */
    gateq_case(2, 512, 16, 544, 0, 512, 1);
    /* Past the small-row gate: several rows, strided gate, partial last block. */
    gateq_case(33, 448, 16, 464, 0, 448, 0);
    std::printf("gateq_strided: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
