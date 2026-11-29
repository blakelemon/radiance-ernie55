/* tests/r4d_emu: the chained launch forms of ERNIE 5.5's large attention kernels and indexer ops
 * (packet CHAIN3B, r4d_chain.h) on the host SIMT emulator.
 *
 * Each converted kernel runs twice on the same operands, once with no `chain` parameter and once
 * with `chain` 1, and the two runs' outputs must be byte identical -- the chained entry is the plain
 * body between r4d_chain_wait and r4d_chain_done, and in the emulator both are no-ops (no engine
 * record ever reaches a launch here, r4d_chain.h), so what the comparison checks is that the second
 * entry computes the same thing over the same inputs, the sentinel-filled cells a kernel leaves
 * alone included. The emulator's launch tap (emu_launch_tap) records which entry each launch
 * emitted, so a chained run that silently fell back to the plain kernel fails, and so does a launch
 * above the family's row limit (r4d_chain_rows.h) that took the chained entry: the row gate is
 * part of the contract.
 *
 * The kernels here are the ones a decode pass still broke the chain on: the HCA union attention
 * (every variant its rows resolve to -- the D == 512 split-KV decode kernel production runs at up to
 * R4D_HCA_DECODE_MAX rows, the D == 512 wide kernel above it, the D == 128 and the general one --
 * and, where validation is on, the gate-open and validator launches in front of it), the MLA sparse
 * attention (cooperative, wave and general forms, bf16 and fp8_ds_mla caches), the indexer logits
 * (both WMMA tile counts and the fallback), the drafter's DSpark attention (D == 512 and general,
 * with and without its validator) and the DSA selection (the single-block kernel, and the nine
 * launches of the multi-block radix protocol at long context).
 *
 * The cases are built like the suites that hold these kernels to libref (test_ernie_hca_pipe.cpp,
 * test_ernie_all.cpp, test_ernie_dspark.cpp, test_ernie_dsa_select.cpp) but compare the two entries
 * of the same launch against each other, so no libref is needed. The row-count gate is exercised on
 * both sides: a case at or below the family's limit must take the chained entry on every launch, one
 * above it must take the plain entry on every launch.
 *
 * The 64-row cases (cases64) run twice, as in test_gemm_chain.cpp: once with R4D_CHAIN_MAX_ROWS unset
 * and once in a fork with the knob at 64, since the knob is read once per process. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_chain_rows.h"   /* the row gate's families (packet CHAINROWS) */
#include <hip/hip_runtime.h>   /* the emulator's: emu_launch_tap, EmuLaunchRec */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

/* The block count the last DSA selection launch used (0 = the single-block kernel), so a case can
 * tell that the route it means to test is the one the launcher took. */
extern "C" int r4d_ernie_dsa_select_last_nb(void);

/* ------------------------------------------------------------------ the harness */

static int g_cases = 0, g_fail = 0;

/* Which entry each launch emitted, in order (the tap sees every R4D_KLAUNCH as the card backend
 * does, core/device/aql.cpp's hipLaunchKernel). An op of several launches (the union attention's
 * validator pair, the DSA selection's nine-launch protocol) has one entry per launch, and every one
 * of them has to be the form the row gate asks for. */
static std::vector<const void*> g_kfns;
static int g_launches = 0;
static bool chain_tap(EmuLaunchRec& r) { g_kfns.push_back(r.kfn); ++g_launches; return true; }

/* One run of `f`, with the tap's record of it. */
template <class F>
static void run_once(F&& f, int* rc, std::vector<const void*>* kfns) {
    g_kfns.clear(); g_launches = 0;
    *rc = f();
    *kfns = g_kfns;
}

/* The comparison: byte-identical outputs, the same (nonzero) number of launches, and every launch's
 * entry the one the row gate asks for at this row count (the chained one at up to kR4dChainMaxRows,
 * the plain one above). */
static void same_run(const std::string& what, const std::vector<uint8_t>& plain,
                     const std::vector<uint8_t>& chained, const std::vector<const void*>& kp,
                     const std::vector<const void*>& kc, bool want_chain) {
    ++g_cases;
    const bool same = plain.size() == chained.size() &&
                      std::memcmp(plain.data(), chained.data(), plain.size()) == 0;
    const bool one = !kp.empty() && kp.size() == kc.size();
    bool entry = one;
    if (one)
        for (size_t i = 0; i < kc.size(); ++i)
            if ((kc[i] != kp[i]) != want_chain) entry = false;
    if (same && one && entry) return;
    ++g_fail;
    std::printf("FAIL %s: outputs %s (%zu vs %zu bytes), launches %zu vs %zu (want %zu), entry %s (want %s)\n",
                what.c_str(), same ? "identical" : "differ", plain.size(), chained.size(),
                kp.size(), kc.size(), kp.size(),
                (one && !kc.empty() && kc[0] == kp[0]) ? "plain" : "chained",
                want_chain ? "chained" : "plain");
}

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_f(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
static RadParam pk_s(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* Tensor builders: rank 1, 2 and 4, the strides given (a row pitch in elements, the last stride 1). */
static RadTensor t1(void* d, int dt, long long n, long long s) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = s; return t;
}
static RadTensor t2(void* d, int dt, long long r0, long long r1, long long s0, long long s1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1;
    t.stride[0] = s0; t.stride[1] = s1; return t;
}
static RadTensor t4(void* d, int dt, long long a, long long b, long long c, long long e,
                    long long s0, long long s1, long long s2, long long s3) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 4;
    t.shape[0] = a; t.shape[1] = b; t.shape[2] = c; t.shape[3] = e;
    t.stride[0] = s0; t.stride[1] = s1; t.stride[2] = s2; t.stride[3] = s3; return t;
}

/* A deterministic bf16 from a small float (the kernels that judge finiteness must not be handed a
 * random NaN). */
static uint16_t bf16_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }

/* ================================================================== ernie_hca_union_attn */

/* The D == 512 union attention (the production shape: ratio 128, head_dim 512, window 128 in blocks
 * of 128, two sequences, a recycled window when `origin`). `depth` is the deepest row's compressed
 * rows, so the context is depth * 128 tokens; the "block" layout is a page of [128, 4] and the
 * "token" layout one of [64, 512] (test_ernie_hca_pipe.cpp's two layouts). `misalign` moves q off a
 * 16-byte boundary, which selects the scalar (non-Vec) entry. */
static void hca_union_case512(const char* what, int H, int M, int depth, bool token_layout,
                              bool origin, bool misalign, bool one_row_pass, int decode_max,
                              bool card_form) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS);
    constexpr int ratio = 128, D = 512, BW = 128, WIN = 128, S = 2;
    std::mt19937 g(1234u + (unsigned)(H * 31 + M * 7 + depth * 3 + (token_layout ? 1 : 0)));
    const int maxp = depth * ratio + 127;
    const int block = token_layout ? 64 : ratio, E = token_layout ? D : D / ratio;
    const int NBc = token_layout ? maxp / 64 + 3 : maxp / ratio + 2;
    const int PC = S * NBc + 3;
    std::vector<uint16_t> ck((size_t)PC * block * E);
    for (auto& x : ck) x = bf16_of(((int)(g() % 2001) - 1000) / 700.0f);
    std::vector<int32_t> pos((size_t)M), req((size_t)M);
    for (int m = 0; m < M; ++m) { req[(size_t)m] = m % S; pos[(size_t)m] = std::max(0, maxp - 3 * m); }
    std::vector<int32_t> org((size_t)S, 0);
    if (origin)
        for (int s = 0; s < S; ++s) {
            int minp = INT32_MAX;
            for (int m = 0; m < M; ++m)
                if (req[(size_t)m] == s) minp = std::min(minp, pos[(size_t)m]);
            if (minp != INT32_MAX && minp >= WIN) org[(size_t)s] = ((minp - WIN + 1) / BW) * BW;
        }
    int NBw = 0;
    for (int s = 0; s < S; ++s) NBw = std::max(NBw, (maxp - org[(size_t)s]) / BW + 2);
    const int PW = S * NBw + 2;
    std::vector<uint16_t> wk((size_t)PW * BW * D);
    for (auto& x : wk) x = bf16_of(((int)(g() % 2001) - 1000) / 900.0f);
    /* Every page is in range and in the table: the two entries must agree on the values, not on a refusal. */
    std::vector<int32_t> wt((size_t)S * NBw), ct((size_t)S * NBc);
    for (int s = 0; s < S; ++s) {
        for (int b = 0; b < NBw; ++b) wt[(size_t)s * NBw + b] = s * NBw + b;
        for (int b = 0; b < NBc; ++b) ct[(size_t)s * NBc + b] = s * NBc + b;
    }
    std::vector<uint16_t> qbuf((size_t)M * H * D + 8);
    for (auto& x : qbuf) x = bf16_of(((int)(g() % 2001) - 1000) / 1200.0f);
    uint16_t* q = qbuf.data() + (misalign ? 1 : 0);
    std::vector<float> sink((size_t)H);
    for (int h = 0; h < H; ++h) sink[(size_t)h] = 0.25f * (float)h - 0.3f;
    const size_t n = (size_t)M * H * D;
    std::vector<uint16_t> out0(n, 0x1234), out1(n, 0x1234);

    auto run = [&](bool chain, std::vector<uint16_t>& out, int* rc, std::vector<const void*>* kfns) {
        if (one_row_pass) setenv("R4D_HCA_UNION_BATCH", "0", 1); else unsetenv("R4D_HCA_UNION_BATCH");
        setenv("R4D_HCA_DECODE_MAX", std::to_string(decode_max).c_str(), 1);
        /* The card form (R4D_ERNIE_CARD_FORM=1): no host scan, and the gate-open and validator
         * launches run in front of the attention, so the op's three launches all carry a record. */
        if (card_form) setenv("R4D_ERNIE_CARD_FORM", "1", 1); else unsetenv("R4D_ERNIE_CARD_FORM");
        RadTensor ts[10] = {t2(q, RAD_BF16, M, H * D, H * D, 1),
                            t4(wk.data(), RAD_BF16, PW, 1, BW, D, (long long)BW * D, (long long)BW * D, D, 1),
                            token_layout ? t4(ck.data(), RAD_BF16, PC, 1, block, D, (long long)block * D, (long long)block * D, D, 1)
                                         : t4(ck.data(), RAD_BF16, PC, 1, ratio, E, (long long)ratio * E, (long long)ratio * E, E, 1),
                            t1(pos.data(), RAD_I32, M, 1), t1(req.data(), RAD_I32, M, 1),
                            t2(wt.data(), RAD_I32, S, NBw, NBw, 1), t2(ct.data(), RAD_I32, S, NBc, NBc, 1),
                            t1(org.data(), RAD_I32, S, 1), t1(sink.data(), RAD_F32, H, 1),
                            t2(out.data(), RAD_BF16, M, H * D, H * D, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("heads", H), pk_i("head_dim", D), pk_i("ratio", ratio),
                                    pk_i("window", WIN), pk_f("scale", 1.0 / std::sqrt((double)D)),
                                    pk_s("cmp_layout", token_layout ? "token" : "block"), pk_i("block_size", block)};
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_hca_union_attn_origin(&a, nullptr); }, rc, kfns);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    unsetenv("R4D_HCA_UNION_BATCH");
    unsetenv("R4D_ERNIE_CARD_FORM");
    char name[160];
    std::snprintf(name, sizeof name, "ernie_hca_union_attn_origin %s H=%d M=%d depth=%d%s%s%s%s%s", what, H, M, depth,
                  token_layout ? " token" : "", origin ? " origin" : "", misalign ? " misaligned" : "",
                  one_row_pass ? " one-row-pass" : "", card_form ? " card-form" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, std::vector<uint8_t>((const uint8_t*)out0.data(), (const uint8_t*)out0.data() + n * 2),
             std::vector<uint8_t>((const uint8_t*)out1.data(), (const uint8_t*)out1.data() + n * 2), k0, k1, want_chain);
}

/* The D == 128 and general union attention: the geometry of test_ernie_hca_origin.cpp's
 * union_attention (ratio 128, window 128, the compressed group a page of 64 rows, two sequences,
 * request 0 on a recycled window and request 1 from the start, a table with -1 holes), with the
 * origin operand the origin-aware entry takes as its eighth tensor. The entry counts its operands
 * before it looks at anything else -- `a->n_t < (with_origin ? 10 : 9)` is RAD_E_INVAL
 * (r4d_ernie_hca.hip:1922) -- so the origin-aware launch carries ten tensors, the origin between
 * the two tables and the sink. The rows cycle the reference's five positions, so a case of any row
 * count is covered; at a decode row count the row's chain record rides on the d128 / general
 * kernel. */
static void hca_union_case_small(const char* what, int H, int D, int M) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS);
    constexpr int ratio = 128, win = 128, block = 64, S = 2, Bw = 3, Bc = 5, Pw = 6, Pc = 6;
    /* The reference's five rows: positions 255, 256, 127, 257, 128 over requests 0, 0, 1, 0, 1. */
    const int ref_pos[5] = {255, 256, 127, 257, 128};
    const int ref_req[5] = {0, 0, 1, 0, 1};
    std::mt19937 g(77u + (unsigned)(D * 13 + M));
    std::vector<uint16_t> q((size_t)M * H * D), wk((size_t)Pw * block * D), ck((size_t)Pc * block * D);
    for (auto& e : q) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    for (auto& e : wk) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    for (auto& e : ck) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    std::vector<int32_t> pos((size_t)M), req((size_t)M), org{(int32_t)win, (int32_t)0};
    std::vector<int32_t> wt((size_t)S * Bw), ct((size_t)S * Bc);
    const int32_t wtab[S][Bw] = {{2, 0, 4}, {3, 2, 1}};
    const int32_t ctab[S][Bc] = {{4, 1, 0, 3, -1}, {3, 2, 1, -1, -1}};
    for (int s = 0; s < S; ++s) {
        for (int b = 0; b < Bw; ++b) wt[(size_t)s * Bw + b] = wtab[s][b];
        for (int b = 0; b < Bc; ++b) ct[(size_t)s * Bc + b] = ctab[s][b];
    }
    for (int m = 0; m < M; ++m) { pos[(size_t)m] = ref_pos[m % 5]; req[(size_t)m] = ref_req[m % 5]; }
    std::vector<float> sink((size_t)H);
    for (int h = 0; h < H; ++h) sink[(size_t)h] = (h == 0) ? -INFINITY : 0.5f * (float)h;
    /* The reference runs the D == 128 rows in the token layout and the general ones dense. */
    const bool dense = (D != 128);
    const size_t n = (size_t)M * H * D;
    std::vector<uint16_t> out0(n, 0x1234), out1(n, 0x1234);
    auto run = [&](bool chain, std::vector<uint16_t>& out, int* rc, std::vector<const void*>* kfns) {
        RadTensor ts[10] = {t2(q.data(), RAD_BF16, M, H * D, H * D, 1),
                            t4(wk.data(), RAD_BF16, Pw, 1, block, D, (long long)block * D, (long long)block * D, D, 1),
                            t4(ck.data(), RAD_BF16, Pc, 1, block, D, (long long)block * D, (long long)block * D, D, 1),
                            t1(pos.data(), RAD_I32, M, 1), t1(req.data(), RAD_I32, M, 1),
                            t2(wt.data(), RAD_I32, S, Bw, Bw, 1), t2(ct.data(), RAD_I32, S, Bc, Bc, 1),
                            t1(org.data(), RAD_I32, S, 1), t1(sink.data(), RAD_F32, H, 1),
                            t2(out.data(), RAD_BF16, M, H * D, H * D, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("heads", H), pk_i("head_dim", D), pk_i("ratio", ratio),
                                    pk_i("window", win), pk_f("scale", 1.0 / std::sqrt((double)D)),
                                    pk_s("cmp_layout", dense ? "dense" : "token")};
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_hca_union_attn_origin(&a, nullptr); }, rc, kfns);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_hca_union_attn_origin %s H=%d M=%d", what, H, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, std::vector<uint8_t>((const uint8_t*)out0.data(), (const uint8_t*)out0.data() + n * 2),
             std::vector<uint8_t>((const uint8_t*)out1.data(), (const uint8_t*)out1.data() + n * 2), k0, k1, want_chain);
}

/* ================================================================== ernie_mla_sparse_attn */

/* The MLA absorbed sparse latent attention (L in {256, 512}, R == 64). `fp8` selects the
 * kv-fp8-latent cache (u8 rows of L + 4 * (L / qb) + 2 * R bytes); `strided` moves q off a packed
 * pitch, which selects the general fallback; `narrow` (W < 64) keeps a small row count on the wave
 * kernel, which the cooperative rule (R4D_MLA_COOP_MAX, production 32) would otherwise take. */
static void mla_sparse_case(const char* what, int H, int L, int R, int bs, int pages, int W, int M,
                            bool fp8, bool strided, int coop_max) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS);
    const int qb = 128;
    const int kvw = fp8 ? L + 4 * (L / qb) + 2 * R : L + R;
    const int qpitch = H * L + (strided ? 1 : 0);
    std::mt19937 g(991u + (unsigned)(H * 17 + L * 3 + M * 5 + W + (fp8 ? 1 : 0) + (strided ? 2 : 0)));
    std::vector<uint16_t> q((size_t)M * qpitch), qr((size_t)M * H * R);
    for (auto& e : q) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    for (auto& e : qr) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    /* The cache rows: a bf16 row of L + R, or the fp8_ds_mla row (E4M3 codes, one f32 scale a
     * quant_block, the rope slice as bf16). Every code is a small finite value. */
    /* A bf16 row is 2 * (L + R) bytes; an fp8_ds_mla row is the packed kvw. */
    std::vector<uint8_t> kv((size_t)pages * bs * kvw * (fp8 ? 1 : 2), 0);
    if (fp8) {
        for (int p = 0; p < pages * bs; ++p) {
            uint8_t* row = kv.data() + (size_t)p * kvw;
            for (int c = 0; c < L; ++c) row[c] = (uint8_t)(g() % 200);
            for (int k = 0; k < L / qb; ++k) {
                float sc = 0.25f + 0.01f * (float)(k % 7);
                std::memcpy(row + L + 4 * k, &sc, 4);
            }
            for (int c = 0; c < 2 * R; ++c) row[L + 4 * (L / qb) + c] = (uint8_t)(g() % 255);
        }
    } else {
        std::vector<uint16_t> k((size_t)pages * bs * (L + R));
        for (auto& e : k) e = bf16_of(0.5f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
        std::memcpy(kv.data(), k.data(), k.size() * 2);
    }
    /* The slot list: distinct slots below pages * bs, so every row reads a live cache row. */
    std::vector<int32_t> slots((size_t)M * W);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < W; ++j) slots[(size_t)m * W + j] = (m * W + j) % (pages * bs);
    std::vector<float> sink((size_t)H);
    for (int h = 0; h < H; ++h) sink[(size_t)h] = (h == 1) ? -INFINITY : 0.5f * (float)h;
    const size_t n = (size_t)M * H * L;
    std::vector<uint16_t> out0(n, 0x1234), out1(n, 0x1234);
    auto run = [&](bool chain, std::vector<uint16_t>& out, int* rc, std::vector<const void*>* kfns) {
        setenv("R4D_MLA_COOP_MAX", std::to_string(coop_max).c_str(), 1);
        RadTensor ts[6] = {t2(q.data(), RAD_BF16, M, H * L, qpitch, 1),
                           t2(qr.data(), RAD_BF16, M, H * R, H * R, 1),
                           fp8 ? t4(kv.data(), RAD_U8, pages, 1, bs, kvw, (long long)bs * kvw, (long long)bs * kvw, kvw, 1)
                               : t4(kv.data(), RAD_BF16, pages, 1, bs, kvw, (long long)bs * kvw, (long long)bs * kvw, kvw, 1),
                           t2(slots.data(), RAD_I32, M, W, W, 1), t1(sink.data(), RAD_F32, H, 1),
                           t2(out.data(), RAD_BF16, M, H * L, H * L, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("heads", H), pk_i("latent_dim", L), pk_i("rope_dim", R),
                                    pk_i("block_size", bs), pk_i("width", W), pk_i("num_pages", pages),
                                    pk_f("scale", 1.0 / std::sqrt(192.0))};
        if (fp8) ps.push_back(pk_s("kv_layout", "fp8_ds_mla"));
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_mla_sparse_attn(&a, nullptr); }, rc, kfns);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[160];
    std::snprintf(name, sizeof name, "ernie_mla_sparse_attn %s H=%d L=%d W=%d M=%d%s%s", what, H, L, W, M,
                  fp8 ? " fp8" : "", strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, std::vector<uint8_t>((const uint8_t*)out0.data(), (const uint8_t*)out0.data() + n * 2),
             std::vector<uint8_t>((const uint8_t*)out1.data(), (const uint8_t*)out1.data() + n * 2), k0, k1, want_chain);
}

/* ================================================================== ernie_idx_logits */

/* The indexer's per-token ReLU dot-product logits. D == 128 with a packed qf takes the WMMA kernel
 * (two tiles at up to R4D_MLA_IDXL_SMALL_MAX rows, four above); another head_dim, or a strided qf,
 * takes the fallback. `L` is the score plane's width, so a last block of the grid is partial when L
 * is not a multiple of the tile (32 keys a block at two tiles, 64 at four). */
static void idx_logits_case(const char* what, int H, int D, int L, int M, int pages, int bs,
                            bool strided, int small_max, bool deep) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS);
    const int S = 1, B = (L + bs - 1) / bs + 1;
    const int qpitch = H * D + (strided ? 1 : 0);
    std::mt19937 g(313u + (unsigned)(H * 7 + D * 11 + L * 5 + M));
    std::vector<uint8_t> qf((size_t)M * qpitch), cache((size_t)pages * bs * (D + 4));
    std::vector<float> qs((size_t)M * H);
    std::vector<uint16_t> w((size_t)M * H);
    for (auto& e : qf) e = (uint8_t)(g() % 200);
    for (auto& e : qs) e = 0.5f + 0.01f * (float)(g() % 100);
    for (auto& e : w) e = bf16_of(0.25f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    for (int s = 0; s < pages * bs; ++s) {
        uint8_t* row = cache.data() + (size_t)s * (D + 4);
        for (int d = 0; d < D; ++d) row[d] = (uint8_t)(g() % 200);
        const float ks = 0.25f;
        std::memcpy(row + D, &ks, 4);
    }
    std::vector<int32_t> bt((size_t)S * B), req((size_t)M, 0), pos((size_t)M);
    for (int b = 0; b < B; ++b) bt[(size_t)b] = b % pages;
    /* A deep context puts the row's end past the whole plane, so every column is a candidate; the
     * shallow one leaves the tail of the plane out. */
    for (int m = 0; m < M; ++m) pos[(size_t)m] = deep ? L + 40 : 40 + 3 * m;
    const size_t n = (size_t)M * L;
    std::vector<float> out0(n, 4660.0f), out1(n, 4660.0f);
    auto run = [&](bool chain, std::vector<float>& out, int* rc, std::vector<const void*>* kfns) {
        setenv("R4D_MLA_IDXL_SMALL_MAX", std::to_string(small_max).c_str(), 1);
        RadTensor ts[8] = {t2(qf.data(), RAD_F8E4M3, M, H * D, qpitch, 1),
                           t2(qs.data(), RAD_F32, M, H, H, 1), t2(w.data(), RAD_BF16, M, H, H, 1),
                           t4(cache.data(), RAD_U8, pages, 1, bs, D + 4, (long long)bs * (D + 4), (long long)bs * (D + 4), D + 4, 1),
                           t2(bt.data(), RAD_I32, S, B, B, 1), t1(req.data(), RAD_I32, M, 1),
                           t1(pos.data(), RAD_I32, M, 1), t2(out.data(), RAD_F32, M, L, L, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("heads", H), pk_i("head_dim", D), pk_i("window", 8),
                                    pk_i("tokens", L), pk_i("seqs", S), pk_i("blocks", B),
                                    pk_i("block_size", bs), pk_i("num_pages", pages)};
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 8; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_idx_logits(&a, nullptr); }, rc, kfns);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[160];
    std::snprintf(name, sizeof name, "ernie_idx_logits %s H=%d D=%d L=%d M=%d%s%s", what, H, D, L, M, strided ? " strided" : "", deep ? " deep" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, std::vector<uint8_t>((const uint8_t*)out0.data(), (const uint8_t*)out0.data() + n * 4),
             std::vector<uint8_t>((const uint8_t*)out1.data(), (const uint8_t*)out1.data() + n * 4), k0, k1, want_chain);
}

/* ================================================================== ernie_hca_dspark_attn */

/* The drafter's non-causal anchor-window attention (K = V, a per-head sink). S sequences of M / S
 * rows, block size `bs`, `pages` cache pages, a block table of `maxb` blocks a sequence; `misalign`
 * moves q off a 16-byte boundary, which selects the scalar (non-Vec) D == 512 entry. */
static void dspark_case(const char* what, int H, int D, int M, int S, int bs, int pages, int maxb,
                        bool misalign, int validate) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS);
    const int rows = M / S;
    const int qpitch = H * D + (misalign ? 1 : 0);
    std::mt19937 g(557u + (unsigned)(H * 13 + D * 3 + M));
    std::vector<uint16_t> qbuf((size_t)M * qpitch + 8), kv((size_t)pages * bs * D);
    for (auto& e : qbuf) e = bf16_of(0.0625f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    for (auto& e : kv) e = bf16_of(0.125f * (float)((int)(g() % 2001) - 1000) / 1000.0f);
    uint16_t* q = qbuf.data() + (misalign ? 1 : 0);
    std::vector<int32_t> bt((size_t)S * maxb, -1), su((size_t)S), cu((size_t)S + 1, 0);
    for (int s = 0; s < S; ++s) {
        for (int b = 0; b < maxb; ++b) bt[(size_t)s * maxb + b] = (s * maxb + b) % pages;
        su[(size_t)s] = (s + 1) * rows;      /* every sequence's used length covers its rows */
        cu[(size_t)s + 1] = (s + 1) * rows;
    }
    std::vector<float> sink((size_t)H);
    for (int h = 0; h < H; ++h) sink[(size_t)h] = (h == 2) ? -INFINITY : 0.25f * (float)h;
    const size_t n = (size_t)M * H * D;
    std::vector<uint16_t> out0(n, 0x1234), out1(n, 0x1234);
    auto run = [&](bool chain, std::vector<uint16_t>& out, int* rc, std::vector<const void*>* kfns) {
        setenv("R4D_DSPARK_VALIDATE", std::to_string(validate).c_str(), 1);
        RadTensor kvt = t4(kv.data(), RAD_BF16, pages, 1, bs, D, (long long)bs * D, (long long)bs * D, D, 1);
        RadTensor ts[7] = {t2(q, RAD_BF16, M, H * D, qpitch, 1), kvt,
                           t2(bt.data(), RAD_I32, S, maxb, maxb, 1), t1(su.data(), RAD_I32, S, 1),
                           t1(cu.data(), RAD_I32, S + 1, 1), t1(sink.data(), RAD_F32, H, 1),
                           t2(out.data(), RAD_BF16, M, H * D, H * D, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("heads", H), pk_i("head_dim", D),
                                    pk_i("window", 4), pk_f("scale", 0.5)};
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_hca_dspark_attn(&a, nullptr); }, rc, kfns);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[160];
    std::snprintf(name, sizeof name, "ernie_hca_dspark_attn %s H=%d D=%d M=%d%s", what, H, D, M, misalign ? " misaligned" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, std::vector<uint8_t>((const uint8_t*)out0.data(), (const uint8_t*)out0.data() + n * 2),
             std::vector<uint8_t>((const uint8_t*)out1.data(), (const uint8_t*)out1.data() + n * 2), k0, k1, want_chain);
}

/* ================================================================== ernie_dsa_select */

/* The DSA top-k + local window selection. With validation on (the emulator's default) the row is the
 * single-block kernel; with R4D_ERNIE_VALIDATE=0 and a score plane of at least 16384 columns the
 * launcher takes the multi-block radix protocol (init, four passes, count, gather, finalize --
 * `nb` blocks a row), whose scratch lives in the slots row.
 *
 * The multi-block form's slots row is not a separate scratch: the launcher requires it to be exactly
 * as wide as the ids row and to hold kDselBins + 2 nb words (r4d_ernie_mla.hip:2513 and 2534), so a
 * row narrower than 1024 + 2 nb is refused (RAD_E_SHAPE) or silently takes the single-block kernel.
 * The multi-block geometry is therefore the production one of test_ernie_dsa_select.cpp: topk 2048,
 * window 128 (a 2176-word row), block 64, two sequences, a table of S * B + 3 pages and the whole
 * plane a candidate. `pages` is the single-block case's; the multi-block one sizes its own. */
static void dsa_select_case(const char* what, int M, int L, int topk, int window, int bs, int pages,
                            bool multi, int nb_pin) {
    const bool want_chain = r4d_chain_rows_ok(M, r4d_chain_family::FLAT);
    const int S = multi ? 2 : 1;
    const int B = multi ? (L + window + bs - 1) / bs + 2 : (L + bs - 1) / bs + 1;
    const int NP = multi ? S * B + 3 : pages;
    const int width = topk + window, slots_w = width;
    std::mt19937 g(881u + (unsigned)(M * 3 + L + topk * 5 + (multi ? 1 : 0)));
    std::vector<float> sc((size_t)M * L);
    for (auto& e : sc) e = (float)(g() % 1000) / 100.0f - 5.0f;
    std::vector<int32_t> pos((size_t)M), req((size_t)M, 0), bt((size_t)S * B);
    for (int b = 0; b < B; ++b) bt[(size_t)b] = b % NP;
    for (int m = 0; m < M; ++m) { pos[(size_t)m] = L + window - 1; req[(size_t)m] = m % S; }   /* the whole plane is a candidate */
    std::vector<int32_t> ids0((size_t)M * width, 0x5a5a5a5a), sl0((size_t)M * slots_w, 0x5a5a5a5a);
    std::vector<int32_t> ids1((size_t)M * width, 0x5a5a5a5a), sl1((size_t)M * slots_w, 0x5a5a5a5a);
    auto run = [&](bool chain, std::vector<int32_t>& ids, std::vector<int32_t>& sl, int* rc,
                   std::vector<const void*>* kfns) {
        /* The multi-block form needs validation off (its scratch lives in the output rows) and a
         * slots row wide enough for the histograms; R4D_DSA_SELECT_BLOCKS pins the block count. */
        if (multi) { setenv("R4D_ERNIE_VALIDATE", "0", 1); setenv("R4D_DSA_SELECT_BLOCKS", std::to_string(nb_pin).c_str(), 1); }
        else { unsetenv("R4D_DSA_SELECT_BLOCKS"); }
        RadTensor ts[6] = {t2(sc.data(), RAD_F32, M, L, L, 1), t1(pos.data(), RAD_I32, M, 1),
                           t1(req.data(), RAD_I32, M, 1), t2(bt.data(), RAD_I32, S, B, B, 1),
                           t2(ids.data(), RAD_I32, M, width, width, 1),
                           t2(sl.data(), RAD_I32, M, slots_w, slots_w, 1)};
        std::vector<RadParam> ps = {pk_i("M", M), pk_i("topk", topk), pk_i("window", window),
                                    pk_i("block_size", bs), pk_i("num_pages", NP)};
        if (chain) ps.push_back(pk_i("chain", 1));
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps.data(); a.n_p = (int)ps.size();
        run_once([&] { return r4d_rad_ernie_dsa_select(&a, nullptr); }, rc, kfns);
        if (multi) unsetenv("R4D_ERNIE_VALIDATE");
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, ids0, sl0, &rc0, &k0);
    run(true, ids1, sl1, &rc1, &k1);
    char name[160];
    std::snprintf(name, sizeof name, "ernie_dsa_select %s M=%d L=%d topk=%d%s", what, M, L, topk, multi ? " multi" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    std::vector<uint8_t> b0((const uint8_t*)ids0.data(), (const uint8_t*)ids0.data() + (size_t)M * width * 4);
    std::vector<uint8_t> b1((const uint8_t*)ids1.data(), (const uint8_t*)ids1.data() + (size_t)M * width * 4);
    b0.insert(b0.end(), (const uint8_t*)sl0.data(), (const uint8_t*)sl0.data() + (size_t)M * slots_w * 4);
    b1.insert(b1.end(), (const uint8_t*)sl1.data(), (const uint8_t*)sl1.data() + (size_t)M * slots_w * 4);
    same_run(name, b0, b1, k0, k1, want_chain);
    /* The route the launcher recorded: the multi-block case must have taken it, and the single-block
     * one must not have (a silent fallback would make the multi-block launch check vacuous). The
     * multi-block case must also have run the protocol as a whole -- the same launch count in both
     * runs (same_run's `one` holds it to that) and more than the single-block kernel's one, so the
     * per-launch entry check above is not vacuous. */
    const int nb = r4d_ernie_dsa_select_last_nb();
    const bool count_ok = !multi || (k0.size() == k1.size() && k0.size() > 1);
    ++g_cases;
    if ((nb > 0) != multi || !count_ok) {
        ++g_fail;
        std::printf("FAIL %s: the launcher took %d blocks (want %s), %zu and %zu launches (want the same count, more than one)\n",
                    name, nb, multi ? "the multi-block form" : "the single-block kernel", k0.size(), k1.size());
    }
}

/* The row gate at 64 rows (packet CHAINROWS), the ROWBLOCKS family: the HCA union attention and
 * the MLA sparse attention, one launch each. The same case runs twice -- in this process with
 * R4D_CHAIN_MAX_ROWS unset and in a fork with the knob at 64. Both are ROWBLOCKS, whose cap is the
 * shipped 32, so both runs must take the plain entry at 64 rows; the limit check is what keeps the
 * case from being vacuous, since a run that never read the knob would agree with itself either way
 * (and the child must be seen to have moved the fp8 limit the knob does control). */
static void cases64(bool knob64) {
    const long long want_fp8 = knob64 ? 64 : 32;
    if (r4d_chain_family_rows(r4d_chain_family::ROWBLOCKS) != 32 ||
        r4d_chain_family_rows(r4d_chain_family::GEMM_FP8) != want_fp8) {
        ++g_fail;
        std::printf("FAIL the 64-row cases: ROWBLOCKS %lld (want 32), GEMM_FP8 %lld (want %lld)\n",
                    r4d_chain_family_rows(r4d_chain_family::ROWBLOCKS),
                    r4d_chain_family_rows(r4d_chain_family::GEMM_FP8), want_fp8);
    }
    hca_union_case_small("d128", 8, 128, 64);
    mla_sparse_case("coop", 2, 256, 64, 4, 8, 32, 64, false, false, 32);
}

int main() {
    emu_launch_tap = chain_tap;
    /* Production's row bands, so the cases resolve to the entries a decode step takes: the union
     * attention's split-KV decode kernel up to 32 rows and the MLA cooperative kernel up to 32. */
    setenv("R4D_HCA_DECODE_MAX", "32", 1);
    setenv("R4D_MLA_COOP_MAX", "32", 1);
    /* The parent decides with the default limit, whatever the ambient environment says: the knob
     * is read once per process, so the fork comes first and the parent clears the variable. The
     * child sets it to 64 and runs the same 64-row cases, where it must see the knob (the cases
     * themselves stay plain: ROWBLOCKS is capped at 32). */
    unsetenv("R4D_CHAIN_MAX_ROWS");
    std::fflush(nullptr);
    const pid_t pid64 = fork();
    if (pid64 == 0) {
        setenv("R4D_CHAIN_MAX_ROWS", "64", 1);
        cases64(true);
        std::fflush(nullptr);   /* _exit does not flush the child's stdout */
        _exit(g_fail ? 1 : 0);
    }
    cases64(false);
    /* The HCA union attention, D == 512: the split-KV decode kernel at eight rows (64 blocks, several
     * blocks a head), at one row, and at a deep context with a recycled window, a misaligned q (the
     * scalar entry) and the one-row compressed pass; the wide kernel above the decode band and at 33
     * rows, where the row gate must fall back to the plain entry. */
    hca_union_case512("decode", 8, 8, 8, false, false, false, false, 32, false);
    hca_union_case512("decode", 2, 1, 1, true, false, false, false, 32, false);
    hca_union_case512("decode", 2, 3, 300, false, true, true, true, 32, false);
    hca_union_case512("wide", 2, 8, 8, false, false, false, false, 0, false);
    hca_union_case512("wide", 2, 33, 8, false, false, false, false, 32, false);
    /* The card form: the validator pair in front of the attention, all three launches chained. */
    hca_union_case512("decode", 2, 3, 8, false, false, false, false, 32, true);
    /* ...and the D == 128 and general entries, either side of the bound: the reference's D == 128
     * (token layout) and generic dense (head_dim 96) geometry, with the origin operand. */
    hca_union_case_small("d128", 8, 128, 3);
    hca_union_case_small("d128", 8, 128, 33);
    hca_union_case_small("gen", 2, 96, 5);
    hca_union_case_small("gen", 2, 96, 33);
    /* The MLA sparse attention: the cooperative kernel at eight rows and eight heads (64 blocks) and
     * at three rows with the fp8_ds_mla cache, the wave kernel below the cooperative window, the
     * general fallback on a strided q (bf16 and fp8), and 33 rows above the bound. */
    mla_sparse_case("coop", 8, 512, 64, 4, 8, 64, 8, false, false, 32);
    mla_sparse_case("coop", 2, 512, 64, 4, 8, 64, 3, true, false, 32);
    mla_sparse_case("coop", 2, 512, 64, 4, 8, 64, 33, false, false, 32);
    mla_sparse_case("wave", 8, 512, 64, 4, 8, 32, 8, false, false, 32);
    mla_sparse_case("general", 2, 512, 64, 4, 8, 64, 3, false, true, 32);
    mla_sparse_case("general", 2, 256, 64, 4, 8, 64, 3, true, true, 32);
    /* The indexer logits: the two-tile WMMA kernel at three rows with a partial last block (100 keys,
     * 32 a block), the four-tile one at eight rows, a deep context (a 4096-wide plane, every column a
     * candidate), the fallback on another head_dim and on a strided qf, and 33 rows above the bound. */
    idx_logits_case("2-tile", 8, 128, 100, 3, 8, 4, false, 4, false);
    idx_logits_case("4-tile", 8, 128, 100, 8, 8, 4, false, 4, false);
    idx_logits_case("4-tile", 8, 128, 4096, 2, 64, 4, false, 4, true);
    idx_logits_case("fallback", 8, 64, 100, 3, 8, 4, false, 4, false);
    idx_logits_case("2-tile", 8, 128, 100, 3, 8, 4, true, 4, false);   /* a strided qf row */
    idx_logits_case("2-tile", 8, 128, 100, 33, 8, 4, false, 4, false);
    /* The drafter's DSpark attention: the D == 512 cooperative kernel (vector and scalar entries) and
     * the general one at eight rows, the validator kernel in front of it (R4D_DSPARK_VALIDATE=2, the
     * card's form), and 33 rows above the bound. */
    dspark_case("d512", 2, 512, 8, 2, 4, 3, 2, false, 1);
    dspark_case("d512", 2, 512, 8, 2, 4, 3, 2, true, 1);
    dspark_case("gen", 2, 256, 8, 2, 4, 3, 2, false, 1);
    dspark_case("d512", 2, 512, 8, 2, 4, 3, 2, false, 2);
    dspark_case("d512", 1, 512, 33, 1, 4, 16, 16, false, 1);
    /* The DSA selection: the single-block kernel at four rows (the radix path, more candidates than
     * topk) and at 33 rows, and the multi-block protocol at long context (a 16384-wide score plane,
     * the production topk 2048 / window 128 row, four blocks a row), chained launch by launch, and
     * plain above the bound. */
    dsa_select_case("single", 4, 64, 8, 4, 4, 8, false, 0);
    dsa_select_case("single", 33, 64, 8, 4, 4, 8, false, 0);
    dsa_select_case("multi", 4, 16384, 2048, 128, 64, 8, true, 4);
    dsa_select_case("multi", 33, 16384, 2048, 128, 64, 8, true, 4);
    /* The child's 64-row run: the knob is read once, so it is a fork, and its verdict is the exit
     * status. A child that died on a signal is a failure, not a skip. */
    int st = 0;
    if (pid64 < 0 || waitpid(pid64, &st, 0) < 0) {
        std::fprintf(stderr, "ernie_chain3b: fork/waitpid: %s\n", std::strerror(errno));
        ++g_fail;
    } else if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::fprintf(stderr, "ernie_chain3b: the 64-row child %s\n",
                     WIFEXITED(st) ? "reported a failure" : "died on a signal");
        ++g_fail;
    }
    emu_launch_tap = nullptr;
    std::printf("ernie_chain3b: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
