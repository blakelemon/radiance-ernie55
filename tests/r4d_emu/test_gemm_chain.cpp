/* tests/r4d_emu: the chained launch forms of the GEMM band (r4d_chain.h) on the host SIMT
 * emulator -- the canonical fp8 weights with an fp8 or bf16 activation (gemm_fp8a8_f32scale,
 * gemm_fp8a16_f32scale), the MXFP4 experts (moe_gemm_mxfp4a8), the paired f32 projection
 * (gemm_nt_f32_pair_bf16) and the routed slots' counting sort (moe_scatter_i32).
 *
 * Each op runs twice on the same operands, once with no `chain` parameter and once with `chain` 1,
 * and the two runs' outputs must be byte identical -- the chained entry is the plain body between
 * r4d_chain_wait and r4d_chain_done, and in the emulator both are no-ops (no engine record ever
 * reaches a launch here, r4d_chain.h), so what the comparison checks is that the second entry
 * computes the same thing over the same inputs, the sentinel-filled cells a kernel leaves alone
 * included. The emulator names the entry each launch emitted: emu_last_kernel for the last, and
 * emu_launch_log for every one in order (R4D_EMIT and hipLaunchKernelGGL both feed it), so a
 * chained run that silently fell back to the plain kernel fails on ANY of its launches -- the
 * paired projection is two -- and so does a launch above the family's row limit (r4d_chain_rows.h)
 * that took the chained entry: the row gate is part of the contract.
 *
 * The cases cover a partial last block (M = 3, M = 5, a routed-row count that is not a whole tile)
 * and several blocks (M = 8, M = 32, and the expert-major band's one-column-block grid over every
 * expert), the unaligned operands that take the legacy fp8 tile and the fp8a16 fallback (with
 * N % 4 != 0, so a block has waves past the rows), the vector pair form at N % 4 != 0, the sort's
 * inverse form, and the row gate at 32 against 33. gemm_fp8a16_f32scale has no case above the gate:
 * its row is bound to M <= 8.
 *
 * The 64-row cases (cases64) run twice: once in this process with R4D_CHAIN_MAX_ROWS unset, and
 * once in a fork with the knob at 64 (packet CHAINROWS). The knob is read once per process, so the
 * fork is the only way to see both answers in one run. The fp8 GEMM and the MXFP4 experts must
 * take the chained entry at 64 rows under the knob and the plain one without it; the paired f32
 * projection is ROWBLOCKS, whose cap is the shipped 32, so it stays plain at 64 rows either way --
 * which is the check that the cap holds. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_chain_rows.h"   /* the row gate's families (packet CHAINROWS) */
#include <hip/hip_runtime.h>   /* the emulator's: emu_last_kernel */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

/* ------------------------------------------------------------------ the harness */

static int g_cases = 0, g_fail = 0;

/* The entry the last launch emitted (R4D_EMIT and hipLaunchKernelGGL both set it). */
extern const char* emu_last_kernel;

/* Every entry name the run launched, in order. emu_last_kernel is only the last, and the paired
 * projection is TWO launches, so a chained run whose first launch silently fell back to the plain
 * entry would otherwise pass; the log is what the comparison below reads. */
static std::vector<std::string> g_launches;
static void log_launch(const char* name) { g_launches.emplace_back(name ? name : "(none)"); }

template <class F>
static std::vector<std::string> run_once(F&& f, int* rc) {
    g_launches.clear();
    emu_last_kernel = nullptr;
    emu_launch_log = log_launch;
    *rc = f();
    emu_launch_log = nullptr;
    return g_launches;
}

static bool is_chain(const std::string& name) {
    return name.find("r4dchain") != std::string::npos;
}

static std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += v[i];
    }
    return s.empty() ? std::string("(none)") : s;
}

/* The comparison: byte-identical outputs, and the entry EVERY launch of the row gate asks for at
 * this row count (the chained one at up to kR4dChainMaxRows, the plain one above). The two runs
 * must also launch the same number of kernels, so a chained run that took a different form fails
 * even where the arithmetic would agree. */
static void same_run(const std::string& what, const std::vector<uint8_t>& plain,
                     const std::vector<uint8_t>& chained,
                     const std::vector<std::string>& names_plain,
                     const std::vector<std::string>& names_chain, bool want_chain) {
    ++g_cases;
    const bool same = plain.size() == chained.size() &&
                      std::memcmp(plain.data(), chained.data(), plain.size()) == 0;
    bool entry = names_plain.size() == names_chain.size() && !names_chain.empty();
    for (const std::string& n : names_plain) entry = entry && !is_chain(n);
    for (const std::string& n : names_chain) entry = entry && (is_chain(n) == want_chain);
    if (same && entry) return;
    ++g_fail;
    std::printf("FAIL %s: outputs %s (%zu vs %zu bytes), entries [%s] / [%s] (want %s)\n",
                what.c_str(), same ? "identical" : "differ", plain.size(), chained.size(),
                join(names_plain).c_str(), join(names_chain).c_str(),
                want_chain ? "chained" : "plain");
}

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_s(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadTensor r2(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1; return t;
}
static RadTensor r1(void* d, uint32_t dt, int64_t n) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t;
}
static RadTensor r3(void* d, uint32_t dt, int64_t a, int64_t b, int64_t c) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 3; t.shape[0] = a; t.shape[1] = b; t.shape[2] = c;
    t.stride[0] = b * c; t.stride[1] = c; t.stride[2] = 1; return t;
}

/* ------------------------------------------------------------------ gemm_fp8a8_f32scale */

/* The dense fp8a8 GEMM as the plugin declares it: `mvm_max` 0 keeps every step on the K-parallel
 * WMMA decode form (fp8_f32scale_decode<1, c>), which is what ERNIE's op declares; omitting the
 * parameter leaves the generic bound, so a step of up to 8 rows takes the matvec instead. */
static void f8a8_case(int N, int K, int M, bool declared_mvm0, bool unaligned = false) {
    std::mt19937 g(11 + N + K + M);
    const int kb = K / 128, nb = N / 128;
    auto code = [&] { uint8_t c; do { c = (uint8_t)(g() & 0xff); } while ((c & 0x7f) == 0x7f); return c; };
    /* The padding and the 2-byte offset are what make the legacy tile run: dense_fast declines an
     * unaligned operand, and the fallback to fp8_f32scale is the third chained entry. */
    std::vector<uint8_t> xq((size_t)M * K + 8), w((size_t)N * K + 8);
    std::vector<float> xs((size_t)M * kb), ws((size_t)nb * kb);
    for (auto& v : xq) v = code();
    for (auto& v : w) v = code();
    for (auto& v : xs) v = 0.002f + (g() % 1000) * 1e-5f;
    for (auto& v : ws) v = 0.01f + (g() % 1000) * 1e-5f;
    const uint8_t* xp = unaligned ? xq.data() + 2 : xq.data();
    const uint8_t* wp = unaligned ? w.data() + 2 : w.data();
    std::vector<uint16_t> y0((size_t)M * N, 0xdead), y1((size_t)M * N, 0xdead);
    char name[96];
    std::snprintf(name, sizeof name, "gemm_fp8a8_f32scale N=%d K=%d M=%d%s%s", N, K, M,
                  declared_mvm0 ? " mvm_max=0" : " generic mvm", unaligned ? " unaligned" : "");
    auto run = [&](bool chain, std::vector<uint16_t>& y, int* rc,
                   std::vector<std::string>* nm) {
        RadTensor t[5] = {r2((void*)xp, RAD_F8E4M3, M, K), r2(xs.data(), RAD_F32, M, kb),
                          r2((void*)wp, RAD_F8E4M3, N, K), r2(ws.data(), RAD_F32, nb, kb),
                          r2(y.data(), RAD_BF16, M, N)};
        /* The parameter list is built, not sliced: `mvm_max` 0 only where the op declares it, then
         * `chain` 1 for the chained run. Slicing a fixed array put mvm_max in chain's place and the
         * chained run never carried the parameter at all. */
        RadParam p[7];
        int np = 0;
        p[np++] = pk_i("M", M);
        p[np++] = pk_i("N", N);
        p[np++] = pk_i("K", K);
        p[np++] = pk_i("group", 128);
        p[np++] = pk_s("dtype", "fp8a8f32");
        if (declared_mvm0) p[np++] = pk_i("mvm_max", 0);
        if (chain) p[np++] = pk_i("chain", 1);
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = np;
        *nm = run_once([&] { return r4d_rad_fp8_f32scale(&a, nullptr); }, rc);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<std::string> n0, n1;
    run(false, y0, &rc0, &n0);
    run(true, y1, &rc1, &n1);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    std::vector<uint8_t> b0(y0.size() * 2), b1(y1.size() * 2);
    std::memcpy(b0.data(), y0.data(), b0.size());
    std::memcpy(b1.data(), y1.data(), b1.size());
    same_run(name, b0, b1, n0, n1, r4d_chain_rows_ok(M, r4d_chain_family::GEMM_FP8));
}

/* ------------------------------------------------------------------ gemm_fp8a16_f32scale */

/* The bf16-activation fp8 GEMM: M == 1 with K == 256 takes the half-wave form, M == 1 above it the
 * single-row matvec, and 2..8 rows the multi-token form. The row is bound to M <= 8, so there is no
 * case above the gate. */
static void f8a16_case(int N, int K, int M, bool unaligned = false) {
    std::mt19937 g(31 + N + K + M);
    const int kb = K / 128, nb = N / 128;
    auto code = [&] { uint8_t c; do { c = (uint8_t)(g() & 0xff); } while ((c & 0x7f) == 0x7f); return c; };
    /* The padding and the 2-byte offset make dense_a16 decline the aligned forms, so the fallback
     * (the fourth chained entry) runs; with N % 4 != 0 its last block has waves past the rows. */
    std::vector<uint16_t> x((size_t)M * K + 8);
    std::vector<uint8_t> w((size_t)N * K + 8);
    std::vector<float> ws((size_t)nb * kb);
    for (auto& v : x) v = (uint16_t)(g() & 0xffff);
    for (auto& v : w) v = code();
    for (auto& v : ws) v = 0.01f + (g() % 1000) * 1e-5f;
    const uint16_t* xp = unaligned ? x.data() + 1 : x.data();
    const uint8_t* wp = unaligned ? w.data() + 2 : w.data();
    std::vector<uint16_t> y0((size_t)M * N, 0xdead), y1((size_t)M * N, 0xdead);
    char name[96];
    std::snprintf(name, sizeof name, "gemm_fp8a16_f32scale N=%d K=%d M=%d%s", N, K, M,
                  unaligned ? " unaligned" : "");
    auto run = [&](bool chain, std::vector<uint16_t>& y, int* rc,
                   std::vector<std::string>* nm) {
        RadTensor t[5] = {r2((void*)xp, RAD_BF16, M, K), RadTensor{},
                          r2((void*)wp, RAD_F8E4M3, N, K), r2(ws.data(), RAD_F32, nb, kb),
                          r2(y.data(), RAD_BF16, M, N)};
        RadParam p[5] = {pk_i("N", N), pk_i("K", K), pk_i("group", 128),
                         pk_s("dtype", "fp8a16f32"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 5 : 4;
        *nm = run_once([&] { return r4d_rad_fp8a16_f32scale(&a, nullptr); }, rc);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<std::string> n0, n1;
    run(false, y0, &rc0, &n0);
    run(true, y1, &rc1, &n1);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    std::vector<uint8_t> b0(y0.size() * 2), b1(y1.size() * 2);
    std::memcpy(b0.data(), y0.data(), b0.size());
    std::memcpy(b1.data(), y1.data(), b1.size());
    same_run(name, b0, b1, n0, n1, r4d_chain_rows_ok(M, r4d_chain_family::GEMM_FP8));
}

/* ------------------------------------------------------------------ moe_gemm_mxfp4a8 */

/* The MXFP4 experts. `down` is the sorted-row projection (the routed rows are M * top_k, so the
 * small-M form covers a shorter step than gate_up's token rows); the other shape is the plain
 * expert-major band with a long K, which is the form a model that is not one of the two validated
 * TP8 slices takes. */
static void mx_case(bool down, int ne, int top, int N, int K, int parts, int M) {
    const bool sorted_a = down;
    const int64_t half0 = (ne + 1) / 2, half1 = ne / 2;
    std::mt19937 g(71 + N + K + M);
    std::vector<uint8_t> w0((size_t)half0 * N * K / 2), w1((size_t)half1 * N * K / 2);
    std::vector<uint8_t> s0((size_t)half0 * N * K / 32), s1((size_t)half1 * N * K / 32);
    for (auto& v : w0) v = (uint8_t)g();
    for (auto& v : w1) v = (uint8_t)g();
    for (auto& v : s0) v = (uint8_t)(122 + g() % 8);
    for (auto& v : s1) v = (uint8_t)(122 + g() % 8);
    std::vector<int32_t> ids((size_t)M * top);
    for (int r = 0; r < M; ++r) {
        std::vector<int> e(ne);
        std::iota(e.begin(), e.end(), 0);
        std::shuffle(e.begin(), e.end(), g);
        for (int k = 0; k < top; ++k) ids[(size_t)r * top + k] = e[k];
    }
    const int64_t T = (int64_t)M * top, Ar = sorted_a ? T : M;
    std::vector<uint8_t> act((size_t)Ar * K);
    std::vector<float> acts((size_t)Ar * (K / 128));
    for (auto& v : act) { uint8_t c; do { c = (uint8_t)g(); } while ((c & 0x7f) == 0x7f); v = c; }
    for (auto& v : acts) v = 0.004f + (g() % 1000) * 1e-5f;
    std::vector<int32_t> sorted((size_t)T), off(ne + 1, 0);
    for (int64_t q = 0; q < T; ++q) sorted[q] = (int32_t)q;
    std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
        return ids[(size_t)(a / top) * top + a % top] < ids[(size_t)(b / top) * top + b % top];
    });
    for (int64_t q = 0; q < T; ++q) off[ids[(size_t)(sorted[q] / top) * top + sorted[q] % top] + 1]++;
    for (int e = 0; e < ne; ++e) off[e + 1] += off[e];
    std::vector<uint16_t> y0((size_t)T * N, 0xdead), y1((size_t)T * N, 0xdead);
    char name[128];
    std::snprintf(name, sizeof name, "moe_gemm_mxfp4a8 %s ne=%d top=%d N=%d K=%d M=%d", down ? "down" : "gate_up",
                  ne, top, N, K, M);
    auto run = [&](bool chain, std::vector<uint16_t>& y, int* rc,
                   std::vector<std::string>* nm) {
        RadTensor t[9] = {r2(act.data(), RAD_F8E4M3, Ar, K), r2(acts.data(), RAD_F32, Ar, K / 128),
                          r3(w0.data(), RAD_FP4E2M1, half0, N, K), r3(s0.data(), RAD_U8, half0, N, K / 32),
                          r1(sorted.data(), RAD_I32, T), r1(off.data(), RAD_I32, ne + 1),
                          r3(w1.data(), RAD_FP4E2M1, half1, N, K), r3(s1.data(), RAD_U8, half1, N, K / 32),
                          r2(y.data(), RAD_BF16, T, N)};
        RadParam p[9] = {pk_i("M", M), pk_i("N", N), pk_i("K", K), pk_i("group", 128),
                         pk_i("n_expert", ne), pk_i("top_k", top), pk_i("parts", parts),
                         pk_s("a_order", sorted_a ? "sorted" : "token"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = chain ? 9 : 8;
        *nm = run_once([&] { return r4d_rad_moe_mxfp4(&a, nullptr); }, rc);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<std::string> n0, n1;
    run(false, y0, &rc0, &n0);
    run(true, y1, &rc1, &n1);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    std::vector<uint8_t> b0(y0.size() * 2), b1(y1.size() * 2);
    std::memcpy(b0.data(), y0.data(), b0.size());
    std::memcpy(b1.data(), y1.data(), b1.size());
    same_run(name, b0, b1, n0, n1, r4d_chain_rows_ok(M, r4d_chain_family::FLAT));
}

/* ------------------------------------------------------------------ gemm_nt_f32_pair_bf16 */

/* The paired bf16 projection: with 16-byte rows and K % 32 == 0 (every ERNIE use) each weight is
 * one launch of the chunked WMMA sum, so the op is two launches and both take the chained entry. */
static void pair_case(int N, int K, int M) {
    std::mt19937 g(41 + N + K + M);
    std::vector<uint16_t> x((size_t)M * K), w0((size_t)N * K), w1((size_t)N * K);
    for (auto& v : x) v = (uint16_t)(g() & 0xffff);
    for (auto& v : w0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : w1) v = (uint16_t)(g() & 0xffff);
    std::vector<float> y00((size_t)M * N, -9.f), y01((size_t)M * N, -9.f);
    std::vector<float> y10((size_t)M * N, -9.f), y11((size_t)M * N, -9.f);
    char name[96];
    std::snprintf(name, sizeof name, "gemm_nt_f32_pair_bf16 N=%d K=%d M=%d", N, K, M);
    auto run = [&](bool chain, std::vector<float>& a0, std::vector<float>& a1, int* rc,
                   std::vector<std::string>* nm) {
        RadTensor t[5] = {r2(x.data(), RAD_BF16, M, K), r2(w0.data(), RAD_BF16, N, K),
                          r2(w1.data(), RAD_BF16, N, K), r2(a0.data(), RAD_F32, M, N),
                          r2(a1.data(), RAD_F32, M, N)};
        RadParam p[5] = {pk_i("M", M), pk_i("N", N), pk_i("K", K), pk_s("dtype", "bf16"),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 5 : 4;
        *nm = run_once([&] { return r4d_rad_gemm_nt_f32_pair(&a, nullptr); }, rc);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<std::string> n0, n1;
    run(false, y00, y01, &rc0, &n0);
    run(true, y10, y11, &rc1, &n1);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    std::vector<uint8_t> b0(y00.size() * 8), b1(y10.size() * 8);
    std::memcpy(b0.data(), y00.data(), y00.size() * 4);
    std::memcpy(b0.data() + y00.size() * 4, y01.data(), y01.size() * 4);
    std::memcpy(b1.data(), y10.data(), y10.size() * 4);
    std::memcpy(b1.data() + y10.size() * 4, y11.data(), y11.size() * 4);
    same_run(name, b0, b1, n0, n1, r4d_chain_rows_ok(M, r4d_chain_family::ROWBLOCKS));
}

/* ------------------------------------------------------------------ moe_scatter_i32 */

/* The routed slots' stable counting sort: one launch at M * top_k <= 1024 (every decode step), four
 * above it. The four-launch form needs the histogram plane in the op's scratch. */
static void scatter_case(int ne, int topk, int M, bool inv = false) {
    const int64_t T = (int64_t)M * topk;
    std::mt19937 g(51 + ne + topk + M);
    std::vector<int32_t> ids((size_t)T);
    for (auto& v : ids) v = (int32_t)(g() % ne);
    std::vector<int32_t> sorted0((size_t)T, 0x5a5a5a5a), off0(ne + 1, 0x5a5a5a5a), cnt0(ne, 0x5a5a5a5a);
    std::vector<int32_t> sorted1((size_t)T, 0x5a5a5a5a), off1(ne + 1, 0x5a5a5a5a), cnt1(ne, 0x5a5a5a5a);
    std::vector<int32_t> inv0((size_t)T, 0x5a5a5a5a), inv1((size_t)T, 0x5a5a5a5a);
    std::vector<int32_t> scratch((size_t)((T + 255) / 256) * ne + 8, 0);
    char name[96];
    std::snprintf(name, sizeof name, "moe_scatter_i32 ne=%d top_k=%d M=%d (T=%lld)%s", ne, topk, M,
                  (long long)T, inv ? " inv" : "");
    auto run = [&](bool chain, std::vector<int32_t>& sorted, std::vector<int32_t>& off,
                   std::vector<int32_t>& cnt, std::vector<int32_t>& iv, int* rc,
                   std::vector<std::string>* nm) {
        RadTensor t[5] = {r2(ids.data(), RAD_I32, M, topk), r1(sorted.data(), RAD_I32, T),
                          r1(off.data(), RAD_I32, ne + 1), r1(cnt.data(), RAD_I32, ne),
                          r1(iv.data(), RAD_I32, T)};
        RadParam p[5] = {pk_i("M", M), pk_i("n_expert", ne), pk_i("top_k", topk),
                         pk_i("expert_base", 0), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = inv ? 5 : 4; a.p = p; a.n_p = chain ? 5 : 4;
        a.scratch = scratch.data(); a.scratch_bytes = (int64_t)scratch.size() * 4;
        *nm = run_once([&] { return inv ? r4d_rad_moe_scatter_inv(&a, nullptr)
                                        : r4d_rad_moe_scatter(&a, nullptr); }, rc);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<std::string> n0, n1;
    run(false, sorted0, off0, cnt0, inv0, &rc0, &n0);
    run(true, sorted1, off1, cnt1, inv1, &rc1, &n1);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    const size_t nbytes = sorted0.size() * 4 + (size_t)(ne + 1) * 4 + (size_t)ne * 4 +
                          (inv ? sorted0.size() * 4 : 0);
    std::vector<uint8_t> b0(nbytes), b1(nbytes);
    size_t o = 0;
    std::memcpy(b0.data() + o, sorted0.data(), sorted0.size() * 4); o += sorted0.size() * 4;
    std::memcpy(b0.data() + o, off0.data(), (ne + 1) * 4); o += (ne + 1) * 4;
    std::memcpy(b0.data() + o, cnt0.data(), ne * 4); o += ne * 4;
    if (inv) std::memcpy(b0.data() + o, inv0.data(), inv0.size() * 4);
    o = 0;
    std::memcpy(b1.data() + o, sorted1.data(), sorted1.size() * 4); o += sorted1.size() * 4;
    std::memcpy(b1.data() + o, off1.data(), (ne + 1) * 4); o += (ne + 1) * 4;
    std::memcpy(b1.data() + o, cnt1.data(), ne * 4); o += ne * 4;
    if (inv) std::memcpy(b1.data() + o, inv1.data(), inv1.size() * 4);
    same_run(name, b0, b1, n0, n1, r4d_chain_rows_ok(M, r4d_chain_family::FLAT));
}

/* ------------------------------------------------------------------ the 64-row cases */

/* The row gate at 64 rows, one kernel a family (packet CHAINROWS): the fp8 GEMM decode form
 * (GEMM_FP8), the MXFP4 experts (FLAT) and the paired f32 projection (ROWBLOCKS). Each case's
 * expected entry comes from the predicate, so the same case checks both answers: with the knob at
 * 64 every launch must take the chained entry, with it unset every launch must take the plain one.
 * The limit check is what keeps the case from being vacuous: a run that never read the knob would
 * agree with itself at either answer. */
static void cases64(bool knob64) {
    const long long want_fp8 = knob64 ? 64 : 32, want_flat = knob64 ? 64 : 32;
    if (r4d_chain_family_rows(r4d_chain_family::GEMM_FP8) != want_fp8 ||
        r4d_chain_family_rows(r4d_chain_family::FLAT) != want_flat ||
        r4d_chain_family_rows(r4d_chain_family::ROWBLOCKS) != 32) {
        ++g_fail;
        std::printf("FAIL the 64-row cases: GEMM_FP8 %lld (want %lld), FLAT %lld (want %lld), "
                    "ROWBLOCKS %lld (want 32)\n",
                    r4d_chain_family_rows(r4d_chain_family::GEMM_FP8), want_fp8,
                    r4d_chain_family_rows(r4d_chain_family::FLAT), want_flat,
                    r4d_chain_family_rows(r4d_chain_family::ROWBLOCKS));
    }
    /* gemm_fp8a8_f32scale at 64 rows: the last row count the decode form serves, and one past it,
     * where the launch falls to the plain prefill kernel and stays plain either way. */
    f8a8_case(1024, 512, 64, true);
    f8a8_case(1024, 512, 65, true);
    /* moe_gemm_mxfp4a8 at 64 rows: the expert-major band, whose blocks do not grow with rows. */
    mx_case(true, 512, 10, 2048, 256, 1, 64);
    /* gemm_nt_f32_pair_bf16 at 64 rows: two launches an op, both gated. */
    pair_case(512, 512, 64);
}

int main() {
    /* The parent decides with the default limit, whatever the ambient environment says: the knob
     * is read once per process, so the fork comes first and the parent clears the variable. The
     * child sets it to 64 and runs the same cases, where the chained entry must be the one. */
    unsetenv("R4D_CHAIN_MAX_ROWS");
    std::fflush(nullptr);
    const pid_t pid64 = fork();
    if (pid64 == 0) {
        setenv("R4D_CHAIN_MAX_ROWS", "64", 1);
        cases64(true);
        std::fflush(nullptr);
        _exit(g_fail ? 1 : 0);
    }
    cases64(false);
    /* gemm_fp8a8_f32scale: the K-parallel decode form (c = 1 at 16 rows and below, c = 2 above at
     * N > 512), a partial last block at M = 3, several blocks at M = 32, and the gate at 33. */
    f8a8_case(1024, 512, 1, true);
    f8a8_case(1024, 512, 3, true);
    f8a8_case(1024, 512, 32, true);
    f8a8_case(1024, 512, 33, true);
    /* the matvec the generic bound takes at up to 8 rows (a model that does not declare mvm_max) */
    f8a8_case(512, 512, 1, false);
    f8a8_case(512, 512, 5, false);
    /* the legacy tile, which dense_fast declines on an unaligned operand: a partial last block */
    f8a8_case(1024, 512, 3, true, true);
    f8a8_case(512, 512, 5, false, true);
    /* gemm_fp8a16_f32scale: the K == 256 half-wave form, the single-row matvec, the multi-token form */
    f8a16_case(512, 256, 1);
    f8a16_case(512, 512, 1);
    f8a16_case(512, 512, 5);
    f8a16_case(512, 512, 8);
    /* the fallback the unaligned forms take, with N % 4 != 0: the last column block has waves past
     * the rows, which return from the body and must still reach the completion in the entry */
    f8a16_case(5, 512, 1, true);
    f8a16_case(5, 512, 5, true);
    /* moe_gemm_mxfp4a8: the validated TP8 slices (the small-M form at gate_up's token rows, with a
     * partial last block at one row and several blocks at eight, and the staged expert-major form at
     * down's K of 256), the expert-major band of a shape that is neither slice, and the gate at 33. */
    mx_case(false, 512, 10, 512, 2048, 2, 1);
    mx_case(false, 512, 10, 512, 2048, 2, 8);
    mx_case(true, 512, 10, 2048, 256, 1, 1);
    mx_case(false, 8, 2, 64, 512, 1, 32);
    mx_case(false, 8, 2, 64, 512, 1, 33);
    /* gemm_nt_f32_pair_bf16: two launches an op, a partial last block and several blocks */
    pair_case(512, 512, 1);
    pair_case(512, 512, 3);
    pair_case(512, 512, 32);
    pair_case(512, 512, 33);
    /* the vector pair form (K not a multiple of 32) with N % 4 != 0: two column blocks, the second
     * with three waves past the columns, and two launches the log must both show chained */
    pair_case(5, 48, 2);
    /* moe_scatter_i32: the one-launch sort at a decode step's slots, the gate at 33, and the
     * four-launch sort above M * top_k == 1024, which stays plain. */
    scatter_case(512, 10, 1);
    scatter_case(512, 10, 4);
    scatter_case(512, 10, 32);
    scatter_case(512, 10, 33);
    scatter_case(64, 20, 64);
    /* the same sort with the inverse it also writes (scatter_small's INV form) */
    scatter_case(512, 10, 4, true);
    /* The child's 64-row run: the knob is read once, so it is a fork, and its verdict is the exit
     * status. A child that died on a signal is a failure, not a skip. */
    int st = 0;
    if (pid64 < 0 || waitpid(pid64, &st, 0) < 0) {
        std::fprintf(stderr, "gemm_chain: fork/waitpid: %s\n", std::strerror(errno));
        ++g_fail;
    } else if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::fprintf(stderr, "gemm_chain: the 64-row child %s\n",
                     WIFEXITED(st) ? "reported a failure" : "died on a signal");
        ++g_fail;
    }
    std::printf("gemm_chain: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
