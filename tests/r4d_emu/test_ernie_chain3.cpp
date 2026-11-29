/* tests/r4d_emu: the chained launch forms of the single-launch chain breakers a decode pass still
 * issued (r4d_chain.h), on the host SIMT emulator -- the mHC post (mhc_post_bf16), the SiTU gated
 * product (ernie_situ_mul_bf16) and its fused 128-group fp8 quantiser (situ_mul_quant_fp8_bf16),
 * the mHC head collapse (ernie_mhc_head_bf16), the piecewise-linear logit warp
 * (ernie_multimax_f32), the per-row request index (ernie_row_req_i32), the f32 -> bf16 cast
 * (cast_f32_bf16) and the mHC stream mean (ernie_mhc_stream_mean_bf16).
 *
 * Each op runs twice on the same operands, once with no `chain` parameter and once with `chain` 1,
 * and the two runs' outputs must be byte identical -- the chained entry is the plain body between
 * r4d_chain_wait and r4d_chain_done, and in the emulator both are no-ops (no engine record ever
 * reaches a launch here, r4d_chain.h), so what the comparison checks is that the second entry
 * computes the same thing over the same inputs, the sentinel-filled cells a kernel leaves alone
 * included.
 *
 * The emulator can name the entry a launch emitted, but only where the launch went through R4D_EMIT
 * or hipLaunchKernelGGL: emu_emit hands emu_launch_log the entry's name (and keeps it in
 * emu_last_kernel). R4D_KLAUNCH goes through emu_launch instead, which calls neither -- it hands
 * emu_launch_tap the entry's address and no name (emu/hip/hip_runtime.h). These ops do not all
 * launch the same way: mhc_post emits through R4D_EMIT and the cast through hipLaunchKernelGGL, and
 * the other six launch through R4D_KLAUNCH. So the harness reads both sources, the log's name where
 * there is one and the tap's address where there is not, and the entry check is the same either way:
 * a chained run that silently fell back to the plain kernel fails on ANY of its launches, and so
 * does a launch above kR4dChainMaxRows that took the chained entry: the row gate is part of the
 * contract.
 *
 * The cases cover a partial last block (n = 300 over 256 threads, a row count that is not a whole
 * grid) and several blocks (three rows, and the mHC post's four blocks over hc * n), either side of
 * the 32-row gate. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include <hip/hip_runtime.h>   /* the emulator's: emu_launch_log, emu_launch_tap, EmuLaunchRec */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

/* ------------------------------------------------------------------ the harness */

static int g_cases = 0, g_fail = 0;

/* One launch, as the source that saw it recorded it. R4D_EMIT and hipLaunchKernelGGL go through
 * emu_emit, which hands emu_launch_log the entry's NAME (and keeps it in emu_last_kernel); the
 * R4D_KLAUNCH path is emu_launch, which calls neither and hands emu_launch_tap the entry's ADDRESS
 * instead (emu/hip/hip_runtime.h). An op of this test launches through one path only, so a run's
 * launches are all named or all addresses. */
struct Launch {
    std::string name;           /* the entry's name, where the log saw the launch */
    const void* kfn = nullptr;  /* the entry's address, where the tap saw it */
};

static std::vector<Launch> g_launches;

static void log_launch(const char* name) {
    Launch l; l.name = name ? name : "(none)"; g_launches.push_back(l);
}
/* The tap's record carries no name, and the launch has to run for the outputs to be compared. */
static bool tap_launch(EmuLaunchRec& r) {
    Launch l; l.kfn = r.kfn; g_launches.push_back(l);
    return true;
}

template <class F>
static std::vector<Launch> run_once(F&& f, int* rc) {
    g_launches.clear();
    emu_launch_log = log_launch;
    emu_launch_tap = tap_launch;
    *rc = f();
    emu_launch_log = nullptr;
    emu_launch_tap = nullptr;
    return g_launches;
}

static bool is_chain(const std::string& name) {
    return name.find("r4dchain") != std::string::npos;
}

/* The plain run's entry: its name where the log saw the launch, and where the tap saw it the plain
 * entry by construction -- that run passes no `chain` parameter at all, and every launcher's first
 * conjunct is r4d_geti_or(a, "chain", 0) != 0. */
static bool plain_entry(const Launch& l) {
    return l.name.empty() ? l.kfn != nullptr : !is_chain(l.name);
}

/* Which of the two entries a launch took. A name says it outright. An address says nothing on its
 * own, so it is read against the plain run's launch at the same position -- which the tap has to
 * have seen too, an address for an address: the chained run's entry is the chained one exactly where
 * the two differ. A launch one source saw and the other did not is Unknown, and fails. */
enum class Entry { Plain, Chained, Unknown };

static Entry entry_of(const Launch& l, const Launch* plain) {
    if (!l.name.empty()) return is_chain(l.name) ? Entry::Chained : Entry::Plain;
    if (plain && plain->name.empty() && plain->kfn)
        return l.kfn == plain->kfn ? Entry::Plain : Entry::Chained;
    return Entry::Unknown;
}

/* The same, spelled for a failure message; `plain` null is the plain run's own launch, whose address
 * is the plain entry by construction (plain_entry). */
static std::string describe(const Launch& l, const Launch* plain) {
    char buf[32];
    if (!l.name.empty()) return l.name;
    if (!plain) return "plain-entry";
    if (plain->name.empty() && plain->kfn)
        return l.kfn == plain->kfn ? std::string("plain-entry") : std::string("chained-entry");
    std::snprintf(buf, sizeof buf, "entry@%p", l.kfn);
    return buf;
}

static std::string join(const std::vector<Launch>& v, const std::vector<Launch>* ref) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += describe(v[i], ref && i < ref->size() ? &(*ref)[i] : nullptr);
    }
    return s.empty() ? std::string("(none)") : s;
}

/* The comparison: byte-identical outputs, and the entry EVERY launch of the row gate asks for at
 * this row count (the chained one at up to kR4dChainMaxRows, the plain one above). The two runs
 * must also launch the same number of kernels, so a chained run that took a different form fails
 * even where the arithmetic would agree. */
static void same_run(const std::string& what, const std::vector<uint8_t>& plain,
                     const std::vector<uint8_t>& chained, const std::vector<Launch>& names_plain,
                     const std::vector<Launch>& names_chain, bool want_chain) {
    ++g_cases;
    const bool same = plain.size() == chained.size() &&
                      std::memcmp(plain.data(), chained.data(), plain.size()) == 0;
    bool entry = names_plain.size() == names_chain.size() && !names_chain.empty();
    for (size_t i = 0; entry && i < names_chain.size(); ++i)
        entry = plain_entry(names_plain[i]) &&
                entry_of(names_chain[i], &names_plain[i]) ==
                    (want_chain ? Entry::Chained : Entry::Plain);
    if (same && entry) return;
    ++g_fail;
    std::printf("FAIL %s: outputs %s (%zu vs %zu bytes), entries [%s] / [%s] (want %s)\n",
                what.c_str(), same ? "identical" : "differ", plain.size(), chained.size(),
                join(names_plain, nullptr).c_str(), join(names_chain, &names_plain).c_str(),
                want_chain ? "chained" : "plain");
}

/* A run that could not launch is a failure of its own, reported once. */
static bool launched(const std::string& what, int rc0, int rc1) {
    if (rc0 == RAD_OK && rc1 == RAD_OK) return true;
    ++g_cases; ++g_fail;
    std::printf("FAIL %s: rc %d and %d (want %d)\n", what.c_str(), rc0, rc1, RAD_OK);
    return false;
}

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_f(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

/* Tensor builders: rank 1 and 2, the row pitch given (the last stride 1). */
static RadTensor t1(void* d, int dt, long long n, long long s) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = s; return t;
}
static RadTensor t2(void* d, int dt, long long r0, long long r1, long long s0, long long s1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1;
    t.stride[0] = s0; t.stride[1] = s1; return t;
}

/* ------------------------------------------------------------------ mhc_post */

/* The source-to-destination manifold residual update: the four-stream vector form (hc == 4, n a
 * multiple of 8, 16B-aligned rows) and the general one. */
static void mhc_post_case(int n, int hc, int rows) {
    const long long width = (long long)hc * n;
    std::mt19937 g(300 + n + hc * 7 + rows);
    std::vector<uint16_t> x0((size_t)rows * n), h0((size_t)rows * width);
    std::vector<float> p0((size_t)rows * hc), c0((size_t)rows * hc * hc);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : h0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : p0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (auto& v : c0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    const size_t ob = (size_t)rows * width * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> o(ob, 0x5a);
        RadTensor t[5]{};
        t[0] = t2(x0.data(), RAD_BF16, rows, n, n, 1);
        t[1] = t2(h0.data(), RAD_BF16, rows, width, width, 1);
        t[2] = t2(p0.data(), RAD_F32, rows, hc, hc, 1);
        t[3] = t2(c0.data(), RAD_F32, rows, hc * hc, hc * hc, 1);
        t[4] = t2(o.data(), RAD_BF16, rows, width, width, 1);
        RadParam p[3] = {pk_i("n", n), pk_i("hc", hc), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 3 : 2;
        *names = run_once([&] { return r4d_rad_mhc_post(&a, nullptr); }, rc);
        std::memcpy(out.data(), o.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "mhc_post n=%d hc=%d rows=%d", n, hc, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_situ_mul */

/* The SiTU gated product: the uint4 vector form (n, both row pitches and both pointers 8/16B
 * aligned) and the general one. */
static void situ_mul_case(int n, int rows) {
    std::mt19937 g(400 + n + rows);
    std::vector<uint16_t> gu0((size_t)rows * 2 * n), y0((size_t)rows * n);
    for (auto& v : gu0) v = (uint16_t)(g() & 0xffff);
    const size_t ob = (size_t)rows * n * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[2]{};
        t[0] = t2(gu0.data(), RAD_BF16, rows, 2 * n, 2 * n, 1);
        t[1] = t2(y.data(), RAD_BF16, rows, n, n, 1);
        RadParam p[4] = {pk_i("n", n), pk_f("beta", 4.0), pk_f("linear_beta", 25.0), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 4 : 3;
        *names = run_once([&] { return r4d_rad_ernie_situ_mul(&a, nullptr); }, rc);
        std::memcpy(out.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_situ_mul n=%d rows=%d", n, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ situ_mul_quant_fp8 */

/* The fused SiTU activation and 128-group E4M3 quantisation: one block a row, the block's waves
 * over the row's groups. */
static void situ_mul_quant_case(int n, int rows) {
    const int nkb = (n + 127) / 128;
    std::mt19937 g(500 + n + rows);
    std::vector<uint16_t> gu0((size_t)rows * 2 * n);
    for (auto& v : gu0) v = (uint16_t)(g() & 0xffff);
    const size_t qb = (size_t)rows * n, sb = (size_t)rows * nkb * 4;
    std::vector<uint8_t> out0(qb + sb), out1(qb + sb);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> q(qb, 0x5a);
        std::vector<float> sc((size_t)rows * nkb, 7.5f);
        RadTensor t[3]{};
        t[0] = t2(gu0.data(), RAD_BF16, rows, 2 * n, 2 * n, 1);
        t[1] = t2(q.data(), RAD_F8E4M3, rows, n, n, 1);
        t[2] = t2(sc.data(), RAD_F32, rows, nkb, nkb, 1);
        RadParam p[5] = {pk_i("n", n), pk_i("group", 128), pk_f("beta", 4.0), pk_f("linear_beta", 25.0),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = chain ? 5 : 4;
        *names = run_once([&] { return r4d_rad_situ_mul_quant_fp8(&a, nullptr); }, rc);
        std::memcpy(out.data(), q.data(), qb);
        std::memcpy(out.data() + qb, sc.data(), sb);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "situ_mul_quant_fp8 n=%d rows=%d", n, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_mhc_head */

/* The final learned stream collapse (eps inside the sqrt): one block a row, the row's width
 * reduced in LDS and the hc gates formed from the same partials. */
static void mhc_head_case(int n, int hc, int rows) {
    const int width = hc * n;
    std::mt19937 g(600 + n + hc * 3 + rows);
    std::vector<uint16_t> h0((size_t)rows * width), x0((size_t)rows * n);
    std::vector<float> fn0((size_t)hc * width), scale0(1), base0(hc);
    for (auto& v : h0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : fn0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    scale0[0] = 1.0f;
    for (auto& v : base0) v = (float)((int)(g() % 201) - 100) / 100.f;
    const size_t ob = (size_t)rows * n * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> x(ob, 0x5a);
        RadTensor t[5]{};
        t[0] = t2(h0.data(), RAD_BF16, rows, width, width, 1);
        t[1] = t2(fn0.data(), RAD_F32, hc, width, width, 1);
        t[2] = t1(scale0.data(), RAD_F32, 1, 1);
        t[3] = t1(base0.data(), RAD_F32, hc, 1);
        t[4] = t2(x.data(), RAD_BF16, rows, n, n, 1);
        RadParam p[6] = {pk_i("M", rows), pk_i("n", n), pk_i("hc", hc), pk_f("eps", 1e-6),
                         pk_f("gate_eps", 0.0), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 6 : 5;
        *names = run_once([&] { return r4d_rad_ernie_mhc_head(&a, nullptr); }, rc);
        std::memcpy(out.data(), x.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_mhc_head n=%d hc=%d rows=%d", n, hc, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_multimax */

/* The piecewise-linear + quadratic logit warp: one thread a column, a row block a row. */
static void multimax_case(int n, int rows) {
    std::mt19937 g(700 + n + rows);
    std::vector<float> x0((size_t)rows * n), rg0(4), cf0(4);
    for (auto& v : x0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (int i = 0; i < 4; ++i) {
        rg0[i] = -2.0f + i * 1.5f;
        cf0[i] = 0.1f * (i + 1);
    }
    const size_t ob = (size_t)rows * n * 4;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[4]{};
        t[0] = t2(x0.data(), RAD_F32, rows, n, n, 1);
        t[1] = t1(rg0.data(), RAD_F32, 4, 1);
        t[2] = t1(cf0.data(), RAD_F32, 4, 1);
        t[3] = t2(y.data(), RAD_F32, rows, n, n, 1);
        RadParam p[3] = {pk_i("M", rows), pk_i("n", n), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = chain ? 3 : 2;
        *names = run_once([&] { return r4d_rad_ernie_multimax(&a, nullptr); }, rc);
        std::memcpy(out.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_multimax n=%d rows=%d", n, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_row_req */

/* The per-row request index: one thread a row, binary-searching the sequence boundaries. */
static void row_req_case(int S, int M) {
    std::mt19937 g(800 + S + M);
    std::vector<int32_t> cu0(S + 1), req0(M, 0x5a5a5a5a);
    cu0[0] = 0;
    for (int s = 1; s <= S; ++s) cu0[s] = cu0[s - 1] + 1 + (int)(g() % 3);
    cu0[S] = M;   /* the launcher (and libref) require the last boundary to be M */
    for (int s = 1; s < S; ++s)
        if (cu0[s] > M) cu0[s] = M;
    const size_t ob = (size_t)M * 4;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        auto req = req0;
        RadTensor t[2]{};
        t[0] = t1(cu0.data(), RAD_I32, S + 1, 1);
        t[1] = t1(req.data(), RAD_I32, M, 1);
        RadParam p[1] = {pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 1 : 0;
        *names = run_once([&] { return r4d_rad_ernie_row_req(&a, nullptr); }, rc);
        std::memcpy(out.data(), req.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_row_req S=%d M=%d", S, M);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ cast_f32_bf16 */

/* The f32 -> bf16 narrowing: one thread a column, a row block a row (grid y capped at 65535). */
static void cast_case(int n, int rows) {
    std::mt19937 g(900 + n + rows);
    std::vector<float> x0((size_t)rows * n);
    for (auto& v : x0) v = (float)((int)(g() % 4001) - 2000) / 1000.f;
    const size_t ob = (size_t)rows * n * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[2]{};
        t[0] = t2(x0.data(), RAD_F32, rows, n, n, 1);
        t[1] = t2(y.data(), RAD_BF16, rows, n, n, 1);
        RadParam p[2] = {pk_i("n", n), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 2 : 1;
        *names = run_once([&] { return r4d_rad_cast_bf16(&a, nullptr); }, rc);
        std::memcpy(out.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "cast_f32_bf16 n=%d rows=%d", n, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_mhc_stream_mean */

/* The mHC stream mean: the uint4 vector form (mult == 4, H a multiple of 8, unit inner strides and
 * 16B-aligned rows) and the general one. */
static void stream_mean_case(int H, int mult, int rows) {
    std::mt19937 g(1000 + H + mult * 3 + rows);
    std::vector<uint16_t> x0((size_t)rows * mult * H);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    const size_t ob = (size_t)rows * H * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<Launch>* names) {
        std::vector<uint8_t> o(ob, 0x5a);
        RadTensor t[2]{};
        t[0] = t2(x0.data(), RAD_BF16, rows, mult * H, mult * H, 1);
        t[1] = t2(o.data(), RAD_BF16, rows, H, H, 1);
        RadParam p[3] = {pk_i("hidden", H), pk_i("mult", mult), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 3 : 2;
        *names = run_once([&] { return r4d_rad_ernie_mhc_stream_mean(&a, nullptr); }, rc);
        std::memcpy(out.data(), o.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<Launch> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_mhc_stream_mean H=%d mult=%d rows=%d", H, mult, rows);
    if (!launched(name, rc0, rc1)) return;
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

int main() {
    /* The mHC post: the four-stream vector form (several row blocks, and a partial column block at
     * n = 300) and the general one, either side of the 32-row gate. */
    mhc_post_case(512, 4, 1);
    mhc_post_case(512, 4, 3);
    mhc_post_case(300, 2, 3);
    mhc_post_case(512, 4, 33);
    /* The SiTU gated product: the uint4 form and the general one (n = 300, a partial last block). */
    situ_mul_case(512, 1);
    situ_mul_case(512, 3);
    situ_mul_case(300, 3);
    situ_mul_case(512, 33);
    /* The fused SiTU + 128-group fp8 quantiser: four groups a row and two (a partial wave). */
    situ_mul_quant_case(512, 1);
    situ_mul_quant_case(512, 3);
    situ_mul_quant_case(300, 3);
    situ_mul_quant_case(512, 33);
    /* The mHC head collapse: one row, three rows (several blocks), and above the gate. */
    mhc_head_case(512, 4, 1);
    mhc_head_case(512, 4, 3);
    mhc_head_case(300, 2, 3);
    mhc_head_case(512, 4, 33);
    /* The piecewise-linear logit warp: a partial last column block at n = 300. */
    multimax_case(512, 1);
    multimax_case(512, 3);
    multimax_case(300, 3);
    multimax_case(512, 33);
    /* The per-row request index: one row, three rows, and above the gate. */
    row_req_case(4, 1);
    row_req_case(4, 3);
    row_req_case(8, 33);
    /* The f32 -> bf16 cast: a partial last column block, several rows, and above the gate. */
    cast_case(512, 1);
    cast_case(300, 3);
    cast_case(512, 33);
    /* The mHC stream mean: the vector form and the general one (mult 2, H = 300). */
    stream_mean_case(512, 4, 1);
    stream_mean_case(512, 4, 3);
    stream_mean_case(300, 2, 3);
    stream_mean_case(512, 4, 33);
    emu_launch_log = nullptr;
    emu_launch_tap = nullptr;
    std::printf("ernie_chain3: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
