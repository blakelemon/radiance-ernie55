/* tests/r4d_emu: the chained launch forms of ERNIE 5.5's decode kernels (r4d_chain.h) on the host
 * SIMT emulator.
 *
 * Each converted kernel runs twice on the same operands, once with no `chain` parameter and once
 * with `chain` 1, and the two runs' outputs must be byte identical -- the chained entry is the plain
 * body between r4d_chain_wait and r4d_chain_done, and in the emulator both are no-ops (no engine
 * record ever reaches a launch here, r4d_chain.h), so what the comparison checks is that the second
 * entry computes the same thing over the same inputs, the sentinel-filled cells a kernel leaves
 * alone included. The emulator's launch tap (emu_launch_tap) records which entry each launch
 * emitted, so a chained run that silently fell back to the plain kernel fails, and so does a launch
 * above kR4dChainMaxRows that took the chained entry: the row gate is part of the contract.
 *
 * The kernels here are the model's own small ones: the mHC pre-collapse (both of its launches), the
 * mHC post add, the value-head mix / projection / apply, the HCA query preparation, the inverse-RoPE
 * grouped wo_a projection, the compressor's pool and the state write, the compressor window's slot
 * gather with a per-request origin, the MLA absorb/expand projection, the indexer's query and key,
 * the per-head column slice and the fp8 latent row writer. The mHC post (mhc_post_bf16) is not here:
 * its kernel is r4d_mhc.hip's, outside this packet. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include <hip/hip_runtime.h>   /* the emulator's: emu_launch_tap, EmuLaunchRec */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

/* ------------------------------------------------------------------ the harness */

static int g_cases = 0, g_fail = 0;

/* Which entry each launch emitted, in order (the tap sees every R4D_KLAUNCH as the card backend
 * does, core/device/aql.cpp's hipLaunchKernel). An op of several launches (the mHC pre-collapse)
 * has one entry per launch, and every one of them has to be the form the row gate asks for. */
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

/* A finite bf16 from a small float: the kernels that judge finiteness (the compressor's pooled row)
 * must not be handed a random NaN. */
static uint16_t bf16_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }

static RadParam pk_i(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam pk_f(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
static RadParam pk_s(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* Tensor builders: rank 1..4, the strides given (a row pitch in elements, the last stride 1). */
static RadTensor t1(void* d, int dt, long long n, long long s) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = s; return t;
}
static RadTensor t2(void* d, int dt, long long r0, long long r1, long long s0, long long s1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1;
    t.stride[0] = s0; t.stride[1] = s1; return t;
}
static RadTensor t3(void* d, int dt, long long a, long long b, long long c,
                    long long s0, long long s1, long long s2) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 3; t.shape[0] = a; t.shape[1] = b; t.shape[2] = c;
    t.stride[0] = s0; t.stride[1] = s1; t.stride[2] = s2; return t;
}
static RadTensor t4(void* d, int dt, long long a, long long b, long long c, long long e,
                    long long s0, long long s1, long long s2, long long s3) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 4;
    t.shape[0] = a; t.shape[1] = b; t.shape[2] = c; t.shape[3] = e;
    t.stride[0] = s0; t.stride[1] = s1; t.stride[2] = s2; t.stride[3] = s3; return t;
}

/* ------------------------------------------------------------------ ernie_rope_tail */

/* The trailing-slice rotary, in place on x: both of its kernels (the R <= 64 form, whose inverse
 * frequencies are an argument, and the table form above it), at the decode row counts and one above
 * the bound. */
static void rope_case(int H, int W, int R, bool bf16_table, int inverse, int M) {
    std::mt19937 g(77 + R + H);
    std::vector<uint16_t> x0((size_t)M * H * W);
    std::vector<int32_t> pos((size_t)M);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : pos) v = (int32_t)(g() % 4096);
    const size_t ob = x0.size() * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        auto x = x0;
        RadTensor t[2]{};
        t[0] = t2(x.data(), RAD_BF16, M, H * W, H * W, 1);
        t[1] = t1(pos.data(), RAD_I32, M, 1);
        RadParam p[7] = {pk_i("heads", H), pk_i("width", W), pk_i("rope_dim", R), pk_f("theta", 10000.0),
                         pk_s("rope_table", bf16_table ? "bf16" : "f32"), pk_i("inverse", inverse),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 7 : 6;
        run_once([&] { return r4d_rad_ernie_rope_tail(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), x.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_rope_tail H=%d W=%d R=%d%s%s M=%d", H, W, R,
                  bf16_table ? " bf16-table" : "", inverse ? " inverse" : "", M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, out0, out1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_router_topk */

static void router_case(int ne, int k, int renorm, int M) {
    std::mt19937 g(91 + ne);
    std::vector<float> lg((size_t)M * 2 * ne), bias(ne), scale(ne);
    for (int e = 0; e < ne; ++e) { bias[e] = (float)((int)(g() % 2001) - 1000) / 1000.f; scale[e] = 1.f + (e % 5) * .25f; }
    for (auto& v : lg) v = (float)((int)(g() % 2001) - 1000) / 500.f;
    const size_t ob = (size_t)M * k * 8;   /* ids and weights, sentinel-filled: a stray write shows */
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<int32_t> ids((size_t)M * k, 0x5a5a5a5a);
        std::vector<float> w((size_t)M * k, 7.5f);
        RadTensor t[5]{};
        t[0] = t2(lg.data(), RAD_F32, M, 2 * ne, 2 * ne, 1);
        t[1] = t1(bias.data(), RAD_F32, ne, 1);
        t[2] = t1(scale.data(), RAD_F32, ne, 1);
        t[3] = t2(ids.data(), RAD_I32, M, k, k, 1);
        t[4] = t2(w.data(), RAD_F32, M, k, k, 1);
        RadParam p[5] = {pk_i("M", M), pk_i("experts", ne), pk_i("topk", k), pk_i("renormalize", renorm),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_router_topk(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), ids.data(), (size_t)M * k * 4);
        std::memcpy(out.data() + (size_t)M * k * 4, w.data(), (size_t)M * k * 4);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_router_topk ne=%d k=%d renorm=%d M=%d", ne, k, renorm, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, out0, out1, k0, k1, M <= 32);
}

/* The fused one-row router (the row a decode step resolves to): ids, weights, the sorted slots and
 * the per-expert offsets and counts, all sentinel-filled. */
static void scatter_case(int ne, int k, int renorm) {
    const int M = 1;
    std::mt19937 g(131 + ne);
    std::vector<float> lg((size_t)2 * ne), bias(ne), scale(ne);
    for (int e = 0; e < ne; ++e) { bias[e] = (float)((int)(g() % 2001) - 1000) / 1000.f; scale[e] = 1.f + (e % 5) * .25f; }
    for (auto& v : lg) v = (float)((int)(g() % 2001) - 1000) / 500.f;
    const size_t ob = (size_t)k * 4 + (size_t)k * 4 + (size_t)k * 4 + (size_t)(ne + 1) * 4 + (size_t)ne * 4;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<int32_t> ids(k, 0x5a5a5a5a), sorted(k, 0x5a5a5a5a), off(ne + 1, 0x5a5a5a5a), cnt(ne, 0x5a5a5a5a);
        std::vector<float> w(k, 7.5f);
        RadTensor t[8]{};
        t[0] = t2(lg.data(), RAD_F32, M, 2 * ne, 2 * ne, 1);
        t[1] = t1(bias.data(), RAD_F32, ne, 1);
        t[2] = t1(scale.data(), RAD_F32, ne, 1);
        t[3] = t2(ids.data(), RAD_I32, M, k, k, 1);
        t[4] = t2(w.data(), RAD_F32, M, k, k, 1);
        t[5] = t1(sorted.data(), RAD_I32, k, 1);
        t[6] = t1(off.data(), RAD_I32, ne + 1, 1);
        t[7] = t1(cnt.data(), RAD_I32, ne, 1);
        RadParam p[5] = {pk_i("M", 1), pk_i("experts", ne), pk_i("topk", k), pk_i("renormalize", renorm),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_router_topk_scatter(&a, nullptr); }, rc, kfns);
        size_t o = 0;
        std::memcpy(out.data() + o, ids.data(), (size_t)k * 4); o += (size_t)k * 4;
        std::memcpy(out.data() + o, sorted.data(), (size_t)k * 4); o += (size_t)k * 4;
        std::memcpy(out.data() + o, w.data(), (size_t)k * 4); o += (size_t)k * 4;
        std::memcpy(out.data() + o, off.data(), (size_t)(ne + 1) * 4); o += (size_t)(ne + 1) * 4;
        std::memcpy(out.data() + o, cnt.data(), (size_t)ne * 4);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_router_topk_scatter ne=%d k=%d renorm=%d", ne, k, renorm);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, out0, out1, k0, k1, true);
}

/* ------------------------------------------------------------------ ernie_mhc_pre_rms */

/* The mHC pre-collapse fused with the weighted RMSNorm: the two-stage form (its partials, then the
 * finish over them -- two launches, both converted) at a decode row count and at one above the chain
 * bound, and the single-launch fallback a non-contiguous h resolves to. `strided` is that fallback. */
static void mhc_pre_rms_case(int hc, int n, int rows, bool strided) {
    const int mix = hc * (hc + 2), width = hc * n;
    std::mt19937 g(400 + hc * 31 + n + rows);
    const long long hs = strided ? 2 : 1;
    std::vector<uint16_t> h0((size_t)rows * width * (size_t)hs), gain0(n);
    std::vector<float> fn0((size_t)mix * width), scale0(3), base0(mix);
    for (auto& v : h0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : gain0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : fn0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    scale0[0] = 1.0f; scale0[1] = 0.5f; scale0[2] = 0.25f;
    for (auto& v : base0) v = (float)((int)(g() % 201) - 100) / 100.f;
    const size_t xb = (size_t)rows * 2 * n + 8;
    const size_t pb = (size_t)rows * hc * 4, cb = (size_t)rows * hc * hc * 4;
    std::vector<uint8_t> out0(xb + pb + cb), out1(xb + pb + cb);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        auto h = h0;
        std::vector<uint8_t> x(xb, 0x5a), post(pb, 0x5a), comb(cb, 0x5a);
        RadTensor t[8]{};
        t[0] = t2(h.data(), RAD_BF16, rows, width, width * (long long)hs, hs);
        t[1] = t2(fn0.data(), RAD_F32, mix, width, width, 1);
        t[2] = t1(scale0.data(), RAD_F32, 3, 1);
        t[3] = t1(base0.data(), RAD_F32, mix, 1);
        t[4] = t1(gain0.data(), RAD_BF16, n, 1);
        t[5] = t2(x.data(), RAD_BF16, rows, n, n, 1);
        t[6] = t2(post.data(), RAD_F32, rows, hc, hc, 1);
        t[7] = t2(comb.data(), RAD_F32, rows, hc * hc, hc * hc, 1);
        RadParam p[10] = {pk_i("M", rows), pk_i("n", n), pk_i("hc", hc), pk_i("iterations", 2),
                          pk_f("eps", 1e-6), pk_f("pre_eps", 0.0), pk_f("sinkhorn_eps", 1e-6),
                          pk_f("post_mult", 1.0), pk_f("rms_eps", 1e-6), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = chain ? 10 : 9;
        run_once([&] { return r4d_rad_ernie_mhc_pre_rms(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), x.data(), xb);
        std::memcpy(out.data() + xb, post.data(), pb);
        std::memcpy(out.data() + xb + pb, comb.data(), cb);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_mhc_pre_rms hc=%d n=%d rows=%d%s", hc, n, rows,
                  strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ ernie_add_mhc_post */

/* The mHC post add: the four-column vector form (hc == 4, n a multiple of 8, aligned) and the
 * general one. */
static void add_mhc_post_case(int n, int hc, int rows) {
    std::mt19937 g(500 + n + hc * 7 + rows);
    const long long width = (long long)hc * n;
    std::vector<uint16_t> a0((size_t)rows * n), b0((size_t)rows * n), h0((size_t)rows * width);
    std::vector<float> p0((size_t)rows * hc), c0((size_t)rows * hc * hc);
    for (auto& v : a0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : b0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : h0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : p0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (auto& v : c0) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    const size_t ob = (size_t)rows * width * 2;
    std::vector<uint8_t> out0(ob), out1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> o(ob, 0x5a);
        RadTensor t[6]{};
        t[0] = t2(a0.data(), RAD_BF16, rows, n, n, 1);
        t[1] = t2(b0.data(), RAD_BF16, rows, n, n, 1);
        t[2] = t2(h0.data(), RAD_BF16, rows, width, width, 1);
        t[3] = t2(p0.data(), RAD_F32, rows, hc, hc, 1);
        t[4] = t2(c0.data(), RAD_F32, rows, hc * hc, hc * hc, 1);
        t[5] = t2(o.data(), RAD_BF16, rows, width, width, 1);
        RadParam p[3] = {pk_i("n", n), pk_i("hc", hc), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = chain ? 3 : 2;
        run_once([&] { return r4d_rad_ernie_add_mhc_post(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), o.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, out0, &rc0, &k0);
    run(true, out1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_add_mhc_post n=%d hc=%d rows=%d", n, hc, rows);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, out0, out1, k0, k1, rows <= 32);
}

/* ------------------------------------------------------------------ the value-head ops */

/* out = (I + V U^T) o across the local heads: the u4 decode form (M <= 8, Hloc 8 or 4, packed), the
 * fast form (Hloc 4/8/16, one or four tokens a block) and the general fallback (Hloc outside those). */
static void vha_mix_case(int H, int D, int R, int W, int M) {
    const int Hloc = H / W;
    std::mt19937 g(600 + H * 13 + D + R + M);
    std::vector<uint16_t> o0((size_t)W * M * Hloc * D), out0((size_t)M * Hloc * D);
    std::vector<uint16_t> u0((size_t)H * R), v0((size_t)H * R);
    for (auto& v : o0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : u0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : v0) v = (uint16_t)(g() & 0xffff);
    const size_t ob = out0.size() * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> o(ob, 0x5a);
        RadTensor t[4]{};
        t[0] = t2(o0.data(), RAD_BF16, W * M, Hloc * D, Hloc * D, 1);
        t[1] = t2(u0.data(), RAD_BF16, H, R, R, 1);
        t[2] = t2(v0.data(), RAD_BF16, H, R, R, 1);
        t[3] = t2(o.data(), RAD_BF16, M, Hloc * D, Hloc * D, 1);
        RadParam p[6] = {pk_i("heads", H), pk_i("dim", D), pk_i("rank", R), pk_i("world_size", W),
                         pk_i("tp_rank", 0), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = chain ? 6 : 5;
        run_once([&] { return r4d_rad_ernie_vha_mix(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), o.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_vha_mix H=%d D=%d R=%d W=%d M=%d", H, D, R, W, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* z = U_loc^T o_loc: the fast form at D == 128 (one rank a block below 8 rows, four above) and at
 * the other widths (eight or four ranks a block, two below 8 rows), and the strided fallback. */
static void vha_proj_case(int H, int D, int R, int W, int M, bool strided) {
    const int Hloc = H / W;
    std::mt19937 g(700 + H * 13 + D + R + M);
    std::vector<uint16_t> o0((size_t)M * Hloc * D * (strided ? 2 : 1));
    std::vector<uint16_t> u0((size_t)H * R);
    for (auto& v : o0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : u0) v = (uint16_t)(g() & 0xffff);
    const long long os = strided ? 2 : 1;
    const size_t ob = (size_t)M * R * D * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> z(ob, 0x5a);
        RadTensor t[3]{};
        t[0] = t2(o0.data(), RAD_BF16, M, Hloc * D, Hloc * D * (long long)os, os);
        t[1] = t2(u0.data(), RAD_BF16, H, R, R, 1);
        t[2] = t2(z.data(), RAD_BF16, M, R * D, R * D, 1);
        RadParam p[5] = {pk_i("heads", H), pk_i("dim", D), pk_i("rank", R), pk_i("world_size", W),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_vha_proj(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), z.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_vha_proj H=%d D=%d R=%d W=%d M=%d%s", H, D, R, W, M,
                  strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* out = o_loc + V_loc z: the same geometry split as the projection's fast form, and the fallback. */
static void vha_apply_case(int H, int D, int R, int W, int M, bool strided) {
    const int Hloc = H / W;
    std::mt19937 g(800 + H * 13 + D + R + M);
    std::vector<uint16_t> o0((size_t)M * Hloc * D), v0((size_t)H * R);
    for (auto& v : o0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : v0) v = (uint16_t)(g() & 0xffff);
    const long long os = strided ? 2 : 1;
    const size_t ob = (size_t)M * Hloc * D * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> z((size_t)M * R * D * 2, 0x5a), o(ob, 0x5a);
        RadTensor t[4]{};
        t[0] = t2(o0.data(), RAD_BF16, M, Hloc * D, Hloc * D * (long long)os, os);
        t[1] = t2(z.data(), RAD_BF16, M, R * D, R * D, 1);
        t[2] = t2(v0.data(), RAD_BF16, H, R, R, 1);
        t[3] = t2(o.data(), RAD_BF16, M, Hloc * D, Hloc * D, 1);
        RadParam p[5] = {pk_i("heads", H), pk_i("dim", D), pk_i("rank", R), pk_i("world_size", W),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_vha_apply(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), o.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_vha_apply H=%d D=%d R=%d W=%d M=%d%s", H, D, R, W, M,
                  strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_hca_q_prep */

/* The weightless per-head RMSNorm + trailing GPT-J RoPE, in place on x: the D == 512 and D == 128
 * register-resident forms and the general one. */
static void hca_q_prep_case(int H, int D, int R, int M) {
    std::mt19937 g(900 + H * 7 + D + M);
    std::vector<uint16_t> x0((size_t)M * H * D);
    std::vector<int32_t> pos((size_t)M);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : pos) v = (int32_t)(g() % 4096);
    const size_t ob = x0.size() * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        auto x = x0;
        RadTensor t[2]{};
        t[0] = t2(x.data(), RAD_BF16, M, H * D, H * D, 1);
        t[1] = t1(pos.data(), RAD_I32, M, 1);
        RadParam p[7] = {pk_i("heads", H), pk_i("head_dim", D), pk_i("rope_dim", R), pk_f("eps", 1e-6),
                         pk_f("theta", 10000.0), pk_s("rope_table", "bf16"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 7 : 6;
        run_once([&] { return r4d_rad_ernie_hca_q_prep(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), x.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_hca_q_prep H=%d D=%d R=%d M=%d", H, D, R, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_head_slice */

/* The per-head contiguous column slice. */
static void head_slice_case(int H, int W, int off, int cnt, int M) {
    std::mt19937 g(950 + H * 5 + W + off + cnt);
    std::vector<uint16_t> x0((size_t)M * H * W);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    const size_t ob = (size_t)M * H * cnt * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[2]{};
        t[0] = t2(x0.data(), RAD_BF16, M, H * W, H * W, 1);
        t[1] = t2(y.data(), RAD_BF16, M, H * cnt, H * cnt, 1);
        RadParam p[5] = {pk_i("heads", H), pk_i("width", W), pk_i("offset", off), pk_i("count", cnt),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_head_slice(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_head_slice H=%d W=%d off=%d cnt=%d M=%d", H, W, off, cnt, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_hca_wo_a */

/* The inverse RoPE + grouped wo_a projection: the row-strided decode form (contiguous, D and R
 * multiples of 8, hg * R <= 4096) and the general fallback a non-contiguous o resolves to. */
static void wo_a_case(int H, int D, int R, int G, int K, int M, bool strided) {
    const int hg = H / G, per = hg * D;
    std::mt19937 g(1000 + H * 11 + D + R + G + K + M);
    std::vector<uint16_t> o0((size_t)M * H * D * (strided ? 2 : 1)), w0((size_t)G * K * per);
    std::vector<int32_t> pos((size_t)M);
    for (auto& v : o0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : w0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : pos) v = (int32_t)(g() % 4096);
    const long long os = strided ? 2 : 1;
    const size_t ob = (size_t)M * G * K * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[4]{};
        t[0] = t2(o0.data(), RAD_BF16, M, H * D, H * D * (long long)os, os);
        t[1] = t1(pos.data(), RAD_I32, M, 1);
        t[2] = t2(w0.data(), RAD_BF16, G * K, per, per, 1);
        t[3] = t2(y.data(), RAD_BF16, M, G * K, G * K, 1);
        RadParam p[7] = {pk_i("heads", H), pk_i("head_dim", D), pk_i("rope_dim", R), pk_i("groups", G),
                         pk_i("rank", K), pk_f("theta", 10000.0), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = chain ? 7 : 6;
        run_once([&] { return r4d_rad_ernie_hca_wo_a(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_hca_wo_a H=%d D=%d R=%d G=%d K=%d M=%d%s", H, D, R, G, K, M,
                  strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_hca_state_write */

/* Write HCA compressor state rows [kv | score + ape]: the one-block-per-column scan (one row, or a
 * repeated slot) and the parallel grid above it. */
static void hca_state_write_case(int D, int M) {
    const int ratio = 4, W = 2 * D, S = 4;
    std::mt19937 g(1100 + D * 3 + M);
    std::vector<float> kv((size_t)M * W), sc((size_t)M * W), ape((size_t)ratio * W), st((size_t)S * 2 * W, -1.f);
    std::vector<int32_t> pos((size_t)M), slot((size_t)M);
    for (auto& v : kv) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (auto& v : sc) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (auto& v : ape) v = (float)((int)(g() % 201) - 100) / 100.f;
    for (int m = 0; m < M; ++m) { pos[m] = 3 + 4 * m; slot[m] = m % S; }
    const size_t ob = st.size() * 4;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& out, int* rc, std::vector<const void*>* kfns) {
        auto s = st;
        RadTensor t[6]{};
        t[0] = t2(kv.data(), RAD_F32, M, W, W, 1);
        t[1] = t2(sc.data(), RAD_F32, M, W, W, 1);
        t[2] = t2(ape.data(), RAD_F32, ratio, W, W, 1);
        t[3] = t1(pos.data(), RAD_I32, M, 1);
        t[4] = t1(slot.data(), RAD_I32, M, 1);
        t[5] = t2(s.data(), RAD_F32, S, 2 * W, 2 * W, 1);
        RadParam p[3] = {pk_i("ratio", ratio), pk_i("head_dim", D), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = chain ? 3 : 2;
        run_once([&] { return r4d_rad_ernie_hca_state_write(&a, nullptr); }, rc, kfns);
        std::memcpy(out.data(), s.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_hca_state_write D=%d M=%d", D, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_hca_gather_slots_origin */

/* Resolve the compressor window state slots from the block table, with a per-request table origin. */
static void hca_gather_origin_case(int M) {
    const int ratio = 4, bs = 4, S = 2, B = 4, Wn = 8;
    std::mt19937 g(1200 + M);
    std::vector<int32_t> pos((size_t)M), req((size_t)M), bt((size_t)S * B), origin(S), out((size_t)M * Wn, 0x5a5a5a5a);
    for (int m = 0; m < M; ++m) { pos[m] = (m == 1) ? 3 : 7; req[m] = m % S; }
    for (int i = 0; i < S * B; ++i) bt[i] = 1 + (int)(g() % 3);
    origin[0] = 0; origin[1] = 0;
    const size_t ob = out.size() * 4;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        auto v = out;
        RadTensor t[5]{};
        t[0] = t1(pos.data(), RAD_I32, M, 1);
        t[1] = t1(req.data(), RAD_I32, M, 1);
        t[2] = t2(bt.data(), RAD_I32, S, B, B, 1);
        t[3] = t1(origin.data(), RAD_I32, S, 1);
        t[4] = t2(v.data(), RAD_I32, M, Wn, Wn, 1);
        RadParam p[3] = {pk_i("ratio", ratio), pk_i("block_size", bs), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = chain ? 3 : 2;
        run_once([&] { return r4d_rad_ernie_hca_gather_slots_origin(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), v.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[96];
    std::snprintf(name, sizeof name, "ernie_hca_gather_slots_origin M=%d", M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_hca_compress */

/* Pool, RMSNorm, RoPE and store the compressed KV rows: the one-block scan (one row) and the
 * one-block-per-row grid above it, in the bf16 and the fp8_ds_mla layouts. */
static void hca_compress_case(int D, int R, int M, bool packed) {
    const int ratio = 4, qb = 64, coff = 2, W = coff * D, Wn = coff * ratio;
    const int nope = D - R, S = 4;
    const long long nb = packed ? nope / qb : 0;
    const long long rb = packed ? nope + 2 * R + nb + 1 : D;
    const int Rr = M;
    std::mt19937 g(1300 + D * 5 + R + M + (packed ? 1 : 0));
    std::vector<float> st((size_t)S * 2 * W);
    std::vector<int32_t> gs((size_t)M * Wn), pos((size_t)M), os((size_t)M);
    std::vector<uint16_t> nw(D);
    for (auto& v : st) v = (float)((int)(g() % 2001) - 1000) / 1000.f;
    for (int m = 0; m < M; ++m) {
        for (int w = 0; w < Wn; ++w) gs[(size_t)m * Wn + w] = (w == 0 && m == 1) ? -1 : (int)(g() % S);
        pos[m] = (m == 2) ? 1 : 3 + 4 * m;
        os[m] = m;
    }
    for (auto& v : nw) v = bf16_of((float)((int)(g() % 2001) - 1000) / 1000.f);
    const size_t ob = (size_t)Rr * rb * (packed ? 1 : 2);
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> v(ob, 0x5a);
        RadTensor t[6]{};
        t[0] = t2(st.data(), RAD_F32, S, 2 * W, 2 * W, 1);
        t[1] = t2(gs.data(), RAD_I32, M, Wn, Wn, 1);
        t[2] = t1(pos.data(), RAD_I32, M, 1);
        t[3] = t1(os.data(), RAD_I32, M, 1);
        t[4] = t1(nw.data(), RAD_BF16, D, 1);
        t[5] = t2(v.data(), packed ? RAD_U8 : RAD_BF16, Rr, (long long)rb, (long long)rb, 1);
        RadParam p[9] = {pk_i("ratio", ratio), pk_i("head_dim", D), pk_i("rope_dim", R),
                         pk_i("quant_block", qb), pk_f("eps", 1e-6), pk_f("theta", 10000.0),
                         pk_s("layout", packed ? "fp8_ds_mla" : "bf16_full"),
                         pk_s("rope_table", "bf16"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = chain ? 9 : 8;
        run_once([&] { return r4d_rad_ernie_hca_compress(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), v.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_hca_compress D=%d R=%d M=%d%s", D, R, M, packed ? " packed" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_mla_project */

/* The MLA kv_b_proj absorb / expand projection: the row-blocked fast form at every R the row count
 * resolves to (1, 4, 16) and the strided fallback. */
static void mla_project_case(int H, int kd, int vd, int L, bool absorb, int M, bool strided) {
    const int xw = absorb ? kd : L, yw = absorb ? L : vd;
    std::mt19937 g(1400 + H * 7 + kd + vd + L + M + (absorb ? 1 : 0));
    std::vector<uint16_t> x0((size_t)M * H * xw * (strided ? 2 : 1)), w0((size_t)H * (kd + vd) * L);
    for (auto& v : x0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : w0) v = (uint16_t)(g() & 0xffff);
    const long long xs = strided ? 2 : 1;
    const size_t ob = (size_t)M * H * yw * 2;
    std::vector<uint8_t> r0(ob), r1(ob);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> y(ob, 0x5a);
        RadTensor t[3]{};
        t[0] = t2(x0.data(), RAD_BF16, M, H * xw, H * xw * (long long)xs, xs);
        t[1] = t2(w0.data(), RAD_BF16, H * (kd + vd), L, L, 1);
        t[2] = t2(y.data(), RAD_BF16, M, H * yw, H * yw, 1);
        RadParam p[6] = {pk_i("heads", H), pk_i("k_dim", kd), pk_i("v_dim", vd), pk_i("latent_dim", L),
                         pk_s("mode", absorb ? "absorb" : "expand"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = chain ? 6 : 5;
        run_once([&] { return r4d_rad_ernie_mla_project(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), y.data(), ob);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_mla_project %s H=%d kd=%d vd=%d L=%d M=%d%s", absorb ? "absorb" : "expand",
                  H, kd, vd, L, M, strided ? " strided" : "");
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_idx_query */

/* The DSA indexer query: NeoX RoPE + FWHT + E4M3 quantisation, the D == 128 register form (one block
 * of eight waves a token above 16 rows, four heads a block below) and the general one. */
static void idx_query_case(int H, int D, int R, int M) {
    std::mt19937 g(1500 + H * 3 + D + M);
    std::vector<uint16_t> q0((size_t)M * H * D);
    std::vector<int32_t> pos((size_t)M);
    for (auto& v : q0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : pos) v = (int32_t)(g() % 4096);
    const size_t qb = (size_t)M * H * D, sb = (size_t)M * H * 4;
    std::vector<uint8_t> r0(qb + sb), r1(qb + sb);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> qf(qb, 0x5a);
        std::vector<float> qs((size_t)M * H, 7.5f);
        RadTensor t[4]{};
        t[0] = t2(q0.data(), RAD_BF16, M, H * D, H * D, 1);
        t[1] = t1(pos.data(), RAD_I32, M, 1);
        t[2] = t2(qf.data(), RAD_F8E4M3, M, H * D, H * D, 1);
        t[3] = t2(qs.data(), RAD_F32, M, H, H, 1);
        RadParam p[5] = {pk_i("heads", H), pk_i("head_dim", D), pk_i("rope_dim", R), pk_f("theta", 10000.0),
                         pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_idx_query(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), qf.data(), qb);
        std::memcpy(o.data() + qb, qs.data(), sb);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_idx_query H=%d D=%d R=%d M=%d", H, D, R, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_idx_key */

/* The DSA indexer key: LayerNorm + NeoX RoPE + FWHT + E4M3 cache write, the D == 128 register form
 * (one wave scanning every row up to 64, a wave a row above) and the general one. */
static void idx_key_case(int D, int R, int M) {
    const int S = M;
    std::mt19937 g(1600 + D * 3 + M);
    std::vector<uint16_t> kb0((size_t)M * D), gm0(D), bt0(D);
    std::vector<int32_t> pos((size_t)M), slot((size_t)M);
    for (auto& v : kb0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : gm0) v = (uint16_t)(g() & 0xffff);
    for (auto& v : bt0) v = (uint16_t)(g() & 0xffff);
    for (int m = 0; m < M; ++m) { pos[m] = (int32_t)(g() % 4096); slot[m] = m; }
    const size_t cb = (size_t)S * (D + 4);
    std::vector<uint8_t> r0(cb), r1(cb);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> cache(cb, 0x5a);
        RadTensor t[6]{};
        t[0] = t2(kb0.data(), RAD_BF16, M, D, D, 1);
        t[1] = t1(gm0.data(), RAD_BF16, D, 1);
        t[2] = t1(bt0.data(), RAD_BF16, D, 1);
        t[3] = t1(pos.data(), RAD_I32, M, 1);
        t[4] = t1(slot.data(), RAD_I32, M, 1);
        t[5] = t3(cache.data(), RAD_U8, S, 1, D + 4, D + 4, D + 4, 1);
        RadParam p[5] = {pk_i("head_dim", D), pk_i("rope_dim", R), pk_f("theta", 10000.0),
                         pk_f("eps", 1e-6), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = chain ? 5 : 4;
        run_once([&] { return r4d_rad_ernie_idx_key(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), cache.data(), cb);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_idx_key D=%d R=%d M=%d", D, R, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

/* ------------------------------------------------------------------ ernie_mla_latent_store */

/* The MLA latent row writer for the fp8_ds_mla cache: E4M3 codes, f32 power-of-two tile scales and
 * the bf16 rope tail. */
static void latent_store_case(int L, int R, int bs, int M) {
    const int qb = 64, pages = 2;
    const long long row = L + 4 * (L / qb) + 2 * R;
    std::mt19937 g(1700 + L + R + M);
    std::vector<uint16_t> src((size_t)M * (L + R));
    std::vector<int32_t> sm((size_t)M);
    for (auto& v : src) v = bf16_of((float)((int)(g() % 2001) - 1000) / 1000.f);
    for (int m = 0; m < M; ++m) sm[m] = m;
    const size_t cb = (size_t)pages * bs * row;
    std::vector<uint8_t> r0(cb), r1(cb);

    auto run = [&](bool chain, std::vector<uint8_t>& o, int* rc, std::vector<const void*>* kfns) {
        std::vector<uint8_t> cache(cb, 0x5a);
        RadTensor t[3]{};
        t[0] = t2(src.data(), RAD_BF16, M, L + R, L + R, 1);
        t[1] = t1(sm.data(), RAD_I32, M, 1);
        t[2] = t4(cache.data(), RAD_U8, pages, 1, bs, (long long)row, bs * row, row, row, 1);
        RadParam p[6] = {pk_i("latent_dim", L), pk_i("rope_dim", R), pk_i("block_size", bs),
                         pk_i("quant_block", qb), pk_s("kv_layout", "fp8_ds_mla"), pk_i("chain", 1)};
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = chain ? 6 : 5;
        run_once([&] { return r4d_rad_ernie_mla_latent_store(&a, nullptr); }, rc, kfns);
        std::memcpy(o.data(), cache.data(), cb);
    };
    int rc0 = 0, rc1 = 0;
    std::vector<const void*> k0, k1;
    run(false, r0, &rc0, &k0);
    run(true, r1, &rc1, &k1);
    char name[128];
    std::snprintf(name, sizeof name, "ernie_mla_latent_store L=%d R=%d bs=%d M=%d", L, R, bs, M);
    if (rc0 != RAD_OK || rc1 != RAD_OK) {
        ++g_cases; ++g_fail;
        std::printf("FAIL %s: rc %d and %d (want %d)\n", name, rc0, rc1, RAD_OK);
        return;
    }
    same_run(name, r0, r1, k0, k1, M <= 32);
}

int main() {
    emu_launch_tap = chain_tap;
    /* The mHC pre-collapse's decode form is bound by R4D_MHC_DECODE_ROWS (libr4d default 0: the
     * many-row form for every step); the plugin exports 4 at model build, and the launcher reads the
     * pin once, so it is set before the first case. */
    setenv("R4D_MHC_DECODE_ROWS", "4", 1);
    /* The rotary: the R <= 64 kernel (its table is an argument) and the table kernel above it, the
     * bf16 and f32 tables, the inverse (YaRN) sign, and the row gate at 32 and above it. */
    rope_case(8, 512, 64, false, 0, 1);
    rope_case(8, 512, 64, true, 0, 3);
    rope_case(8, 512, 64, false, 1, 32);
    rope_case(4, 256, 128, false, 0, 5);
    rope_case(4, 256, 128, true, 1, 33);
    /* The router between the two projections and the dispatch: both slot counts (8 and 16 experts a
     * lane), both grid forms (one wave at M == 1, four waves a block above), and the row gate. */
    router_case(64, 4, 1, 1);
    router_case(64, 4, 0, 3);
    router_case(64, 16, 1, 32);
    router_case(512, 10, 1, 5);
    router_case(288, 8, 1, 33);
    /* The fused one-row router, which is the row a decode step resolves to. */
    scatter_case(64, 4, 1);
    scatter_case(64, 16, 0);
    scatter_case(512, 10, 1);
    /* The mHC pre-collapse: the partials + finish at a decode row count (both launches chained) and
     * at 33 rows (the many-row partials, above the bound so plain), and the single-launch fallback a
     * strided h resolves to. */
    mhc_pre_rms_case(4, 512, 1, false);
    mhc_pre_rms_case(4, 512, 3, false);
    mhc_pre_rms_case(4, 512, 33, false);
    mhc_pre_rms_case(4, 512, 2, true);
    /* The mHC post add: the four-column vector form and the general one, either side of the bound. */
    add_mhc_post_case(512, 4, 1);
    add_mhc_post_case(512, 4, 3);
    add_mhc_post_case(512, 2, 3);
    add_mhc_post_case(300, 4, 33);
    /* The value-head mix: the u4 decode form, the fast form at eight rows (four tokens a block) and
     * below it (one token a block), and the general fallback. */
    vha_mix_case(8, 512, 8, 1, 1);
    vha_mix_case(8, 512, 8, 1, 3);
    vha_mix_case(8, 512, 8, 1, 8);
    vha_mix_case(2, 512, 8, 1, 3);
    /* The value-head projection and apply: D == 128 and the other widths, either side of eight rows,
     * and the strided fallback. */
    vha_proj_case(2, 128, 4, 1, 1, false);
    vha_proj_case(2, 128, 4, 1, 8, false);
    vha_proj_case(2, 512, 8, 1, 8, false);
    vha_proj_case(2, 512, 4, 1, 8, false);
    vha_proj_case(2, 512, 8, 1, 3, false);
    vha_proj_case(2, 512, 4, 1, 3, true);
    vha_apply_case(2, 128, 4, 1, 1, false);
    vha_apply_case(2, 128, 4, 1, 8, false);
    vha_apply_case(2, 512, 8, 1, 8, false);
    vha_apply_case(2, 512, 4, 1, 8, false);
    vha_apply_case(2, 512, 8, 1, 3, false);
    vha_apply_case(2, 512, 4, 1, 3, true);
    /* The HCA query preparation: the D == 512 register form (one wave a head, and four), the D == 128
     * form, and the general one. */
    hca_q_prep_case(2, 512, 64, 1);
    hca_q_prep_case(2, 512, 64, 5);
    hca_q_prep_case(2, 128, 64, 3);
    hca_q_prep_case(2, 256, 64, 3);
    /* The per-head column slice, with a partial last block of columns and several row blocks. */
    head_slice_case(4, 512, 0, 512, 1);
    head_slice_case(4, 512, 128, 64, 3);
    head_slice_case(2, 256, 0, 100, 33);
    /* The inverse-RoPE grouped wo_a projection: the row-strided decode form and the fallback. */
    wo_a_case(8, 128, 64, 1, 8, 1, false);
    wo_a_case(8, 128, 64, 1, 8, 3, false);
    wo_a_case(8, 128, 64, 1, 8, 2, true);
    /* The compressor state write: the column scan at one row and the parallel grid above it. */
    hca_state_write_case(8, 1);
    hca_state_write_case(8, 3);
    hca_state_write_case(8, 33);
    /* The compressor window's slot gather with a per-request origin. */
    hca_gather_origin_case(1);
    hca_gather_origin_case(3);
    hca_gather_origin_case(33);
    /* The compressor's pool: the one-block scan and the per-row grid, bf16 and fp8_ds_mla. */
    hca_compress_case(8, 4, 1, false);
    hca_compress_case(8, 4, 3, false);
    hca_compress_case(128, 64, 3, true);
    hca_compress_case(8, 4, 33, false);
    /* The MLA absorb / expand projection: every row block the rule can pick, and the fallback. */
    mla_project_case(2, 4, 4, 8, true, 1, false);
    mla_project_case(2, 4, 4, 8, true, 16, false);
    mla_project_case(2, 4, 4, 8, true, 33, false);
    mla_project_case(2, 4, 4, 8, false, 4, false);
    mla_project_case(2, 4, 4, 8, true, 3, true);
    /* The indexer's query: the D == 128 register form below and above 16 rows, and the general one. */
    idx_query_case(2, 128, 64, 1);
    idx_query_case(2, 128, 64, 20);
    idx_query_case(2, 64, 32, 3);
    idx_query_case(2, 64, 32, 33);
    /* The indexer's key: the register form's one-wave scan and parallel grid, and the general pair. */
    idx_key_case(128, 64, 1);
    idx_key_case(128, 64, 20);
    idx_key_case(128, 64, 80);
    idx_key_case(64, 32, 3);
    idx_key_case(64, 32, 80);
    /* The fp8 latent row writer. */
    latent_store_case(64, 8, 4, 1);
    latent_store_case(64, 8, 4, 3);
    emu_launch_tap = nullptr;
    std::printf("ernie_chain: %d cases, %d failure(s)\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
