/* tests/r4d_emu/test_ernie_latent_split.cpp -- the token-split latent pack (kv-latent-split): libr4d's ernie_latent_pack, run by the
 * SIMT emulator, against libref.so.
 *   pack     the device send buffer equals libref's, byte for byte, for every rank of world 2/4/8 at R 656/128 and cap 64/192 (owned
 *            slots spread over pages, the last slot of the pool, -1 in the middle and at the end; other ranks' segments filled with
 *            their own slots and ignored); its refusals (a need entry below -1, at or past the pool, or a slot this rank does not own,
 *            a send geometry or need dtype violation) match libref's code and leave send untouched, while a foreign entry in ANOTHER
 *            rank's segment does not refuse (libref scans only this rank's segment)
 *   card     with the host scan off (R4D_MLA_VALIDATE=0, a card's situation) a foreign entry at k = 3 launches OK, leaves send row 3
 *            as it was, packs every other row as libref does, and latches event bit 4 of the MLA log (r4d_ernie_mla_take_error)
 *   cap      a capacity larger than needed (the bucketed cap a recorded pass issues is up to twice the exact one): pack at twice the
 *            cap equals libref, the rows the tight cap produces are the SAME rows and the rows past it are the -1 padding's zeroes;
 *            need at twice the tight cap equals libref byte for byte (the list padded -1, the remap spread over the larger cap)
 *   need     the device de-duplicated owner-major list (need) and remap (sl2) equal libref's byte for byte, from identical slots, with
 *            outputs pre-filled with the same garbage so a missed element shows: W 2/4/8, M 1/7/64, width 12/72, cap round_up(max
 *            count, 64) and the tight max count; edges (all -1, a single slot 0, the last slot of the last representable page); the
 *            Dmax distinct-page bound (Dmax-1 / Dmax pass, Dmax+1 refuses and keeps the sentinel), high page ids with few pages,
 *            heavy duplication (every row the same 2,048 slots -> >256 dense pages, the multi-chunk scan), and a per-owner count at
 *            cap / cap+1. Refusals (count > cap, a slot -2, block_size 3 with world 2) match libref's code and keep the pre-fill;
 *            distinct-pages > Dmax is the DEVICE's extra refusal (libref ignores max_ctx / max_seqs): device RAD_E_SHAPE, nothing
 *            stored. A scratch one byte short refuses (RAD_E_SCRATCH).
 *   card     need with the host scan off (R4D_MLA_VALIDATE=0): a count > cap launches OK, need and sl2 keep the pre-fill entirely,
 *            and event bit 8 of the MLA log is latched (r4d_ernie_mla_take_error)
 *   card     need at the distinct-page bound with the host scan off, the arena inside a guarded allocation (a sentinel in both ends
 *            and in every alignment gap between the parts the launcher carves): D == Dmax still equals libref and leaves every guard
 *            intact, Dmax+1 and Dmax+1000 launch, store nothing, latch bit 8 and leave every guard intact -- the passes that would
 *            index mask/obase past Dmax do not run at all
 *   card     need with the host scan off and a slot -2: the device's own negative-slot refusal (the host scan is off, so only the
 *            mark-pages pass can catch it) stores nothing, latches bit 8 and keeps the pre-fill, and a following valid launch on the
 *            same arena equals libref; likewise the review's reproducer shape (W 2, bs 64, cap 1, slots {0,2}, where one owner's
 *            block raises the over-cap latch (flags[2], its own word) while another is running): clean refusal, bit 8, then a valid
 *            launch that succeeds
 *   geom     the device geometry contract: world 2/4/8 and block_size REQUIRED 1..64 and a multiple of world. block_size omitted /
 *            0 / 65 / 128 / a non-multiple refuses (RAD_E_SHAPE, pre-fill kept) on BOTH device and libref; world 1 / 3 refuses on the
 *            device only (its own extra refusal, libref accepts); block_size 64 world 2 is the accepted boundary (device == libref)
 *   strided  need with padded rows and non-unit column strides on every operand (slots ss/sc, need np, sl2 s0/s1, lp_cnt npc): device == libref on
 *            every active element and both leave the sentinel padding untouched
 *   lp_cnt   need's fourth output, owner o's distinct-slot count: an empty owner, every slot on one owner, -1 pads, and the
 *            over-cap refusal (0 on both sides), each held to the host's own count as well as to libref
 *   counted   pack with the optional lp_cnt: only this rank's first lp_cnt[rank] rows are written (the same rows the uncounted
 *            pack writes), the rest keep the pre-fill, and 0 / past-cap counts write nothing / clamp
 *   cache-refuse  the need refusals with the cache operand PRESENT (the pool named): a slot -2, a per-owner count above cap and
 *            (the device's own extra bound) more distinct pages than Dmax all match libref's code and keep the pre-fill, and
 *            lp_cnt is 0 on both; a mix of in-pool and out-of-pool slots makes the out-of-pool ones pads (device == libref ==
 *            the same list with those slots -1, lp_cnt the host's count)
 *   cache-work  the NWe bound: with a 3-page pool the level-1 passes may touch only ceil(pages/32) = 1 word of pbits and wpre,
 *            so the words past it (pre-filled with a sentinel) must survive the launch -- the check that fails if the bound is
 *            removed and the passes fall back to the worst-case NW
 * SPDX-License-Identifier: Apache-2.0
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>

static RadParam pi(const char* k, int64_t v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadTensor t1(void* d, uint32_t dt, int64_t n) { RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t; }
static RadTensor t2(void* d, uint32_t dt, int64_t r, int64_t c) { RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1; return t; }
static RadTensor t4(void* d, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 4;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
    t.stride[3] = 1; t.stride[2] = d3; t.stride[1] = d2 * d3; t.stride[0] = d1 * d2 * d3;
    return t;
}
static std::map<std::string, RadLaunchFn> g_ref;
static bool load_libref(const char* path) {
    void* h = dlopen(path, RTLD_NOW);
    if (!h) { std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror()); return false; }
    auto cnt_fn = (int(*)(void))dlsym(h, "rad_kernel_count");
    auto at_fn = (const RadKernelInfo*(*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt_fn || !at_fn) return false;
    for (int i = 0, n = cnt_fn(); i < n; ++i) { const RadKernelInfo* k = at_fn(i); if (k && k->op && k->launch && !g_ref.count(k->op)) g_ref[k->op] = k->launch; }
    return g_ref.count("ernie_latent_pack") != 0 && g_ref.count("ernie_latent_need") != 0;
}
static int g_pass = 0, g_fail = 0;
static void check_true(const std::string& name, bool ok) {
    if (ok) { std::printf("PASS %-60s\n", name.c_str()); ++g_pass; }
    else { std::printf("FAIL %-60s\n", name.c_str()); ++g_fail; }
}
static bool bytes_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

extern "C" int r4d_ernie_mla_take_error(void);
extern "C" int rad_kernel_poll_error(void);

struct PackGeo { int world, rank, bs, pages, cap, Rw; int R() const { return Rw * world; } int slots() const { return pages * bs; } };

/* Build the need list for `g`: this rank's segment a mix of owned slots (spread over pages, the last pool slot for its owner) and -1
 * (middle and end); every other rank's segment its own owned slots. Deterministic. */
static std::vector<int32_t> make_need(const PackGeo& g) {
    const int W = g.world, per = g.slots() / W;
    auto owned = [&](int o, int k) -> int { return o + W * ((k * 7 + o * 3) % per); };
    std::vector<int32_t> need((size_t)W * g.cap);
    for (int o = 0; o < W; ++o) {
        for (int k = 0; k < g.cap; ++k) {
            int s;
            if (o == g.rank && (k == g.cap / 2 || k == g.cap - 1)) s = -1;            /* -1 in the middle and at the end */
            else if (o == g.rank && k == 1 && (g.slots() - 1) % W == g.rank) s = g.slots() - 1;   /* the last slot of the pool */
            else s = owned(o, k);
            need[(size_t)o * g.cap + k] = s;
        }
    }
    return need;
}
static std::vector<uint8_t> make_cache(const PackGeo& g) {
    std::vector<uint8_t> c((size_t)g.pages * g.bs * g.Rw);
    /* every byte depends on its page, its row in the page and its column (a byte pattern with a short period would hide a wrong page term) */
    const size_t page = (size_t)g.bs * g.Rw;
    for (size_t i = 0; i < c.size(); ++i) c[i] = (uint8_t)(((i % page) * 131 + (i / page) * 197 + (i / g.Rw) * 29 + 17) & 0xff);
    return c;
}
static std::vector<uint8_t> garbage(size_t n) {
    std::vector<uint8_t> g(n);
    for (size_t i = 0; i < n; ++i) g[i] = (uint8_t)(0xCD ^ (i & 0x3f));
    return g;
}

static int run_pack(RadLaunchFn fn, const PackGeo& g, std::vector<int32_t>& need, std::vector<uint8_t>& cache, std::vector<uint8_t>& send) {
    RadParam p[3] = {pi("world", g.world), pi("rank", g.rank), pi("block_size", g.bs)};
    RadTensor t[3] = {t1(need.data(), RAD_I32, (int64_t)need.size()),
                      t4(cache.data(), RAD_U8, g.pages, 1, g.bs, g.Rw),
                      t2(send.data(), RAD_U8, g.cap, g.R())};
    RadArgs a{t, 3, p, 3};
    return fn(&a, nullptr);
}

/* device send == libref send, byte for byte, from identical inputs (both must succeed) */
static void pack_equal(const PackGeo& g) {
    std::vector<int32_t> need = make_need(g);
    std::vector<uint8_t> cache = make_cache(g);
    std::vector<uint8_t> sd = garbage((size_t)g.cap * g.R()), sr = sd;
    const int rd = run_pack(r4d_rad_ernie_latent_pack, g, need, cache, sd);
    const int rr = run_pack(g_ref["ernie_latent_pack"], g, need, cache, sr);
    char name[96];
    std::snprintf(name, sizeof name, "W=%d r=%d R=%d cap=%d", g.world, g.rank, g.R(), g.cap);
    check_true(std::string("pack equal ") + name, rd == RAD_OK && rr == RAD_OK && bytes_equal(sd, sr));
}

/* A capacity larger than needed (the bucketed cap a recorded pass issues is up to twice the exact one): the
 * device equals libref byte for byte at the doubled cap, the send rows the tight cap produces are the SAME
 * rows, and the rows past it are the -1 padding's zeroes -- a larger cap changes the padding and the
 * indices, never a packed row. */
static void pack_double_cap() {
    const int cap = 64;
    for (int W : {2, 4, 8})
        for (int r = 0; r < W; ++r)
            for (int R : {656, 128}) {
                const PackGeo g{W, r, 64, 5, cap, R / W};
                PackGeo d = g; d.cap = 2 * cap;
                const std::vector<int32_t> need = make_need(g);
                std::vector<int32_t> dneed((size_t)W * d.cap, -1);   /* the same owner lists, padded -1 to the larger cap */
                for (int o = 0; o < W; ++o)
                    for (int k = 0; k < cap; ++k) dneed[(size_t)o * d.cap + k] = need[(size_t)o * cap + k];
                std::vector<uint8_t> cache = make_cache(g);
                std::vector<uint8_t> sd = garbage((size_t)d.cap * d.R()), sr = sd;
                const int rd = run_pack(r4d_rad_ernie_latent_pack, d, dneed, cache, sd);
                const int rr = run_pack(g_ref["ernie_latent_pack"], d, dneed, cache, sr);
                std::vector<int32_t> tneed = need;
                std::vector<uint8_t> st = garbage((size_t)g.cap * g.R());
                const int rt = run_pack(r4d_rad_ernie_latent_pack, g, tneed, cache, st);
                bool ok = rd == RAD_OK && rr == RAD_OK && rt == RAD_OK && bytes_equal(sd, sr);
                for (int k = 0; k < cap && ok; ++k)
                    for (int i = 0; i < d.R(); ++i)
                        if (sd[(size_t)k * d.R() + i] != st[(size_t)k * g.R() + i]) { ok = false; break; }
                for (int k = cap; k < d.cap && ok; ++k)
                    for (int i = 0; i < d.R(); ++i)
                        if (sd[(size_t)k * d.R() + i] != 0) { ok = false; break; }
                char name[96];
                std::snprintf(name, sizeof name, "W=%d r=%d R=%d cap=%d->%d", W, r, d.R(), cap, d.cap);
                check_true(std::string("pack double cap ") + name, ok);
            }
}

/* a refusal: device and libref return the same non-OK code and the device leaves send untouched (the host scan refuses first) */
static void pack_refuse(const std::string& name, const PackGeo& g, std::vector<int32_t> need, std::vector<uint8_t> cache,
                        std::vector<uint8_t> send, int send_shape0, int send_shape1, uint32_t need_dt) {
    const std::vector<uint8_t> snapshot = send;   /* what send holds before either launch */
    RadParam p[3] = {pi("world", g.world), pi("rank", g.rank), pi("block_size", g.bs)};
    RadTensor td[3] = {t1(need.data(), need_dt, (int64_t)need.size()),
                       t4(cache.data(), RAD_U8, g.pages, 1, g.bs, g.Rw),
                       t2(send.data(), RAD_U8, send_shape0, send_shape1)};
    RadArgs ad{td, 3, p, 3};
    const int rd = r4d_rad_ernie_latent_pack(&ad, nullptr);
    const int rr = g_ref["ernie_latent_pack"](&ad, nullptr);
    check_true("refuse " + name, rd != RAD_OK && rd == rr && send == snapshot);
}

static void refusals() {
    const PackGeo g{4, 2, 64, 5, 64, 32};   /* W=4, r=2, R=128, slots=320 */
    std::vector<int32_t> base = make_need(g);
    std::vector<uint8_t> cache = make_cache(g);
    std::vector<uint8_t> send = garbage((size_t)g.cap * g.R());
    {   /* -2 in this rank's segment */
        std::vector<int32_t> n = base; n[(size_t)g.rank * g.cap + 5] = -2;
        pack_refuse("-2 in this rank's segment", g, n, cache, send, g.cap, g.R(), RAD_I32);
    }
    {   /* a slot at the pool size (out of range) */
        std::vector<int32_t> n = base; n[(size_t)g.rank * g.cap + 5] = g.slots();
        pack_refuse("slot == pages*block_size", g, n, cache, send, g.cap, g.R(), RAD_I32);
    }
    {   /* a foreign slot (s % W != rank) in this rank's segment */
        std::vector<int32_t> n = base; n[(size_t)g.rank * g.cap + 5] = (g.rank + 1) % g.world;
        pack_refuse("foreign slot in this rank's segment", g, n, cache, send, g.cap, g.R(), RAD_I32);
    }
    {   /* send.shape[0] != cap */
        std::vector<int32_t> n = base;
        std::vector<uint8_t> big = garbage((size_t)(g.cap + 1) * g.R());
        pack_refuse("send.shape[0] != cap", g, n, cache, big, g.cap + 1, g.R(), RAD_I32);
    }
    {   /* R != Rw * world */
        std::vector<int32_t> n = base;
        std::vector<uint8_t> big = garbage((size_t)g.cap * (g.R() + 1));
        pack_refuse("R != Rw*W", g, n, cache, big, g.cap, g.R() + 1, RAD_I32);
    }
    {   /* need dtype not i32 */
        std::vector<int32_t> n = base;
        pack_refuse("need dtype not i32", g, n, cache, send, g.cap, g.R(), RAD_U32);
    }
    /* a foreign-to-this-rank entry in ANOTHER rank's segment must NOT refuse (libref scans only this rank's segment): device == libref */
    {   /* another rank's segment holds a slot owned by that rank (foreign to r) */
        std::vector<int32_t> n = base; n[(size_t)((g.rank + 1) % g.world) * g.cap + 5] = (g.rank + 1) % g.world;
        std::vector<uint8_t> sd = send, sr = send;
        const int rd = run_pack(r4d_rad_ernie_latent_pack, g, n, cache, sd);
        const int rr = run_pack(g_ref["ernie_latent_pack"], g, n, cache, sr);
        check_true("foreign slot in another rank's segment does not refuse", rd == RAD_OK && rr == RAD_OK && bytes_equal(sd, sr));
    }
    {   /* another rank's segment holds -2 (invalid for that rank, but libref never looks there) */
        std::vector<int32_t> n = base; n[(size_t)((g.rank + 1) % g.world) * g.cap + 5] = -2;
        std::vector<uint8_t> sd = send, sr = send;
        const int rd = run_pack(r4d_rad_ernie_latent_pack, g, n, cache, sd);
        const int rr = run_pack(g_ref["ernie_latent_pack"], g, n, cache, sr);
        check_true("-2 in another rank's segment does not refuse", rd == RAD_OK && rr == RAD_OK && bytes_equal(sd, sr));
    }
}

/* pack with the optional lp_cnt (i32 [world]): only this rank's first lp_cnt[rank] rows are written, the rest of send keeps its
 * pre-fill, and a count of 0 writes nothing. Device == libref, and the counted rows are the same rows the uncounted pack writes. */
static void pack_counted() {
    const PackGeo g{4, 2, 64, 5, 8, 32};   /* W=4, r=2, R=128, slots=320, cap=8 */
    std::vector<int32_t> need = make_need(g);
    std::vector<uint8_t> cache = make_cache(g);
    auto one = [&](int cnt, const char* name) {
        std::vector<int32_t> lp((size_t)g.world, 0);
        lp[(size_t)g.rank] = cnt;
        std::vector<uint8_t> sd = garbage((size_t)g.cap * g.R()), sr = sd;
        const std::vector<uint8_t> pre = sd;
        RadParam p[3] = {pi("world", g.world), pi("rank", g.rank), pi("block_size", g.bs)};
        RadTensor td[4] = {t1(need.data(), RAD_I32, (int64_t)need.size()),
                           t4(cache.data(), RAD_U8, g.pages, 1, g.bs, g.Rw),
                           t2(sd.data(), RAD_U8, g.cap, g.R()), t1(lp.data(), RAD_I32, (int64_t)lp.size())};
        RadArgs ad{td, 4, p, 3};
        const int rd = r4d_rad_ernie_latent_pack(&ad, nullptr);
        RadTensor tr[4] = {td[0], td[1], td[2], td[3]};
        tr[2].data = sr.data();
        RadArgs ar{tr, 4, p, 3};
        const int rr = g_ref["ernie_latent_pack"](&ar, nullptr);
        const int n = cnt < 0 ? 0 : (cnt > g.cap ? g.cap : cnt);
        bool ok = rd == RAD_OK && rr == RAD_OK && sd == sr;
        /* the rows past the count keep the pre-fill (they are never read: sl2 names only k < count) */
        for (int k = n; k < g.cap && ok; ++k)
            for (int i = 0; i < g.R(); ++i)
                if (sd[(size_t)k * g.R() + i] != pre[(size_t)k * g.R() + i]) { ok = false; break; }
        /* the counted rows are exactly the uncounted pack's rows */
        std::vector<uint8_t> su = garbage((size_t)g.cap * g.R());
        const int ru = run_pack(r4d_rad_ernie_latent_pack, g, need, cache, su);
        for (int k = 0; k < n && ok; ++k)
            for (int i = 0; i < g.R(); ++i)
                if (sd[(size_t)k * g.R() + i] != su[(size_t)k * g.R() + i]) { ok = false; break; }
        check_true(std::string("pack counted ") + name, ok && ru == RAD_OK);
    };
    one(3, "rank 2 of 4, 3 rows");
    one(0, "zero rows");
    one(8, "full cap");
    one(100, "past cap (clamped)");
}

static void card_form() {
    const PackGeo g{4, 2, 64, 5, 64, 32};   /* W=4, r=2, R=128, slots=320 */
    std::vector<int32_t> need = make_need(g);
    std::vector<uint8_t> cache = make_cache(g);
    const int k = 3;
    need[(size_t)g.rank * g.cap + k] = (g.rank + 1) % g.world;   /* a foreign slot at k = 3 (3 % 4 != 2) */
    std::vector<uint8_t> sd = garbage((size_t)g.cap * g.R()), sr = sd;
    const std::vector<uint8_t> prefill = sd;

    setenv("R4D_MLA_VALIDATE", "0", 1);
    (void)r4d_ernie_mla_take_error();
    /* libref on the same need with entry 3 replaced by -1 (valid): its row 3 is zeros, every other row is the reference output */
    std::vector<int32_t> nmod = need; nmod[(size_t)g.rank * g.cap + k] = -1;
    const int rr = run_pack(g_ref["ernie_latent_pack"], g, nmod, cache, sr);
    const int rc = run_pack(r4d_rad_ernie_latent_pack, g, need, cache, sd);
    const int got = r4d_ernie_mla_take_error();
    const int again = r4d_ernie_mla_take_error();

    bool row3_kept = true;
    for (int i = 0; i < g.R(); ++i) row3_kept &= sd[(size_t)k * g.R() + i] == prefill[(size_t)k * g.R() + i];
    bool others_equal = true;
    for (int r = 0; r < g.cap; ++r) {
        if (r == k) continue;
        for (int i = 0; i < g.R(); ++i) others_equal &= sd[(size_t)r * g.R() + i] == sr[(size_t)r * g.R() + i];
    }
    const bool ok = rc == RAD_OK && rr == RAD_OK && (got & 4) && again == 0 && row3_kept && others_equal;
    std::printf("%s card form (scan off): foreign entry at k=3 rc %d, latched 0x%x, row 3 kept %d, others equal %d\n",
                ok ? "PASS" : "FAIL", rc, got, row3_kept, others_equal);
    ok ? ++g_pass : ++g_fail;
    unsetenv("R4D_MLA_VALIDATE");
}

/* ================================================================ ernie_latent_need */
struct NeedGeo { int world, bs, M, width, cap, max_ctx, max_seqs; int need_len() const { return world * cap; } };

static std::vector<int32_t> gi32(size_t n) {   /* a non-trivial pre-fill: a written element must differ from this, an unwritten one keeps it */
    std::vector<int32_t> g(n);
    for (size_t i = 0; i < n; ++i) g[i] = (int32_t)(0x5A5A0000u ^ (i * 2654435761u));
    return g;
}

/* libref's own decision, on the host: the distinct page count D, each owner's distinct-slot count, and their max. */
static void need_counts(const NeedGeo& g, const std::vector<int32_t>& s, long long& D, std::vector<long long>& cnt, long long& maxcnt) {
    std::vector<int32_t> v;
    for (int e = 0; e < g.M * g.width; ++e) if (s[(size_t)e] >= 0) v.push_back(s[(size_t)e]);
    std::sort(v.begin(), v.end());
    cnt.assign((size_t)g.world, 0);
    D = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i == 0 || v[i] / g.bs != v[i - 1] / g.bs) ++D;
        if (i == 0 || v[i] != v[i - 1]) ++cnt[(size_t)(v[i] % g.world)];
    }
    maxcnt = 0;
    for (long long c : cnt) maxcnt = maxcnt < c ? c : maxcnt;
}

/* run one launch; the device gets exactly the scratch the hook sizes (unless short_bytes >= 0, then that many).
 * lp_cnt is the fourth operand (i32 [world]); it is always passed, and the caller checks it. */
static int run_need_at(RadLaunchFn fn, const NeedGeo& g, std::vector<int32_t>& slots, std::vector<int32_t>& need,
                       std::vector<int32_t>& sl2, std::vector<int32_t>& cnt, void* scratch, int64_t scratch_bytes) {
    RadParam p[6] = {pi("M", g.M), pi("width", g.width), pi("world", g.world), pi("block_size", g.bs),
                     pi("max_ctx", g.max_ctx), pi("max_seqs", g.max_seqs)};
    RadTensor t[4] = {t2(slots.data(), RAD_I32, g.M, g.width), t1(need.data(), RAD_I32, (int64_t)need.size()),
                      t2(sl2.data(), RAD_I32, g.M, g.width), t1(cnt.data(), RAD_I32, (int64_t)cnt.size())};
    RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 6;
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

static int run_need(RadLaunchFn fn, const NeedGeo& g, std::vector<int32_t>& slots, std::vector<int32_t>& need,
                    std::vector<int32_t>& sl2, std::vector<int32_t>& cnt, int short_bytes = -1,
                    bool with_scratch = true) {
    std::vector<uint8_t> scr;
    void* sp = nullptr;
    int64_t bytes = 0;
    if (with_scratch) {
        RadParam p[6] = {pi("M", g.M), pi("width", g.width), pi("world", g.world), pi("block_size", g.bs),
                         pi("max_ctx", g.max_ctx), pi("max_seqs", g.max_seqs)};
        RadTensor t[4] = {t2(slots.data(), RAD_I32, g.M, g.width), t1(need.data(), RAD_I32, (int64_t)need.size()),
                          t2(sl2.data(), RAD_I32, g.M, g.width), t1(cnt.data(), RAD_I32, (int64_t)cnt.size())};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 6;
        const int64_t n = r4d_rad_ernie_latent_need_scratch(&a);
        bytes = short_bytes >= 0 ? (int64_t)short_bytes : n;
        if (bytes < 0) bytes = 0;
        scr.assign((size_t)(bytes ? bytes : 1), 0);
        sp = scr.data();
    }
    return run_need_at(fn, g, slots, need, sl2, cnt, sp, bytes);
}

/* The arena the hook sizes for `g`, allocated once: two launches on the SAME bytes show that a refused one leaves the arena as the
 * clear pass left it, so the next launch is unaffected (the launcher's own scratch is per-launch, but a card reuses one arena). */
static std::vector<uint8_t> need_arena(const NeedGeo& g) {
    RadParam p[6] = {pi("M", g.M), pi("width", g.width), pi("world", g.world), pi("block_size", g.bs),
                     pi("max_ctx", g.max_ctx), pi("max_seqs", g.max_seqs)};
    RadArgs a{}; a.p = p; a.n_p = 6;   /* the scratch hook reads the params alone (no tensors) */
    const int64_t n = r4d_rad_ernie_latent_need_scratch(&a);
    return std::vector<uint8_t>(n > 0 ? (size_t)n : 1, 0);
}

/* The arena the launcher carves (libr4d/r4d_ernie_mla.hip, need_scratch_layout), mirrored so a test can put a sentinel in every byte
 * the kernels may not touch: the alignment gap after each part, and both ends. pbits, wpre, mask, dpage, obase, flags. flags is 8 u32:
 * [0] = D, [1] = the refusal bits (slot below -1, D > Dmax), [2] = the per-owner over-cap latch -- all within the same 32-byte part, so
 * the mirror is unchanged by the latch moving off flags[1] onto its own word. */
struct NeedLayout { long long off[6], total, NW, Dmax; };
static long long need_align256(long long n) { return (n + 255) & ~255LL; }
static NeedLayout need_layout(const NeedGeo& g) {
    /* the page-id bound, in 64 bits BEFORE the add: INT32_MAX + bs is past int (every guarded case has bs = 64), and a wrapped
     * negative NP would make NW, every offset and the allocation size negative. The launcher's own expression (r4d_ernie_mla.hip,
     * need_scratch_layout) has a long long operand and cannot wrap. */
    const long long NP = ((int64_t)INT32_MAX + g.bs) / g.bs;   /* one page per page id a non-negative i32 slot can name */
    const long long N = (long long)g.M * g.width;
    NeedLayout L{};
    L.NW = (NP + 31) / 32;
    /* Dmax = min(N, NP, max_seqs * (ceil(max_ctx/bs) + 1)) -- the device's need_dmax, the NP cap included (D can never exceed the
     * page-id count). For every guarded case N is small, so the NP cap does not bind and this equals the old min(N, ...). */
    L.Dmax = N < NP ? N : NP;
    if (g.max_ctx > 0 && g.max_seqs > 0 && g.max_ctx <= N * g.bs) {
        const long long pages = ((int64_t)g.max_ctx + g.bs - 1) / g.bs + 1;   /* promoted: the same class of add */
        if (g.max_seqs <= L.Dmax / pages) L.Dmax = (long long)g.max_seqs * pages < L.Dmax ? (long long)g.max_seqs * pages : L.Dmax;
    }
    L.off[0] = 0;
    L.off[1] = L.off[0] + need_align256(4 * L.NW);
    L.off[2] = L.off[1] + need_align256(4 * L.NW);
    L.off[3] = L.off[2] + need_align256(8 * L.Dmax);
    L.off[4] = L.off[3] + need_align256(4 * L.Dmax);
    L.off[5] = L.off[4] + need_align256(4 * (long long)g.world * (L.Dmax + 1));
    L.total = L.off[5] + 256;
    return L;
}

static const uint8_t kScratchGuard = 0xA5;

/* One need launch with the arena inside a larger allocation whose every non-part byte is kScratchGuard: a pass that WRITES past a
 * part (or past the arena) changes a guard byte and fails `guards_kept` instead of corrupting the heap. The sentinels detect
 * out-of-bounds WRITES only -- an out-of-bounds READ leaves them intact and is not caught here (that needs an instrumented allocator
 * or a memory checker). The parts are exactly the ones the launcher carves, so a legitimate launch leaves every guard byte as it was. */
static int run_need_guarded(RadLaunchFn fn, const NeedGeo& g, std::vector<int32_t>& slots, std::vector<int32_t>& need,
                            std::vector<int32_t>& sl2, std::vector<int32_t>& cnt, bool& guards_kept) {
    const long long guard = 8192;   /* > the furthest a D past Dmax could reach: obase's end is 512 bytes before the arena's */
    const NeedLayout L = need_layout(g);
    const size_t n = (size_t)(L.total + 2 * guard);
    std::vector<uint8_t> buf(n, kScratchGuard), part(n, 0);
    auto allow = [&](long long off, long long bytes) {
        for (long long i = off; i < off + bytes; ++i) part[(size_t)(i + guard)] = 1;
    };
    allow(L.off[0], 4 * L.NW);                                 /* pbits */
    allow(L.off[1], 4 * L.NW);                                 /* wpre */
    allow(L.off[2], 8 * L.Dmax);                               /* mask */
    allow(L.off[3], 4 * L.Dmax);                               /* dpage */
    allow(L.off[4], 4 * (long long)g.world * (L.Dmax + 1));    /* obase */
    allow(L.off[5], 32);                                       /* flags: 8 u32 ([0]=D, [1]=refusal bits, [2]=over-cap latch) */
    const int rc = run_need_at(fn, g, slots, need, sl2, cnt, buf.data() + guard, (int64_t)L.total);
    guards_kept = true;
    for (size_t i = 0; i < n; ++i)
        if (!part[i] && buf[i] != kScratchGuard) { guards_kept = false; break; }
    return rc;
}

/* device need, sl2 and lp_cnt == libref's, byte for byte, from identical inputs; both must succeed and write every element.
 * lp_cnt is also held to the host's own per-owner distinct count (need_counts), so a device and a libref that agreed on a
 * wrong count would still fail. */
static void need_equal(const NeedGeo& g, std::vector<int32_t> slots, const std::string& tag) {
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), nr = nd, sd = gi32(slots.size()), sr = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
    long long D = 0, maxcnt = 0; std::vector<long long> cnt;
    need_counts(g, slots, D, cnt, maxcnt);
    const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
    const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nr, sr, cr);
    bool ok = rd == RAD_OK && rr == RAD_OK && nd == nr && sd == sr && cd == cr;
    for (int o = 0; o < g.world && ok; ++o)
        if (cd[(size_t)o] != (int32_t)cnt[(size_t)o]) ok = false;   /* the host's own distinct count */
    check_true("need equal " + tag, ok);
}

/* slots [M, width] drawn (LCG) from a pool of page ids spread up to max_page: duplicates within a row, across rows, and pads. */
static std::vector<int32_t> make_slots(const NeedGeo& g, uint32_t seed, int npool, int max_page, int pad_every) {
    std::vector<int32_t> s((size_t)g.M * g.width);
    uint32_t x = seed;
    auto rnd = [&]() { x = x * 1664525u + 1013904223u; return x; };
    std::vector<int> pool((size_t)npool);
    for (int i = 0; i < npool; ++i) pool[(size_t)i] = (int)(rnd() % (uint32_t)(max_page + 1));
    for (int e = 0; e < g.M * g.width; ++e) {
        if (pad_every && e % pad_every == pad_every - 1) { s[(size_t)e] = -1; continue; }
        const int pg = pool[rnd() % (uint32_t)npool], off = (int)(rnd() % (uint32_t)g.bs);
        s[(size_t)e] = pg * g.bs + off;
    }
    return s;
}

/* a refusal libref shares: device and libref return the same non-OK code and the device keeps the pre-fill (host scan first).
 * lp_cnt is the one output a refusal defines: both sides write 0, so it is compared to 0 rather than to the pre-fill. */
static void need_refuse(const NeedGeo& g, std::vector<int32_t> slots, const std::string& name, int expect,
                        bool counts_zero = true) {
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
    const std::vector<int32_t> nd0 = nd, sd0 = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
    const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
    std::vector<int32_t> nr = nd0, sr = sd0;
    const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nr, sr, cr);
    bool zero = true;
    for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0 && cr[(size_t)o] == 0;
    /* a geometry refusal (a bad block_size) leaves lp_cnt untouched, as it leaves need and sl2; only a
     * data refusal defines it as 0 */
    check_true("refuse " + name, rd == expect && rd == rr && nd == nd0 && sd == sd0 && (!counts_zero || zero));
}

static void need_suite() {
    /* W 2/4/8, M 1/7/64, width 12/72; cap round_up(max count, 64) and the tight max count; Dmax = M*width (max_ctx/max_seqs huge). */
    for (int W : {2, 4, 8})
        for (int M : {1, 7, 64})
            for (int width : {12, 72}) {
                NeedGeo g{W, 64, M, width, 0, 1 << 20, 64};
                std::vector<int32_t> slots = make_slots(g, 0x1234u + (uint32_t)(W * 131 + M * 17 + width), 40, 5000, 5);
                long long D, maxcnt; std::vector<long long> cnt;
                need_counts(g, slots, D, cnt, maxcnt);
                g.cap = (int)(((maxcnt + 63) / 64) * 64); if (g.cap < 1) g.cap = 64;
                char tag[96]; std::snprintf(tag, sizeof tag, "W=%d M=%d width=%d cap=%d(round)", W, M, width, g.cap);
                need_equal(g, slots, tag);
                g.cap = (int)maxcnt; if (g.cap < 1) g.cap = 1;
                std::snprintf(tag, sizeof tag, "W=%d M=%d width=%d cap=%d(tight)", W, M, width, g.cap);
                need_equal(g, slots, tag);
            }
    /* a capacity larger than needed (the bucketed cap a recorded pass issues): the device's need and sl2
     * equal libref's byte for byte at twice the tight cap too -- the list is padded -1 to the larger cap
     * and the remap is spread over it, so a larger cap changes the padding, never a selected slot. */
    for (int W : {2, 4, 8})
        for (int M : {1, 7, 64})
            for (int width : {12, 72}) {
                NeedGeo g{W, 64, M, width, 0, 1 << 20, 64};
                std::vector<int32_t> slots = make_slots(g, 0x1234u + (uint32_t)(W * 131 + M * 17 + width), 40, 5000, 5);
                long long D, maxcnt; std::vector<long long> cnt;
                need_counts(g, slots, D, cnt, maxcnt);
                g.cap = (int)(((maxcnt + 63) / 64) * 64); if (g.cap < 1) g.cap = 64;
                g.cap *= 2;
                char tag[96];
                std::snprintf(tag, sizeof tag, "W=%d M=%d width=%d cap=%d(double)", W, M, width, g.cap);
                need_equal(g, slots, tag);
            }
    /* edges */
    {   /* all -1: need and sl2 all -1 (cap >= 1) */
        NeedGeo g{4, 64, 5, 12, 8, 1 << 20, 64};
        need_equal(g, std::vector<int32_t>((size_t)g.M * g.width, -1), "all -1");
    }
    {   /* a single slot 0 */
        NeedGeo g{2, 64, 1, 1, 1, 1 << 20, 64};
        need_equal(g, std::vector<int32_t>{0}, "single slot 0");
    }
    {   /* the last slot of the last representable page: the page-bitmap edge */
        const int32_t top = INT32_MAX, last = (int32_t)((int64_t)(top / 64) * 64 + 63);
        NeedGeo g{2, 64, 1, 1, 1, 1 << 20, 64};
        need_equal(g, std::vector<int32_t>{last}, "last slot of last page");
    }
    /* the Dmax distinct-page bound: a fixed Dmax = 8 (max_seqs 1, max_ctx 7*64), D = Dmax-1 / Dmax pass, Dmax+1 refuses. */
    {
        const int T = 8;
        NeedGeo g{2, 64, 16, 16, 16, (T - 1) * 64, 1};   /* Dmax = min(256, ceil(448/64)+1) = 8 */
        auto with_pages = [&](int D) {
            std::vector<int32_t> s((size_t)g.M * g.width, -1);
            for (int i = 0; i < D; ++i) s[(size_t)i] = (1000 + i * 7) * 64;   /* D distinct pages, off 0 -> owner 0 */
            return s;
        };
        need_equal(g, with_pages(T - 1), "Dmax-1 distinct pages");
        need_equal(g, with_pages(T), "Dmax distinct pages");
        {   /* Dmax+1: the DEVICE refuses (libref ignores max_ctx/max_seqs and does not); nothing stored, sentinel kept,
             * and lp_cnt is 0 on the device (its refusal defines it) while libref's own counts are written */
            std::vector<int32_t> slots = with_pages(T + 1);
            std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
            const std::vector<int32_t> nd0 = nd, sd0 = sd;
            std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
            const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
            std::vector<int32_t> nr = nd0, sr = sd0;
            const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nr, sr, cr);
            bool zero = true;
            for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
            check_true("refuse Dmax+1 distinct pages (device extra; libref ok)",
                       rd == RAD_E_SHAPE && rr == RAD_OK && nd == nd0 && sd == sd0 && zero);
        }
    }
    /* high page ids with few pages (a retained prefix page): the level-1 bitmap covers every page id, max_ctx 0 -> Dmax = M*width. */
    {
        const int32_t P = (int32_t)((INT32_MAX) / 64);   /* the last page id a non-negative i32 slot can name */
        NeedGeo g{2, 64, 1, 4, 4, 0, 0};
        std::vector<int32_t> slots = {(int32_t)(P * 64), (int32_t)(P * 64 - 1), (int32_t)((P - 100) * 64 + 2), -1};
        need_equal(g, slots, "high page ids, few pages");
    }
    /* heavy duplication: every row the same 2,048 slots over 2,048 distinct pages -> >256 dense pages, the multi-chunk scan. */
    {
        std::vector<int32_t> row((size_t)2048);
        for (int i = 0; i < 2048; ++i) row[(size_t)i] = i * 64 + (i % 64);   /* page i, off i%64: distinct pages, owners alternate */
        NeedGeo g{2, 64, 4, 2048, 1024, 0, 0};
        std::vector<int32_t> slots((size_t)g.M * g.width);
        for (int m = 0; m < g.M; ++m) for (int j = 0; j < g.width; ++j) slots[(size_t)m * g.width + j] = row[(size_t)j];
        need_equal(g, slots, "heavy duplication 2048 slots (D=2048)");
    }
    /* a per-owner count at cap (pass) and cap+1 (refuse): 8 distinct even slots are all owner 0. */
    {
        NeedGeo g{2, 64, 1, 8, 8, 1 << 20, 64};
        std::vector<int32_t> slots = {0, 2, 4, 6, 8, 10, 12, 14};
        need_equal(g, slots, "per-owner count == cap");
        NeedGeo g2 = g; g2.cap = 7;
        need_refuse(g2, slots, "per-owner count cap+1", RAD_E_SHAPE);
    }
    /* refusals libref shares (host scan on): count > cap, a slot -2, block_size 3 with world 2. */
    {
        NeedGeo g{4, 64, 7, 12, 0, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0xABCDu, 40, 5000, 5);
        long long D, maxcnt; std::vector<long long> cnt; need_counts(g, slots, D, cnt, maxcnt);
        g.cap = (int)maxcnt - 1;   /* one below the max per-owner count */
        need_refuse(g, slots, "count > cap", RAD_E_SHAPE);
    }
    {   /* a slot -2 */
        NeedGeo g{4, 64, 7, 12, 64, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0x55u, 40, 5000, 0);
        slots[6] = -2;
        need_refuse(g, slots, "slot -2", RAD_E_SHAPE);
    }
    {   /* block_size 3 with world 2: 3 % 2 != 0, both refuse on geometry */
        NeedGeo g{2, 3, 4, 8, 4, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0x77u, 40, 5000, 3);
        need_refuse(g, slots, "block_size 3 with world 2", RAD_E_SHAPE, false);
    }
    /* a scratch one byte short refuses (RAD_E_SCRATCH): the launcher sizes the arena from the hook and will not run without it. */
    {
        NeedGeo g{4, 64, 7, 12, 64, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0x99u, 40, 5000, 5);
        RadParam p[6] = {pi("M", g.M), pi("width", g.width), pi("world", g.world), pi("block_size", g.bs),
                         pi("max_ctx", g.max_ctx), pi("max_seqs", g.max_seqs)};
        RadTensor t[4] = {t2(slots.data(), RAD_I32, g.M, g.width), t1(nullptr, RAD_I32, g.need_len()),
                          t2(nullptr, RAD_I32, g.M, g.width), t1(nullptr, RAD_I32, g.world)};
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 6;
        const int64_t n = r4d_rad_ernie_latent_need_scratch(&a);
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
        const std::vector<int32_t> nd0 = nd, sd0 = sd;
        std::vector<int32_t> cd = gi32((size_t)g.world);
        const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, (int)n - 1);
        check_true("refuse scratch one byte short", n > 0 && rd == RAD_E_SCRATCH && nd == nd0 && sd == sd0);
    }
}

/* the card form (host scan off): a count > cap launches OK, need and sl2 keep the pre-fill, event bit 8 latches, and lp_cnt is 0. */
static void need_card_form() {
    NeedGeo g{4, 64, 7, 12, 0, 1 << 20, 64};
    std::vector<int32_t> slots = make_slots(g, 0xABCDu, 40, 5000, 5);
    long long D, maxcnt; std::vector<long long> cnt; need_counts(g, slots, D, cnt, maxcnt);
    g.cap = (int)maxcnt - 1;   /* one owner is over cap: the scatter must store nothing */
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
    const std::vector<int32_t> prefill_n = nd, prefill_s = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world);

    setenv("R4D_MLA_VALIDATE", "0", 1);
    (void)r4d_ernie_mla_take_error();
    const int rc = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
    const int got = r4d_ernie_mla_take_error();
    const int again = r4d_ernie_mla_take_error();
    bool zero = true;
    for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
    const bool ok = rc == RAD_OK && (got & 8) && again == 0 && nd == prefill_n && sd == prefill_s && zero;
    std::printf("%s card form (scan off): need count>cap rc %d, latched 0x%x, need kept %d, sl2 kept %d, lp_cnt 0 %d\n",
                ok ? "PASS" : "FAIL", rc, got, nd == prefill_n, sd == prefill_s, zero);
    ok ? ++g_pass : ++g_fail;
    unsetenv("R4D_MLA_VALIDATE");
}

/* The card form at the distinct-page bound (host scan off), the arena inside a guarded allocation: D == Dmax must still equal libref
 * and leave every guard intact; Dmax+1 and Dmax+1000 must launch, store nothing, latch bit 8 and leave every guard intact. The
 * passes that would index mask/obase with a dense rank past Dmax (owner prefix, and the scatter's remap) must not run at all. */
static void need_card_bound() {
    struct Case { const char* name; int D; bool refused; };
    const Case cases[] = {{"Dmax", 8, false}, {"Dmax+1", 9, true}, {"Dmax+1000", 1008, true}};
    setenv("R4D_MLA_VALIDATE", "0", 1);
    (void)r4d_ernie_mla_take_error();
    for (const Case& c : cases) {
        NeedGeo g{2, 64, 16, 64, 1024, 448, 1};   /* Dmax = min(M*width = 1024, max_seqs * (ceil(448/64) + 1) = 8) = 8 */
        std::vector<int32_t> slots((size_t)g.M * g.width, -1);
        for (int i = 0; i < c.D; ++i) slots[(size_t)i] = i * g.bs;   /* page i, offset 0: one distinct page each, all owner 0 */
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
        const std::vector<int32_t> nd0 = nd, sd0 = sd;
        std::vector<int32_t> cd = gi32((size_t)g.world);
        bool kept = false;
        const int rc = run_need_guarded(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, kept);
        const int got = r4d_ernie_mla_take_error();
        const int again = r4d_ernie_mla_take_error();
        bool ok = rc == RAD_OK && kept && again == 0;
        if (c.refused) {
            bool zero = true;
            for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
            ok = ok && (got & 8) != 0 && nd == nd0 && sd == sd0 && zero;   /* refused: nothing stored, bit 8 latched, lp_cnt 0 */
        } else {
            std::vector<int32_t> nr = nd0, sr = sd0, cr = cd;
            const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nr, sr, cr);
            ok = ok && rr == RAD_OK && (got & 8) == 0 && nd == nr && sd == sr && cd == cr;   /* not refused: libref's bytes */
        }
        if (!ok)
            std::printf("      %s: rc %d, latched 0x%x, guards kept %d, need kept %d, sl2 kept %d\n",
                        c.name, rc, got, kept, nd == nd0, sd == sd0);
        check_true(std::string("need card (scan off) ") + c.name, ok);
    }
    unsetenv("R4D_MLA_VALIDATE");
}

/* The card form (host scan off) with a slot below -1, the refusal the device's own negative-slot test owns (the host scan is what
 * catches it in the suite above, so without this case removing the device test would go unnoticed): the mark-pages pass raises
 * bit 0, every later pass stores nothing, the scatter latches bit 8, and need and sl2 keep the pre-fill. A following VALID launch
 * on the same arena must then succeed and equal libref -- recovery. */
static void need_card_slot_neg2() {
    NeedGeo g{4, 64, 7, 12, 64, 1 << 20, 64};
    std::vector<int32_t> slots = make_slots(g, 0x55u, 40, 5000, 0);
    slots[6] = -2;   /* one entry below -1, the rest a valid list */
    std::vector<uint8_t> arena = need_arena(g);

    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
    const std::vector<int32_t> nd0 = nd, sd0 = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world);
    setenv("R4D_MLA_VALIDATE", "0", 1);
    (void)r4d_ernie_mla_take_error();
    const int rc = run_need_at(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, arena.data(), (int64_t)arena.size());
    const int got = r4d_ernie_mla_take_error();
    const int again = r4d_ernie_mla_take_error();
    bool zero = true;
    for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
    const bool ok = rc == RAD_OK && (got & 8) != 0 && again == 0 && nd == nd0 && sd == sd0 && zero;
    if (!ok)
        std::printf("      slot -2: rc %d, latched 0x%x, need kept %d, sl2 kept %d, lp_cnt 0 %d\n",
                    rc, got, nd == nd0, sd == sd0, zero);
    check_true("need card (scan off) slot -2 refuses, keeps outputs, lp_cnt 0", ok);

    /* recovery: the same list with the offending entry a pad libref accepts, on the same arena, must equal libref */
    std::vector<int32_t> ok_slots = slots; ok_slots[6] = -1;
    std::vector<int32_t> nd2 = gi32((size_t)g.need_len()), sd2 = gi32(ok_slots.size());
    std::vector<int32_t> nr = nd2, sr = sd2, cr = cd;
    const int rc2 = run_need_at(r4d_rad_ernie_latent_need, g, ok_slots, nd2, sd2, cd, arena.data(), (int64_t)arena.size());
    const int rr2 = run_need_at(g_ref["ernie_latent_need"], g, ok_slots, nr, sr, cr, arena.data(), (int64_t)arena.size());
    const bool ok2 = rc2 == RAD_OK && rr2 == RAD_OK && nd2 == nr && sd2 == sr && cd == cr &&
                     (r4d_ernie_mla_take_error() & 8) == 0;
    if (!ok2) std::printf("      recovery: rc %d ref %d, need equal %d, sl2 equal %d, lp_cnt equal %d\n",
                          rc2, rr2, nd2 == nr, sd2 == sr, cd == cr);
    check_true("need card (scan off) slot -2 then valid launch recovers", ok2);
    unsetenv("R4D_MLA_VALIDATE");
}

/* The reproducer shape from the review: world 2, bs 64, cap 1, slots {0, 2}. Both slots are owner 0's, so owner 0's block raises
 * bit 2 (count 2 > cap 1) while owner 1's block is running -- the case the owner-prefix launch must survive (it tests only the bits
 * an earlier launch wrote). The launch must refuse cleanly: nothing stored, bit 8 latched, no hang. A following valid launch (cap 2,
 * so the same list fits) must succeed and equal libref. */
static void need_card_repro() {
    NeedGeo g{2, 64, 1, 2, 1, 0, 0};   /* M 1, width 2, cap 1, Dmax = M*width = 2 (max_ctx/max_seqs unknown) */
    std::vector<int32_t> slots = {0, 2};
    std::vector<uint8_t> arena = need_arena(g);

    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
    const std::vector<int32_t> nd0 = nd, sd0 = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world);
    setenv("R4D_MLA_VALIDATE", "0", 1);
    (void)r4d_ernie_mla_take_error();
    const int rc = run_need_at(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, arena.data(), (int64_t)arena.size());
    const int got = r4d_ernie_mla_take_error();
    const int again = r4d_ernie_mla_take_error();
    bool zero = true;
    for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
    const bool ok = rc == RAD_OK && (got & 8) != 0 && again == 0 && nd == nd0 && sd == sd0 && zero;
    if (!ok)
        std::printf("      repro: rc %d, latched 0x%x, need kept %d, sl2 kept %d, lp_cnt 0 %d\n",
                    rc, got, nd == nd0, sd == sd0, zero);
    check_true("need card (scan off) repro W2 bs64 cap1 {0,2} refuses", ok);

    NeedGeo g2 = g; g2.cap = 2;   /* the same slots, a segment that holds both: valid */
    std::vector<int32_t> nd2 = gi32((size_t)g2.need_len()), sd2 = gi32(slots.size());
    std::vector<int32_t> nr = nd2, sr = sd2, cr = cd;
    const int rc2 = run_need_at(r4d_rad_ernie_latent_need, g2, slots, nd2, sd2, cd, arena.data(), (int64_t)arena.size());
    const int rr2 = run_need_at(g_ref["ernie_latent_need"], g2, slots, nr, sr, cr, arena.data(), (int64_t)arena.size());
    const bool ok2 = rc2 == RAD_OK && rr2 == RAD_OK && nd2 == nr && sd2 == sr && cd == cr;
    if (!ok2) std::printf("      repro recovery: rc %d ref %d, need equal %d, sl2 equal %d\n", rc2, rr2, nd2 == nr, sd2 == sr);
    check_true("need card (scan off) repro then valid launch recovers", ok2);
    unsetenv("R4D_MLA_VALIDATE");
}

/* The device geometry contract (the ACCEPTED GEOMETRY note in r4d_rad_ernie_latent_need): world in {2,4,8}, block_size REQUIRED
 * 1..64 and a multiple of world. A launch outside it refuses (RAD_E_SHAPE) before any store, the pre-fill kept. block_size omitted /
 * 0 / 65 / 128 / a non-multiple is refused by BOTH device and libref (libref's schema and impl now require 1..64 too); world 1 / 3 is
 * refused by the device only (libref still accepts world >= 1 -- only the device needs world >= 2 to bound its int indices), the
 * device's own extra refusal. The omitted-block_size row is the dispatch-level regression for the optional-parameter blocker. */
static void need_geom_refuse() {
    const int M = 3, width = 8, cap = M * width;   /* cap = M*width always holds the band */
    std::vector<int32_t> slots((size_t)M * width);
    for (int e = 0; e < M * width; ++e) slots[e] = (e % 5 == 4) ? -1 : (int32_t)((e * 3) % 20) * 64 + (e % 64);
    auto pworld = [&](const std::vector<RadParam>& pp) {
        for (const RadParam& q : pp) if (q.key && std::strcmp(q.key, "world") == 0) return (int)q.ival;
        return 2;
    };
    auto one = [&](const char* name, std::vector<RadParam> p, int n_p, int expect_dev, int expect_ref) {
        const int W = pworld(p);   /* lp_cnt is [world], so its length follows the case's world */
        std::vector<int32_t> nd = gi32((size_t)2 * cap), nr = nd, sd = gi32(slots.size()), sr = sd;
        const std::vector<int32_t> nd0 = nd, sd0 = sd;
        std::vector<int32_t> cd = gi32((size_t)W), cr = cd;
        RadTensor td[4] = {t2(slots.data(), RAD_I32, M, width), t1(nd.data(), RAD_I32, 2 * cap),
                           t2(sd.data(), RAD_I32, M, width), t1(cd.data(), RAD_I32, W)};
        RadArgs ad{}; ad.t = td; ad.n_t = 4; ad.p = p.data(); ad.n_p = n_p;
        const int rd = r4d_rad_ernie_latent_need(&ad, nullptr);
        RadTensor tr[4] = {t2(slots.data(), RAD_I32, M, width), t1(nr.data(), RAD_I32, 2 * cap),
                           t2(sr.data(), RAD_I32, M, width), t1(cr.data(), RAD_I32, W)};
        RadArgs ar{}; ar.t = tr; ar.n_t = 4; ar.p = p.data(); ar.n_p = n_p;
        const int rr = g_ref["ernie_latent_need"](&ar, nullptr);
        const bool kept = nd == nd0 && sd == sd0;   /* the DEVICE buffers: a geometry refusal stores nothing (lp_cnt included) */
        check_true(std::string("need geom refuse ") + name, rd == expect_dev && rr == expect_ref && kept);
    };
    auto base = [&]() {
        return std::vector<RadParam>{pi("M", M), pi("width", width), pi("world", 2),
                                     pi("max_ctx", 1 << 20), pi("max_seqs", 64)};
    };
    {   /* the boundary the contract accepts: block_size 64, world 2 -- device == libref */
        NeedGeo g{2, 64, M, width, cap, 1 << 20, 64};
        need_equal(g, slots, "geom block_size 64 (ok)");
    }
    { auto p = base(); one("block_size omitted", p, 5, RAD_E_SHAPE, RAD_E_SHAPE); }              /* 5 params: no block_size */
    { auto p = base(); p.push_back(pi("block_size", 0));   one("block_size 0", p, 6, RAD_E_SHAPE, RAD_E_SHAPE); }
    { auto p = base(); p.push_back(pi("block_size", 65));  one("block_size 65 (>64)", p, 6, RAD_E_SHAPE, RAD_E_SHAPE); }
    { auto p = base(); p.push_back(pi("block_size", 128)); one("block_size 128 (>64, %2)", p, 6, RAD_E_SHAPE, RAD_E_SHAPE); }
    { auto p = base(); p.push_back(pi("block_size", 3));   one("block_size 3 (3%2!=0)", p, 6, RAD_E_SHAPE, RAD_E_SHAPE); }
    {   /* world 1: the device refuses (its own extra refusal); libref accepts and writes its own buffers */
        std::vector<RadParam> p = {pi("M", M), pi("width", width), pi("world", 1),
                                   pi("block_size", 1), pi("max_ctx", 1 << 20), pi("max_seqs", 64)};
        one("world 1 (device extra)", p, 6, RAD_E_SHAPE, RAD_OK);
    }
    {   /* world 3: the device refuses; libref accepts (block_size 3 divides 3) */
        std::vector<RadParam> p = {pi("M", M), pi("width", width), pi("world", 3),
                                   pi("block_size", 3), pi("max_ctx", 1 << 20), pi("max_seqs", 64)};
        one("world 3 (device extra)", p, 6, RAD_E_SHAPE, RAD_OK);
    }
}

/* A launch with padded rows and non-unit column strides on every operand (slots ss/sc, need np, sl2 s0/s1): the device and libref
 * must agree on every ACTIVE element, and the padding (the row/column gaps, pre-filled with a sentinel) must be left untouched by
 * both. The launcher hands the kernels these strides straight from the tensors, so a mutation that ignored sc, np or s1 would read
 * or write the wrong element -- disagreeing with libref or disturbing the padding. The pitches must clear the last column's offset
 * ((width-1)*sc, (width-1)*s1), not merely the row width, or two distinct elements alias one word. */
static void need_strided() {
    const int W = 2, bs = 64, M = 5, width = 12;
    std::vector<int32_t> active((size_t)M * width);
    uint32_t x = 0x2468u;
    auto rnd = [&]() { x = x * 1664525u + 1013904223u; return x; };
    for (int e = 0; e < M * width; ++e)
        active[e] = (e % 7 == 6) ? -1 : (int32_t)((rnd() % 24) * bs + (rnd() % bs));
    NeedGeo g{W, bs, M, width, 0, 1 << 20, 64};
    long long D, maxcnt; std::vector<long long> cnt; need_counts(g, active, D, cnt, maxcnt);
    const int cap = (int)maxcnt + 3;   /* slack so the -1 tail is non-empty */
    /* The pitch must clear the LAST column's offset, not just the row width: element (m, width-1) sits at (width-1)*sc, so a
     * pitch of width+5 with sc 3 aliases it into row m+1 for every width > 5 (and s0 = width+4 with s1 2 likewise) -- two
     * DISTINCT elements would share a word and the comparison would be vacuous. Each pitch is (width-1)*stride[1] + 1 plus a
     * tail of padding words, and the buffers are sized from the pitches. */
    const int sc = 3, s1 = 2, np = cap + 6, npc = W + 3;   /* lp_cnt's own element pitch */
    const int ss = (width - 1) * sc + 1 + 5, s0 = (width - 1) * s1 + 1 + 4;
    const size_t nSlots = (size_t)(M - 1) * (size_t)ss + (size_t)(width - 1) * (size_t)sc + 1 + 5;
    const size_t nNeed = (size_t)W * (size_t)cap * (size_t)np;
    const size_t nSl2 = (size_t)(M - 1) * (size_t)s0 + (size_t)(width - 1) * (size_t)s1 + 1 + 4;
    const size_t nCnt = (size_t)W * (size_t)npc;
    const int32_t kPad = (int32_t)0x70ADBEEFu;
    auto buf = [&](size_t n) { return std::vector<int32_t>(n, kPad); };
    std::vector<int32_t> slotsD = buf(nSlots), slotsR = slotsD;
    std::vector<int32_t> needD = buf(nNeed), needR = needD;
    std::vector<int32_t> sl2D = buf(nSl2), sl2R = sl2D;
    std::vector<int32_t> cntD = buf(nCnt), cntR = cntD;
    auto sidx = [&](int m, int j) { return (size_t)m * ss + (size_t)j * sc; };   /* row pitch ss = stride[0], col stride sc = stride[1] */
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < width; ++j) {
            slotsD[sidx(m, j)] = active[m * width + j];
            slotsR[sidx(m, j)] = active[m * width + j];
        }
    std::vector<uint8_t> arena = need_arena(g);   /* the scratch the hook sizes (params only, strides do not change it) */
    RadParam p[6] = {pi("M", M), pi("width", width), pi("world", W), pi("block_size", bs),
                     pi("max_ctx", 1 << 20), pi("max_seqs", 64)};
    auto run = [&](RadLaunchFn fn, std::vector<int32_t>& sl, std::vector<int32_t>& nd, std::vector<int32_t>& s2,
                   std::vector<int32_t>& ct) {
        RadTensor t[4] = {};
        t[0] = t2(sl.data(), RAD_I32, M, width); t[0].stride[0] = ss; t[0].stride[1] = sc;
        t[1] = t1(nd.data(), RAD_I32, W * cap);  t[1].stride[0] = np;
        t[2] = t2(s2.data(), RAD_I32, M, width); t[2].stride[0] = s0; t[2].stride[1] = s1;
        t[3] = t1(ct.data(), RAD_I32, W);        t[3].stride[0] = npc;
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 6;
        a.scratch = arena.data(); a.scratch_bytes = (int64_t)arena.size();
        return fn(&a, nullptr);
    };
    const int rd = run(r4d_rad_ernie_latent_need, slotsD, needD, sl2D, cntD);
    const int rr = run(g_ref["ernie_latent_need"], slotsR, needR, sl2R, cntR);
    bool ok = rd == RAD_OK && rr == RAD_OK && slotsD == slotsR;   /* slots is an input: neither side writes it */
    int badTensor = -1; long long badIdx = -1; uint32_t badDev = 0, badRef = 0; bool padChanged = false;
    /* active need and sl2 agree, device vs libref. need is 1-D with element pitch np, so the active element (o,k) sits at
     * (o*cap + k)*np (the device scatter, r4d_ernie_mla.hip:2910, and libref, ref_ernie_latent_split.cpp:87, both write there);
     * sl2 element (m,j) sits at m*s0 + j*s1. */
    for (int o = 0; o < W && ok; ++o)
        for (int k = 0; k < cap && ok; ++k) {
            const size_t ix = (size_t)(o * cap + k) * np;
            if (needD[ix] != needR[ix]) { ok = false; badTensor = 1; badIdx = (long long)o * cap + k; badDev = (uint32_t)needD[ix]; badRef = (uint32_t)needR[ix]; }
        }
    for (int m = 0; m < M && ok; ++m)
        for (int j = 0; j < width && ok; ++j) {
            const size_t ix = (size_t)m * s0 + j * s1;
            if (sl2D[ix] != sl2R[ix]) { ok = false; badTensor = 2; badIdx = (long long)m * width + j; badDev = (uint32_t)sl2D[ix]; badRef = (uint32_t)sl2R[ix]; }
        }
    for (int o = 0; o < W && ok; ++o) {   /* lp_cnt at its own pitch: device == libref == the host's distinct count */
        const size_t ix = (size_t)o * (size_t)npc;
        if (cntD[ix] != cntR[ix] || cntD[ix] != (int32_t)cnt[(size_t)o]) {
            ok = false; badTensor = 3; badIdx = o; badDev = (uint32_t)cntD[ix];
            badRef = (uint32_t)(cntD[ix] != cntR[ix] ? cntR[ix] : (uint32_t)cnt[(size_t)o]);
        }
    }
    /* EVERY padding word of EVERY buffer still holds the sentinel after the run, in the device AND the reference image:
     * slots (an input, so neither side may write it at all), need (the np-1 gap after each element) and sl2 (the row and
     * column gaps). The active cells are marked at their strided offsets, so a kernel that ignored a stride and wrote the
     * packed element instead of the strided one shows up here as well as in the element comparison above. */
    std::vector<char> slotsActive(nSlots, 0), needActive(nNeed, 0), sl2Active(nSl2, 0), cntActive(nCnt, 0);
    for (int m = 0; m < M; ++m)
        for (int j = 0; j < width; ++j) {
            slotsActive[(size_t)m * (size_t)ss + (size_t)j * (size_t)sc] = 1;
            sl2Active[(size_t)m * (size_t)s0 + (size_t)j * (size_t)s1] = 1;
        }
    for (int o = 0; o < W; ++o) {
        for (int k = 0; k < cap; ++k) needActive[(size_t)(o * cap + k) * (size_t)np] = 1;
        cntActive[(size_t)o * (size_t)npc] = 1;
    }
    auto pad_kept = [&](const char* what, const std::vector<int32_t>& d, const std::vector<int32_t>& r,
                        const std::vector<char>& act) {
        for (size_t i = 0; i < d.size(); ++i)
            if (!act[i] && (d[i] != kPad || r[i] != kPad)) {
                std::printf("      strided: %s padding changed at %zu: dev 0x%08x ref 0x%08x (sentinel 0x%08x)\n", what, i,
                            (uint32_t)d[i], (uint32_t)r[i], (uint32_t)kPad);
                return false;
            }
        return true;
    };
    if (ok && !pad_kept("slots", slotsD, slotsR, slotsActive)) { ok = false; padChanged = true; badTensor = 0; }
    if (ok && !pad_kept("need", needD, needR, needActive)) { ok = false; padChanged = true; badTensor = 1; }
    if (ok && !pad_kept("sl2", sl2D, sl2R, sl2Active)) { ok = false; padChanged = true; badTensor = 2; }
    if (ok && !pad_kept("lp_cnt", cntD, cntR, cntActive)) { ok = false; padChanged = true; badTensor = 3; }
    if (!ok) {
        const char* tn = badTensor == 1 ? "need" : badTensor == 2 ? "sl2" : badTensor == 3 ? "lp_cnt"
                       : badTensor == 0 ? "slots" : "none";
        std::printf("      strided: rc %d ref %d, slots kept %d, first diff tensor %s idx %lld dev 0x%08x ref 0x%08x, padding changed %d\n",
                    rd, rr, slotsD == slotsR, tn, badIdx, badDev, badRef, padChanged ? 1 : 0);
    }
    check_true("need strided (padded rows, non-unit strides) equals libref, padding untouched", ok);
}

/* lp_cnt, the need op's fourth output: owner o's distinct-slot count in this piece. The cases the spec names -- an empty owner,
 * every slot on one owner, -1 pads, and the over-cap refusal (counts 0) -- with the expected counts written out, so a device and a
 * libref that agreed on a wrong count would still fail. */
static void need_lp_cnt() {
    {   /* an empty owner and a full one: world 4, every slot owned by 0 (slot 0), owner 1/2/3 empty; -1 pads do not count */
        NeedGeo g{4, 64, 3, 8, 16, 1 << 20, 64};
        std::vector<int32_t> slots((size_t)g.M * g.width, -1);
        slots[0] = 0; slots[1] = 0; slots[2] = 0; slots[9] = 0;   /* four draws of slot 0, the rest pads */
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
        std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
        long long D = 0, maxcnt = 0; std::vector<long long> cnt;
        need_counts(g, slots, D, cnt, maxcnt);
        const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
        const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nd, sd, cr);
        bool ok = rd == RAD_OK && rr == RAD_OK && cd == cr;
        const int32_t want[4] = {1, 0, 0, 0};
        for (int o = 0; o < 4 && ok; ++o)
            if (cd[(size_t)o] != want[o] || (int32_t)cnt[(size_t)o] != want[o]) ok = false;
        check_true("lp_cnt empty owner / one owner / pads", ok);
    }
    {   /* all slots on one owner, no pads: world 2, every slot even (owner 0) */
        NeedGeo g{2, 64, 2, 6, 16, 1 << 20, 64};   /* cap 16 >= the 12 distinct slots owner 0 holds */
        std::vector<int32_t> slots = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22};
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
        std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
        const int rd = run_need(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd);
        const int rr = run_need(g_ref["ernie_latent_need"], g, slots, nd, sd, cr);
        check_true("lp_cnt all slots on one owner", rd == RAD_OK && rr == RAD_OK && cd == cr &&
                   cd[0] == 12 && cd[1] == 0);
    }
    {   /* the over-cap refusal: one owner above cap, counts 0 on both sides (need_refuse checks it too) */
        NeedGeo g{2, 64, 1, 8, 3, 1 << 20, 64};
        std::vector<int32_t> slots = {0, 2, 4, 6, 8, 10, 12, 14};   /* 8 distinct even slots, cap 3 */
        need_refuse(g, slots, "lp_cnt over-cap refusal", RAD_E_SHAPE);
    }
}

/* run one need launch with the optional cache operand (the fifth tensor, this layer's kv_latent [pages, 1, bs, Rw]): only its
 * shape[0] = pages is read, so the data is a throwaway. The scratch is the params-only arena (the hook reads no tensors). */
static int run_need_cache(RadLaunchFn fn, const NeedGeo& g, std::vector<int32_t>& slots, std::vector<int32_t>& need,
                          std::vector<int32_t>& sl2, std::vector<int32_t>& cnt, int pages, void* scratch, int64_t scratch_bytes) {
    std::vector<uint8_t> cache((size_t)(pages > 0 ? pages : 1) * g.bs * 16 + 1, 0);
    RadParam p[6] = {pi("M", g.M), pi("width", g.width), pi("world", g.world), pi("block_size", g.bs),
                     pi("max_ctx", g.max_ctx), pi("max_seqs", g.max_seqs)};
    RadTensor t[5] = {t2(slots.data(), RAD_I32, g.M, g.width), t1(need.data(), RAD_I32, (int64_t)need.size()),
                      t2(sl2.data(), RAD_I32, g.M, g.width), t1(cnt.data(), RAD_I32, (int64_t)cnt.size()),
                      t4(cache.data(), RAD_U8, pages, 1, g.bs, 16)};
    RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 6;
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

/* The optional cache operand (the fifth input, this layer's kv_latent): present, only shape[0] = pages is read, the level-1
 * bitmap shrinks to ceil(pages/32) words, and a slot at or past pages*bs is a pad. The spec's cases:
 *   neutral  with the cache and every slot below pages*bs, need / sl2 / lp_cnt equal the no-cache result byte for byte (device
 *            and libref), so passing the pool changes nothing when it covers every slot;
 *   pad      a slot at / past pages*bs acts as a pad: device == libref, and the result equals the one with that slot set to -1
 *            (the boundary pages*bs-1 is still in the pool, pages*bs is not);
 *   small    pages 3 (not a multiple of 32) and pages 33 (just over one word): the bitmap bound and the pad rule at tiny pools. */
static void need_cache_operand() {
    /* neutrality: W 2/4/8, slots drawn below a pool that covers them all; cache result == no-cache result. */
    for (int W : {2, 4, 8}) {
        NeedGeo g{W, 64, 7, 12, 0, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0x321u + (uint32_t)W, 40, 5000, 5);   /* page ids in [0, 5000] */
        long long D, maxcnt; std::vector<long long> cnt; need_counts(g, slots, D, cnt, maxcnt);
        g.cap = (int)(((maxcnt + 63) / 64) * 64); if (g.cap < 1) g.cap = 64;
        const int pages = 5001;   /* pages*bs = 320064 > every slot (max 5000*64+63 = 320063) */
        std::vector<uint8_t> arena = need_arena(g);
        std::vector<int32_t> nd0 = gi32((size_t)g.need_len()), sd0 = gi32(slots.size()), cd0 = gi32((size_t)g.world);
        const int rd0 = run_need(r4d_rad_ernie_latent_need, g, slots, nd0, sd0, cd0);
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size()), cd = gi32((size_t)g.world);
        const int rd = run_need_cache(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, pages, arena.data(), (int64_t)arena.size());
        std::vector<int32_t> nr = gi32((size_t)g.need_len()), sr = gi32(slots.size()), cr = gi32((size_t)g.world);
        const int rr = run_need_cache(g_ref["ernie_latent_need"], g, slots, nr, sr, cr, pages, arena.data(), (int64_t)arena.size());
        const bool ok = rd0 == RAD_OK && rd == RAD_OK && rr == RAD_OK && nd == nd0 && sd == sd0 && cd == cd0 &&
                        nd == nr && sd == sr && cd == cr;
        char tag[48]; std::snprintf(tag, sizeof tag, "W=%d all slots in pool", W);
        check_true(std::string("need cache neutral ") + tag, ok);
    }
    /* the pad rule and the pool boundary, at pages 3 (not a multiple of 32) and pages 33 (just over one 32-page word). */
    for (int pages : {3, 33}) {
        NeedGeo g{2, 64, 4, 8, 16, 1 << 20, 64};
        const int64_t pool = (int64_t)pages * g.bs;   /* slots [0, pool) are in the pool; >= pool is a pad */
        std::vector<int32_t> slots((size_t)g.M * g.width);
        for (int e = 0; e < g.M * g.width; ++e) {
            /* a spread that straddles the boundary: some well below, the last in-pool slot, the first out-of-pool slot, and high */
            int64_t s;
            switch (e % 6) {
                case 0: s = 0; break;
                case 1: s = pool - 1; break;          /* the last in-pool slot */
                case 2: s = pool; break;              /* the first out-of-pool slot: a pad */
                case 3: s = pool + 7; break;          /* out of pool: a pad */
                case 4: s = (int64_t)5000 * g.bs + 3; break;   /* far out of pool: a pad */
                default: s = (e * 3) % (pool > 0 ? pool : 1); break;   /* a valid in-pool slot */
            }
            slots[(size_t)e] = (int32_t)s;
        }
        /* the masked list: every out-of-pool slot replaced by -1 (what the pad rule must be equivalent to) */
        std::vector<int32_t> masked = slots;
        for (int32_t& s : masked) if (s >= pool) s = -1;
        std::vector<uint8_t> arena = need_arena(g);
        auto run3 = [&](RadLaunchFn fn, std::vector<int32_t>& sl, std::vector<int32_t>& nd, std::vector<int32_t>& sd,
                        std::vector<int32_t>& cd) {
            return run_need_cache(fn, g, sl, nd, sd, cd, pages, arena.data(), (int64_t)arena.size());
        };
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size()), cd = gi32((size_t)g.world);
        const int rd = run3(r4d_rad_ernie_latent_need, slots, nd, sd, cd);
        std::vector<int32_t> nr = gi32((size_t)g.need_len()), sr = gi32(slots.size()), cr = gi32((size_t)g.world);
        const int rr = run3(g_ref["ernie_latent_need"], slots, nr, sr, cr);
        /* the reference: the masked list through the cache operand (and the host's own per-owner count on the masked list) */
        std::vector<int32_t> md = gi32((size_t)g.need_len()), ms = gi32(masked.size()), mc = gi32((size_t)g.world);
        const int rm = run3(r4d_rad_ernie_latent_need, masked, md, ms, mc);
        long long D = 0, maxcnt = 0; std::vector<long long> cnt; need_counts(g, masked, D, cnt, maxcnt);
        bool cnt_ok = true;
        for (int o = 0; o < g.world && cnt_ok; ++o) cnt_ok = cd[(size_t)o] == (int32_t)cnt[(size_t)o];
        const bool ok = rd == RAD_OK && rr == RAD_OK && rm == RAD_OK && nd == nr && sd == sr && cd == cr &&
                        nd == md && sd == ms && cd == mc && cnt_ok;
        char tag[48]; std::snprintf(tag, sizeof tag, "pages=%d pad rule == -1", pages);
        check_true(std::string("need cache pad ") + tag, ok);
    }
}

/* A refusal with the optional cache operand PRESENT (the fifth tensor, so the pool is named): device and libref return the same
 * non-OK code, the device keeps the pre-fill, and lp_cnt is 0 on both (a refusal defines it). */
static void need_cache_refuse(const NeedGeo& g, std::vector<int32_t> slots, const std::string& name, int pages,
                              int expect, bool counts_zero = true) {
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
    const std::vector<int32_t> nd0 = nd, sd0 = sd;
    std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
    std::vector<uint8_t> arena = need_arena(g);
    const int rd = run_need_cache(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, pages, arena.data(),
                                  (int64_t)arena.size());
    std::vector<int32_t> nr = nd0, sr = sd0;
    const int rr = run_need_cache(g_ref["ernie_latent_need"], g, slots, nr, sr, cr, pages, arena.data(),
                                  (int64_t)arena.size());
    bool zero = true;
    for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0 && cr[(size_t)o] == 0;
    check_true("refuse cache " + name, rd == expect && rd == rr && nd == nd0 && sd == sd0 && (!counts_zero || zero));
}

/* The need refusals with the cache operand present (pages 5001, so every drawn slot is inside the pool): a slot -2, a per-owner
 * count above cap, and -- the device's own extra bound, which libref does not have -- more distinct pages than Dmax. The first
 * two are libref's refusals and must match its code; the third is the device's alone (libref returns RAD_OK), and in all three
 * nothing is stored and lp_cnt is 0. */
static void need_cache_refusals() {
    {   /* a slot below -1, every other slot inside the pool */
        NeedGeo g{4, 64, 7, 12, 64, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0x55u, 40, 5000, 0);
        slots[6] = -2;
        need_cache_refuse(g, slots, "slot -2", 5001, RAD_E_SHAPE);
    }
    {   /* one owner above cap: cap one below the max per-owner distinct count */
        NeedGeo g{4, 64, 7, 12, 0, 1 << 20, 64};
        std::vector<int32_t> slots = make_slots(g, 0xABCDu, 40, 5000, 5);
        long long D, maxcnt; std::vector<long long> cnt; need_counts(g, slots, D, cnt, maxcnt);
        g.cap = (int)(maxcnt > 1 ? maxcnt - 1 : 1);
        need_cache_refuse(g, slots, "per-owner count cap+1", 5001, RAD_E_SHAPE);
    }
    {   /* D > Dmax: the DEVICE refuses (libref ignores max_ctx / max_seqs and does not); nothing stored, lp_cnt 0 */
        NeedGeo g{2, 64, 16, 64, 1024, 448, 1};   /* Dmax = min(M*width = 1024, ceil(448/64)+1 = 8) = 8 */
        std::vector<int32_t> slots((size_t)g.M * g.width, -1);
        for (int i = 0; i < 9; ++i) slots[(size_t)i] = i * g.bs;   /* 9 distinct pages, offset 0 -> all owner 0 */
        std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size());
        const std::vector<int32_t> nd0 = nd, sd0 = sd;
        std::vector<int32_t> cd = gi32((size_t)g.world), cr = cd;
        std::vector<uint8_t> arena = need_arena(g);
        const int rd = run_need_cache(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, 1024, arena.data(),
                                      (int64_t)arena.size());
        std::vector<int32_t> nr = nd0, sr = sd0;
        const int rr = run_need_cache(g_ref["ernie_latent_need"], g, slots, nr, sr, cr, 1024, arena.data(),
                                      (int64_t)arena.size());
        bool zero = true;
        for (int o = 0; o < g.world; ++o) zero = zero && cd[(size_t)o] == 0;
        check_true("refuse cache Dmax+1 distinct pages (device extra; libref ok)",
                   rd == RAD_E_SHAPE && rr == RAD_OK && nd == nd0 && sd == sd0 && zero);
    }
}

/* A mix of in-pool and out-of-pool slots with the cache present: a slot at or past pages*bs is a pad (no bit, sl2 -1, not
 * counted), exactly as -1, so the device and libref must both equal the same list with those slots replaced by -1 -- and lp_cnt
 * must be the host's own per-owner distinct count on that masked list. */
static void need_cache_mix() {
    const int pages = 5;
    NeedGeo g{4, 64, 3, 10, 0, 1 << 20, 64};
    const int64_t pool = (int64_t)pages * g.bs;   /* slots [0, pool) are in the pool; >= pool is a pad */
    std::vector<int32_t> slots((size_t)g.M * g.width);
    for (int e = 0; e < g.M * g.width; ++e) {
        int64_t s;
        switch (e % 6) {
            case 0: s = 0; break;
            case 1: s = pool - 1; break;                       /* the last in-pool slot */
            case 2: s = pool; break;                           /* the first out-of-pool slot: a pad */
            case 3: s = pool + 7; break;                       /* out of pool: a pad */
            case 4: s = (int64_t)5000 * g.bs + 3; break;       /* far out of pool: a pad */
            default: s = (e * 11) % pool; break;               /* a valid in-pool slot */
        }
        slots[(size_t)e] = (int32_t)s;
    }
    std::vector<int32_t> masked = slots;
    for (int32_t& s : masked) if (s >= pool) s = -1;
    long long D = 0, maxcnt = 0; std::vector<long long> cnt;
    need_counts(g, masked, D, cnt, maxcnt);
    g.cap = (int)(maxcnt > 0 ? maxcnt : 1);
    std::vector<uint8_t> arena = need_arena(g);
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size()), cd = gi32((size_t)g.world);
    const int rd = run_need_cache(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, pages, arena.data(),
                                  (int64_t)arena.size());
    std::vector<int32_t> nr = gi32((size_t)g.need_len()), sr = gi32(slots.size()), cr = gi32((size_t)g.world);
    const int rr = run_need_cache(g_ref["ernie_latent_need"], g, slots, nr, sr, cr, pages, arena.data(),
                                  (int64_t)arena.size());
    /* the reference: the masked list through the same cache operand */
    std::vector<int32_t> md = gi32((size_t)g.need_len()), ms = gi32(masked.size()), mc = gi32((size_t)g.world);
    const int rm = run_need_cache(r4d_rad_ernie_latent_need, g, masked, md, ms, mc, pages, arena.data(),
                                  (int64_t)arena.size());
    bool cnt_ok = true;
    for (int o = 0; o < g.world && cnt_ok; ++o) cnt_ok = cd[(size_t)o] == (int32_t)cnt[(size_t)o];
    const bool ok = rd == RAD_OK && rr == RAD_OK && rm == RAD_OK && nd == nr && sd == sr && cd == cr &&
                    nd == md && sd == ms && cd == mc && cnt_ok;
    check_true("need cache mix in-pool / out-of-pool (pads) == masked list", ok);
}

/* The NWe bound (r4d_ernie_mla.hip: the level-1 words the passes touch): with the cache operand present the clear and
 * word-prefix passes touch only the first NWe = ceil(pages/32) words of pbits and wpre, not the declared worst case NW (the
 * scratch is still sized at NW, so the hook is unchanged). The whole arena is pre-filled with a sentinel and the words
 * [NWe, NW) of both parts must survive the launch untouched -- the check that fails if the bound is removed, since the clear
 * pass would zero them and the word prefix would write a prefix into them. The first NWe words must be written (pbits[0]
 * cleared and then marked, wpre[0] the empty prefix), so a launch that did nothing cannot pass. */
static void need_cache_work_bound() {
    const int pages = 3;   /* NWe = ceil(3/32) = 1, against a declared NW of 1 << 20 words */
    NeedGeo g{2, 64, 4, 8, 0, 1 << 20, 64};
    const int64_t pool = (int64_t)pages * g.bs;   /* 192 slots */
    std::vector<int32_t> slots((size_t)g.M * g.width);
    for (int e = 0; e < g.M * g.width; ++e)
        slots[(size_t)e] = (e % 4 == 3) ? (int32_t)(pool + 5) : (int32_t)((e * 5) % pool);   /* pads and in-pool */
    /* the host's own counts are over the MASKED list: an out-of-pool slot is a pad and counts for nothing */
    std::vector<int32_t> masked = slots;
    for (int32_t& s : masked) if (s >= pool) s = -1;
    long long D = 0, maxcnt = 0; std::vector<long long> cnt;
    need_counts(g, masked, D, cnt, maxcnt);
    g.cap = (int)(maxcnt > 0 ? maxcnt : 1);

    const NeedLayout L = need_layout(g);
    const long long NWe = (long long)((pages + 31) / 32) > L.NW ? L.NW : (long long)((pages + 31) / 32);
    std::vector<uint8_t> arena = need_arena(g);
    std::fill(arena.begin(), arena.end(), kScratchGuard);   /* every byte a sentinel, the parts included */
    std::vector<int32_t> nd = gi32((size_t)g.need_len()), sd = gi32(slots.size()), cd = gi32((size_t)g.world);
    const int rc = run_need_cache(r4d_rad_ernie_latent_need, g, slots, nd, sd, cd, pages, arena.data(),
                                  (int64_t)arena.size());
    const uint32_t* pbits = (const uint32_t*)(arena.data() + (size_t)L.off[0]);
    const uint32_t* wpre = (const uint32_t*)(arena.data() + (size_t)L.off[1]);
    const uint32_t kSentinelWord = 0xA5A5A5A5u;   /* four kScratchGuard bytes */
    /* the head must be written (so a launch that did nothing cannot pass): pbits[0] was cleared and
     * then marked with the pool's pages, so it is anything but the sentinel; wpre[0] is the empty
     * exclusive prefix, 0. */
    bool head_written = rc == RAD_OK && pbits[0] != kSentinelWord && wpre[0] == 0u;
    bool tail_kept = true;
    for (long long w = NWe; w < L.NW && tail_kept; ++w)
        if (pbits[w] != kSentinelWord || wpre[w] != kSentinelWord) tail_kept = false;
    bool cnt_ok = true;
    for (int o = 0; o < g.world && cnt_ok; ++o) cnt_ok = cd[(size_t)o] == (int32_t)cnt[(size_t)o];
    if (!tail_kept)
        std::printf("      cache work bound: a level-1 word past NWe=%lld was written (NW=%lld)\n", NWe, L.NW);
    check_true("need cache work bound: pbits/wpre past NWe untouched", head_written && tail_kept && cnt_ok);
}

int main(int argc, char** argv) {
    const char* ref_path = argc > 1 ? argv[1] : "/src/build-ernie55/libref.so";
    if (!load_libref(ref_path)) { std::fprintf(stderr, "could not load libref / find ernie_latent_pack + ernie_latent_need\n"); return 2; }

    for (int W : {2, 4, 8})
        for (int r = 0; r < W; ++r)
            for (int R : {656, 128})
                for (int cap : {64, 192}) {
                    PackGeo g{W, r, 64, 5, cap, R / W};
                    pack_equal(g);
                }

    refusals();
    card_form();
    pack_counted();
    pack_double_cap();

    need_suite();
    need_lp_cnt();
    need_card_form();
    need_card_bound();
    need_card_slot_neg2();
    need_card_repro();
    need_geom_refuse();
    need_strided();
    need_cache_operand();
    need_cache_refusals();
    need_cache_mix();
    need_cache_work_bound();

    std::printf("\nSUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
