/* ernie55_lp_plan.h -- the latent partition's piece plan and its pass-key fingerprint, host-pure.
 * The plan is the loop step() runs over the batch's host seqused and positions mirrors (E55), moved
 * here so a test can hold its pieces and the key the pass is recorded under; ernie55.cpp calls
 * plan() in step() and pass_key() in rad_arch_pass_key. A pure function of the step's shape, so every
 * rank plans the same pieces and a recorded pass replays identically. A piece's cap is BUCKETED
 * (bucket(), below) rather than the exact rounded sum, so the key is constant while the exact need
 * stays inside one power-of-two band instead of moving every `bs * world` tokens of context -- and it
 * is clamped to the staging bound (cap_bound(), the exact bound in whole blocks), so past the band the
 * bound sits in, the cap is that bound and the key is constant there too. The buffers hold the bound's
 * rows, never a power-of-two bucket above it. */
#ifndef ERNIE55_LP_PLAN_H
#define ERNIE55_LP_PLAN_H
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ernie55 {
namespace lp {

struct Piece { int64_t r0, n, cap; };

/* The bucket a capacity is recorded and issued under: the smallest power of two that is at least `cap`
 * (256 at the minimum), a whole number of blocks (the staging is [world * cap / bs, 1, bs, R], so a cap
 * that is not a multiple of bs would leave the last stage row short), and -- when `cap_max` is given --
 * never past it: `cap_max` is the absolute maximum the piece can need, its rows times the slot width,
 * and a bucket above it would stage rows the piece can never name. plan() clamps the result once more,
 * to the staging bound (cap_bound(lp_cap)), which is what the buffers are declared at, so a piece's cap
 * always fits them -- and that clamp is what keeps the buffers at the exact bound instead of a power of
 * two above it.
 *
 * The exact cap (plan()'s rounded running sum) grows by one row every `bs * world` tokens of context, so
 * a decode step re-plans a different cap every 512 tokens (world 8, block 64) and a recorded pass keyed on
 * it re-records continuously. The bucket is a pure function of which power-of-two band the exact cap is in,
 * so it is constant across every ctx value inside a band and the pass key (key()) is constant with it; the
 * device ops then work with a capacity that is larger than the exact need, which changes only the scratch
 * they touch (need pads -1 up to cap, pack zeroes the rows past an owner's count, and the attention reaches
 * the staging only through sl2, which names k < count), never a byte of output. */
inline int64_t bucket(int64_t cap, int64_t bs) {
    int64_t b = 256;
    while (b < cap) b <<= 1;
    return (b + bs - 1) / bs * bs;
}
inline int64_t bucket(int64_t cap, int64_t cap_max, int64_t bs) {
    int64_t b = 256;
    while (b < cap) b <<= 1;
    if (b > cap_max) b = cap_max;
    return (b + bs - 1) / bs * bs;
}

/* The capacity every buffer is declared at: the exact bound (plan()'s input, one sequence's per-owner
 * rows rounded up to whole blocks) taken up to whole blocks -- which the bound ernie55.cpp computes
 * already is, so this is the identity there and only a guard for another caller. Deliberately NOT a
 * power-of-two step: the staging holds the exact bound's rows, and only a piece's cap (the bucket,
 * clamped to this) is rounded up, so a bucket above the bound is never staged. Both the plugin's buffer
 * declarations and the tests' arithmetic read it from here, so a change of rule cannot leave the
 * declaration and the plan disagreeing about how much staging a piece may address. */
inline int64_t cap_bound(int64_t lp_cap, int64_t bs) { return (lp_cap + bs - 1) / bs * bs; }

/* the piece plan, as step() runs it: returns nullptr and fills *out, or the failure text. `lp_cap` is
 * the EXACT staging bound (one sequence's per-owner bound, rounded up to whole blocks): the cut test and
 * the last piece's min() use it, so the pieces are the ones the exact need has always produced. Only the
 * cap a piece is recorded and issued with is bucketed, and it is clamped to the bound the buffers are
 * declared at (cap_bound(lp_cap)), never below the piece's exact need. */
inline const char* plan(int64_t world, int64_t bs, int64_t w2p, int64_t lp_cap, int64_t T, int64_t S,
                        const int32_t* used, const int32_t* posh, std::vector<Piece>* out) {
    out->clear();
    if (!used || !posh) return "ernie55 latent partition needs the host seqused and positions mirrors";
    const int64_t Wd = world, W2p = w2p;
    const int64_t cap_bound = lp::cap_bound(lp_cap, bs);   /* what the staging buffers hold (ernie55.cpp declares them at this) */
    int64_t r = 0, p0 = 0, sum = 0;
    /* The cap a piece of `rows` rows is recorded and issued with, from its exact need: the bucket, never
     * past the piece's absolute maximum (rows * W2p) or the buffer's bound, never below the exact need.
     * That it is never below the need is the plan's cut rule, not luck: a piece is closed as soon as the
     * rounded running sum would pass lp_cap, so every piece but the last has exact <= lp_cap, and the last
     * takes min(lp_cap, ...) -- every exact is <= lp_cap = cap_bound. And bucket(exact, rows * W2p) is at
     * least exact: it is either the next power of two (>= exact, a whole number of blocks) or the rows * W2p
     * clamp, whose rounding up is at least exact's (exact is the rounded sum of per-sequence bounds, each
     * <= rows * W2p, so exact <= round_up(rows * W2p)). Hence min(cap_bound, bucket) >= min(lp_cap, exact)
     * = exact. */
    auto piece_cap = [&](int64_t exact, int64_t rows) {
        return std::min(cap_bound, bucket(exact, rows * W2p, bs));
    };
    for (int64_t s = 0; s < S; ++s) {
        const int64_t ctx = used[s];
        /* a sequence's rows are contiguous and its positions consecutive, ending at ctx - 1 */
        if (r >= T) return "ernie55 latent partition: a sequence's rows do not match its context length";   /* no row left for it: never read past posh */
        int64_t rows = ctx - posh[r];
        if (rows < 1 || r + rows > T) return "ernie55 latent partition: a sequence's rows do not match its context length";
        const int64_t bnd = std::min((ctx + Wd - 1) / Wd, rows * W2p);
        if (r > p0 && ((sum + bnd + bs - 1) / bs * bs) > lp_cap) {
            /* the piece is a whole number of sequences, so its rows are r - p0 and its absolute maximum
             * need is (r - p0) * W2p: the bucket is clamped to that, never to the exact sum. */
            out->push_back({p0, r - p0, piece_cap((sum + bs - 1) / bs * bs, r - p0)});
            p0 = r; sum = 0;
        }
        sum += bnd; r += rows;
    }
    if (r != T) return "ernie55 latent partition: the sequences' rows do not add up to the step";
    if (r > p0) out->push_back({p0, r - p0, piece_cap(std::min(lp_cap, (sum + bs - 1) / bs * bs), r - p0)});
    return nullptr;
}

constexpr uint64_t kOffKey = 0x4c50304646ull;   /* the fixed nonzero key of a switch-off pass (any fixed value) */

/* a 64-bit mix over the piece count then each piece's r0, n, cap in order (the splitmix/boost-style
 * mix of core/runtime/ctx.cpp's Ctx::pass_key); never 0 (h |= 1), never kOffKey. The caps are the
 * bucketed ones (clamped to the staging bound), so the key is a function of the band the exact need is in
 * -- and, once that band's bucket would pass the bound, of the bound -- not of the need itself. */
inline uint64_t key(const std::vector<Piece>& p) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
    };
    mix((uint64_t)p.size());
    for (const Piece& pc : p) { mix((uint64_t)pc.r0); mix((uint64_t)pc.n); mix((uint64_t)pc.cap); }
    h |= 1;
    if (h == kOffKey) return kOffKey ^ 2;
    return h;
}

/* The whole callback (rad_arch_pass_key in ernie55.cpp) over the host mirrors, so a test can hold every route:
 * a prefill or mixed pass is live (0), whatever the switch; with the switch off, or in a pass step() plans no
 * pieces for (`plan_pass` false: a draft pass, no rows, no latent group), one constant; otherwise the plan's
 * key, or live (0) when the plan fails (step() then fails the step with the plan's text). */
inline uint64_t pass_key(bool prefill_or_mixed, bool lpart_on, bool plan_pass, int64_t world, int64_t bs, int64_t w2p,
                         int64_t lp_cap, int64_t T, int64_t S, const int32_t* used, const int32_t* posh) {
    if (prefill_or_mixed) return 0;
    if (!lpart_on || !plan_pass) return kOffKey;
    std::vector<Piece> p;
    if (plan(world, bs, w2p, lp_cap, T, S, used, posh, &p)) return 0;
    return key(p);
}

}  // namespace lp
}  // namespace ernie55
#endif
