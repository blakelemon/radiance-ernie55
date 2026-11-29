/* r4d_chain_rows.h -- the row count a chained launch is allowed at, by family (packet CHAINROWS).
 *
 * Host-only, with no dependency but the standard library, so the host test can drive it
 * (tests/chain_rows_test.cpp) without a HIP toolchain: r4d_chain.h includes it for the launchers,
 * exactly as r4d_rows.cpp includes r4d_chain_groups.h for the row table.
 */
#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>

/* CHAINROWS: the row count a chained launch is allowed at, by family (packet CHAINROWS).
 *
 * A chained launch only at steps of up to 32 token rows: above that the waiting blocks hold room
 * a wide predecessor needs. That is still the default and it is unchanged -- with
 * R4D_CHAIN_MAX_ROWS unset every family answers 32, exactly as before this packet.
 *
 * The knob is the widest row count a family may chain at, and the families differ because their
 * blocks do not grow alike (the packet's report carries the table, site by site):
 *
 *   ROWBLOCKS   the launches whose grid carries the rows (and heads/groups): the row-scaled
 *               elementwise ops, the attention and MLA kernels, wo_a at decode. At 64 rows one of
 *               these is 1024-2048 blocks at H=16, so the limit is min(env, 32): the knob can only
 *               lower it. It is not min(env, 64) -- see the note on kR4dChainMaxRows.
 *   GEMM_FP8    the fp8 trunk GEMM decode forms. min(env, 64), and 64 is also the last row count
 *               the decode form serves: 65..127 rows fall to the plain prefill kernel, which has
 *               no chained entry, so the gate has to answer plain there.
 *   FLAT        the launches whose block count does not grow with rows -- the int8 narrow GEMM, the
 *               mxfp4 expert GEMM, mHC pre/finish/head, the router's one-wave forms, the routed
 *               slots' sort -- and the small per-row kernels that stay under a few hundred blocks
 *               at 128 rows. The limit is the knob itself.
 *   COLLECTIVE  ar_mhc at four ranks and ar8: unchanged at 32 (a lower knob lowers them with
 *               everything else), and ar8 needs a finite chained-work BLOCK budget as well
 *               (core/device/chain_budget.h) -- its group alone chains nothing.
 *
 * R4D_CHAIN_MAX_ROWS is read once per process, like R4D_CHAIN_GROUPS (r4d_chain_groups.h):
 * libr4d is dlopened per rank, so every rank of a run must be given the same value. A malformed
 * value -- a sign, a non-digit, a trailing character, a value too large for long long -- warns
 * once and reads as the default 32, never as a small limit and never as a wrapped one; "0" is a
 * limit like any other, and chains nothing. One line is printed where the value is first read,
 * stating the four effective limits. */
enum class r4d_chain_family { ROWBLOCKS = 0, GEMM_FP8 = 1, FLAT = 2, COLLECTIVE = 3 };

/* The default limit, for every family: what the tree shipped before this packet. It is also the
 * ROWBLOCKS limit, and that is deliberate (packet CHAINROWS, part 3): at 64 rows the worst window
 * of a decode pass -- the launches between two collectives, which still keep the barrier bit at 64
 * rows -- is about 9,000 chained blocks, against the 128-192 blocks a gfx1201 card runs at once
 * (64 CUs, 2-3 blocks a CU; the tree records no capacity figure, so this is the estimate the
 * packet's study uses). That is several times over at any cap the knob can name, the shipped 32
 * included (about 4,500 there), so the row-scaled family is not raised past what ships: the knob
 * can only lower it. The fp8 GEMMs are the exception -- at 64 rows a decode form is 128-256
 * blocks, the size the shipped default already runs at 32 rows. */
constexpr long long kR4dChainMaxRows = 32;
/* The widest the fp8 decode form is let go to, whatever the knob says: 64 is the last row count it
 * serves (65..127 fall to the plain prefill kernel, which has no chained entry). */
constexpr long long kR4dChainMaxRowsFp8 = 64;

/* The default gate, unchanged: the limit of the family the knob does not name. */
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }

/* The knob, read once. Unset or empty is the default; a positive decimal is the limit; anything
 * else warns once and is the default (never a small limit, never a wrapped one). */
inline long long r4d_chain_env_rows() {
    static const long long limit = [] {
        long long v = kR4dChainMaxRows;
        const char* e = std::getenv("R4D_CHAIN_MAX_ROWS");
        if (e && *e) {
            bool digits = true;
            for (const char* p = e; *p; ++p)
                if (*p < '0' || *p > '9') { digits = false; break; }
            errno = 0;
            char* end = nullptr;
            const unsigned long long x = digits ? std::strtoull(e, &end, 10) : 0ull;
            if (!digits || errno == ERANGE || end == e || *end != '\0' ||
                x > (unsigned long long)9223372036854775807ull) {
                std::fprintf(stderr, "r4d: R4D_CHAIN_MAX_ROWS='%s' is not a decimal row limit; the "
                                     "chained-row limit stays %lld\n", e, kR4dChainMaxRows);
            } else {
                v = (long long)x;
            }
        }
        const long long wide = v < kR4dChainMaxRows ? v : kR4dChainMaxRows;
        const long long fp8 = v < kR4dChainMaxRowsFp8 ? v : kR4dChainMaxRowsFp8;
        std::fprintf(stderr, "r4d: chain rows: R4D_CHAIN_MAX_ROWS %s -> ROWBLOCKS %lld, "
                             "GEMM_FP8 %lld, FLAT %lld, COLLECTIVE %lld\n",
                     (e && *e) ? e : "(unset: default)", wide, fp8, v, wide);
        return v;
    }();
    return limit;
}

/* The limit of one family (see the note above). */
inline long long r4d_chain_family_rows(r4d_chain_family family) {
    const long long v = r4d_chain_env_rows();
    switch (family) {
        case r4d_chain_family::GEMM_FP8:
            return v < kR4dChainMaxRowsFp8 ? v : kR4dChainMaxRowsFp8;
        case r4d_chain_family::ROWBLOCKS:
        case r4d_chain_family::COLLECTIVE:
            return v < kR4dChainMaxRows ? v : kR4dChainMaxRows;
        case r4d_chain_family::FLAT:
        default:
            return v;
    }
}

/* The gate at a call site: the row count against the family's limit. */
inline bool r4d_chain_rows_ok(long long rows, r4d_chain_family family) {
    return rows <= r4d_chain_family_rows(family);
}
