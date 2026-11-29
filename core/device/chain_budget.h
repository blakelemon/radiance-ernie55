#pragma once
/* chain_budget.h -- how far a chain of chained launches may run before a packet keeps its
 * barrier bit (packet CHAINBUDGET).
 *
 * A chained kernel that has lost its barrier bit is announced while the packets in front of it may
 * still be running, and waits in its own prologue for the chained blocks it depends on (aql.cpp,
 * "the acquire of a chained launch", and "collectives on a shared card"). The tree's safety
 * argument for that is an argument about packet order, not about slots: nothing bounded how many
 * chained blocks could be announced and waiting at once. A decode pass is ~2,089 launches and the
 * packet ring is 4,096 (aql.cpp kQueuePackets), so a whole pass can be announced before the first
 * launch ends, and with the eight-rank all-reduce chained (r4d_rows.cpp kChained) every one of the
 * ~130 collectives of a pass chains too: the announced set is the pass, not the card's capacity
 * (audit AR8CHAIN, P0-1a).
 *
 * This header is the whole decision, with no dependency but the standard library, so a host test
 * can drive it (tests/chain_budget_test.cpp): a per-stream count of the chained blocks and the
 * chained packets issued since the last packet that kept the barrier bit, and the rule that a
 * chained packet keeps the bit once issuing it would take the count past the budget.
 *
 * The unit is the packet, and a run is the packets that hold their barrier bit down: a packet that
 * keeps the bit is announced only when every packet in front of it has completed, so it begins a
 * run the next chained packet can drop its bit into. A chained packet that keeps the bit therefore
 * starts the next run with its OWN blocks and packet, not with zero (chain_count): the packet after
 * it is announced beside it and waits in its prologue, so its blocks are in flight while that one
 * waits. A plain packet starts a run from zero, since nothing chained is in flight behind it. The
 * consequence is the bound the audit asked for: an anchor of blocks >= the block budget makes every
 * chained packet that follows keep the bit as well -- an oversized kernel runs alone.
 *
 * The bit a packet keeps for an ORDER reason is still an anchor: a chained packet a completion
 * signal, a stream start, a queue that moved or a collective on a shared card already ordered is
 * announced only once everything before it has completed, and the packet after it is announced
 * beside it. So its own blocks go into the count whatever the order said (chain_step): counting an
 * order-forced anchor as zero is how a 64-block anchor at a 64-block budget could be followed by
 * another 64 chained blocks.
 *
 * The budget is read once per process from RADIANCE_CHAIN_BUDGET_BLOCKS and
 * RADIANCE_CHAIN_BUDGET_PACKETS. Unset or empty is unlimited, which is what the tree did before
 * this packet: with no chained collective (and in particular with the eight-rank all-reduce plain,
 * which needs a finite BLOCK budget -- r4d_ar_entry.hip) no decision changes. "0", a sign, a
 * non-digit or a value too large for uint64_t is a malformed knob: it warns once and reads as
 * unlimited, never as a small budget and never as a wrapped one (strtoull would have turned "-5"
 * into 2^64-5). */
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace rad {
namespace aql {

/* Unlimited: the budget never forces a barrier. UINT64_MAX is also what a value too large for
 * strtoull saturates to, so an absurd knob reads as unlimited rather than as a small budget. */
constexpr uint64_t kChainUnlimited = UINT64_MAX;

/* The two knobs. */
struct ChainBudget {
    uint64_t blocks  = kChainUnlimited;
    uint64_t packets = kChainUnlimited;
};

/* What has been issued since the last packet that kept the barrier bit. */
struct ChainCount {
    uint64_t blocks  = 0;
    uint64_t packets = 0;
};

inline bool chain_budget_finite(const ChainBudget& b) {
    return b.blocks != kChainUnlimited || b.packets != kChainUnlimited;
}

/* `have + add > budget`, written so that it cannot overflow. */
inline bool chain_past(uint64_t have, uint64_t add, uint64_t budget) {
    return budget != kChainUnlimited && (have > budget || add > budget - have);
}

/* CHAINBUDGET: whether a packet keeps its barrier bit because of the budget.
 *
 * `c` is what has been issued since the last packet that kept the bit, `blocks` this packet's
 * block count (blocks_of). A plain packet always keeps the bit -- the budget bounds chained work
 * only -- so this answers true for one, and a caller that would drop the bit for a plain packet
 * (a recorded overlap, PlayRun::put) must not ask. Unlimited answers false for every chained
 * packet, which is every decision the tree made before this packet. */
inline bool chain_keep_barrier(const ChainCount& c, bool chain, uint64_t blocks,
                               const ChainBudget& b) {
    if (!chain) return true;
    return chain_past(c.blocks, blocks, b.blocks) || chain_past(c.packets, 1, b.packets);
}

/* Advance the count past a packet just published with `keep`: a packet that kept the bit ends the
 * run (everything before it has completed), a chained one that dropped it joins it. A plain packet
 * that dropped the bit (a recorded overlap) changes nothing: it adds no chained block. */
inline void chain_count(ChainCount& c, bool chain, uint64_t blocks, bool keep) {
    if (keep) { c.blocks = chain ? blocks : 0; c.packets = chain ? 1 : 0; return; }
    if (chain) { c.blocks += blocks; c.packets += 1; }
}

/* CHAINBUDGET: one packet's whole step -- the barrier bit to publish, and the count it leaves.
 *
 * This is the one place the budget is applied, so the two launch paths (aql.cpp dispatch and
 * PlayRun::put) and the host test (tests/chain_budget_test.cpp) cannot drift apart on it: all
 * three call this and nothing else.
 *
 * `keep` is the packet's bit from the packet order alone (dispatch's `keep`, the play's `ordered`);
 * the budget can only ADD the bit, never remove it. `blocks` is the packet's block count
 * (blocks_of), which the caller computes for every CHAINED packet and passes as 0 for a plain one
 * -- a plain dispatch is most of a pass and blocks_of is three integer divisions, while a plain
 * packet's bit is decided by the order rules whatever the count says. The returned `blocks` is what
 * the count takes and what the caller adds to its issued count: the packet's OWN, whatever the order
 * said. A chained packet that keeps the bit for an order reason is the next run's anchor (see the
 * note above), and a caller that zeroed it there would let the next packet measure itself against
 * an empty count.
 *
 * The count is advanced here, before the caller publishes the packet; the two are independent. */
struct ChainStep {
    uint64_t blocks = 0;    /* this packet's chained blocks: the count's, and the issued count's */
    bool     keep   = true; /* the barrier bit to publish */
};

inline ChainStep chain_step(ChainCount& c, bool chain, uint64_t blocks, bool keep,
                            const ChainBudget& b) {
    if (chain && !keep && chain_keep_barrier(c, chain, blocks, b)) keep = true;
    chain_count(c, chain, blocks, keep);
    return ChainStep{ chain ? blocks : 0, keep };
}

/* One knob: unset or empty is unlimited; a positive decimal is the budget; anything else (a sign,
 * a non-digit, a trailing character, ERANGE, or "0", which would budget nothing) warns once and is
 * unlimited. */
inline uint64_t chain_budget_env(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !*e) return kChainUnlimited;
    for (const char* p = e; *p; ++p) {
        if (*p < '0' || *p > '9') {
            std::fprintf(stderr, "rad: %s='%s' is not a positive decimal; the chained-work budget "
                                 "stays unlimited\n", name, e);
            return kChainUnlimited;
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(e, &end, 10);
    if (errno == ERANGE || end == e || *end != '\0') {
        std::fprintf(stderr, "rad: %s='%s' is out of range; the chained-work budget stays "
                             "unlimited\n", name, e);
        return kChainUnlimited;
    }
    if (v == 0) {
        /* Not a budget: it would keep every chained packet's bit, which is the plain path with the
         * chained form's cost and none of its overlap. */
        std::fprintf(stderr, "rad: %s='0' budgets no chained work; the chained-work budget stays "
                             "unlimited\n", name);
        return kChainUnlimited;
    }
    return (uint64_t)v;
}

inline ChainBudget chain_budget_from_env() {
    ChainBudget b;
    b.blocks  = chain_budget_env("RADIANCE_CHAIN_BUDGET_BLOCKS");
    b.packets = chain_budget_env("RADIANCE_CHAIN_BUDGET_PACKETS");
    return b;
}

/* Read once per process, in the one binary every user links into (core/CMakeLists.txt: select.cpp
 * and aql.cpp are both compiled into rad_core, and the engine and the tools link it whole-archive;
 * tools/CMakeLists.txt). A function-local static in an inline function is one object program wide,
 * so a malformed knob warns once and every stream, every rank and every replay of a recorded pass
 * see the same budget. */
inline const ChainBudget& chain_budget() {
    static const ChainBudget b = chain_budget_from_env();
    return b;
}

/* CHAINBUDGET: the budget the packet processor's chained form needs. A chained collective is the
 * one launch whose blocks wait on another card, so a chained one requires a finite BLOCK budget:
 * a packets-only budget leaves the announced block count to the packet count (select.cpp, the
 * `chain_budget` launch parameter). */
inline bool chain_blocks_budgeted(const ChainBudget& b) {
    return b.blocks != kChainUnlimited;
}

/* The knob as a line: a number, or "unlimited" (not 18446744073709551615). */
inline void chain_budget_print(char* out, size_t cap, uint64_t v) {
    if (v == kChainUnlimited) std::snprintf(out, cap, "unlimited");
    else std::snprintf(out, cap, "%llu", (unsigned long long)v);
}

}  // namespace aql
}  // namespace rad
