/* chain_budget_test.cpp -- the CHAINBUDGET decision (core/device/chain_budget.h), host side.
 *
 * The header is the whole rule and has no dependency but the standard library, so this runs
 * anywhere the tree's host tests run: no card, no HIP, no plugin. It drives the rule over a
 * recorded pass's launch sequence (docs/ernie55/device-dispatch.md's chain segments, the map
 * Q-CHAINMAP) and checks the claims the packet makes:
 *
 *   - unlimited (both knobs unset) decides nothing: every chained packet's bit is decided by the
 *     packet order alone, exactly as before;
 *   - a finite budget forces the bit exactly where the running sum would pass it, and a packet that
 *     keeps the bit starts the next count with its OWN blocks and packet (P0-1) -- whether the order
 *     rules kept it or the budget did -- so an anchor of at least the block budget isolates the next
 *     chained packet as well; a plain packet resets to 0;
 *   - the live path (aql.cpp dispatch) and the recorded path (PlayRun::put) decide the same, on the
 *     same sequence, with their own order rules -- and where those rules differ (an overlap, a queue
 *     that moved) both still bound the count. Both go through the callers' own chain_step, so the
 *     test cannot drift from them;
 *   - the knobs parse once, and unset/0/a sign/a non-digit/ERANGE are unlimited.
 */
#include "../core/device/chain_budget.h"
#include "rad_test.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using rad::aql::ChainBudget;
using rad::aql::ChainCount;

namespace {

/* One packet of a recorded pass: what the two paths' order rules read, and the packet's blocks. */
struct Pkt {
    bool chain = false;
    uint64_t blocks = 1;
    bool overlap = false;   /* TapeRec::overlap: the analysis let it start early */
    bool foreign = false;   /* the queue moved since this thread's last play */
    bool done = false;      /* a record or a ride completes with this dispatch */
    bool peer = false;      /* TapeRec::peer: a collective's packet */
    bool shared = false;    /* card_shared(s) */
};

/* The state both paths keep on a Stream (aql.cpp), minus the queue indices. `cnt` is what the
 * budget bounds: the chained blocks and packets announced since the last packet that kept the bit,
 * the anchor's own included (chain_count). */
struct Sim {
    ChainCount cnt;
    uint64_t chain_issued = 0, chain_frontier = 0;
    bool frontier_open = false, prev_chained = false, plain_inflight = false, peer_inflight = false;
};

/* aql.cpp dispatch(): the natural rule, then the SAME chain_step the callers use (the block count
 * goes in for every chained packet, whatever the order said), then the state. */
bool live(const Pkt& p, Sim& s, const ChainBudget& b) {
    bool keep = !(p.chain && s.prev_chained && !s.plain_inflight && !p.done &&
                  !(s.peer_inflight && p.shared));
    const rad::aql::ChainStep st =
        rad::aql::chain_step(s.cnt, p.chain, p.chain ? p.blocks : 0, keep, b);
    keep = st.keep;
    s.chain_frontier = s.chain_issued;
    s.frontier_open = !keep;
    if (p.chain) s.chain_issued += st.blocks;
    s.prev_chained = p.chain;
    s.plain_inflight = keep ? !p.chain : s.plain_inflight || !p.chain;
    s.peer_inflight = keep ? p.peer : s.peer_inflight || p.peer;
    return keep;
}

/* aql.cpp PlayRun::put(): its own order rules (dependent, foreign, the frontier), then the same
 * chain_step, then the same state. */
bool played(const Pkt& p, Sim& s, const ChainBudget& b) {
    const bool dependent = p.foreign || !p.overlap || p.done || (!p.chain && s.frontier_open);
    bool ordered = dependent;
    if (p.chain && s.prev_chained && !s.plain_inflight && !p.foreign && !p.done) ordered = false;
    if (p.chain && s.peer_inflight && p.shared) ordered = true;
    const rad::aql::ChainStep st =
        rad::aql::chain_step(s.cnt, p.chain, p.chain ? p.blocks : 0, ordered, b);
    ordered = st.keep;
    if (dependent) {
        s.chain_frontier = s.chain_issued;
        s.frontier_open = !ordered;
    }
    if (p.chain) s.chain_issued += st.blocks;
    s.prev_chained = p.chain;
    s.plain_inflight = ordered ? !p.chain : s.plain_inflight || !p.chain;
    s.peer_inflight = ordered ? p.peer : s.peer_inflight || p.peer;
    return ordered;
}

/* The pass's shape (Q-CHAINMAP): runs of chained launches between plain ones, the longest 16 (the
 * MLA and HCA heads), and a collective (plain, and a barrier) every layer. */
std::vector<Pkt> pass(uint64_t blocks_per_launch, int runs = 43) {
    std::vector<Pkt> v;
    for (int i = 0; i < runs; ++i) {
        for (int k = 0; k < 16; ++k) v.push_back(Pkt{ true, blocks_per_launch });
        v.push_back(Pkt{ false, blocks_per_launch });          /* mhc_post, a break */
        for (int k = 0; k < 7; ++k) v.push_back(Pkt{ true, blocks_per_launch });
        v.push_back(Pkt{ false, blocks_per_launch, false, false, false, true });  /* the AR */
    }
    return v;
}

ChainBudget budget(uint64_t blocks, uint64_t packets) {
    ChainBudget b;
    b.blocks = blocks;
    b.packets = packets;
    return b;
}

/* The largest chained-block count the sequence reaches (what a stalled collective could find
 * announced behind it), and the largest chained-packet count. */
uint64_t worst_blocks(const std::vector<Pkt>& p, const ChainBudget& b, bool recorded) {
    Sim s;
    uint64_t worst = 0;
    for (const Pkt& q : p) {
        if (recorded) played(q, s, b); else live(q, s, b);
        if (s.cnt.blocks > worst) worst = s.cnt.blocks;
    }
    return worst;
}
uint64_t worst_packets(const std::vector<Pkt>& p, const ChainBudget& b, bool recorded) {
    Sim s;
    uint64_t worst = 0;
    for (const Pkt& q : p) {
        if (recorded) played(q, s, b); else live(q, s, b);
        if (s.cnt.packets > worst) worst = s.cnt.packets;
    }
    return worst;
}

/* The number of packets that kept the bit, on the live path. */
int kept_packets(const std::vector<Pkt>& p, const ChainBudget& b) {
    Sim s;
    int kept = 0;
    for (const Pkt& q : p) kept += live(q, s, b) ? 1 : 0;
    return kept;
}

}  // namespace

TEST(unlimited_decides_nothing) {
    const ChainBudget b;   /* both unlimited */
    ChainCount c;
    /* Every chained packet: the rule says no, whatever the run. */
    for (uint64_t i = 0; i < 5000; ++i) {
        CHECK(!rad::aql::chain_keep_barrier(c, true, 64, b));
        rad::aql::chain_count(c, true, 64, false);
    }
    CHECK_EQ(c.packets, 5000u);
    CHECK_EQ(c.blocks, 5000u * 64u);
    /* A plain packet keeps the bit and ends the run. */
    CHECK(rad::aql::chain_keep_barrier(c, false, 64, b));
    rad::aql::chain_count(c, false, 64, true);
    CHECK_EQ(c.packets, 0u);
    CHECK_EQ(c.blocks, 0u);
    /* And over a recorded pass the decisions are the order rules' alone. */
    const std::vector<Pkt> p = pass(64);
    Sim a, z;
    for (const Pkt& q : p) CHECK_EQ(live(q, a, b), played(q, z, b));
}

TEST(a_packet_budget_forces_at_the_edge_and_resets) {
    /* A run longer than any the pass has (40 chained launches, no break), so the budget is what
     * ends it. The count starts at the first launch (it keeps the bit, and the next is announced
     * behind it), so a budget of 16 lets 16 chained packets into the count and forces the 17th,
     * which then starts a new count with its own packet. */
    const ChainBudget b = budget(rad::aql::kChainUnlimited, 16);
    std::vector<Pkt> p;
    for (int i = 0; i < 40; ++i) p.push_back(Pkt{ true, 64 });
    Sim s;
    uint64_t most = 0;   /* the largest count the sequence reaches */
    for (const Pkt& q : p) {
        live(q, s, b);
        if (s.cnt.packets > most) most = s.cnt.packets;
        CHECK(s.cnt.packets <= 16);      /* the count never passes the packet budget */
    }
    CHECK_EQ(most, 16u);
    /* 40 launches: the 1st, the 17th and the 33rd keep the bit, and the last count is 8 long. */
    CHECK_EQ(kept_packets(p, b), 3);
    CHECK_EQ(s.cnt.packets, 8u);
    CHECK_EQ(s.cnt.blocks, 8u * 64u);
    /* The recorded path bounds the same sequence the same way. */
    CHECK(worst_packets(p, b, true) <= 16);
}

TEST(a_block_budget_forces_at_the_edge_and_resets) {
    /* 1024 blocks at 64 a launch: the same edge as 16 packets. The packet that would take the
     * count past the budget keeps the bit instead, so the count never passes it. */
    const ChainBudget b = budget(1024, rad::aql::kChainUnlimited);
    std::vector<Pkt> p;
    for (int i = 0; i < 40; ++i) p.push_back(Pkt{ true, 64 });
    Sim s;
    uint64_t worst = 0;
    for (const Pkt& q : p) {
        live(q, s, b);
        if (s.cnt.blocks > worst) worst = s.cnt.blocks;
        CHECK(s.cnt.blocks <= 1024);
    }
    CHECK_EQ(worst, 1024u);
    /* 40 = 16 + 16 + 8: the 1st, the 17th and the 33rd keep the bit and the last count is 8. */
    CHECK_EQ(kept_packets(p, b), 3);
    CHECK_EQ(s.cnt.blocks, 8u * 64u);
    /* The recorded path bounds the same sequence the same way. */
    CHECK(worst_blocks(p, b, true) <= 1024);
}

TEST(an_anchor_starts_the_count_with_its_own_blocks) {
    /* P0-1. A chained packet that keeps the bit does not end the count (the next chained packet
     * drops its bit behind it), so the next packet is measured against a count that already holds
     * the anchor. 16 chained packets of 64 fill a 1024-block budget; the 17th is the packet that
     * would take the count past it, so it keeps the bit (the anchor), and the packet after it is
     * measured against a count that already holds the anchor's 64: 64 + 64 is still inside the
     * budget, so it drops its bit. With the old {0, 0} reset the count would have been empty and
     * the same packet would also have dropped its bit -- the difference is what the count holds
     * afterwards, and the case an anchor past the budget isolates. */
    const ChainBudget b = budget(1024, rad::aql::kChainUnlimited);
    std::vector<Pkt> p;
    for (int i = 0; i < 17; ++i) p.push_back(Pkt{ true, 64 });
    Sim s;
    std::vector<bool> keep;
    for (const Pkt& q : p) keep.push_back(live(q, s, b));
    CHECK(!keep[15]);       /* the 16th fills the budget exactly and may drop the bit */
    CHECK(keep[16]);        /* the budget is what keeps the 17th */
    CHECK_EQ(s.cnt.blocks, 64u);      /* its own blocks (P0-1), not 0 */
    CHECK_EQ(s.cnt.packets, 1u);      /* and its own packet, not 0 */
    /* The 18th is measured against those 64: it joins. */
    std::vector<Pkt> q = p;
    q.push_back(Pkt{ true, 64 });
    Sim t;
    std::vector<bool> kq;
    for (const Pkt& r : q) kq.push_back(live(r, t, b));
    CHECK(!kq[17]);
    CHECK_EQ(t.cnt.blocks, 128u);
    CHECK_EQ(t.cnt.packets, 2u);
    /* The same through the recorded path: the same packets and the same final counts. */
    Sim z;
    for (size_t i = 0; i < q.size(); ++i) CHECK_EQ(kq[i], played(q[i], z, b));
    CHECK_EQ(t.cnt.blocks, z.cnt.blocks);
    CHECK_EQ(t.cnt.packets, z.cnt.packets);
    /* The packet alone: a chained packet is the first of a count whether or not it keeps the bit. */
    Sim u;
    CHECK(live(Pkt{ true, 64 }, u, b));
    CHECK_EQ(u.cnt.blocks, 64u);
    CHECK_EQ(u.cnt.packets, 1u);
}

TEST(an_order_forced_anchor_counts_its_own_blocks) {
    /* P0-1, the reviewer's scenario: a chained packet the ORDER rules already keep -- a completion
     * signal (dispatch), a record riding on the dispatch (PlayRun::put), a queue that moved
     * (foreign), a collective on a shared card -- is announced only once everything before it has
     * completed, so it is the next run's anchor and its own blocks go into the count. At a 64-block
     * budget a 64-block order-forced anchor leaves the count at 64, and the 64-block chained packet
     * after it keeps the bit too. With the anchor counted as zero (the callers' old
     * `chain && !keep` guard) the second packet would drop its bit and 128 blocks would be
     * announced. Both paths read both order fields, so each is checked both ways. */
    const ChainBudget b = budget(64, rad::aql::kChainUnlimited);
    for (int which = 0; which < 2; ++which) {
        /* which 0: a completion signal, the live path's reason. 1: a foreign queue, the recorded
         * path's. */
        std::vector<Pkt> p;
        p.push_back(Pkt{ false, 64 });          /* a break: the count starts empty */
        p.push_back(Pkt{ true, 64, false, which == 1, which == 0 });   /* the anchor */
        p.push_back(Pkt{ true, 64 });           /* the packet after it */
        Sim s;
        std::vector<bool> keep;
        for (const Pkt& q : p) keep.push_back(live(q, s, b));
        CHECK(keep[0]);
        CHECK(keep[1]);                 /* the anchor: the order rules keep it */
        CHECK_EQ(s.cnt.blocks, 64u);    /* its own 64 blocks, not 0 (P0-1) */
        CHECK_EQ(s.cnt.packets, 1u);
        CHECK(keep[2]);                 /* 64 + 64 > 64: the budget keeps the second too */
        CHECK_EQ(s.cnt.blocks, 64u);    /* and the second is the new anchor */
        CHECK_EQ(s.cnt.packets, 1u);
        Sim z;
        std::vector<bool> kq;
        for (const Pkt& q : p) kq.push_back(played(q, z, b));
        CHECK(kq[0]);
        CHECK(kq[1]);
        CHECK(kq[2]);
        CHECK_EQ(z.cnt.blocks, 64u);
        CHECK_EQ(z.cnt.packets, 1u);
        CHECK_EQ(keep[2], kq[2]);
    }
    /* The same with a collective on a shared card, which orders a chained packet on both paths. */
    {
        std::vector<Pkt> p;
        p.push_back(Pkt{ true, 64, false, false, false, true, true });   /* peer, shared */
        p.push_back(Pkt{ true, 64 });
        Sim s;
        CHECK(live(p[0], s, b));
        CHECK_EQ(s.cnt.blocks, 64u);
        CHECK(live(p[1], s, b));        /* 64 + 64 > 64 */
        Sim z;
        CHECK(played(p[0], z, b));
        CHECK(played(p[1], z, b));
        CHECK_EQ(z.cnt.blocks, 64u);
    }
    /* An anchor past the budget isolates the next packet on both paths as well. */
    {
        std::vector<Pkt> p;
        p.push_back(Pkt{ false, 64 });
        p.push_back(Pkt{ true, 4096, false, false, true });   /* done: order-forced, oversized */
        p.push_back(Pkt{ true, 64 });
        Sim s;
        CHECK(live(p[0], s, b));
        CHECK(live(p[1], s, b));
        CHECK_EQ(s.cnt.blocks, 4096u);
        CHECK(live(p[2], s, b));
        Sim z;
        for (size_t i = 0; i < p.size(); ++i) CHECK(played(p[i], z, b));
        CHECK_EQ(z.cnt.blocks, 64u);
    }
}

TEST(a_plain_packet_resets_the_count) {
    /* A plain packet keeps the bit and nothing chained is announced behind it: the count is 0, and
     * the next chained packet is measured from zero. */
    const ChainBudget b = budget(1000, rad::aql::kChainUnlimited);
    Sim s;
    for (int i = 0; i < 3; ++i) live(Pkt{ true, 64 }, s, b);
    CHECK_EQ(s.cnt.blocks, 192u);
    live(Pkt{ false, 512 }, s, b);                       /* a plain break, blocks it may have */
    CHECK_EQ(s.cnt.blocks, 0u);
    CHECK_EQ(s.cnt.packets, 0u);
    CHECK(live(Pkt{ true, 64 }, s, b));   /* the first packet after a break keeps the bit */
    CHECK_EQ(s.cnt.blocks, 64u);
    CHECK_EQ(s.cnt.packets, 1u);
}

TEST(an_anchor_past_the_block_budget_isolates_the_next_packet) {
    /* The reviewer's consequence: an anchor with at least the block budget leaves the count at or
     * past it, so the next chained packet keeps the bit too -- an oversized kernel runs alone. */
    const ChainBudget b = budget(1000, rad::aql::kChainUnlimited);
    for (uint64_t blocks : { 64u, 900u, 1000u, 4096u }) {
        std::vector<Pkt> p;
        p.push_back(Pkt{ false, 64 });                  /* a break: the count starts empty */
        p.push_back(Pkt{ true, blocks });               /* the anchor */
        p.push_back(Pkt{ true, 64 });                   /* the packet after it */
        Sim s;
        std::vector<bool> keep;
        for (const Pkt& q : p) keep.push_back(live(q, s, b));
        CHECK(keep[0]);
        CHECK(keep[1]);       /* the anchor: the first packet after a break */
        /* 900 + 64 is inside the budget, so only an anchor of 1000 or more isolates. */
        if (blocks >= 1000) CHECK_EQ(keep[2], 1);       /* isolated */
        else CHECK_EQ(keep[2], 0);
        Sim z;
        for (size_t i = 0; i < p.size(); ++i) CHECK_EQ(keep[i], played(p[i], z, b));
    }
    /* A single chained packet whose blocks alone exceed the budget keeps the bit: the budget is
     * what keeps it, not the packet order. */
    Sim s;
    const Pkt big{ true, 4096 };
    CHECK_EQ(live(big, s, b), 1);
    CHECK_EQ(s.cnt.blocks, 4096u);
    CHECK_EQ(live(Pkt{ true, 64 }, s, b), 1);           /* still past it */
}

TEST(a_packets_only_budget_does_not_bound_blocks) {
    /* Why select.cpp gates the chained collective on the BLOCK knob: a packet budget of 64 at 512
     * blocks a launch lets 64 of them into the count, which is 32,768 announced blocks. */
    const ChainBudget b = budget(rad::aql::kChainUnlimited, 64);
    std::vector<Pkt> p;
    for (int i = 0; i < 200; ++i) p.push_back(Pkt{ true, 512 });
    CHECK(worst_packets(p, b, false) <= 64);
    CHECK(worst_blocks(p, b, false) == 64u * 512u);
    CHECK(!rad::aql::chain_blocks_budgeted(b));
    CHECK(rad::aql::chain_blocks_budgeted(budget(64, rad::aql::kChainUnlimited)));
}

TEST(the_recorded_path_decides_as_the_live_one) {
    /* The two paths' order rules differ only where the tape, not the packet order, decides: a
     * played packet the analysis marked overlap, and one that finds the queue moved since the last
     * play (foreign, a replay-only guard the live path has no use for). Neither is the budget's
     * business, so the comparison is over the rest: the breaks, the collectives, and a record
     * riding on a dispatch. */
    const ChainBudget bs[] = { ChainBudget{}, budget(1024, rad::aql::kChainUnlimited),
                               budget(rad::aql::kChainUnlimited, 16), budget(64, 4) };
    for (const ChainBudget& b : bs) {
        std::vector<Pkt> p = pass(64);
        for (size_t i = 0; i < p.size(); ++i) p[i].done = (i % 17 == 0);
        Sim a, z;
        for (size_t i = 0; i < p.size(); ++i) {
            const bool ka = live(p[i], a, b), kz = played(p[i], z, b);
            if (ka != kz)
                std::fprintf(stderr, "  packet %zu: live %d, played %d\n", i, (int)ka, (int)kz);
            CHECK_EQ(ka, kz);
            CHECK_EQ(a.cnt.blocks, z.cnt.blocks);
            CHECK_EQ(a.cnt.packets, z.cnt.packets);
        }
    }
}

TEST(an_overlap_may_decide_differently_and_still_bounded) {
    /* The reviewer's overlap case: a chained packet the analysis marked overlap. On the live path
     * (dispatch) it keeps its bit; on the recorded path it drops it behind a chained one -- so the
     * two paths' counts differ, which is the divergence the review predicts and calls safe. What
     * both must do is keep the count inside the budget. */
    const ChainBudget bs[] = { budget(1024, rad::aql::kChainUnlimited), budget(64, 4),
                               budget(rad::aql::kChainUnlimited, 16), ChainBudget{} };
    for (const ChainBudget& b : bs) {
        for (int mode = 0; mode < 4; ++mode) {
            /* mode 0: no overlap. 1: every packet. 2: every packet after a barrier. 3: a chained
             * packet at every budget edge. */
            std::vector<Pkt> p = pass(64);
            if (mode == 1) {
                for (Pkt& q : p) q.overlap = true;
            } else if (mode == 2) {
                for (size_t i = 0; i < p.size(); ++i)
                    if (!p[i].chain) p[i].overlap = true;
            } else if (mode == 3) {
                for (size_t i = 0; i < p.size(); ++i)
                    if (p[i].chain && i % 40 == 0) p[i].overlap = true;
            }
            if (rad::aql::chain_blocks_budgeted(b))
                CHECK(worst_blocks(p, b, false) <= b.blocks);
            if (b.packets != rad::aql::kChainUnlimited)
                CHECK(worst_packets(p, b, false) <= b.packets);
            if (rad::aql::chain_blocks_budgeted(b))
                CHECK(worst_blocks(p, b, true) <= b.blocks);
            if (b.packets != rad::aql::kChainUnlimited)
                CHECK(worst_packets(p, b, true) <= b.packets);
        }
    }
    /* The concrete divergence: a chained overlap after a plain packet. */
    {
        const ChainBudget b = budget(1024, rad::aql::kChainUnlimited);
        std::vector<Pkt> p;
        p.push_back(Pkt{ true, 64 });
        p.push_back(Pkt{ false, 64 });                  /* the break */
        p.push_back(Pkt{ true, 64, true });             /* chained, overlap */
        p.push_back(Pkt{ true, 64 });
        Sim a, z;
        bool diverged = false;
        for (size_t i = 0; i < p.size(); ++i)
            if (live(p[i], a, b) != played(p[i], z, b)) diverged = true;
        CHECK(diverged);
        CHECK(worst_blocks(p, b, false) <= 1024);
        CHECK(worst_blocks(p, b, true) <= 1024);
    }
}

TEST(a_foreign_play_and_a_shared_card) {
    /* foreign: a played packet whose queue moved since this thread's last play is dependent (the
     * live path has no such state), so the recorded path keeps its bit where the live one would
     * not; shared: a collective may be running, which keeps a chained packet's bit on both. */
    const ChainBudget b = budget(1024, rad::aql::kChainUnlimited);
    {
        std::vector<Pkt> p;
        for (int i = 0; i < 6; ++i) p.push_back(Pkt{ true, 64 });
        Sim s;
        for (size_t i = 0; i < p.size(); ++i) {
            const bool keep = live(p[i], s, b);
            CHECK_EQ(keep, i == 0);      /* only the first keeps the bit */
        }
        /* The same sequence with the queue moved at packet 3: the recorded path orders it. */
        std::vector<Pkt> q = p;
        for (size_t i = 0; i < q.size(); ++i) q[i].foreign = (i == 3);
        Sim z;
        bool ordered_at_3 = false;
        for (size_t i = 0; i < q.size(); ++i)
            if (i == 3) ordered_at_3 = played(q[i], z, b);
        CHECK(ordered_at_3);
        CHECK(worst_blocks(q, b, true) <= 1024);
    }
    {
        /* A collective on a shared card: every packet is a peer's, and while one may be running a
         * chained packet keeps its bit, so nothing is ever announced behind one. */
        std::vector<Pkt> p;
        for (int i = 0; i < 6; ++i) p.push_back(Pkt{ true, 64, false, false, false, true, true });
        Sim s;
        for (const Pkt& q : p) CHECK(live(q, s, b));
        CHECK_EQ(worst_blocks(p, b, false), 64u);   /* one packet's blocks, never two */
    }
}

TEST(the_knobs_read_once_and_unset_is_unlimited) {
    const char* names[] = { "RADIANCE_CHAIN_BUDGET_BLOCKS", "RADIANCE_CHAIN_BUDGET_PACKETS" };
    std::string saved[2];
    bool had[2];
    for (int i = 0; i < 2; ++i) {
        const char* e = std::getenv(names[i]);
        had[i] = e != nullptr;
        if (had[i]) saved[i] = e;
        ::unsetenv(names[i]);
    }
    ChainBudget b = rad::aql::chain_budget_from_env();
    CHECK_EQ(b.blocks, rad::aql::kChainUnlimited);
    CHECK_EQ(b.packets, rad::aql::kChainUnlimited);
    CHECK(!rad::aql::chain_budget_finite(b));
    ::setenv(names[0], "0", 1);                         /* 0 is rejected, not unlimited-by-fiat */
    b = rad::aql::chain_budget_from_env();
    CHECK_EQ(b.blocks, rad::aql::kChainUnlimited);
    ::setenv(names[0], "4096", 1);
    ::setenv(names[1], "64", 1);
    b = rad::aql::chain_budget_from_env();
    CHECK_EQ(b.blocks, 4096u);
    CHECK_EQ(b.packets, 64u);
    CHECK(rad::aql::chain_budget_finite(b));
    /* The malformed knobs the review names: each is unlimited, never a small or wrapped budget. */
    const char* bad[] = { "many", "-1", "-5", "+7", " 8", "8 ", "1e3", "0x10", "12x",
                          "18446744073709551616" };   /* ERANGE */
    for (const char* v : bad) {
        ::setenv(names[0], v, 1);
        b = rad::aql::chain_budget_from_env();
        if (b.blocks != rad::aql::kChainUnlimited)
            std::fprintf(stderr, "  '%s' parsed as %llu\n", v, (unsigned long long)b.blocks);
        CHECK_EQ(b.blocks, rad::aql::kChainUnlimited);
        CHECK_EQ(b.packets, 64u);                       /* the other knob is untouched */
    }
    ::setenv(names[0], "18446744073709551615", 1);      /* UINT64_MAX: saturates, unlimited */
    b = rad::aql::chain_budget_from_env();
    CHECK_EQ(b.blocks, rad::aql::kChainUnlimited);
    for (int i = 0; i < 2; ++i) {
        if (had[i]) ::setenv(names[i], saved[i].c_str(), 1);
        else ::unsetenv(names[i]);
    }
}

TEST(the_knobs_print_unlimited) {
    char buf[32];
    rad::aql::chain_budget_print(buf, sizeof buf, rad::aql::kChainUnlimited);
    CHECK(std::string(buf) == "unlimited");
    rad::aql::chain_budget_print(buf, sizeof buf, 64);
    CHECK(std::string(buf) == "64");
}

TEST(the_pass_at_three_packet_budgets) {
    /* The worst case the map allows: every launch 64 blocks (its stated 1-64 range). The pass's own
     * longest run is 16 launches, so a budget of 16 packets or more never bites here; what the
     * budget bounds is any run, which is what a pass with more rows chained (the map's next
     * candidates) would have. */
    const uint64_t budgets[] = { 16, 64, 256 };
    for (uint64_t n : budgets) {
        const ChainBudget b = budget(rad::aql::kChainUnlimited, n);
        const std::vector<Pkt> p = pass(64);
        const uint64_t worst = worst_blocks(p, b, false);
        std::fprintf(stderr, "  packets=%llu: worst %llu chained blocks in the count\n",
                     (unsigned long long)n, (unsigned long long)worst);
        CHECK(worst <= 16 * 64);         /* 16 launches a run, all of them chained */
        CHECK(worst <= n * 64);          /* and never past the budget's own bound */
    }
    /* A pass with nothing but chained launches: the budget is the only bound. */
    for (uint64_t n : budgets) {
        const ChainBudget b = budget(rad::aql::kChainUnlimited, n);
        std::vector<Pkt> p;
        for (int i = 0; i < 2089; ++i) p.push_back(Pkt{ true, 64 });
        Sim s;
        uint64_t worst = 0;
        for (const Pkt& q : p) {
            live(q, s, b);
            if (s.cnt.blocks > worst) worst = s.cnt.blocks;
            CHECK(s.cnt.packets <= n);
        }
        std::fprintf(stderr, "  packets=%llu, no breaks: worst %llu chained blocks\n",
                     (unsigned long long)n, (unsigned long long)worst);
        CHECK(worst <= n * 64);
        CHECK(worst > (n - 1) * 64);
    }
}

TEST(a_decode_pass_at_the_recommended_block_budgets) {
    /* The report's launch map for one decode pass: 2,089 launches of 1-64 blocks, ~130 of them
     * collectives, the longest chained run 16. A packet budget of 64 or 256 at 64 blocks a launch
     * lets 4,096 or 16,384 blocks into the count; a BLOCK budget of 64/128/256 bounds the count to
     * itself, which for the map's own runs means every packet past the first keeps its bit. */
    const uint64_t budgets[] = { 64, 128, 256 };
    for (uint64_t n : budgets) {
        const ChainBudget b = budget(n, rad::aql::kChainUnlimited);
        const std::vector<Pkt> p = pass(64);            /* 43 layers, the pass's shape */
        const uint64_t worst = worst_blocks(p, b, false);
        std::fprintf(stderr, "  blocks=%llu: worst chained blocks in the count %llu\n",
                     (unsigned long long)n, (unsigned long long)worst);
        CHECK(worst <= n);
        /* The recorded path bounds the same sequence the same way. */
        CHECK(worst_blocks(p, b, true) <= n);
    }
    /* And what the packet budgets announce on the same pass, for contrast. */
    for (uint64_t n : { 64u, 256u }) {
        const ChainBudget b = budget(rad::aql::kChainUnlimited, n);
        const uint64_t worst = worst_blocks(pass(64), b, false);
        std::fprintf(stderr, "  packets=%llu (no block budget): worst %llu chained blocks\n",
                     (unsigned long long)n, (unsigned long long)worst);
        CHECK(worst > n);              /* the packet count does not bound the blocks */
    }
}

RAD_TEST_MAIN()
