/* ar_slot_sizing_test.cpp -- the all-reduce scratch slot rule (libr4d/r4d_ar_shards.h), host only.
 *
 * An instance's slots are sized once, in build() (r4d_ar_entry.hip), from the declared message bound
 * alone: RadInitFn is not told which row resolved. The default rule gives every slot a whole
 * message, which the one-shots and the gathers need and the two-shot families do not. Under
 * R4D_AR_SLOT_SIZING=shard the rule sizes a slot for the largest need of the two-shot families that
 * can serve the instance (the plain exact two-shot's two shards, the coded two-shot's two regions
 * where the coded wire could be selected, the tiered-int8 wire's two images), except where a
 * one-shot or a full-message op is bound to the instance -- at or below the width's one-shot bound,
 * at world 2, above the two-shot's own bound, or when an init announced the whole message (the
 * gather rows do) -- and never below the largest message the one-shot can still serve.
 *
 * What is checked, for every (world, dtype, bound) of a spread that includes the production bounds
 * (2048 rows x {2048, 4096, 6144, 8192} at eight ranks) and the bounds the review found broken:
 *   - the families' needs, by their own formulas and again by a longhand restatement of the layouts;
 *   - the shard-sized slot holds each family's need wherever that family has a row, on the shard
 *     branch and on the full-message branch alike (the gap the review showed: the check used to be
 *     skipped whenever the slot was the message);
 *   - it holds what an op announced, whatever the family maximum is, and the announcement itself
 *     never exceeds the message (the clamp that keeps the cache from missing on every op);
 *   - it is the whole message wherever the rule must keep the old sizing, and it is exactly the old
 *     value when the switch is off (byte-identical allocations);
 *   - the rule never returns less than the announced need;
 *   - the cache's instance count for a declared sequence of ops: one per key with the switch off
 *     (today's behaviour, whatever the bounds), and the announced-need rule with it on.
 *
 * The families' formulas are the ones the launchers check against the same slot (r4d_ar_shards.h
 * restates the coded region and the tiered-int8 group; the entry's refusals are the audit that the
 * rule and the launchers agree). No HIP, no card: this is the rule the card applies. */
#include "rad_test.h"

#include "r4d_ar_shards.h"
#include "r4d_args.h"   // r4d_ar_esize: the dtype codes' element size

#include <cstdio>
#include <vector>

namespace {

/* The bounds the rule is held to: the decode and prefill messages of a 5120-wide residual at 2048
 * rows, the one-shot band edges, the two-shot's own upper bound, and a spread of powers and
 * non-powers past them. 32 and 8200 are the review's: 32 elements are one tiered-int8 group (whose
 * wire is 38 bytes, more than the 64-byte message), 8200 an odd 16-byte word count at two ranks. */
const long long kBounds[] = {
    32, 64, 128, 1000, 8192, 8193, 8200, 65536, 262144, 1048576, 2097152,
    2048LL * 2048, 2048LL * 4096, 2048LL * 6144, 2048LL * 8192,
    1LL << 24, 1LL << 28, (1LL << 28) + 1, 1LL << 29,
};
const int kDtypes[] = { 0, 1, 2 };   /* bf16, fp16, fp32 (r4d_ar_dtype_code) */

long slot(int world, int esize, long long bound, int sizing, long announced, bool coded) {
    return r4d_ar_slot_bytes(world, esize, bound, sizing, announced, coded, nullptr);
}

/* The families' needs at a bound, by their own formulas. A family that has no row at a width has no
 * need there: the plain and tiered-int8 two-shots start at three ranks, the coded two-shot at four
 * (the two-rank coded push is the one-shot's, whose need is the message plus a 128th, applied by
 * build() and not by this rule). */
struct Need {
    long full, plain, coded, ti8, family;
};
Need needs(int world, int esize, long long bound, bool coded_possible) {
    const long n16 = (long)(bound * esize / 16);
    Need n{};
    n.full = r4d_ar_slot_need_full(bound, esize);
    n.plain = world >= 3 ? r4d_ar_slot_need_twoshot(n16, world, nullptr) : 0;
    n.coded = world >= 4 ? r4d_ar_slot_need_coded(n16, world) : 0;
    n.ti8 = world >= 3 ? r4d_ar_slot_need_ti8(bound, world) : 0;
    n.family = world >= 3 ? r4d_ar_slot_need_twoshot_max(bound, esize, world, coded_possible,
                                                         nullptr)
                          : n.full;
    return n;
}

/* The same needs written out longhand from the layouts, without calling a sizing helper: the plain
 * two-shot's even shards, the coded region (12 dwords, a base word a group of eight, the raw shadow,
 * padded to 16 and the whole to 256) and the tiered-int8 wire (38 bytes a 32-element group, each
 * image padded to a word). A disagreement means the helper and this restatement differ, so one of
 * them is wrong; the helpers are what the card runs, so the restatement is the check. */
Need longhand(int world, int esize, long long bound) {
    const long n16 = (long)(bound * esize / 16);
    Need n{};
    n.full = (long)((bound * esize + 15) / 16);
    n.plain = world >= 3 ? 2 * ((n16 + world - 1) / world) : 0;
    if (world >= 4) {
        const long SL = n16 / world;
        const long shadow = (12 * SL + SL / 8 + 15) / 16 * 16;
        const long region = (shadow + 16 * SL + 255) / 256 * 256;
        n.coded = 2 * ((region + 15) / 16);
    }
    if (world >= 3) {
        const long groups = (long)((bound + 31) / 32);
        const long shard = (groups + world - 1) / world;
        n.ti8 = 2 * ((shard * 38 + 15) / 16);
    }
    n.family = n.full;   /* filled by the caller, which knows the coded arm */
    return n;
}

/* Whether the rule takes the shard branch here: a width with two-shot rows, above the one-shot's
 * bound, at or below the two-shot's own bound, and nothing announced that needs the whole message. */
bool shard_branch(int world, long long bound, long family, long full) {
    return world >= 3 && bound > r4d_ar_oneshot_max_elems(world) &&
           bound <= (long long)R4D_AR_SHARDS_WIDE_MAX_ELEMS && family < full;
}

/* Whether the plain / tiered-int8 / coded two-shot has a row that could serve this bound at all:
 * above the one-shot's bound (the selector's band edge), and for the tiered-int8 wire a 16-bit
 * dtype. The slot must hold the family's need wherever this is true, on either branch. */
bool plain_row(int world, long long bound) {
    return world >= 3 && bound > r4d_ar_oneshot_max_elems(world) &&
           bound <= (long long)R4D_AR_SHARDS_WIDE_MAX_ELEMS;
}

TEST(coded_possible_matches_the_row_table) {
    /* The row table, written out: the coded two-shot is the four-rank lane form (r4d_rows.cpp's
     * ar_twoshot_4rank_exact_lane, world 4) and the eight-rank wire inside ar_twoshot_8rank_exact
     * (world 8, R4D_AR8_CODED), both bf16 (r4d_ar_twoshot_coded_ok). No coded two-shot at two or
     * three ranks. The table is [world][dtype][environment]. */
    static const bool kCoded[4][3][2] = {
        { { 0, 0 }, { 0, 0 }, { 0, 0 } },   /* world 2: the one-shot's coded push, not this wire */
        { { 0, 0 }, { 0, 0 }, { 0, 0 } },   /* world 3: no coded two-shot row */
        { { 1, 1 }, { 0, 0 }, { 0, 0 } },   /* world 4: the lane form codes by default */
        { { 0, 1 }, { 0, 0 }, { 0, 0 } },   /* world 8: only under R4D_AR8_CODED */
    };
    const int worlds[4] = { 2, 3, 4, 8 };
    for (int wi = 0; wi < 4; ++wi)
        for (int dt = 0; dt < 3; ++dt)
            for (int env = 0; env <= 1; ++env)
                CHECK(r4d_ar_coded_possible(worlds[wi], dt, env != 0) ==
                      (kCoded[wi][dt][env] != 0));
}

TEST(family_formulas_match_a_longhand_restatement) {
    for (int world : { 3, 4, 8 }) {
        for (int dt : kDtypes) {
            const int esize = r4d_ar_esize(dt);
            for (long long bound : kBounds) {
                for (int coded = 0; coded <= 1; ++coded) {
                    const bool cp = r4d_ar_coded_possible(world, dt, coded != 0);
                    const Need a = needs(world, esize, bound, cp);
                    const Need b = longhand(world, esize, bound);
                    CHECK(a.full == b.full);
                    if (world >= 3) {
                        CHECK(a.plain == b.plain);
                        CHECK(a.ti8 == b.ti8);
                    }
                    if (world >= 4) CHECK(a.coded == b.coded);
                }
            }
        }
    }
}

TEST(shard_slot_holds_every_family) {
    for (int world : { 2, 3, 4, 8 }) {
        for (int dt : kDtypes) {
            const int esize = r4d_ar_esize(dt);
            for (long long bound : kBounds) {
                for (int coded = 0; coded <= 1; ++coded) {
                    const bool cp = r4d_ar_coded_possible(world, dt, coded != 0);
                    const Need n = needs(world, esize, bound, cp);
                    /* What the plain all-reduce announces: the two-shot maximum, clamped to the
                     * message exactly as ar_init clamps it. */
                    long announced = n.family;
                    if (announced > n.full) announced = n.full;
                    const long s = slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, announced,
                                        cp);
                    CHECK(s % 16 == 0);
                    CHECK(s <= n.full * 16);   /* never larger than the old sizing */
                    /* The announcement always fits: the rule may not return less than it. */
                    CHECK(s / 16 >= announced);
                    if (!shard_branch(world, bound, n.family, n.full)) {
                        CHECK(s == n.full * 16);
                    }
                    /* The family checks are NOT skipped on the full-message branch: a family with a
                     * row here must fit whatever the slot turned out to be. This is the gap the
                     * review showed -- the checks used to sit behind the shard branch. */
                    if (plain_row(world, bound)) {
                        CHECK(s / 16 >= n.plain);
                        if (dt != 2) CHECK(s / 16 >= n.ti8);
                        if (cp) CHECK(s / 16 >= n.coded);
                        CHECK(s / 16 >= n.family);
                    }
                    if (shard_branch(world, bound, n.family, n.full)) CHECK(s < n.full * 16);
                }
            }
        }
    }
}

TEST(the_announced_need_never_exceeds_the_message) {
    /* The review's triggers, where the raw family formula is larger than the message: the clamp is
     * load-bearing, not decorative. */
    CHECK(2 * r4d_ar_shard_max_bound(1025, 2, nullptr) > 1025);      /* world 2, odd n16 */
    CHECK(r4d_ar_slot_need_coded(8, 4) > 8);                          /* world 4, tiny bound */
    CHECK(r4d_ar_slot_need_ti8(32, 8) > 4);                           /* 32 elements, ti8 */
    for (int world : { 2, 3, 4, 8 }) {
        for (int dt : kDtypes) {
            const int esize = r4d_ar_esize(dt);
            for (long long bound : kBounds) {
                for (int coded = 0; coded <= 1; ++coded) {
                    const bool cp = r4d_ar_coded_possible(world, dt, coded != 0);
                    const long full16 = r4d_ar_slot_need_full(bound, esize);
                    const long a =
                        r4d_ar_slot_need_twoshot_max(bound, esize, world, cp, nullptr);
                    CHECK(a <= full16);
                    /* And the slot it sizes holds it, on both branches. */
                    const long s = slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, a, cp);
                    CHECK(s / 16 >= a);
                    CHECK(s <= full16 * 16);
                }
            }
        }
    }
}

TEST(shard_slot_is_the_announced_need_when_it_is_the_largest) {
    for (int world : { 3, 4, 8 }) {
        for (long long bound : kBounds) {
            const int esize = 2;
            const Need n = needs(world, esize, bound, false);
            /* An announced need between the family maximum and the message: the slot holds it. */
            long announced = n.family + 1;
            if (announced < n.full) {
                const long s = slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, announced, false);
                CHECK(s / 16 >= announced);
                CHECK(s / 16 >= n.family);
            }
            /* The whole message announced: the old sizing, exactly. */
            const long full = slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, n.full, true);
            CHECK(full == n.full * 16);
            CHECK(full == slot(world, esize, bound, R4D_AR_SLOT_SIZING_FULL, 0, false));
        }
    }
}

TEST(full_sizing_is_byte_identical) {
    for (int world : { 2, 3, 4, 8 }) {
        for (int dt : kDtypes) {
            const int esize = r4d_ar_esize(dt);
            for (long long bound : kBounds) {
                /* Unset and `full` are the same rule; the switch's own value is not read here, so
                 * this is what build() computed before the switch existed. */
                const long want = (long)((bound * esize + 15) / 16) * 16;
                CHECK(slot(world, esize, bound, R4D_AR_SLOT_SIZING_FULL, 0, false) == want);
                CHECK(slot(world, esize, bound, R4D_AR_SLOT_SIZING_FULL, 12345, true) == want);
            }
        }
    }
}

TEST(full_where_the_old_rule_must_hold) {
    for (int dt : kDtypes) {
        const int esize = r4d_ar_esize(dt);
        for (long long bound : kBounds) {
            /* World 2: one peer, one-shot transport, the fused writes' pack buffer. */
            const Need n2 = needs(2, esize, bound, true);
            CHECK(slot(2, esize, bound, R4D_AR_SLOT_SIZING_SHARD, 0, true) == n2.full * 16);
            for (int world : { 3, 4, 8 }) {
                const long cap = r4d_ar_oneshot_max_elems(world);
                if (bound <= cap) {
                    /* At or below the width's one-shot bound the one-shot row is what resolves. */
                    const Need n = needs(world, esize, bound, false);
                    CHECK(slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, 0, false) ==
                          n.full * 16);
                } else if (bound > (long long)R4D_AR_SHARDS_WIDE_MAX_ELEMS) {
                    /* Above the two-shot's bound no two-shot row resolves: the one-shot alone. */
                    const Need n = needs(world, esize, bound, false);
                    CHECK(slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, 0, false) ==
                          n.full * 16);
                } else {
                    /* Above it the shard sizing applies, and is strictly smaller than the message
                     * for every family the rule takes the maximum over. */
                    const Need n = needs(world, esize, bound, false);
                    const long s = slot(world, esize, bound, R4D_AR_SLOT_SIZING_SHARD, n.family,
                                        false);
                    CHECK(s < n.full * 16);
                    /* ... but never below what the one-shot can still serve on this instance: the
                     * review's reproducer (eight ranks, bound 16384, an 8192-element one-shot). */
                    const long one = r4d_ar_slot_need_full(
                        bound < cap ? bound : cap, esize);
                    CHECK(s / 16 >= one);
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ the cache's instance count
 *
 * build() needs a card, so the count is checked against a model of acquire() and build() that uses
 * the production rule and the production fit test (r4d_ar_slot_bytes, r4d_ar_slot_fits) and nothing
 * else: the model's only claim is that the lookup's filter and the slot's size decide the count, and
 * both are the shipped functions. What it cannot show is that release() preserves declaration order
 * (it erases in order, r4d_ar_entry.hip) or that the rendezvous is symmetric; those are read, not
 * run. */
struct Op {
    int      world, esize, kind;   /* kind 0: the plain all-reduce, 1: a gather / fused one-shot */
    long long numel;
};

long op_full16(const Op& o) { return r4d_ar_slot_need_full(o.numel, o.esize); }

/* What ar_init announces (r4d_ar_entry.hip): nothing with the switch off, the whole message at world
 * 2 and for a full-message op, the two-shot maximum elsewhere, never more than the message. */
long op_announced(const Op& o, int sizing, bool coded_env) {
    if (sizing != R4D_AR_SLOT_SIZING_SHARD) return 0;
    const long full16 = op_full16(o);
    if (o.kind == 1 || o.world == 2) return full16;
    const bool cp = r4d_ar_coded_possible(o.world, o.esize == 2 ? 0 : 2, coded_env);
    long a = r4d_ar_slot_need_twoshot_max(o.numel, o.esize, o.world, cp, nullptr);
    return a > full16 ? full16 : a;
}

/* The slot build() gives that op's instance, in 16-byte words. The two-rank coded push only enlarges
 * a world-2 slot, which is the message anyway, so leaving it out cannot change a count. */
long op_slot16(const Op& o, int sizing, bool coded_env) {
    const bool cp = r4d_ar_coded_possible(o.world, o.esize == 2 ? 0 : 2, coded_env);
    return r4d_ar_slot_bytes(o.world, o.esize, o.numel, sizing, op_announced(o, sizing, coded_env),
                             cp, nullptr) /
           16;
}

struct ModelInst {
    int  world, esize;
    long long numel;
    long slot16;
};

/* The number of instances the declared sequence builds, and the slot each op lands on. */
int model_instances(const std::vector<Op>& ops, int sizing, bool coded_env,
                    std::vector<long>* chosen = nullptr) {
    std::vector<ModelInst> cache;
    int built = 0;
    for (const Op& o : ops) {
        const long need = op_announced(o, sizing, coded_env);
        ModelInst* hit = nullptr;
        for (ModelInst& m : cache)
            if (m.world == o.world && m.esize == o.esize && m.numel == o.numel &&
                r4d_ar_slot_fits(sizing, m.slot16, need)) {
                hit = &m;
                break;
            }
        if (!hit) {
            cache.push_back(ModelInst{ o.world, o.esize, o.numel,
                                       op_slot16(o, sizing, coded_env) });
            hit = &cache.back();
            ++built;
        }
        if (chosen) chosen->push_back(hit->slot16);
    }
    return built;
}

TEST(instance_count_is_unchanged_with_the_switch_off) {
    /* A declared sequence over the review's triggers and the sibling case: two ranks with an odd word
     * count and a tiny bound, four ranks at a bound the coded region's padding outgrows, eight ranks
     * below 32 elements, three ranks, the one-shot reproducer (a bound above the one-shot's, a
     * smaller launch under it), and a gather sharing an all-reduce's key. */
    const std::vector<Op> ops = {
        { 2, 4, 0, 8200 }, { 2, 4, 0, 8200 },          /* odd n16 at world 2 */
        { 2, 2, 0, 1000 }, { 2, 2, 0, 1000 }, { 2, 2, 0, 1000 },
        { 4, 2, 0, 128 }, { 4, 2, 0, 128 },            /* coded padding at a tiny bound */
        { 4, 2, 0, 1000 },
        { 8, 2, 0, 32 }, { 8, 2, 0, 32 },              /* one ti8 group */
        { 3, 2, 0, 1000 }, { 3, 2, 0, 1000 },
        { 8, 2, 0, 16384 }, { 8, 2, 0, 16384 },        /* the one-shot reproducer */
        { 8, 2, 0, 1048576 }, { 8, 2, 0, 1048576 },    /* the all-reduce first ... */
        { 8, 2, 1, 1048576 },                          /* ... then the gather on its key */
    };
    int keys = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
        bool seen = false;
        for (size_t j = 0; j < i; ++j)
            seen = seen || (ops[j].world == ops[i].world && ops[j].esize == ops[i].esize &&
                            ops[j].numel == ops[i].numel);
        if (!seen) ++keys;
    }

    std::vector<long> off, on;
    const int n_off = model_instances(ops, R4D_AR_SLOT_SIZING_FULL, false, &off);
    const int n_on = model_instances(ops, R4D_AR_SLOT_SIZING_SHARD, false, &on);

    /* Off: one instance a key, exactly as before the switch -- no announcement can miss. */
    CHECK(n_off == keys);
    for (size_t i = 0; i < ops.size(); ++i)
        CHECK(off[i] >= op_full16(ops[i]));   /* every op's whole message fits */

    /* On: the same, plus the one sibling the gather's whole-message announcement needs. */
    CHECK(n_on == keys + 1);
    for (size_t i = 0; i < ops.size(); ++i)
        CHECK(on[i] >= op_announced(ops[i], R4D_AR_SLOT_SIZING_SHARD, false));

    /* The switch is what makes the difference, and it is the announcement alone: the same sequence
     * with every op announcing the message (the gather's class) is one instance a key either way. */
    std::vector<Op> all_full = ops;
    for (Op& o : all_full) o.kind = 1;
    CHECK(model_instances(all_full, R4D_AR_SLOT_SIZING_SHARD, false) == keys);
    CHECK(model_instances(all_full, R4D_AR_SLOT_SIZING_FULL, false) == keys);
}

TEST(the_fit_test_is_the_pre_switch_lookup_with_the_switch_off) {
    for (int sizing : { R4D_AR_SLOT_SIZING_FULL, R4D_AR_SLOT_SIZING_SHARD }) {
        for (long slot16 : { 0L, 1L, 8L, 1024L }) {
            for (long announced : { 0L, 1L, 8L, 1024L, 4096L }) {
                const bool want = sizing == R4D_AR_SLOT_SIZING_FULL || slot16 >= announced;
                CHECK(r4d_ar_slot_fits(sizing, slot16, announced) == want);
            }
        }
    }
}

TEST(production_geometry_saves_three_quarters) {
    /* The production bounds (2048 rows of a 5120-wide residual at eight ranks, bf16), 16 slots an
     * instance, and the pack buffer the old rule allocated at every width (build's locpack: half the
     * slot, a sixteenth for the scales and a page) -- the totals the startup line reports. */
    const long long bounds[] = { 2048LL * 2048, 2048LL * 4096, 2048LL * 6144, 2048LL * 8192 };
    long long now = 0, full = 0;
    for (long long bound : bounds) {
        const Need n = needs(8, 2, bound, false);
        const long s = slot(8, 2, bound, R4D_AR_SLOT_SIZING_SHARD, n.family, false);
        const long f = n.full * 16;
        now += 16LL * s;                       /* the shard rule: no pack buffer at eight ranks */
        full += 16LL * f + (f / 2 + f / 16 + 4096);
        std::printf("ar_slot: bound %8lld elements: slot %7ld B (%.1f MiB) against %7ld B (%.1f MiB)"
                    " plus a %.1f MiB pack buffer\n",
                    bound, s, s / 1048576.0, f, f / 1048576.0, (f / 2 + f / 16 + 4096) / 1048576.0);
    }
    std::printf("ar_slot: per rank %.1f MiB -> %.1f MiB (%.0f%% saved)\n",
                full / 1048576.0, now / 1048576.0, 100.0 * (1.0 - (double)now / full));
    CHECK(now < full);
    CHECK(now * 4 <= full);   /* at least three quarters */
}

}  // namespace

RAD_TEST_MAIN()
