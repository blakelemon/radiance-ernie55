#pragma once
/* r4d_chain_groups.h -- which of the rows this packet adds to the chain table are chained.
 *
 * `rad_kernel_chain` (r4d_rows.cpp) answers for the rows production chains: the list branch
 * ernie55-cand4 shipped, reproduced there verbatim. The rows the CHAIN3A / CHAIN3B / CHAINBUDGET
 * packets added are NOT in that list; each is here, tagged with the group a card run can turn on,
 * and answers "chained" only where its group is enabled.
 *
 * R4D_CHAIN_GROUPS is a comma-separated list of group names (unset or empty: no group, so exactly
 * the production rows chain). It is read once per process, here, so every rank of a run and every
 * replay of a recorded pass decide the same way -- the engine's answer and the launcher's `chain`
 * parameter are the same predicate by construction (core/plugin/select.cpp sets the parameter from
 * this answer, and every launcher takes its chained entry only where that parameter is set), so a
 * row that is off answers "not chained" AND launches the plain kernel.
 *
 * The groups, and the rows each adds (the packet's names):
 *   small   packet CHAIN3A's single-launch chain breakers of a decode pass
 *   attn    the large attention kernels: the HCA union attention (both rows) and the MLA sparse
 *           attention
 *   idx     the indexer logits and the DSA selection (the single-block kernel and the nine-launch
 *           multi-block protocol)
 *   dspark  the drafter's DSpark attention
 *   ar8     the eight-rank two-shot exact all-reduce -- which ALSO needs a finite chained-work BLOCK
 *           budget (RADIANCE_CHAIN_BUDGET_BLOCKS, core/device/chain_budget.h): the entry launches
 *           the plain kernel without one (libr4d/r4d_ar_entry.hip), so the group alone chains
 *           nothing
 *   gateq   the two-operand gate . x -> quantise (fusion; the fused quant op is off by default)
 *   all     every group above
 *
 * A name that is not one of these is warned about once and ignored, so a typo cannot silently
 * enable everything (an empty list is the default, not "all").
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace r4d_chain_groups {

enum Group : unsigned {
    kSmall = 1u, kAttn = 2u, kIdx = 4u, kDspark = 8u, kAr8 = 16u, kGateq = 32u,
    kAll   = kSmall | kAttn | kIdx | kDspark | kAr8 | kGateq,
};

struct Row { const char* name; unsigned group; };

/* Every row the chain table gained after the production list, with its group. */
inline constexpr Row kRows[] = {
    /* small (packet CHAIN3A) */
    { "mhc_post_bf16",              kSmall },
    { "ernie_situ_mul_bf16",        kSmall },
    { "situ_mul_quant_fp8_bf16",    kSmall },
    { "ernie_mhc_head_bf16",        kSmall },
    { "ernie_multimax_f32",         kSmall },
    { "ernie_row_req_i32",          kSmall },
    { "cast_f32_bf16",              kSmall },
    { "ernie_mhc_stream_mean_bf16", kSmall },
    /* attn (packet CHAIN3B) */
    { "ernie_hca_union_attn_bf16",         kAttn },
    { "ernie_hca_union_attn_origin_bf16",  kAttn },
    { "ernie_mla_sparse_attn_bf16",        kAttn },
    /* idx (packet CHAIN3B) */
    { "ernie_idx_logits_e4m3",      kIdx },
    { "ernie_dsa_select_f32",       kIdx },
    /* dspark (packet CHAIN3B) */
    { "ernie_hca_dspark_attn_bf16", kDspark },
    /* ar8 (packet CHAINBUDGET; also needs the block budget) */
    { "ar_twoshot_8rank_exact",     kAr8 },
    /* gateq (packet FUSE2; the fused quant op is off by default) */
    { "gate_quant_fp8",             kGateq },
};

struct GroupName { const char* name; unsigned group; };
inline constexpr GroupName kGroupNames[] = {
    { "small", kSmall }, { "attn", kAttn }, { "idx", kIdx }, { "dspark", kDspark },
    { "ar8", kAr8 },     { "gateq", kGateq }, { "all", kAll },
};

/* The group bit of a row name, 0 for a row that is not one of this packet's (the production list
 * is answered from r4d_rows.cpp's own table). */
inline unsigned row_group(const char* name) {
    if (!name) return 0;
    for (const Row& r : kRows)
        if (std::strcmp(r.name, name) == 0) return r.group;
    return 0;
}

/* The enabled set, read once. Unset, empty, or only unknown names: no group (the production rows
 * alone). One line per process, where the set is first asked for -- the engine asks at plugin load,
 * before it prints "chained launches", so the line lands in the startup block. */
inline unsigned enabled_mask() {
    static const unsigned mask = [] {
        unsigned m = 0;
        const char* e = std::getenv("R4D_CHAIN_GROUPS");
        if (e && *e) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s", e);
            for (char* tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ",")) {
                /* A token is a group name; spaces around one are the shell's, not the list's. */
                while (*tok == ' ') ++tok;
                char* end = tok + std::strlen(tok);
                while (end > tok && end[-1] == ' ') *--end = 0;
                if (!*tok) continue;
                bool hit = false;
                for (const GroupName& g : kGroupNames)
                    if (std::strcmp(g.name, tok) == 0) { m |= g.group; hit = true; break; }
                if (!hit)
                    std::fprintf(stderr, "r4d: R4D_CHAIN_GROUPS: '%s' is not a chain group "
                                         "(small, attn, idx, dspark, ar8, gateq, all); ignored\n",
                                 tok);
            }
        }
        char names[128] = "";
        for (const GroupName& g : kGroupNames) {
            if (g.group == kAll || !(m & g.group)) continue;
            if (*names) std::strncat(names, ",", sizeof names - std::strlen(names) - 1);
            std::strncat(names, g.name, sizeof names - std::strlen(names) - 1);
        }
        std::fprintf(stderr, "r4d: chain groups: %s\n", *names ? names : "(none: production rows)");
        return m;
    }();
    return mask;
}

/* Whether a row answers "chained" to the engine (and therefore launches its chained entry). */
inline bool row_enabled(const char* name) {
    const unsigned g = row_group(name);
    return g != 0 && (enabled_mask() & g) != 0;
}

}  // namespace r4d_chain_groups
