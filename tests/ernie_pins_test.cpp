/* ernie_pins_test.cpp -- the ERNIE row-band rules and their env pins hold to their documented values.
 *
 * A pin is diagnostic: unset (or empty) it must leave today's kernel choice, set it must give the pinned choice. The rules and the pin parsing are plain
 * functions (libr4d/r4d_ernie_pins.h, arch/ernie55/ernie55_pins.h) that the launchers call, so a band edge cannot move without this test seeing it.
 * Each case lists the shipped bound first (the value an unset variable has), the rows either side of it, then the pinned forms. */
#include "rad_test.h"
#include "r4d_ernie_pins.h"
#include "ernie55_pins.h"
#include "ernie55_lp_plan.h"
#include <cstdlib>
#include <string>

namespace {
namespace P = r4d_ernie::pin;
namespace A = ernie55::pin;
namespace L = ernie55::lp;

struct Env {   /* sets a variable for one scope */
    std::string name;
    Env(const char* n, const char* v) : name(n) { if (v) setenv(n, v, 1); else unsetenv(n); }
    ~Env() { unsetenv(name.c_str()); }
};
}  // namespace

TEST(parse_unset_and_empty_give_the_default_a_value_gives_itself) {
    unsetenv("R4D_PIN_TEST");
    CHECK_EQ(P::from_env("R4D_PIN_TEST", 7), 7);
    { Env e("R4D_PIN_TEST", ""); CHECK_EQ(P::from_env("R4D_PIN_TEST", 7), 7); }
    { Env e("R4D_PIN_TEST", "0"); CHECK_EQ(P::from_env("R4D_PIN_TEST", 7), 0); }
    { Env e("R4D_PIN_TEST", "12"); CHECK_EQ(P::from_env("R4D_PIN_TEST", 7), 12); }
}

TEST(hca_union_attention_takes_the_split_kv_decode_kernel_up_to_4_rows_unless_set) {
    /* row identity: the decode and the wide kernel compute the same bits for a row (hca512_part / hca512_merge), so the fast decode kernel stays the rule */
    CHECK_EQ(P::kHcaDecodeMax, 4);
    for (int rows : {1, 2, 3, 4}) CHECK(P::hca_decode(rows, P::kHcaDecodeMax));
    for (int rows : {5, 8, 16, 43, 129}) CHECK(!P::hca_decode(rows, P::kHcaDecodeMax));
    for (int rows : {1, 5, 129}) CHECK(!P::hca_decode(rows, 0));       /* =0: every step on the wide kernel */
    for (int rows : {1, 5, 16}) CHECK(P::hca_decode(rows, 16));         /* =16: every 1..16-row step on the decode kernel */
}

TEST(hca_wo_a_decode_kernel_is_up_to_16_rows_unless_pinned) {
    CHECK_EQ(P::kHcaWoADecodeMax, 16);
    CHECK(P::woa_decode(16, P::kHcaWoADecodeMax));
    CHECK(!P::woa_decode(17, P::kHcaWoADecodeMax));
    CHECK(P::woa_decode(129, 65535));
    CHECK(!P::woa_decode(1, 0));
}

TEST(mhc_pre_collapse_takes_the_many_row_form_for_every_row_count_unless_set) {
    CHECK_EQ(P::kMhcDecodeRows, 0);
    for (int rows : {1, 2, 3, 4, 129}) CHECK(!P::mhc_decode(rows, P::kMhcDecodeRows));
    for (int rows : {1, 2, 3}) CHECK(P::mhc_decode(rows, 4));           /* =4: the old rule */
    for (int rows : {4, 5, 64}) CHECK(!P::mhc_decode(rows, 4));
    for (int rows : {1, 4, 129}) CHECK(!P::mhc_decode(rows, 0));        /* =0: every step on the many-row form */
}

TEST(mla_indexer_logits_two_tile_form_is_up_to_4_rows_unless_pinned) {
    CHECK_EQ(P::kMlaIdxlSmallMax, 4);
    CHECK(P::idxl_small(4, P::kMlaIdxlSmallMax));
    CHECK(!P::idxl_small(5, P::kMlaIdxlSmallMax));
    CHECK(!P::idxl_small(1, 0));
}

TEST(mla_projection_rows_a_block_follow_the_step_unless_pinned_to_one) {
    CHECK_EQ(P::kMlaProjRows, 0);
    const int want[][2] = {{1, 1}, {2, 2}, {3, 2}, {4, 4}, {7, 4}, {8, 8}, {15, 8}, {16, 16}, {100, 16}};
    for (auto& w : want) CHECK_EQ(P::mla_proj_rows(w[0], P::kMlaProjRows), w[1]);
    for (auto& w : want) CHECK_EQ(P::mla_proj_rows(w[0], 1), 1);        /* =1: one row a block for every step */
    for (auto& w : want) CHECK_EQ(P::mla_proj_rows(w[0], 5), w[1]);     /* any other value is the rule */
}

TEST(mla_sparse_attention_takes_the_cooperative_kernel_up_to_8_rows_unless_set) {
    /* row identity: the cooperative and the wave kernel compute the same bits (mla_part / the partition fold), so the cooperative decode kernel stays the rule */
    CHECK_EQ(P::kMlaCoopMax, 8);
    CHECK(P::mla_coop(8, 64, P::kMlaCoopMax));
    CHECK(!P::mla_coop(9, 64, P::kMlaCoopMax));
    CHECK(!P::mla_coop(8, 63, P::kMlaCoopMax));
    CHECK(!P::mla_coop(1, 4096, 0));                                    /* =0: every step on the wave kernel */
}

TEST(fp8a8_generic_default_keeps_the_matvec_to_8_rows_and_ernie_pins_0) {
    CHECK_EQ(P::f8a8_mvm_max(nullptr), 8);                                /* generic default: other models use this kernel */
    CHECK_EQ(P::f8a8_mvm_max(""), 8);
    CHECK(P::f8a8_mvm(1, P::f8a8_mvm_max(nullptr)));
    CHECK_EQ(P::f8a8_mvm_max("0"), 0);
    CHECK_EQ(P::f8a8_mvm_max("4"), 4);
    CHECK_EQ(P::f8a8_mvm_max("64"), 8);                                  /* the matvec is declared for M <= 8: larger values are clamped */
    CHECK(P::f8a8_mvm(8, 8));
    CHECK(!P::f8a8_mvm(9, 8));
    CHECK(!P::f8a8_mvm(1, 0));
}

TEST(moe_mxfp4_small_pin_is_0_the_rule_unless_set) {
    CHECK_EQ(P::kMoeMxSmallPin, 0);
    Env e("R4D_MOE_MX_SMALL_PIN", nullptr);
    CHECK_EQ(P::from_env("R4D_MOE_MX_SMALL_PIN", P::kMoeMxSmallPin), 0);
    Env f("R4D_MOE_MX_SMALL_PIN", "2");
    CHECK_EQ(P::from_env("R4D_MOE_MX_SMALL_PIN", P::kMoeMxSmallPin), 2);
}

TEST(pair_vec_parser_retired_but_kept_for_old_scripts) {   /* gemm_nt_f32_pair reads no variable (row identity) */
    CHECK_EQ(P::pair_vec_max(nullptr), 8);
    CHECK_EQ(P::pair_vec_max(""), 8);
    CHECK_EQ(P::pair_vec_max("65535"), 65535);
    CHECK_EQ(P::pair_vec_max("99999999"), 65535);                       /* clamped to the launcher's row limit */
    CHECK_EQ(P::pair_vec_max("-3"), 0);
    CHECK_EQ(P::pair_vec_max("0"), 0);
    for (long rows : {1L, 2L, 8L}) CHECK(P::pair_vec(rows, P::pair_vec_max(nullptr)));
    for (long rows : {9L, 17L, 43L, 129L, 2048L}) CHECK(!P::pair_vec(rows, P::pair_vec_max(nullptr)));
    for (long rows : {1L, 9L, 129L, 2048L, 65535L}) CHECK(P::pair_vec(rows, P::pair_vec_max("65535")));
}

TEST(plugin_a16_activation_path_is_off_unless_set_up_to_8) {
    CHECK_EQ(A::a16_max(nullptr), 0);                                    /* row identity: fp8a8 for every row */
    CHECK_EQ(A::a16_max(""), 0);
    CHECK(!A::use_a16(true, 1, A::a16_max(nullptr), true));
    CHECK_EQ(A::a16_max("0"), 0);
    CHECK_EQ(A::a16_max("3"), 3);
    CHECK_EQ(A::a16_max("64"), 8);                                       /* clamped: the fp8a16f32 ops are declared for M <= 8 */
    CHECK_EQ(A::a16_max("-5"), 0);
    for (int64_t rows : {1, 4, 8}) CHECK(A::use_a16(true, rows, A::a16_max("8"), true));
    for (int64_t rows : {9, 64}) CHECK(!A::use_a16(true, rows, A::a16_max("8"), true));
    CHECK(!A::use_a16(true, 1, A::a16_max("0"), true));                  /* =0: every row on the fp8a8 path */
    CHECK(!A::use_a16(false, 1, 8, true));                               /* a non-fp8 weight has no a16 form */
    CHECK(!A::use_a16(true, 1, 8, false));                               /* nor does an op declared without one */
}

TEST(plugin_router_one_row_step_is_fused_unless_split_is_pinned) {
    CHECK(!A::router_split(nullptr));
    CHECK(!A::router_split(""));
    CHECK(!A::router_split("0"));
    CHECK(A::router_split("1"));
    CHECK(A::router_split("yes"));
    CHECK(A::router_fused(1, true, A::router_split(nullptr)));
    CHECK(!A::router_fused(2, true, false));
    CHECK(!A::router_fused(1, false, false));
    CHECK(!A::router_fused(1, true, A::router_split("1")));
}

TEST(plugin_vha_takes_the_reduce_path_for_every_step_unless_set) {
    CHECK_EQ(A::vha_dec_cap(nullptr), 0);
    CHECK_EQ(A::vha_dec_cap(""), 0);
    CHECK_EQ(A::vha_dec_cap("0"), 0);
    CHECK_EQ(A::vha_dec_cap("32"), 32);
    CHECK_EQ(A::vha_dec_cap("-1"), 0);
}


TEST(the_combined_schedule_only_cuts_a_step_in_the_row_identical_bands) {
    /* The combined indexer split + collectives overlap runs its pieces at T/2 rows and a straddling
     * rank's indexer again at as few as one, so it may only cut a step whose every op is row
     * identical: the row-identical bands (the drafter in the file or a depth requested, or
     * ERNIE_ROW_IDENTITY=1) are exactly that, and the previous bands are not (a16 8 sends a piece of
     * <= 8 rows to the bf16 GEMV, mhc 4 a straddling rank's < 4-row tail to the decode form). */
    CHECK(A::row_identity_on(nullptr, false, 0) == false);
    CHECK(A::a16_max(nullptr, false) > 0);          /* previous bands: a row-dependent projection form */
    CHECK(P::mhc_decode(1, A::kMhcDecodeRowsPrev)); /* ...and a row-dependent mHC form */
    CHECK(A::row_identity_on("1", false, 0));
    CHECK_EQ(A::a16_max(nullptr, true), 0);         /* row-identical: every count on one form */
    CHECK_EQ(A::kMhcDecodeRowsRowId, 0);
    CHECK(!P::mhc_decode(1, 0));
    CHECK(A::row_identity_on(nullptr, true, 0));    /* a drafter in the file turns it on by itself */
    CHECK(A::row_identity_on(nullptr, false, 7));   /* and so does a requested speculative depth */
    /* the bands no mode moves are row identical either way, so the HCA and MLA pieces are safe */
    CHECK(P::hca_decode(1, P::kHcaDecodeMax));
    CHECK(P::mla_coop(1, 128, P::kMlaCoopMax));
}

RAD_TEST_MAIN()

TEST(the_plugin_declares_its_fp8a8_matvec_bound_per_op_and_sets_no_environment) {
    /* each fp8a8f32 op carries mvm_max: 0 in the row-identical bands (the WMMA forms for every row count), 8 in the previous bands; no process state, no setenv */
    unsetenv("R4D_F8A8_MVM_MAX");
    bool ov = true;
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared(nullptr, true, &ov), 0);
    CHECK(!ov);
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared(nullptr, false, &ov), 8);   /* a non-drafter file at depth 0: the previous bands, legitimately 8 */
    CHECK(!ov);
    CHECK(getenv("R4D_F8A8_MVM_MAX") == nullptr);                        /* the plugin exports nothing */
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared("", true, &ov), 0);          /* empty = unset */
    CHECK(!ov);
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared("8", true, &ov), 8);        /* a diagnostic override is read and reported */
    CHECK(ov);
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared("64", true, &ov), 8);       /* clamped to the matvec's ceiling */
    CHECK_EQ(ernie55::pin::f8a8_mvm_declared("-3", false, &ov), 0);
    CHECK(!ernie55::pin::f8a8_mvm_refused(0, true));                     /* declared 0 in the row-identical bands: fine */
    CHECK(!ernie55::pin::f8a8_mvm_refused(8, false));                    /* the previous bands (non-drafter file, depth 0): 8 is the rule, not refused */
    CHECK(ernie55::pin::f8a8_mvm_refused(8, true));                      /* a nonzero bound in the row-identical bands: refused */
    CHECK(ernie55::pin::f8a8_mvm_refused(1, true));
    /* the launcher: a declared bound wins over the generic one, an absent one (negative) leaves the generic bound; the ceiling clamps */
    CHECK_EQ(P::f8a8_mvm_bound(0, 8), 0);
    CHECK_EQ(P::f8a8_mvm_bound(-1, 8), 8);
    CHECK_EQ(P::f8a8_mvm_bound(-1, 3), 3);
    CHECK_EQ(P::f8a8_mvm_bound(64, 0), 8);
    CHECK_EQ(P::f8a8_mvm_bound(4, 8), 4);
}

TEST(row_bands_follow_speculation_unless_overridden) {
    /* the declared decision: the drafter in the file or a requested depth turns row identity on; ERNIE_ROW_IDENTITY overrides both ways */
    CHECK(!A::row_identity_on(nullptr, false, 0));
    CHECK(A::row_identity_on(nullptr, true, 0));
    CHECK(A::row_identity_on(nullptr, false, 7));
    CHECK(A::row_identity_on("", false, 3));
    CHECK(A::row_identity_on("1", false, 0));
    CHECK(!A::row_identity_on("0", true, 7));
    /* the bands of each mode (an explicit value wins in both) */
    CHECK_EQ(A::a16_max(nullptr, false), 8);
    CHECK_EQ(A::a16_max(nullptr, true), 0);
    CHECK_EQ(A::a16_max("3", false), 3);
    CHECK_EQ(A::a16_max("0", false), 0);
    CHECK_EQ(A::vha_dec_cap(nullptr, false), 8);
    CHECK_EQ(A::vha_dec_cap(nullptr, true), 0);
    CHECK_EQ(A::vha_dec_cap("32", true), 32);
    for (int64_t rows : {1, 4, 8}) CHECK(A::use_a16(true, rows, A::a16_max(nullptr, false), true));   /* previous mode: the bf16 GEMV up to 8 rows, as before */
    for (int64_t rows : {9, 64}) CHECK(!A::use_a16(true, rows, A::a16_max(nullptr, false), true));
    /* the log's copies of the libr4d bands that no mode moves */
    CHECK_EQ(A::kHcaDecodeMaxLog, P::kHcaDecodeMax);
    CHECK_EQ(A::kMlaCoopMaxLog, P::kMlaCoopMax);
    CHECK_EQ(A::kMhcDecodeRowsRowId, P::kMhcDecodeRows);   /* libr4d's own default is the row-identical value */
    CHECK_EQ(A::kF8a8MvmPrev, P::kF8a8MvmMax);             /* and the generic matvec bound is the previous one */
}

TEST(process_pins_name_both_variables_in_both_modes_and_an_explicit_value_wins) {
    const char* names[] = {"R4D_F8A8_MVM_MAX", "R4D_MHC_DECODE_ROWS"};   /* the plugin exports only the second; the first is a declared op parameter and stays untouched */
    for (int mode = 0; mode < 2; ++mode) {
        for (const char* n : names) unsetenv(n);
        A::export_process_pins(mode == 1);
        CHECK_EQ(A::env_int("R4D_F8A8_MVM_MAX", -1), -1);
        CHECK_EQ(A::env_int("R4D_MHC_DECODE_ROWS", -1), mode ? A::kMhcDecodeRowsRowId : A::kMhcDecodeRowsPrev);
    }
    setenv("R4D_MHC_DECODE_ROWS", "4", 1);
    A::export_process_pins(true);
    CHECK_EQ(A::env_int("R4D_MHC_DECODE_ROWS", -1), 4);
    for (const char* n : names) unsetenv(n);
}

TEST(an_empty_band_variable_is_overwritten_by_the_export_like_an_unset_one) {
    for (const char* n : {"R4D_F8A8_MVM_MAX", "R4D_MHC_DECODE_ROWS"}) setenv(n, "", 1);
    A::export_process_pins(false);
    CHECK_EQ(A::env_int("R4D_MHC_DECODE_ROWS", -1), A::kMhcDecodeRowsPrev);   /* what libr4d will use (4), and what the log prints */
    CHECK_EQ(A::env_int("R4D_F8A8_MVM_MAX", -1), -1);                         /* untouched (empty reads as unset) */
    for (const char* n : {"R4D_F8A8_MVM_MAX", "R4D_MHC_DECODE_ROWS"}) unsetenv(n);
}

TEST(lp_plan_one_piece_when_the_staging_holds_every_sequence) {
    /* world 2, bs 64, w2p 12, lp_cap 1024; seq0 ctx 100 (row at pos 99), seq1 ctx 50 (row at pos 49).
     * bnd0 = min(ceil(100/2)=50, 1*12=12) = 12; bnd1 = min(ceil(50/2)=25, 12) = 12; sum = 24; the
     * running rounded sum 64 never exceeds lp_cap 1024, so one piece {0, 2, min(1024, round_up(24,64)=64)}. */
    int32_t used[2] = {100, 50}, posh[2] = {99, 49};
    std::vector<L::Piece> p;
    CHECK(L::plan(2, 64, 12, 1024, 2, 2, used, posh, &p) == nullptr);
    REQUIRE_EQ(p.size(), (size_t)1);
    CHECK_EQ(p[0].r0, 0); CHECK_EQ(p[0].n, 2); CHECK_EQ(p[0].cap, 64);
}

TEST(lp_plan_splits_into_pieces_when_the_bound_exceeds_the_staging) {
    /* world 2, bs 64, w2p 12, lp_cap 64; six 1-row seqs each ctx 100 (pos 99) -> bnd 12 each. The
     * rounded running sum hits 128 > 64 at the 6th row, so it cuts after 5 rows: {0,5,round_up(60,64)=64},
     * then the last row {5,1,min(64,round_up(12,64)=64)=64}. */
    int32_t used[6] = {100, 100, 100, 100, 100, 100}, posh[6] = {99, 99, 99, 99, 99, 99};
    std::vector<L::Piece> p;
    CHECK(L::plan(2, 64, 12, 64, 6, 6, used, posh, &p) == nullptr);
    REQUIRE_EQ(p.size(), (size_t)2);
    CHECK_EQ(p[0].r0, 0); CHECK_EQ(p[0].n, 5); CHECK_EQ(p[0].cap, 64);
    CHECK_EQ(p[1].r0, 5); CHECK_EQ(p[1].n, 1); CHECK_EQ(p[1].cap, 64);
}

TEST(lp_plan_refuses_rows_that_do_not_match_the_context) {
    /* rows = ctx - posh[r] must be >= 1 and fit the step: posh 0 gives 100 rows for a 2-row step. */
    int32_t used[2] = {100, 50}, bad[2] = {0, 49}, posh[2] = {99, 49};
    std::vector<L::Piece> p;
    const char* e = L::plan(2, 64, 12, 1024, 2, 2, used, bad, &p);
    CHECK(e != nullptr);
    CHECK(std::string(e) == "ernie55 latent partition: a sequence's rows do not match its context length");
    /* a null mirror fails first, with the mirrors message */
    e = L::plan(2, 64, 12, 1024, 2, 2, nullptr, posh, &p);
    CHECK(e != nullptr);
    CHECK(std::string(e) == "ernie55 latent partition needs the host seqused and positions mirrors");
}

TEST(lp_key_is_nonzero_differs_from_off_and_tracks_the_plan) {
    /* plan 1: one piece {0, 2, 64} (see lp_plan_one_piece_when_the_staging_holds_every_sequence). */
    int32_t used[2] = {100, 50}, posh[2] = {99, 49};
    std::vector<L::Piece> p;
    CHECK(L::plan(2, 64, 12, 1024, 2, 2, used, posh, &p) == nullptr);
    const uint64_t k = L::key(p);
    CHECK(k != 0);
    CHECK(k != L::kOffKey);
    std::vector<L::Piece> q = p;                                   /* an equal plan gives an equal key */
    CHECK_EQ(L::key(q), k);
    q = p; q[0].cap = 128; CHECK(L::key(q) != k);                 /* a different cap changes the key */
    q = p; q[0].n = 3;     CHECK(L::key(q) != k);                 /* a different n changes the key */
    q = p; q.push_back({2, 1, 64}); CHECK(L::key(q) != k);        /* a different piece count changes the key */
}

TEST(lp_plan_refuses_a_sequence_with_no_row_left_without_reading_past_the_positions) {
    /* review reproducer: seq0 ctx 2 at pos 0 takes both rows of a 2-row step, so seq1 has no
     * row: the planner must refuse before it reads posh[2] (an ASan build caught the old loop reading it). */
    int32_t used[2] = {2, 1}, posh[2] = {0, 1};
    std::vector<L::Piece> p;
    const char* e = L::plan(2, 64, 12, 1024, 2, 2, used, posh, &p);
    CHECK(e != nullptr);
    CHECK(std::string(e) == "ernie55 latent partition: a sequence's rows do not match its context length");
}

TEST(lp_key_tracks_each_piece_start_and_the_piece_order) {
    const std::vector<L::Piece> a = {{0, 5, 64}, {5, 1, 64}};
    std::vector<L::Piece> q = a;
    q[1].r0 = 4; CHECK(L::key(q) != L::key(a));                          /* r0 alone */
    q = {{5, 1, 64}, {0, 5, 64}}; CHECK(L::key(q) != L::key(a));          /* the same pieces in the other order */
}

TEST(lp_pass_key_routes_prefill_live_off_constant_and_on_by_the_plan) {
    int32_t used[6] = {100, 100, 100, 100, 100, 100}, posh[6] = {99, 99, 99, 99, 99, 99};
    /* prefill or mixed: live, switch on or off, valid plan or not */
    CHECK_EQ(L::pass_key(true, false, false, 2, 64, 12, 64, 6, 6, used, posh), (uint64_t)0);
    CHECK_EQ(L::pass_key(true, true, true, 2, 64, 12, 64, 6, 6, used, posh), (uint64_t)0);
    /* switch off, or a pass step() plans nothing for: the one constant, whatever the mirrors hold */
    CHECK_EQ(L::pass_key(false, false, true, 2, 64, 12, 64, 6, 6, used, posh), L::kOffKey);
    CHECK_EQ(L::pass_key(false, false, false, 2, 64, 12, 64, 6, 6, nullptr, nullptr), L::kOffKey);
    CHECK_EQ(L::pass_key(false, true, false, 2, 64, 12, 64, 6, 6, used, posh), L::kOffKey);
    /* on: the plan's key; a failing plan is live */
    std::vector<L::Piece> p;
    CHECK(L::plan(2, 64, 12, 64, 6, 6, used, posh, &p) == nullptr);
    CHECK_EQ(L::pass_key(false, true, true, 2, 64, 12, 64, 6, 6, used, posh), L::key(p));
    CHECK_EQ(L::pass_key(false, true, true, 2, 64, 12, 64, 6, 6, nullptr, posh), (uint64_t)0);
    /* two decode passes with the same scalar shape (6 rows, 6 sequences) but different contexts plan different
     * launches -- 2 pieces vs 1 (all contexts 10: bnd 5 each, 30 rows of staging fit one 64-row segment) -- so
     * their keys differ and neither replays the other's counts */
    int32_t used2[6] = {10, 10, 10, 10, 10, 10}, posh2[6] = {9, 9, 9, 9, 9, 9};
    std::vector<L::Piece> p2;
    CHECK(L::plan(2, 64, 12, 64, 6, 6, used2, posh2, &p2) == nullptr);
    CHECK_EQ(p2.size(), (size_t)1);
    CHECK_EQ(p.size(), (size_t)2);
    CHECK(L::pass_key(false, true, true, 2, 64, 12, 64, 6, 6, used2, posh2) != L::pass_key(false, true, true, 2, 64, 12, 64, 6, 6, used, posh));
}

TEST(lp_bucket_is_the_smallest_power_of_two_of_at_least_256_in_whole_blocks) {
    /* the shape of a recorded cap: a power of two, 256 at the minimum, a whole number of blocks (the
     * staging is [world * cap / bs, 1, bs, R], so a cap that is not a multiple of bs leaves the last
     * stage row short and the attention would read past it) */
    CHECK_EQ(L::bucket(1, 64), 256);
    CHECK_EQ(L::bucket(255, 64), 256);
    CHECK_EQ(L::bucket(256, 64), 256);
    CHECK_EQ(L::bucket(257, 64), 512);
    CHECK_EQ(L::bucket(1000, 64), 1024);
    CHECK_EQ(L::bucket(1024, 64), 1024);
    CHECK_EQ(L::bucket(1025, 64), 2048);
    /* a block that is not a power of two: the bucket is still a whole number of blocks */
    CHECK_EQ(L::bucket(1, 3) % 3, 0);
    CHECK(L::bucket(1, 3) >= 256);
    CHECK_EQ(L::bucket(1000, 3), 1026);   /* 1024 is not a multiple of 3: the next one is */
    /* the clamp: never past the absolute maximum the piece can need (its rows times the slot width) */
    CHECK_EQ(L::bucket(1000, 8, 64), 64);       /* 8 rows * 12 = 96 -> the max, in whole blocks */
    CHECK_EQ(L::bucket(17408, 17408, 64), 17408);   /* 2176 * 8: already a whole number of blocks */
    CHECK_EQ(L::bucket(17409, 17409, 64), 17408 + 64);   /* one row past it */
}

TEST(lp_plan_records_a_bucketed_cap_that_covers_the_exact_need_and_fits_the_staging) {
    /* world 8, block 64, w2p 2176 (the shipped widths), one 1-row sequence: the exact cap is
     * round_up(ceil(ctx / 8), 64) and moves every 512 tokens of context; the recorded cap is its
     * bucket, so it is constant inside a band, never below the exact need, never past the piece's
     * absolute maximum (1 * 2176) or the staging bound, and always a whole number of blocks. */
    const int64_t bs = 64, w2p = 2176, lp_cap = 1 << 20;
    for (int64_t ctx = 1; ctx <= 40000; ctx += 3) {
        int32_t used[1] = {(int32_t)ctx}, posh[1] = {(int32_t)(ctx - 1)};
        std::vector<L::Piece> p;
        REQUIRE(L::plan(8, bs, w2p, lp_cap, 1, 1, used, posh, &p) == nullptr);
        REQUIRE_EQ(p.size(), (size_t)1);
        const int64_t exact = (std::min((ctx + 7) / 8, w2p) + bs - 1) / bs * bs;
        CHECK_EQ(p[0].cap, std::min(L::cap_bound(lp_cap, bs), L::bucket(exact, w2p, bs)));
        CHECK_EQ(p[0].cap % bs, 0);
        CHECK(p[0].cap >= exact);      /* the bucket is never below the need it stands in for */
        CHECK(p[0].cap <= w2p);        /* ... and never past the piece's absolute maximum */
    }
    /* a piece of several sequences is clamped to its own rows * W: six 1-row sequences of ctx 10 at
     * w2p 12 have the exact cap round_up(6 * 5, 64) = 64, and the bucket of 64 is 256, past the
     * piece's maximum 6 * 12 = 72, so the cap is 72 rounded up to a block = 128. */
    int32_t used[6] = {10, 10, 10, 10, 10, 10}, posh[6] = {9, 9, 9, 9, 9, 9};
    std::vector<L::Piece> p;
    CHECK(L::plan(2, 64, 12, 1024, 6, 6, used, posh, &p) == nullptr);
    REQUIRE_EQ(p.size(), (size_t)1);
    CHECK_EQ(p[0].cap, 128);
    /* the same step with a 64-row staging bound: the buffers are at the bound itself (cap_bound(64) = 64,
     * whole blocks -- no power-of-two step) and the piece's exact need is min(64, round_up(72, 64)) = 64, so
     * the cap is clamped from the piece's own bucket (128) down to the bound */
    CHECK(L::plan(2, 64, 12, 64, 6, 6, used, posh, &p) == nullptr);
    REQUIRE_EQ(p.size(), (size_t)1);
    CHECK_EQ(p[0].cap, 64);
    CHECK_EQ(L::cap_bound(64, 64), 64);            /* the bound is not rounded up to a power of two */
    CHECK_EQ(p[0].cap, std::min<int64_t>(L::cap_bound(64, 64), L::bucket(64, 6 * 12, 64)));
    CHECK(p[0].cap >= 64);                         /* ... and it still covers the piece's exact need */
}

TEST(lp_plan_piece_cap_is_the_bucket_clamped_to_the_bound_the_gather_is_declared_at) {
    /* The declare bug this pins: the latent all_gather is declared with the staging bound,
     * lp::cap_bound(lp_cap, bs) -- the same expression lp_send / lp_stage are sized at -- and the plan must
     * never issue a piece past it. The bound is the EXACT bound (one sequence's per-owner bound in whole
     * blocks), NOT a power-of-two bucket of it, so the staging holds no rows a piece cannot name. At the
     * production geometry (world 8, block 64, max-model-len 1M) the exact bound is 131136 rows (ceil(1M / 8)
     * + 64, already a whole number of blocks) and cap_bound is that same 131136, where the old rule rounded
     * it up to the 262144 bucket and staged 2x the rows.
     * The batch here makes one piece of 121 one-row sequences whose exact need is 131100 rows (120 *
     * ceil(8736 / 8) = 131040, plus ceil(480 / 8) = 60), which rounds to 131136 and so is not cut (the cut
     * needs the rounded running sum above the exact bound). 121 rows * 2176 is past the bucket, so the
     * rows * W2p clamp does not hold the cap down: the bucket of the 131136-row need is 262144, past the
     * bound, so the cap is the bound itself. */
    const int64_t bs = 64, w2p = 2176, lp_cap = 131136;              /* the production exact bound at world 8 */
    enum { NS = 121 };
    int32_t used[NS], posh[NS];
    for (int i = 0; i < 120; ++i) { used[i] = 8736; posh[i] = 8735; }  /* bnd = 1092 each */
    used[120] = 480; posh[120] = 479;                                 /* bnd = 60: the exact need is 131100 */
    std::vector<L::Piece> p;
    REQUIRE(L::plan(8, bs, w2p, lp_cap, NS, NS, used, posh, &p) == nullptr);
    REQUIRE_EQ(p.size(), (size_t)1);
    CHECK_EQ(p[0].r0, 0);
    CHECK_EQ(p[0].n, NS);
    CHECK_EQ(p[0].cap, lp_cap);                    /* the exact bound: the 262144 bucket is clamped to it */
    CHECK(p[0].cap >= 131100);                     /* ... and it still covers the piece's exact need */
    CHECK(p[0].cap <= L::cap_bound(lp_cap, bs));   /* ... and it fits what the staging buffers hold */
    /* the helper relationship the plugin's declaration uses: the bound is the exact one, so a piece whose
     * bucket would pass it is issued at the bound and never past the declared numel range */
    CHECK_EQ(L::cap_bound(lp_cap, bs), lp_cap);
    CHECK(L::bucket(131136, bs) > L::cap_bound(lp_cap, bs));   /* the bucket really is past the bound here */
}

TEST(lp_key_is_constant_across_the_contexts_of_one_bucket_and_changes_across_buckets) {
    /* The review's reproducer: world 8, block 64, w2p 2176, one 1-row sequence. The exact cap
     * round_up(ceil(ctx / 8), 64) moves every 512 tokens of context, so a key over it re-records the
     * pass every 512 tokens; the bucketed key is constant over the whole first band (ctx 1..2048,
     * cap 256) and moves only when the exact need crosses into the next power of two. */
    const int64_t lp_cap = 1 << 20;
    int32_t used[1], posh[1];
    auto key_at = [&](int64_t ctx) {
        used[0] = (int32_t)ctx; posh[0] = (int32_t)(ctx - 1);
        return L::pass_key(false, true, true, 8, 64, 2176, lp_cap, 1, 1, used, posh);
    };
    auto exact_at = [](int64_t ctx) { return ((ctx + 7) / 8 + 63) / 64 * 64; };
    /* the exact need really does move inside the band the key holds still (the test has teeth) */
    CHECK(exact_at(1024) != exact_at(1536));
    CHECK(exact_at(1536) != exact_at(2048));
    const uint64_t k256 = key_at(1);
    for (int64_t ctx = 1; ctx <= 2048; ++ctx) CHECK_EQ(key_at(ctx), k256);
    /* ... and the key changes at every band edge, then holds across the next band */
    const uint64_t k512 = key_at(4096);
    CHECK(k512 != k256);
    for (int64_t ctx = 2049; ctx <= 4096; ++ctx) CHECK_EQ(key_at(ctx), k512);
    const uint64_t k1024 = key_at(8192);
    CHECK(k1024 != k512);
    for (int64_t ctx = 4097; ctx <= 8192; ++ctx) CHECK_EQ(key_at(ctx), k1024);
    const uint64_t k2048 = key_at(16384);
    CHECK(k2048 != k1024);
    for (int64_t ctx = 8193; ctx <= 16384; ++ctx) CHECK_EQ(key_at(ctx), k2048);
    /* the clamp's own band: past rows * W = 2176 the exact need stops growing, so the key is fixed */
    const uint64_t kmax = key_at(16385);
    CHECK(kmax != k2048);
    for (int64_t ctx = 16385; ctx <= 40000; ctx += 7) CHECK_EQ(key_at(ctx), kmax);
    /* the bound's own band: at the production bound (world 8, block 64, lp_cap 131136) a piece of 100 one-row
     * sequences has an exact need in (65536, 131072] for every ctx in 8736..8800, so its cap is the 131072
     * bucket throughout and the key holds while the exact need moves -- the last band below the bound. */
    const int64_t lp_cap_p = 131136;
    int32_t u100[100], p100[100];
    auto key100 = [&](int64_t ctx) {
        for (int i = 0; i < 100; ++i) { u100[i] = (int32_t)ctx; p100[i] = (int32_t)(ctx - 1); }
        return L::pass_key(false, true, true, 8, 64, 2176, lp_cap_p, 100, 100, u100, p100);
    };
    const uint64_t k131072 = key100(8736);
    for (int64_t ctx = 8737; ctx <= 8800; ++ctx) CHECK_EQ(key100(ctx), k131072);
    /* ... and the exact need really does move inside it (the test has teeth) */
    const int64_t sum100 = 100 * ((8736 + 7) / 8), sum100b = 100 * ((8800 + 7) / 8);
    CHECK((sum100 + 63) / 64 * 64 != (sum100b + 63) / 64 * 64);
    /* the same step at a different world (the exact need's divisor) is a different plan */
    used[0] = 4096; posh[0] = 4095;
    CHECK(L::pass_key(false, true, true, 4, 64, 2176, lp_cap, 1, 1, used, posh) != k512);
}
