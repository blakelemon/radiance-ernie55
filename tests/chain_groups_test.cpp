/* chain_groups_test.cpp -- which rows rad_kernel_chain answers "chained" for (R4D_CHAIN_GROUPS).
 *
 * The chain table has two halves: the rows production chains (the list branch ernie55-cand4
 * shipped, verbatim in libr4d/r4d_rows.cpp) and the rows packets CHAIN3A / CHAIN3B / CHAINBUDGET
 * added, each behind a group in libr4d/r4d_chain_groups.h. This checks the answer, not the
 * kernels: the plugin is dlopen'd for its row table and every row is asked.
 *
 *   - with R4D_CHAIN_GROUPS unset the rows answering "chained" are EXACTLY production's list, no
 *     more and no fewer (the candidate must not change what a default run chains);
 *   - each group adds exactly its own rows, and only those;
 *   - "all" adds every group's rows;
 *   - an unknown name is ignored (the set stays production's), never treated as "all".
 *
 * The set is read once per process (r4d_chain_groups.h), so each configuration is a fork of this
 * one: the child sets the variable, dlopens, asks and leaves; the parent reports. No card is
 * touched -- the row table is host code -- but the plugin is a HIP library, so the test needs the
 * HIP runtime to load (RAD_HIP_FOUND, as the other libr4d tests).
 *
 * The plugin's path is NOT a command-line argument: argv belongs to the harness, which reads case
 * name patterns from it (rad_test.h), so a path there would select no case at all. It is found the
 * way the other host tests find the shipped libraries -- $RADIANCE_HOME/kernels/libr4d.so, or
 * $RAD_TESTPLUGIN_HOME -- and the ctest entry sets RADIANCE_HOME (tests/CMakeLists.txt).
 */
#include "rad_test.h"
#include "rad_abi.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "libr4d/r4d_chain_groups.h"

namespace {

/* The rows production chains: the kChained list of branch ernie55-cand4, in the file's order.
 * A row added to the production list must be added here too (and to the plugin's), or the unset
 * case below fails -- which is the point. */
const char* const kProd[] = {
    /* the two host twins rad_kernel_chain answers for outside kChained (kChainedHostTwins), in production too */
    "ar_hc_write_host", "ar_gather_hc_write_host",
    "gemm_w4a8_nt_m64", "gelu_mul_quant_i8", "gelu_mul_quant_i8g", "qkv_norm_rope_bf16",
    "qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store_bf16",
    "attn_decode_h256_gqa2_i8", "attn_decode_h256_gqa2_bf16kv",
    "attn_qrow_decode_h256_gqa2_i8", "attn_qrow_decode_h256_gqa2_bf16kv",
    "attn_qrow_tree_decode_h256_gqa2_i8", "attn_qrow_tree_decode_h256_gqa2_bf16kv",
    "ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8_4rank",
    "ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_bf16",
    "ar_mhc_post_collapse_rmsnorm_4rank", "ar_mhc_post_collapse_rmsnorm_4rank_ti8",
    "ar_mhc_post_4rank", "ar_mhc_post_4rank_ti8",
    "attn_qrow_h512_gqa2_i8kv", "attn_qrow_h512_gqa2_bf16kv",
    "attn_qrow_h512_gqa4_i8kv", "attn_qrow_h512_gqa4_bf16kv",
    "attn_qrow_h512_gqa8_i8kv", "attn_qrow_h512_gqa8_bf16kv",
    "attn_qrow_tree_h512_gqa2_i8kv", "attn_qrow_tree_h512_gqa2_bf16kv",
    "attn_qrow_tree_h512_gqa4_i8kv", "attn_qrow_tree_h512_gqa4_bf16kv",
    "attn_qrow_tree_h512_gqa8_i8kv", "attn_qrow_tree_h512_gqa8_bf16kv",
    "quant_act_i8", "quant_act_i8g",
    "gemm_i8a8_nt_m16", "quant_act_fp8", "rmsnorm_bf16", "add_rmsnorm_bf16",
    "gemm_i8a8_multi_m16",
    "gemm_iq8r_nt_m16", "had_quant_act_iq8r", "rmsnorm_had_quant_iq8r",
    "gated_had_quant_iq8r", "gate_had_quant_iq8r",
    "gemm_bf16_nt_m16", "gemm_bf16_nt_m64", "dflash_conv_t2_g16_bf16",
    "gemm_bf16x12_nt_m16", "gemm_bf16x12_nt_m64",
    "ar_oneshot_4rank_exact", "ar_twoshot_4rank_exact",
    "ar_oneshot_2rank_exact", "ar_oneshot_2rank_wht6",
    "embed_lookup_bf16", "gather_rows_bf16", "logits_gemm_i8",
    "logit_softcap_bf16", "logit_softcap_f32",
    "sample_temp_f32", "sample_topk_f32", "sample_merge_topk_f32", "sample_pick_f32",
    "ar_gather_4rank", "gemm_w8a8_nt_m64", "rowtopk_bf16", "rowtopk_merge",
    "dflash_select_bf16", "dflash_tree_bf16",
    "prefetch",
    "hc_read_e4m3", "router_gemm_topk_scatter_bf16", "moe_gemm_iqr", "moe_gemm_iqr_mod4",
    "gemm_iqr_nt_m64", "gemm_iqr_gated", "gated_had_quant_i8g", "gate_had_quant_i8g",
    "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update_had_k128_v128_bf16",
    "gdn_conv_recurrent_update_tree_k128_v128_bf16",
    "gdn_conv_recurrent_update_had_tree_k128_v128_bf16",
    "ar_hc_write", "ar_gather_hc_write",
    "moe_gemm_w4a8", "moe_gemm_w4a8_mod4",
    "moe_gemm_i8a8", "moe_gemm_i8a8_mod4", "moe_gemm_w4a8i8", "moe_gemm_w4a8i8_mod4",
    "qsa_work_bf16", "qsa_tail_store_bf16", "qsa_block_key_bf16", "qsa_score_bf16",
    "qsa_select_i32", "qk_norm_rope_gate",
    "situ_mul_bf16", "rmsnorm_had_quant_i8g",
    "qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store_bf16",
    "attn_decode_h256_gqa12_bf16kv", "attn_decode_h256_gqa12_i8",
    "attn_decode_h256_gqa6_bs4_bf16kv", "attn_decode_h256_gqa6_bs4_i8",
    "attn_decode_h256_gqa6_i8", "attn_decode_h256_gqa6_bf16kv",
    "attn_tree_decode_h256_gqa6_i8", "attn_tree_decode_h256_gqa6_bf16kv",
    "moe_gemm_bf16", "silu_mul_bf16",
    "ngram_ids_i32", "ngram_hint_i32", "hc_enter_bf16", "rope_table_f32", "ple_gate_bf16",
    "ple_conv_bf16",
    "add_bf16", "mul_bf16",
    "gelu_mul_bf16", "kv_store_bf16", "qkv_norm_rope_h128_bf16", "attn_decode_h128_gqa2_bf16kv",
    "attn_decode_h128_gqa2_i8",
    "mtp_enter_bf16", "mtp_enter_e4m3", "gemm_w2a8_nt", "logit_rerank_i8",
    "logit_rerank_iqr",
    "rope_bf16", "sigmoid_bf16",
    "attn_decode_h256_gqa4_i8", "attn_decode_h256_gqa4_bf16kv",
    "attn_decode_h256_gqa8_bf16kv", "attn_decode_h256_gqa8_i8",
    "attn_decode_h128_gqa8_bf16kv", "attn_decode_h128_gqa8_i8",
    "attn_window_h128_gqa1_bf16kv", "attn_window_h128_gqa1_i8kv",
    "attn_qrow_h128_gqa1_bf16kv", "attn_qrow_h128_gqa1_i8kv",
    "moe_gather_bf16", "moe_gather_inv_bf16",
    "attn_decode_h128_gqa4_i8", "attn_decode_h128_gqa4_bf16kv",
    "kv_store_i8",
    "attn_rel_h128_gqa1_bf16kv", "attn_rel_h128_gqa1_i8kv",
    "attn_rel_h128_gqa2_bf16kv", "attn_rel_h128_gqa2_i8kv",
    "attn_rel_h128_gqa3_bf16kv", "attn_rel_h128_gqa3_i8kv",
    "attn_rel_h128_gqa4_bf16kv", "attn_rel_h128_gqa4_i8kv",
    "attn_rel_h128_gqa8_bf16kv", "attn_rel_h128_gqa8_i8kv",
    "l2_clip_bf16", "attn_res_mix_bf16",
    "act_mul_bf16", "gemm_nt_f32_bf16",
    "router_sigmoid_topk_f32", "router_sigmoid_topk_scatter_f32",
    "ernie_rope_tail_bf16", "ernie_router_topk_f32", "ernie_router_topk_scatter_f32",
    "ernie_mhc_pre_rms_bf16", "ernie_add_mhc_post_bf16",
    "ernie_vha_mix_bf16", "ernie_vha_proj_bf16", "ernie_vha_apply_bf16",
    "ernie_hca_q_prep_bf16", "ernie_hca_wo_a_bf16", "ernie_hca_compress_bf16",
    "ernie_hca_state_write_f32", "ernie_hca_gather_slots_origin_i32",
    "ernie_mla_project_bf16", "ernie_idx_query_e4m3", "ernie_idx_key_e4m3",
    "ernie_head_slice_bf16", "ernie_mla_latent_store_fp8_ds_mla",
    "loop_ctl_bf16", "loop_ctl_blend_bf16", "plane_copy_bf16",
    "sconv_res_bf16", "sconv_res_add_bf16",
    "kv_clip_norm_store_bf16", "kv_clip_norm_store_i8", "qr_l2_clip_bf16",
    "attn_res_mix3_bf16", "attn_res_mix4_bf16",
    "gemm_fp8a8_f32scale", "gemm_fp8a16_f32scale", "moe_gemm_mxfp4a8",
    "gemm_nt_f32_pair_bf16", "moe_scatter_i32",
};

/* The libr4d whose row table is asked: the shipped-plugin home the other host tests use
 * (tests/shipped_plugins_test.cpp's dir_of("kernels")). */
std::string plugin_path() { return home() + "/kernels/libr4d.so"; }

using ChainFn = int (*)(int);

struct Plugin {
    void* h = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    ChainFn chain = nullptr;
};

bool load(Plugin& p, const char* path) {
    p.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!p.h) return false;
    p.count = (int (*)())dlsym(p.h, "rad_kernel_count");
    p.at = (const RadKernelInfo* (*)(int))dlsym(p.h, "rad_kernel_at");
    p.chain = (ChainFn)dlsym(p.h, "rad_kernel_chain");
    return p.count && p.at && p.chain;
}

/* The groups a configuration enables, as the header spells them (an unknown name enables
 * nothing, as in the header). */
std::vector<unsigned> groups_of(const std::string& cfg) {
    std::vector<unsigned> g;
    size_t at = 0;
    while (at <= cfg.size()) {
        size_t comma = cfg.find(',', at);
        const std::string tok = cfg.substr(at, comma == std::string::npos ? std::string::npos
                                                                         : comma - at);
        for (const r4d_chain_groups::GroupName& gn : r4d_chain_groups::kGroupNames)
            if (tok == gn.name) { g.push_back(gn.group); break; }
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return g;
}

/* The answer the configuration implies for a row. */
bool want(const std::string& cfg, const char* name) {
    for (const char* p : kProd)
        if (std::strcmp(p, name) == 0) return true;
    const unsigned row = r4d_chain_groups::row_group(name);
    if (!row) return false;
    for (unsigned g : groups_of(cfg))
        if (g == r4d_chain_groups::kAll || (g & row)) return true;
    return false;
}

/* One configuration, in a fork of this process: the set is read once, so it cannot be re-read.
 * `label` is the configuration as the messages spell it ("unset" for the empty one). */
int check(const std::string& lib, const std::string& label, const std::string& cfg) {
    if (cfg.empty()) unsetenv("R4D_CHAIN_GROUPS");
    else setenv("R4D_CHAIN_GROUPS", cfg.c_str(), 1);
    Plugin p;
    if (!load(p, lib.c_str())) {
        std::fprintf(stderr, "chain groups [%s]: dlopen %s: %s\n", label.c_str(), lib.c_str(),
                     dlerror());
        return 1;
    }
    int bad = 0;
    std::set<std::string> got, exp, names;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (!k) continue;
        names.insert(k->name);
        const int c = p.chain(i);
        if (c != 0 && c != 2) {
            std::fprintf(stderr, "chain groups [%s]: %s answers %d (not 0 or 2)\n", label.c_str(),
                         k->name, c);
            ++bad;
        }
        if (c) got.insert(k->name);
        if (want(cfg, k->name)) exp.insert(k->name);
    }
    /* Every name the two tables use must be a row of the plugin, or the check is vacuous. This is
     * about the row being declared at all, not about its answer: a group row that is off is in
     * neither got nor exp, and is still required to exist. */
    for (const char* n : kProd)
        if (!names.count(n)) {
            std::fprintf(stderr, "chain groups [%s]: production row %s is not in the plugin\n",
                         label.c_str(), n);
            ++bad;
        }
    for (const r4d_chain_groups::Row& r : r4d_chain_groups::kRows)
        if (!names.count(r.name)) {
            std::fprintf(stderr, "chain groups [%s]: group row %s is not in the plugin\n",
                         label.c_str(), r.name);
            ++bad;
        }
    /* Which rows differ, by name: a configuration that fails says what it saw, not just that the
     * child exited 1. */
    std::vector<std::string> missing, extra;
    for (const std::string& n : got)
        if (!exp.count(n)) extra.push_back(n);
    for (const std::string& n : exp)
        if (!got.count(n)) missing.push_back(n);
    if (!missing.empty() || !extra.empty()) {
        std::fprintf(stderr, "chain groups [%s]: %zu chained row(s) missing, %zu extra\n",
                     label.c_str(), missing.size(), extra.size());
        for (const std::string& n : missing)
            std::fprintf(stderr, "chain groups [%s]:   missing: %s answers plain, expected chained\n",
                         label.c_str(), n.c_str());
        for (const std::string& n : extra)
            std::fprintf(stderr, "chain groups [%s]:   extra:   %s answers chained, expected plain\n",
                         label.c_str(), n.c_str());
        bad += (int)(missing.size() + extra.size());
    }
    if (!bad)
        std::printf("chain groups [%s]: %zu rows chained, exactly as expected\n", label.c_str(),
                    got.size());
    return bad ? 1 : 0;
}

/* One configuration, in a fork of this process: the enabled set is read once, so the parent must
 * never ask for it (a fork inherits the answer). The child's report is captured and reprinted by
 * the parent, so a failure carries the configuration and the rows that differ. */
void run(const std::string& lib, const std::string& cfg) {
    const std::string label = cfg.empty() ? "unset" : cfg;
    std::fflush(nullptr);
    int fds[2];
    if (pipe(fds) != 0) {
        std::fprintf(stderr, "chain groups [%s]: pipe: %s\n", label.c_str(), std::strerror(errno));
        CHECK(false);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        close(fds[1]);
        const int rc = check(lib, label, cfg);
        std::fflush(nullptr);  /* _exit does not flush the child's stdout */
        _exit(rc);
    }
    close(fds[1]);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out.append(buf, (size_t)n);
    close(fds[0]);
    std::fputs(out.c_str(), stderr);
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) < 0) {
        std::fprintf(stderr, "chain groups [%s]: fork/waitpid: %s\n", label.c_str(),
                     std::strerror(errno));
        CHECK(false);
        return;
    }
    const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 1;
    if (rc)
        std::fprintf(stderr, "chain groups [%s]: child %s\n", label.c_str(),
                     WIFEXITED(st) ? "exited 1" : "died on a signal");
    CHECK_EQ(0, rc);
    /* An unknown name is warned about once and ignored (r4d_chain_groups.h): the set stays
     * production's (checked above) and the warning is on the child's captured stderr. */
    if (cfg.find("nosuchgroup") != std::string::npos) {
        CHECK(has(out, "is not a chain group"));
        CHECK(has(out, "ignored"));
    }
}

}  // namespace

TEST(chain_groups_unset_is_production) {
    /* The candidate's default must be the production chain table, exactly. */
    const std::string lib = plugin_path();
    NEED_ARTIFACT(lib);
    run(lib, "");
}

TEST(chain_groups_each_group_adds_its_rows) {
    const std::string lib = plugin_path();
    NEED_ARTIFACT(lib);
    const char* const names[] = { "small", "attn", "idx", "dspark", "ar8", "gateq" };
    for (const char* n : names) run(lib, n);
}

TEST(chain_groups_all_and_unknown) {
    const std::string lib = plugin_path();
    NEED_ARTIFACT(lib);
    const char* const cfgs[] = { "all", "small,idx", "nosuchgroup", "small,nosuchgroup" };
    for (const char* c : cfgs) run(lib, c);
}

RAD_TEST_MAIN()
