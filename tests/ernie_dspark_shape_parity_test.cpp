/* ernie_dspark_shape_parity_test.cpp -- libr4d's operand descriptions for the two DSpark ops hold to libref's.
 *
 * `opd_shape` sizes and types every operand a harness draws for an op, so a description that
 * disagrees with the kernel (libr4d once described ernie_hca_dspark_attn's seqused as rank-2 {S, M}
 * where the kernel and libref read a rank-1 [S]) is a bug only a device run would otherwise show.
 * libref is the reference the CPU suites run, libr4d's shapes (host code, compiled into this test)
 * must name the same dtype, rank, extents, fill kind, flags (an ascending cu_seqlens is RAD_OPD_F_IDX_CU) and
 * index bound for each operand at a geometry both accept.
 */
#include "rad_test.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

RadParam pint(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadShapeFn ref_shape(const char* op) {
    static void* lib = nullptr;
    if (!lib) {
        const char* home = std::getenv("RADIANCE_HOME");
        const std::string path = std::string(home ? home : ".") + "/kernels/libref.so";
        lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) return nullptr;
    }
    auto count = reinterpret_cast<int (*)()>(dlsym(lib, "rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(lib, "rad_kernel_at"));
    if (!count || !at) return nullptr;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0 && k->opd_shape) return k->opd_shape;
    }
    return nullptr;
}

/* Every operand both describe agrees on dtype, rank, extents and a constant fill. */
void parity(const char* op, RadShapeFn r4d, const std::vector<RadParam>& p, int n_operands) {
    RadShapeFn ref = ref_shape(op);
    REQUIRE(ref != nullptr);
    for (int i = 0; i < n_operands; ++i) {
        RadOpdDesc a{}, b{};
        REQUIRE_EQ(ref(p.data(), (int)p.size(), i, &a), RAD_OK);
        REQUIRE_EQ(r4d(p.data(), (int)p.size(), i, &b), RAD_OK);
        CHECK_EQ(b.dtype, a.dtype);
        CHECK_EQ(b.rank, a.rank);
        for (uint32_t d = 0; d < a.rank && d < b.rank; ++d) CHECK_EQ(b.shape[d], a.shape[d]);
        CHECK_EQ(b.idx_const, a.idx_const);
        CHECK_EQ(b.fill, a.fill);
        CHECK_EQ(b.flags, a.flags);
        if (a.fill == (uint32_t)RAD_FILL_INDEX && a.idx_const < 0) CHECK_EQ(b.idx_max, a.idx_max);
    }
}

}  // namespace

TEST(ernie_mhc_stream_mean_shapes_match_libref) {
    const std::vector<RadParam> p = {pint("M", 3), pint("hidden", 16), pint("mult", 4)};
    parity("ernie_mhc_stream_mean", r4d_shape_ernie_mhc_stream_mean, p, 2);
}

TEST(ernie_hca_dspark_attn_shapes_match_libref) {
    /* q, kv, block_table, seqused, cu_seqlens, sink, out */
    for (int64_t M : {1, 3, 7, 56}) {
        const std::vector<RadParam> p = {pint("M", M), pint("heads", 2), pint("head_dim", 8), pint("seqs", 2),
                                         pint("block_size", 4), pint("blocks", 3)};
        parity("ernie_hca_dspark_attn", r4d_shape_ernie_hca_dspark_attn, p, 7);
    }
}

/* libr4d's shape callback for ernie_latent_need must refuse a `need` operand the device launcher refuses. The launcher
 * (libr4d/r4d_ernie_mla.hip) bounds the int band by world * cap > INT32_MAX, and need is world * M * width elements, so a
 * geometry whose slots row fits the band can still have a need length past it (M 1, width 2^28, world 8 => 2^31). The
 * callback is called directly on a descriptor: no buffer is allocated, so the INT32_MAX-scale cases cost nothing. Every
 * case carries exactly ONE invalid parameter -- block_size is REQUIRED, so it is valid (64, a multiple of the world)
 * unless it is the case's own key. */
TEST(ernie_latent_need_shape_callback_bounds_the_need_length) {
    auto call = [](const std::vector<RadParam>& p, int operand) {
        RadOpdDesc d{};
        return r4d_shape_ernie_latent_need(p.data(), (int)p.size(), operand, &d);
    };
    auto base = [](int64_t M, int64_t width, int64_t world, int64_t bs) {
        return std::vector<RadParam>{pint("M", M), pint("width", width), pint("world", world), pint("block_size", bs)};
    };
    /* the reproducer: M * width = 2^28 fits the int band, but the need length is world * that = 2^31 */
    CHECK_EQ(call(base(1, 268435456, 8, 64), 1), RAD_E_UNSUPPORTED);
    /* the largest accepted case: M * width == INT32_MAX / world (2147483647 / 8 = 268435455) */
    {
        const std::vector<RadParam> p = base(1, 268435455, 8, 64);
        RadOpdDesc d{};
        REQUIRE_EQ(r4d_shape_ernie_latent_need(p.data(), (int)p.size(), 1, &d), RAD_OK);
        CHECK_EQ(d.rank, 1u);
        CHECK_EQ(d.shape[0], (int64_t)8 * 268435455);      /* need: world * M * width */
        RadOpdDesc s{};
        REQUIRE_EQ(r4d_shape_ernie_latent_need(p.data(), (int)p.size(), 0, &s), RAD_OK);
        CHECK_EQ(s.rank, 2u);
        CHECK_EQ(s.shape[0], 1);
        CHECK_EQ(s.shape[1], 268435455);
    }
    /* the same boundary at world 4: 4 * 2^29 = 2^31 refuses, 4 * (2^29 - 1) is the largest accepted */
    CHECK_EQ(call(base(1, 536870912, 4, 64), 1), RAD_E_UNSUPPORTED);
    CHECK_EQ(call(base(1, 536870911, 4, 64), 1), RAD_OK);
    /* one invalid parameter at a time */
    CHECK_EQ(call(base(1, 4, 8, 0), 1), RAD_E_UNSUPPORTED);    /* block_size 0: the key */
    CHECK_EQ(call(base(1, 4, 8, 65), 1), RAD_E_UNSUPPORTED);   /* block_size > 64: the key */
    CHECK_EQ(call(base(1, 4, 3, 3), 1), RAD_E_UNSUPPORTED);    /* world 3, with a block_size (3) valid for it */
    CHECK_EQ(call(base(0, 4, 8, 64), 1), RAD_E_UNSUPPORTED);   /* M 0 */
    CHECK_EQ(call(base(1, 0, 8, 64), 1), RAD_E_UNSUPPORTED);   /* width 0 */
    {
        std::vector<RadParam> p = base(1, 4, 8, 64);
        p.push_back(pint("max_ctx", -1));
        CHECK_EQ(call(p, 1), RAD_E_UNSUPPORTED);
    }
    {
        std::vector<RadParam> p = base(1, 4, 8, 64);
        p.push_back(pint("max_seqs", -1));
        CHECK_EQ(call(p, 1), RAD_E_UNSUPPORTED);
    }
    CHECK_EQ(call(base(1, 4, 8, 64), 1), RAD_OK);              /* the plain accepted geometry */
}

RAD_TEST_MAIN()
