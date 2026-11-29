/* ERNIE 5.5 MLA latent-cache token split (P3): the two host ops that gather a de-duplicated
 * owner-major list of the selected slots and copy each rank's owned latent rows into a send buffer,
 * so the EXISTING all_gather (plain concatenation, ref_collective.cpp) can rebuild the full
 * [W * cap / bs, 1, bs, R] staging the unchanged ernie_mla_sparse_attn reads through a remapped
 * list. Same bytes, same list order => bit-identical attention (docs/ernie55, the DCP split).
 *
 * The split cache of one layer on rank r is [pages, 1, bs, R / W] u8, packed, where R is the full
 * row bytes; owned slot s lives at byte (s / bs) * stride[0] + ((s % bs) / W) * R (as
 * ref_ernie_mla_latent_store writes it with split_world / split_rank).
 *
 * Every launch validates every operand and every index before the first store, so a refusal never
 * leaves a partial result -- except lp_cnt, the one output a refusal still defines (0), so a
 * consumer that reads it anyway moves nothing. */
#include "ref_common.h"
#include "ref_ops.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
using namespace ref;

namespace {
/* A positive-stride view: the ops index by element strides, so a row of a wider buffer is legal. */
bool pos_strides(const RadTensor& t) {
    for (uint32_t i = 0; i < t.rank; ++i)
        if (t.stride[i] < 1 || t.shape[i] < 0) return false;
    return true;
}
}  // namespace

/* ------------------------------------------------------------------ ernie_latent_need */
/* The de-duplicated owner-major list of the selected slots, identical on every rank. slots [M,
 * width] i32 (physical slot, -1 = pad); owner of slot s is o = s % world. D_o is the sorted
 * distinct non-pad slots owned by o, count_o = |D_o|; need [world * cap] i32 (cap = need.shape[0] /
 * world) holds D_o at need[o * cap + k] for k < count_o and -1 for count_o <= k < cap (every
 * element written). sl2 [M, width] i32 is the remap: -1 where slots is -1, else o * cap + k with
 * D_o[k] == slots[m][j]. A slot below -1 or a count_o above cap refuses (RAD_E_SHAPE) before any
 * store. Deterministic.
 *
 * lp_cnt [world] i32 (the fourth operand) is owner o's distinct-slot count count_o. It is written
 * on every successful launch, and as 0 on the two data-dependent refusals (a slot below -1, a
 * count_o above cap), so a consumer that reads it anyway moves nothing; a geometry or dtype
 * refusal leaves it untouched, as it leaves need and sl2.
 *
 * block_size is REQUIRED (1..64, a multiple of world) and max_ctx / max_seqs are optional (absent = 0 = not
 * given): they describe a DEVICE kernel's de-duplication, which marks a page bitmap and then per-page offset
 * masks and sizes that scratch at declare from the params alone: it needs block_size to split a slot into page
 * and offset and the bound max_seqs * (ceil(max_ctx / block_size) + 1) on the distinct pages one launch
 * references. libref has no scratch: max_ctx / max_seqs do not change the output, and only the geometry is
 * checked here, before any store -- block_size's range included, so libref refuses exactly what the device does. */
int ref_ernie_latent_need(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor &slots = a->t[0], &need = a->t[1], &sl2 = a->t[2], &lp_cnt = a->t[3];
    /* The optional fifth operand cache (this layer's kv_latent [pages, 1, bs, Rb]): only shape[0] is read, as the pool page
     * count. Present, a slot at or past pages*bs is a pad (no bit, sl2 -1, not counted), matching the device; absent, every
     * non-negative slot is in the pool, as before. The attention already masks s >= pages*bs invalid, so this is bit-identical. */
    const RadTensor* cache = t_in(a, 4);
    /* clamped: no i32 slot names a page at or past INT32_MAX, and the clamp keeps pages * block_size from overflowing */
    const int64_t pages = cache ? (cache->shape[0] > (int64_t)INT32_MAX ? (int64_t)INT32_MAX : cache->shape[0]) : 0;
    if (cache && (cache->rank < 1 || cache->shape[0] < 1)) return RAD_E_SHAPE;
    const int64_t width = p_int(a, "width", 0), world = p_int(a, "world", 0);
    if (width < 1 || world < 1 || slots.rank != 2 || need.rank != 1 || sl2.rank != 2)
        return RAD_E_SHAPE;
    const int64_t M = slots.shape[0];
    if (M < 1 || slots.shape[1] != width || need.shape[0] % world != 0 ||
        sl2.shape[0] != M || sl2.shape[1] != width)
        return RAD_E_SHAPE;
    const int64_t cap = need.shape[0] / world;
    if (cap < 1) return RAD_E_SHAPE;
    /* block_size is required (1..64, a multiple of world); max_ctx / max_seqs are optional (absent = 0).
     * libref ignores max_ctx / max_seqs, but the geometry is part of the op's contract and refuses here, like
     * any other shape violation, before a store -- block_size's range included, matching the device. */
    const int64_t block_size = p_int(a, "block_size", 0), max_ctx = p_int(a, "max_ctx", 0),
                  max_seqs = p_int(a, "max_seqs", 0);
    if (block_size < 1 || block_size > 64 || block_size % world != 0 || max_ctx < 0 || max_seqs < 0)
        return RAD_E_SHAPE;   /* the device kernel splits a slot into page / offset and bounds its dense pages by these */
    if (!pos_strides(slots) || !pos_strides(need) || !pos_strides(sl2) || !pos_strides(lp_cnt))
        return RAD_E_SHAPE;
    if (slots.dtype != RAD_I32 || need.dtype != RAD_I32 || sl2.dtype != RAD_I32 || lp_cnt.dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!slots.data || !need.data || !sl2.data || !lp_cnt.data) return RAD_E_INVAL;
    if (lp_cnt.rank != 1 || lp_cnt.shape[0] != world) return RAD_E_SHAPE;
    int32_t* cp = (int32_t*)lp_cnt.data;
    auto zero_cnt = [&]() { for (int64_t o = 0; o < world; ++o) cp[o * lp_cnt.stride[0]] = 0; };
    /* Collect the distinct non-pad slots per owner; a slot below -1 refuses before any store. */
    std::vector<std::vector<int64_t>> owned((size_t)world);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t j = 0; j < width; ++j) {
            const int64_t s = ld_int(slots.dtype, slots.data, m * slots.stride[0] + j * slots.stride[1]);
            if (s < -1) { zero_cnt(); return RAD_E_SHAPE; }
            if (s < 0) continue;
            if (pages > 0 && s >= pages * block_size) continue;   /* out of pool: a pad when the cache names the pool */
            owned[(size_t)(s % world)].push_back(s);
        }
    for (int64_t o = 0; o < world; ++o) {
        auto& v = owned[(size_t)o];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        if ((int64_t)v.size() > cap) { zero_cnt(); return RAD_E_SHAPE; }   /* more distinct slots than the segment holds */
    }
    /* Every element of need is written: the owned list, then -1 padding. lp_cnt is owner o's count. */
    int32_t* np = (int32_t*)need.data;
    for (int64_t o = 0; o < world; ++o) {
        const auto& v = owned[(size_t)o];
        cp[o * lp_cnt.stride[0]] = (int32_t)v.size();
        for (int64_t k = 0; k < cap; ++k)
            np[(o * cap + k) * need.stride[0]] = (int32_t)(k < (int64_t)v.size() ? v[(size_t)k] : -1);
    }
    /* The remap: a binary search of the owner's list gives k, so sl2 = o * cap + k. */
    int32_t* sp = (int32_t*)sl2.data;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t j = 0; j < width; ++j) {
            const int64_t s = ld_int(slots.dtype, slots.data, m * slots.stride[0] + j * slots.stride[1]);
            if (s < 0) { sp[m * sl2.stride[0] + j * sl2.stride[1]] = -1; continue; }
            if (pages > 0 && s >= pages * block_size) { sp[m * sl2.stride[0] + j * sl2.stride[1]] = -1; continue; }   /* out of pool: a pad */
            const int64_t o = s % world;
            const auto& v = owned[(size_t)o];
            const int64_t k = (int64_t)(std::lower_bound(v.begin(), v.end(), s) - v.begin());
            sp[m * sl2.stride[0] + j * sl2.stride[1]] = (int32_t)(o * cap + k);
        }
    return RAD_OK;
}

/* ------------------------------------------------------------------ ernie_latent_pack */
/* Copy this rank's owned latent rows out of its split cache into the send buffer all_gather
 * concatenates. need [world * cap] i32 (the ernie_latent_need list); cache [pages, 1, block_size,
 * Rw] u8 IN (this rank's split layer, packed: stride[3] == 1, stride[2] == Rw, stride[0] ==
 * block_size * Rw); send [cap, R] u8 OUT with R == Rw * world and send.shape[0] == cap. For k in
 * [0, cap): s = need[rank * cap + k]; s == -1 writes R zero bytes, else the R bytes at cache byte
 * (s / block_size) * stride[0] + ((s % block_size) / world) * R. A negative-below-(-1), out-of-pool
 * or foreign slot in this rank's segment, or a geometry/dtype violation, refuses (RAD_E_SHAPE /
 * RAD_E_DTYPE) before any write.
 *
 * The optional fourth operand lp_cnt (i32 [world], the ernie_latent_need counts) bounds the rows:
 * only k < min(lp_cnt[rank], cap) is validated and written, and the rows past it are left as they
 * were (the attention reaches the staging only through sl2, which names only k < count). Absent,
 * the count is cap and every row is written exactly as before. */
int ref_ernie_latent_pack(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor &need = a->t[0], &cache = a->t[1], &send = a->t[2];
    const RadTensor* lpc = t_in(a, 3);
    const int64_t world = p_int(a, "world", 0), rank = p_int(a, "rank", 0), bs = p_int(a, "block_size", 0);
    if (world < 1 || rank < 0 || rank >= world || bs < 1 || bs % world != 0 || need.rank != 1 ||
        cache.rank != 4 || send.rank != 2)
        return RAD_E_SHAPE;
    if (need.shape[0] % world != 0) return RAD_E_SHAPE;
    const int64_t cap = need.shape[0] / world;
    const int64_t pages = cache.shape[0], Rw = cache.shape[3];
    if (cap < 1 || pages < 1 || Rw < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        send.shape[0] != cap)
        return RAD_E_SHAPE;
    const int64_t R = send.shape[1];
    if (R != Rw * world) return RAD_E_SHAPE;
    if (!pos_strides(need) || !pos_strides(cache) || !pos_strides(send) || cache.stride[3] != 1 ||
        cache.stride[2] != Rw || cache.stride[0] != bs * Rw || send.stride[1] != 1)
        return RAD_E_SHAPE;
    if (need.dtype != RAD_I32 || cache.dtype != RAD_U8 || send.dtype != RAD_U8) return RAD_E_DTYPE;
    if (!need.data || !cache.data || !send.data) return RAD_E_INVAL;
    /* The optional count: this rank's rows only, clamped to the segment (the device clamps the same way). */
    int64_t cnt = cap;
    if (lpc) {
        if (lpc->rank != 1 || lpc->dtype != RAD_I32 || lpc->shape[0] != world || lpc->stride[0] != 1)   /* unit stride, as the device requires */
            return RAD_E_SHAPE;
        if (!lpc->data) return RAD_E_INVAL;
        const int64_t v = ld_int(lpc->dtype, lpc->data, rank * lpc->stride[0]);
        cnt = v < 0 ? 0 : (v > cap ? cap : v);
    }
    /* Validate this rank's counted rows before the first store. */
    const int64_t slots = pages * bs;
    for (int64_t k = 0; k < cnt; ++k) {
        const int64_t s = ld_int(need.dtype, need.data, (rank * cap + k) * need.stride[0]);
        if (s < -1 || s >= slots || (s >= 0 && s % world != rank)) return RAD_E_SHAPE;
    }
    uint8_t* sp = (uint8_t*)send.data;
    const uint8_t* cp = (const uint8_t*)cache.data;
    for (int64_t k = 0; k < cnt; ++k) {
        const int64_t s = ld_int(need.dtype, need.data, (rank * cap + k) * need.stride[0]);
        uint8_t* dst = sp + (size_t)k * (size_t)send.stride[0];
        if (s < 0) { std::memset(dst, 0, (size_t)R); continue; }
        const uint8_t* src = cp + (size_t)(s / bs) * (size_t)cache.stride[0] +
                             (size_t)((s % bs) / world) * (size_t)R;
        std::memcpy(dst, src, (size_t)R);
    }
    return RAD_OK;
}
