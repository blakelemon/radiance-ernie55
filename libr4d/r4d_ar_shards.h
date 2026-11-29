#pragma once
// r4d_ar_shards.h: the exact two-shot's shard table. Shard s is the 16-byte words
// [off[s], off[s+1]) and is reduced by rank s. Host only and HIP-free: the launcher, the plugin
// shim (which sizes scratch and picks the block count from it) and the selftest (which prints it)
// must derive the same table from the same inputs.
//
// The even split is n16 / ws words a shard with the first n16 % ws shards one word longer. Weights
// split proportionally (floor(n16 * w_s / sum)) and hand the few remaining words, one each, to the
// weighted ranks in ascending order; equal weights therefore reproduce the even split exactly, and
// a zero weight always means an empty shard. Which rank owns a word changes only the link it
// crosses, not its fold (fp32, ascending rank), so every table gives the same bits.
#include <cstdlib>

/* The coded region's helpers are called from __device__ code (r4d_arc_region, in the coded
 * launcher), so they carry the qualifiers explicitly rather than relying on constexpr's implicit
 * host+device. Nothing on the host-only path (the sizer, the selftest) expands this. */
#if defined(__HIPCC__)
#define R4D_ARC_HD __host__ __device__
#else
#define R4D_ARC_HD
#endif

/* r4d.h's R4D_AR_TWOSHOT_WIDE_MAX_ELEMS, restated because this header is host-only and HIP-free and
 * r4d.h is neither: above it no two-shot row resolves (r4d_rows.cpp's cArTsExact* all cap at it), so
 * the one-shot is the only exact wire and a slot holds the whole message. r4d_ar_entry.hip asserts
 * the two agree. */
enum { R4D_AR_SHARDS_WIDE_MAX_ELEMS = 268435456 };

/* The one-shot's element bound at each width, where the selector stops resolving the one-shot row and
 * the two-shot above it (r4d_rows.cpp's cArExact3/4/8 and cArTsExact3/4/8 restate these; the row
 * descriptions print them with R4D_XSTR, so they are macros). At or below the bound a slot must hold
 * the whole message; above it no one-shot is resolved, so the two-shot families' smaller need is
 * enough. A multiple of the two-shot's DIV (128 at three and four ranks, 64 at eight). */
#define R4D_AR_WIDE_ONESHOT_MAX_ELEMS 524288
#define R4D_AR_8RANK_ONESHOT_MAX_ELEMS 8192

/* The element bound of the one-shot row at `world` (the eight-rank bound at eight, the wide one at
 * three and four; world 2 is always one-shot and is sized for the message anyway). */
inline long r4d_ar_oneshot_max_elems(int world) {
    return world == 8 ? R4D_AR_8RANK_ONESHOT_MAX_ELEMS : R4D_AR_WIDE_ONESHOT_MAX_ELEMS;
}

// The coded two-shot region's layout, in bytes (r4d_ar_twoshot_Nrank_exact.hip's R4dArcRegion): the
// packed dwords (12 a 16-byte word), the group bases (a word each eight) and the raw shadow, padded
// to 16 bytes and the whole to 256. One definition, so the sizer and the launcher cannot drift.
R4D_ARC_HD constexpr unsigned long r4d_arc_shadow_off(long SL) {
    return ((unsigned long)12 * SL + (unsigned long)SL / 8 + 15) & ~(unsigned long)15;
}
R4D_ARC_HD constexpr unsigned long r4d_arc_region_bytes(long SL) {
    return (r4d_arc_shadow_off(SL) + (unsigned long)16 * SL + 255) & ~(unsigned long)255;
}

// Below R4D_AR8_MIN_ELEMS_DEFAULT elements the weights and the pieces do not apply: a
// decode-sized message pays more for the extra handshakes and the uneven split than its link time
// saves (measured on the eight R9700: 196608 elements run fastest even and in one piece, 524288
// already gain from weights and two pieces).
// The eight-rank two-shot's form, its launch parameter `form` (r4d_ar_twoshot_Nrank_exact.hip):
// lockstep (one handshake a step), ring (the first hop sent to the ranks in ring order from the
// next one) or split (ring, and a flag after each half of a step, each awaited only where its data
// is read). Every form folds the same words in the same order, so all give the same bits. The
// engine runs lockstep; the other two exist to time a board (r4d_selftest --perfar8).
enum { R4D_AR8_FORM_LOCKSTEP = 0, R4D_AR8_FORM_RING = 1, R4D_AR8_FORM_SPLIT = 2 };
enum {
  R4D_AR_SHARD_WEIGHT_MAX = 65535,
  R4D_AR8_MIN_ELEMS_DEFAULT = 262144,
};

// The eight-rank two-shot's settings. The engine runs the defaults: weights from each card's
// slowest PCIe hop (r4d_ar_weights_from_rates, r4d_ar_links.h), the piece count from the message
// size (r4d_ar8_auto_pieces), both from R4D_AR8_MIN_ELEMS_DEFAULT elements. r4d_selftest sets
// others through r4d_ar8_test_settings (r4d.h) to check unequal and empty shards, fixed piece
// counts and the floors, and to time another board's weights.
enum { R4D_AR8_WEIGHTS_AUTO = 0, R4D_AR8_WEIGHTS_EVEN = 1, R4D_AR8_WEIGHTS_SET = 2 };
struct R4DAr8Settings {
  int weights = R4D_AR8_WEIGHTS_AUTO;
  int w[8] = { 0 };       // R4D_AR8_WEIGHTS_SET: the eight weights
  int pieces = 0;         // 0: r4d_ar8_auto_pieces
  long long weights_min = R4D_AR8_MIN_ELEMS_DEFAULT;
  long long pieces_min = R4D_AR8_MIN_ELEMS_DEFAULT;
};

// The piece count when none is set, by message size in elements: more pieces
// shorten the one-way first and last steps ((K+1)/K of the link time) but add a handshake each,
// which only a large message amortises (measured at 4,1,0,4,0,1,4,4: K2 best at 524288, K4 at
// 2097152, K8 at 8388608).
inline int r4d_ar8_auto_pieces(long long numel) {
  if (numel < 262144) return 1;
  if (numel < 1048576) return 2;
  if (numel < 4194304) return 4;
  return 8;
}

// "lockstep", "ring" or "split" as R4D_AR8_FORM_*; -1 for anything else.
inline int r4d_ar8_form_parse(const char* s) {
  if (!s) return -1;
  const char* names[3] = { "lockstep", "ring", "split" };
  for (int f = 0; f < 3; ++f) {
    const char* a = names[f];
    const char* b = s;
    while (*a && *a == *b) { ++a; ++b; }
    if (!*a && !*b) return f;
  }
  return -1;
}

// `ws` non-negative integers separated by commas, each at most R4D_AR_SHARD_WEIGHT_MAX, summing
// to more than zero; nothing else (no blanks, signs or trailing text).
inline bool r4d_ar_shard_weights_parse(const char* s, int ws, int* w) {
  if (!s) return false;
  long sum = 0;
  for (int i = 0; i < ws; ++i) {
    if (*s < '0' || *s > '9') return false;
    long v = 0;
    while (*s >= '0' && *s <= '9') {
      v = v * 10 + (*s++ - '0');
      if (v > R4D_AR_SHARD_WEIGHT_MAX) return false;
    }
    w[i] = (int)v;
    sum += v;
    if (i + 1 < ws) {
      if (*s != ',') return false;
      ++s;
    }
  }
  return *s == '\0' && sum > 0;
}

// Fills off[0..ws] and returns the longest shard. `w` null: the even split.
inline long r4d_ar_shard_table(long n16, int ws, const int* w, long* off) {
  long len[16];
  if (!w) {
    const long base = n16 / ws, rem = n16 % ws;
    for (int s = 0; s < ws; ++s) len[s] = base + (s < rem ? 1 : 0);
  } else {
    long sum = 0;
    for (int s = 0; s < ws; ++s) sum += w[s];
    long left = n16;
    for (int s = 0; s < ws; ++s) {
      len[s] = n16 * w[s] / sum;
      left -= len[s];
    }
    for (int s = 0; s < ws && left > 0; ++s)
      if (w[s] > 0) { ++len[s]; --left; }
  }
  long sh_max = 0;
  off[0] = 0;
  for (int s = 0; s < ws; ++s) {
    off[s + 1] = off[s] + len[s];
    if (len[s] > sh_max) sh_max = len[s];
  }
  return sh_max;
}

// The longest shard any message of at most n16 words can get under `w` (null: even): what the
// scratch slot must hold twice.
inline long r4d_ar_shard_max_bound(long n16, int ws, const int* w) {
  if (!w) return (n16 + ws - 1) / ws;
  long sum = 0, wmax = 0;
  for (int s = 0; s < ws; ++s) {
    sum += w[s];
    if (w[s] > wmax) wmax = w[s];
  }
  const long b = n16 * wmax / sum + 1;
  return b < n16 ? b : n16;
}

/* ---- what one slot must hold ---------------------------------------------------------------------
 *
 * An instance's slots are sized once, in build() (r4d_ar_entry.hip), from the declared bound alone:
 * RadInitFn is not told which row resolved, so the bound is all it has. A slot holds a whole
 * message, which the one-shots, the gathers and the fused one-shot transports need and the two-shot
 * families do not:
 *
 *   plain exact two-shot   2 * the longest shard                  (2 * shard_max_bound words)
 *   coded two-shot         2 * r4d_arc_region_bytes(shard words)  (the four-rank lane form by
 *                                                                default, the eight-rank under
 *                                                                R4D_AR8_CODED)
 *   tiered-int8 two-shot   2 * a shard's wire image               (38 bytes a 32-element group)
 *
 * At eight ranks the production bounds are 8 MiB to 32 MiB a message and a slot is one of 16, so
 * sizing for the largest family rather than the message saves three quarters of the scratch --
 * memory taken before the engine plans the KV cache, so every byte saved enlarges it (docs/OPS.md's
 * arena).
 *
 * R4D_AR_SLOT_SIZING=shard turns the smaller sizing on; unset or `full` is the old rule, byte for
 * byte. The rule is host-only and HIP-free so the selftest can hold it to every family's own need.
 *
 * `announced16` is the per-slot need, in 16-byte words, that the op which built the instance
 * announced at init: the gather rows announce the whole message (a slot holds their whole input),
 * the fused one-shot forms the same, the plain all-reduce the two-shot maximum (clamped to the
 * message -- see r4d_ar_slot_need_twoshot_max). An op that needs more than the instance holds does
 * not shrink or grow it -- acquire() builds a sibling for that op (r4d_ar_entry.hip), so the rule
 * never has to guess which ops share a key. With the sizing off nothing is announced and the filter
 * is not applied at all (r4d_ar_slot_fits), so the lookup is the pre-switch one.
 *
 * `coded_possible` says the coded two-shot could be selected here, which needs the whole of the
 * launcher's condition (r4d_ar_twoshot_coded_ok): the four-rank lane form, or the eight-rank under
 * R4D_AR8_CODED, and bf16. A launch's `coded` parameter can ask for the eight-rank wire without the
 * environment; the slot then refuses it and the plain wire runs, which is correct (the same bits). */
enum { R4D_AR_SLOT_SIZING_FULL = 0, R4D_AR_SLOT_SIZING_SHARD = 1 };

/* The whole message, in 16-byte words: the one-shots', the gathers' and the fused forms' need. */
inline long r4d_ar_slot_need_full(long long max_numel, int esize) {
    return (long)((max_numel * esize + 15) / 16);
}

/* The plain exact two-shot's need: two regions of the longest shard `n16` words can get at `world`
 * (with the instance's weights, or the even split when `w` is null). */
inline long r4d_ar_slot_need_twoshot(long n16, int world, const int* w) {
    return 2 * r4d_ar_shard_max_bound(n16, world, w);
}

/* The coded two-shot's need: two coded regions of one shard. The form needs bf16 and a message that
 * shards into whole 256-value waves; the bound is an upper bound on both. */
inline long r4d_ar_slot_need_coded(long n16, int world) {
    return 2 * (long)((r4d_arc_region_bytes(n16 / world) + 15) / 16);
}

/* The tiered-int8 two-shot's need: two wire images of one shard, 38 bytes a 32-element group, each
 * image padded to a whole 16-byte word (r4d_ar_ti8.h's TI8_GROUP_BYTES, restated here because that
 * header is not HIP-free). */
enum { R4D_AR_TI8_GROUP_BYTES = 38 };
inline long r4d_ar_slot_need_ti8(long long max_numel, int world) {
    const long long groups = (max_numel + 31) / 32;
    const long long shard = (groups + world - 1) / world;
    return 2 * (long)((shard * R4D_AR_TI8_GROUP_BYTES + 15) / 16);
}

/* The largest need of the two-shot families that can serve this instance (the plain all-reduce's
 * announced need): the plain wire, the coded wire when it could be selected, the tiered-int8 wire
 * where its row exists (three ranks and up). `w` is the instance's shard weight table, or null for
 * the even split.
 *
 * The result is clamped to the whole message. No two-shot family's need may exceed the message it
 * reduces -- the coded region's 256-byte padding does at a tiny bound, the tiered-int8 wire's group
 * does below 32 elements, and the even split's rounding does at an odd word count -- and an
 * announcement above the message would never fit any slot, so the cache would miss on every op and
 * build a sibling instance each time (the switch-off regression this clamp closes). */
inline long r4d_ar_slot_need_twoshot_max(long long max_numel, int esize, int world,
                                         bool coded_possible, const int* w) {
    const long n16 = (long)(max_numel * esize / 16);
    const long full16 = r4d_ar_slot_need_full(max_numel, esize);
    long need = r4d_ar_slot_need_twoshot(n16, world, w);
    if (coded_possible) {
        const long coded = r4d_ar_slot_need_coded(n16, world);
        if (coded > need) need = coded;
    }
    if (world >= 3) {
        const long ti8 = r4d_ar_slot_need_ti8(max_numel, world);
        if (ti8 > need) need = ti8;
    }
    return need < full16 ? need : full16;
}

/* One slot's bytes. The rule of the section above; see it for the arguments.
 *
 * `announced16` is what the op that built the instance announced (clamped by the caller); `w` the
 * instance's weights where they are known, null while build() is still sizing (ar8_settle's barrier
 * is what fixes them, and build() grows the slot to the weighted need there). */
inline long r4d_ar_slot_bytes(int world, int esize, long long max_numel, int sizing,
                              long announced16, bool coded_possible, const int* w) {
    const long full16 = r4d_ar_slot_need_full(max_numel, esize);
    if (sizing != R4D_AR_SLOT_SIZING_SHARD) return full16 * 16;   /* today's sizing */
    if (world == 2) return full16 * 16;                          /* one peer, one-shot transport */
    /* At or below the one-shot's bound the one-shot row is what the selector resolves. */
    if (max_numel <= r4d_ar_oneshot_max_elems(world)) return full16 * 16;
    /* Above the two-shot's bound no two-shot row resolves at all (r4d_rows.cpp's cArTsExact* cap at
     * it), so the one-shot is the only exact wire and the slot holds the message. */
    if (max_numel > R4D_AR_SHARDS_WIDE_MAX_ELEMS) return full16 * 16;
    /* An op that stores a whole message is bound to this instance (a gather sharing the key). */
    if (announced16 >= full16) return full16 * 16;
    long need16 = announced16;
    const long family = r4d_ar_slot_need_twoshot_max(max_numel, esize, world, coded_possible, w);
    if (family > need16) need16 = family;
    /* A smaller launch on this instance can still take the one-shot: the one-shot rows have no lower
     * bound (r4d_rows.cpp's cArExact*), and the exact op a deployment declares beside a tiered-int8
     * row for the sizes that row refuses can resolve to the one-shot. So the slot also holds the largest
     * message the one-shot can serve here -- the whole message below its bound, 16 KiB at eight ranks
     * above it. Without this floor a shard-sized slot rejects a valid smaller one-shot launch. */
    const long one = r4d_ar_slot_need_full(
        max_numel < r4d_ar_oneshot_max_elems(world) ? max_numel : r4d_ar_oneshot_max_elems(world),
        esize);
    if (one > need16) need16 = one;
    return need16 * 16;
}

/* Whether the coded two-shot could be selected on an instance of this width and dtype, which is the
 * whole of the launcher's condition (r4d_ar_twoshot_coded_ok): bf16, and the four-rank lane form
 * (which codes by default) or the eight-rank under R4D_AR8_CODED. There is no coded two-shot at two
 * or three ranks -- r4d_rows.cpp's rows put the four-rank lane form at four and the eight-rank wire
 * inside ar_twoshot_8rank_exact -- so a slot at those widths need not hold the coded regions. */
inline bool r4d_ar_coded_possible(int world, int dtype_code, bool coded_env) {
    return dtype_code == 0 && (world == 4 || (world == 8 && coded_env));
}

/* Whether an instance of `slot16` words can serve an op that announced `announced16`: the cache's
 * only test (acquire, acquire_at_least), in one place so the rule and the host-only test that counts
 * instances cannot drift. With the sizing off nothing is announced, so every instance of the key
 * fits -- exactly the pre-switch lookup. */
inline bool r4d_ar_slot_fits(int sizing, long slot16, long announced16) {
    return sizing != R4D_AR_SLOT_SIZING_SHARD || slot16 >= announced16;
}

// The two-shot timeline, a diagnostic (r4d.h, `timeline`): per block R4D_AR_TL_WORDS stamps of the
// device wall clock (hipDeviceAttributeWallClockRate), [0] after the sequence step, an (arrive,
// release) pair per handshake, then the end of the block's last local work, so a launch in K
// pieces fills 2 + 2 * (K + 1). R4D_AR_TL_BLOCKS is the wide family's block ceiling.
enum { R4D_AR_TL_WORDS = 2 + 2 * (16 + 1), R4D_AR_TL_BLOCKS = 64 };
