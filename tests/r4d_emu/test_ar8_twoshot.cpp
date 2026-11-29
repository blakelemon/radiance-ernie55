/* tests/r4d_emu: the OUTPUT BITS of libr4d's 8-rank exact two-shot all-reduce
 * (libr4d/r4d_ar_twoshot_Nrank_exact.hip, r4d_ar_twoshot_wide_exact_kernel, bf16 wire) on the host SIMT emulator,
 * in all three forms (lockstep, ring, split), against the all-reduce's definition: the elementwise sum of the eight
 * ranks' inputs in fp32, accumulated in ascending rank order from 0.0f, converted to bf16 (libref/ref_collective.cpp,
 * ref_all_reduce lines 177-181 and the store at 186, restated in oracle() below).
 *
 * HOW EIGHT RANKS RUN. The emulator runs one launch at a time, every block of it to completion, on one scheduler
 * (emu/emu.cpp `Sched S`), and a spinning fiber never yields, so the kernel's handshake (each block spins on flags its seven
 * peers' blocks set) can never complete inside one emulated launch. Here each rank is a HOST THREAD that makes its own
 * launch (emu_emit), over host memory that stands in for every rank's scratch, flags and sequence counters; the seven
 * peers' flag stores and pushes are real stores from the other threads, and the spin ends when they land. That needs
 * the emulator to be re-entrant per OS thread: emu.cpp built with -DEMU_THREAD_LOCAL (this test's own build of it; no
 * other test sets it) makes its scheduler thread_local, and below `__shared__` is thread_local too (the kernel's
 * `__shared__` locals are statics on the host). The flag atomics are real acquire/release (`__hip_atomic_*` below) and
 * the spin's s_sleep is sched_yield with a watchdog, so a handshake that cannot complete is reported, not hung.
 * Blocks of one rank still run b = 0..nb-1 one after another, on every rank in the same order; block b only waits on
 * block b of its peers (flag word [b][source rank]), so a rank is never waiting on a block that another rank has not
 * started: no cycle, as on a card where the grids are resident together.
 *
 * WHAT IS NOT RUN. The kernel source's own host launcher (ar_twoshot_launch) spells its launch `<<<nb, nt, 0, st>>>`
 * and cannot be compiled as C++, so CMake builds this test from libr4d/r4d_ar_twoshot_Nrank_exact.hip cut at its
 * "// --- host side ---" marker (the kernels, byte for byte) and plan() below restates the launcher's host logic: shard
 * table (the real r4d_ar_shard_table), block/thread clamps, pieces, peers' rank mapping, kernel selection. Each line
 * says which launcher line it mirrors; a change there must be mirrored here. The entry point (r4d_ar_entry.hip:1420
 * r4d_rad_ar_twoshot_8rank_exact: nb rule, pieces rule, refusals) is not run either; its rules are restated in
 * prod_nb()/prod_pieces() and said in the case table. Flags/seq/scratch are laid out as r4d_ar_wide.h and
 * r4d_ar_seq.h document them (flags: one word per (block, source rank); seq_ctrs: 2 * 64 words; scratch: 2 * ws slots).
 *
 * Built with -fno-strict-aliasing: the kernel reads a 16-byte word (int4) through a `const T*` of its bf16 elements; with the
 * emulator's plain-struct int4 and strict aliasing, g++ -O2 turned every sum into 0 (checked), clang's TBAA may do the same.
 *
 * Every case is run on a fresh instance per form; a case of 1 MiB or less runs two launches back to back on the same
 * instance (other inputs, so the second takes the other slot parity and the next flag values). Poisoned scratch and
 * output, with guard areas after both, show a word the kernel failed to write or wrote out of place. Before the first
 * launch on an instance the unused flag/check/tail words and a post-flags guard are poisoned too: wake must write only
 * its word, with a peer block index, and every other poisoned word must survive. A later launch on the same instance
 * re-poisons only that unused region and the guard, so it runs on the flags the previous launch left, as on a card.
 * Direct host-helper tests cover the peer
 * permutation and exact order plus the pure environment parsers; the entry's cached wrappers and extent check are not
 * runnable here. The OS-thread emulator cannot expose real-PCIe data/flag drain ordering, wake contention or sinking.
 * THE TWO SWITCHES. Every case also runs with the eight-rank two-shot's two launch options (r4d_ar_entry.hip's
 * R4D_AR8_WAKE and R4D_AR8_PEER_ORDER, passed here as template arguments so the test does not read the environment):
 * wake on, peer order `near`, and both, each on a fresh instance and each required to give the same bytes. Lockstep
 * runs all four option sets on every case; ring and split, the timing forms, run the three non-default sets on the
 * cases of at most kOptSmallElems elements (the decode shapes and the forced 64K forms, pieces > 1 among them), so the
 * cross product does not multiply the largest cases' emulator time.
 * THE CHAINED FORM. At a message the entry's ar_chain admits (r4d_ar_chain_ok: the row's `chain` parameter and the
 * 1 MiB gate, both tested in test_host_helpers) every case also runs the chained kernel
 * (r4dchain_ar_twoshot_wide_exact, the same body between r4d_chain_wait and r4d_chain_done) on a fresh instance with
 * the default options, and it must give the plain launch's bytes: on the emulator the wait and the add are no-ops (no
 * engine record reaches a launch here), so this checks that the chained instantiation is the plain body and that the
 * launcher's chain branch keeps the pre-option instantiations. Above the gate the entry stays plain and there is no
 * chained arm. The coded eight-rank entry is not chained at all (r4d_ar_entry.hip passes 0L: its body reads a
 * wave-uniform bases[] byte behind r4d_chain_wait_vec, which skips the scalar-cache invalidate), so it has no arm
 * here either.
 * Env: R4D_AR8_ONLY=<substring of a case name>, R4D_AR8_SKIP_BIG=1 (drop the cases of 4M elements and up),
 * R4D_AR8_TIMEOUT_S (a launch's watchdog, default 120). Memory: the largest case holds about 0.8 GB. */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sched.h>
#include <unistd.h>

#include "rad_plugin.h"      /* rad_bf16_to_f32, rad_f32_to_bf16: the converters libref and libr4d use */
#include <hip/hip_runtime.h> /* the emulator's (tests/r4d_emu/emu) */
#include <hip/hip_bf16.h>

/* ---- the HIP names the all-reduce sources use that the emulator header does not define ------------------------------ */
namespace {
std::atomic<long long> g_deadline_ns{0};
long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
thread_local unsigned t_spins = 0;
/* s_sleep inside a spin: let the other rank threads run; a handshake that has waited past the watchdog is a failure */
void ar8_pause() {
    sched_yield();
    if ((++t_spins & 0x3fffu) == 0 && g_deadline_ns.load(std::memory_order_relaxed) && now_ns() > g_deadline_ns.load()) {
        std::fprintf(stderr, "ar8: a handshake spin ran past the watchdog (a flag that never arrives: lockstep violation or a lost wake)\n");
        std::fflush(stderr);
        _exit(4);
    }
}
}  // namespace
/* __half: only the (uninstantiated) fp16 conversions of r4d_ar_wide.h name it */
struct __half { _Float16 h; };
inline float __half2float(__half x) { return (float)x.h; }
inline __half __float2half(float f) { return __half{(_Float16)f}; }
inline int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
inline unsigned long long wall_clock64() { return (unsigned long long)now_ns() / 10ull; }   /* 100 MHz ticks; only a timeline reads it */
typedef void* hipDeviceptr_t;   /* r4d_ar_wide.h's host-side extent check, which this test never calls */
inline hipError_t hipMemGetAddressRange(hipDeviceptr_t*, size_t*, hipDeviceptr_t) { return 1; }
/* One OS thread a rank: the block's `__shared__` statics must be per thread (they are per block on a card) */
#undef __shared__
#define __shared__ static thread_local
/* Flags are real cross-thread release/acquire stores and loads (system scope on a card) */
#undef __builtin_amdgcn_s_sleep
#define __builtin_amdgcn_s_sleep(n) ar8_pause()
#define __HIP_MEMORY_SCOPE_SYSTEM 5
#define __hip_atomic_load(p, order, scope) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define __hip_atomic_store(p, v, order, scope) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
/* the gfx12 store-counter wait (r4d_ar_drain, `drain == 3`): not x86, and with the store a no-op here it orders nothing */
#define asm if (0) __asm__

#include "ar8_twoshot_device.inc"   /* libr4d/r4d_ar_twoshot_Nrank_exact.hip up to its host side, generated by tests/CMakeLists.txt */

#undef asm

namespace {
constexpr int WS = 8;

/* ---- the launcher's rules, restated ---------------------------------------------------------------------------------- */
/* r4d_ar_entry.hip:875 nb_for and :898 nb_for_shard, and ar_setup :946-966 for a two-shot at eight ranks:
 * the cap is min(nb_cap = R4D_AR_NB_DESIGN, 8); a shard of up to kTsDecodeShard (43008) words takes nb_for_shard, a larger one nb_for. */
int nb_for(long words16, int max_nb) {
    long nb = words16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > max_nb) nb = max_nb;
    if (nb > words16) nb = words16 > 0 ? words16 : 1;
    return (int)nb;
}
int nb_for_shard(long shard16, int max_nb) {
    long nb = shard16 / 2688;
    if (nb < 2) nb = 2;
    if (nb > 8) nb = 8;
    if (nb > max_nb) nb = max_nb;
    if (nb > shard16) nb = shard16 > 0 ? shard16 : 1;
    return (int)nb;
}
int prod_nb(long basis) { return basis <= 43008 ? nb_for_shard(basis, 8) : nb_for(basis, 8); }
/* r4d_ar_entry.hip:305 ar8_pieces_for: under pieces_min (262144) one piece, else the instance's count or the size rule */
int prod_pieces(long numel) { return numel < R4D_AR8_MIN_ELEMS_DEFAULT ? 1 : r4d_ar8_auto_pieces(numel); }

struct Case {
    const char* name;
    long n;               /* bf16 elements per rank */
    int nt;               /* threads a block (launcher clamps to 64..1024) */
    int nb;               /* 0: the entry's rule */
    int pieces;           /* 0: the entry's rule; else forced (below 262144 elements the entry itself would use 1) */
    const int* w;         /* shard weights, null: the even split */
    long slack;           /* slot stride beyond 2 * sh_max, in 16-byte words */
    bool big;
};
const int kW[8] = {1, 1, 2, 0, 4, 1, 1, 3};   /* a rank with weight 0 owns nothing and only pushes, gathers and handshakes */
const Case kCases[] = {
    /* the model's messages (TP8 residual, bf16): decode 8 and 64 rows, prefill 2048 rows */
    {"8x512",            8L * 512,         64,  0,  0, nullptr, 0,  false},
    {"64x4096",          64L * 4096,       64,  0,  0, nullptr, 0,  false},
    {"64x4096_nt256",    64L * 4096,       256, 0,  0, nullptr, 0,  false},
    {"2048x512",         2048L * 512,      64,  0,  0, nullptr, 0,  false},
    {"2048x4096",        2048L * 4096,     64,  0,  0, nullptr, 0,  true },
    /* the one-shot / two-shot boundary at eight ranks (8192 elements) */
    {"8192-64",          8192 - 64,        64,  0,  0, nullptr, 0,  false},
    {"8192",             8192,             64,  0,  0, nullptr, 0,  false},
    {"8192+64",          8192 + 64,        64,  0,  0, nullptr, 0,  false},
    /* the piece-count steps of r4d_ar8_auto_pieces: 262144 -> 2 pieces, 1048576 -> 4, 4194304 -> 8 */
    {"pieces1_262080",   262144 - 64,      64,  0,  0, nullptr, 0,  false},
    {"pieces4_4194240",  4194304 - 64,     64,  0,  0, nullptr, 0,  true },
    {"pieces8_4194304",  4194304,          64,  0,  0, nullptr, 0,  true },
    /* not a multiple of the shard granularity (n16 % 8 != 0): the kernel launcher accepts and splits 65,64,.. words; the entry refuses it without weights */
    {"uneven_4104",      4104,             64,  0,  0, nullptr, 0,  false},
    {"uneven_pieces",    262144 + 8 * 3,   64,  0,  0, nullptr, 0,  false},
    /* forced forms of the launch: many pieces on few blocks, a wider slot stride, an empty shard */
    {"pieces16_nb2",     65536,            64,  2,  16, nullptr, 0,  false},
    {"stride_slack",     65536,            64,  3,  3,  nullptr, 37, false},
    {"weights_empty",    65536,            64,  0,  3,  kW,     0,  false},
    /* R4D_AR_SLOT_SIZING=shard's slot: the 2048x512 band's bound sized for two shards (2 * 16384
     * words) while this 64x512 message needs 1024 -- the production case, where the slot is sized
     * from the declared bound and the message is smaller. The guard bytes after every slot must
     * survive, as for a slot exactly the message's size. */
    {"bound_slot_64x512", 64L * 512,      64,  0,  0,  nullptr, 31744, false},
};

struct Plan {
    long n16, off[WS + 1], sh_max, stride16;
    int nb, nt, np, form;
    bool pieced;
    R4DArShardOff<WS> sh;
};
/* r4d_ar_twoshot_Nrank_exact.hip ar_twoshot_launch (the host side, lines 421-): the same clamps in the same order */
Plan plan(const Case& c, int form) {
    Plan p{};
    p.form = form;
    if ((c.n * 2) % 16) throw std::runtime_error("n*esize not 16B-aligned");
    p.n16 = c.n * 2 / 16;
    if (!c.w && p.n16 < WS) throw std::runtime_error("shorter than one word a rank");
    p.sh_max = r4d_ar_shard_table(p.n16, WS, c.w, p.off);
    for (int s = 0; s <= WS; ++s) p.sh.off[s] = (int)p.off[s];
    p.sh.sh_max = (int)p.sh_max;
    p.stride16 = 2 * p.sh_max + c.slack;
    /* ar_setup's basis: words16 / world for even shards, the weighted table's longest shard otherwise */
    int nb = c.nb ? c.nb : prod_nb(c.w ? p.sh_max : p.n16 / WS);
    if (nb < 1) nb = R4D_AR_NB_DESIGN;
    if (nb > p.sh_max) nb = (int)p.sh_max;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    p.nb = nb;
    int nt = c.nt;
    if (nt < 64) nt = 64;
    if (nt > 1024) nt = 1024;
    p.nt = nt;
    const int pieces = c.pieces ? c.pieces : prod_pieces(c.n);
    if (pieces < 1 || pieces > R4D_AR_TS_MAX_PIECES) throw std::runtime_error("pieces outside 1..16");
    const long words_a_block = (p.sh_max + nb - 1) / nb;
    p.np = (int)(pieces < words_a_block ? pieces : words_a_block);
    p.pieced = p.np > 1;
    return p;
}

/* ---- memory ---------------------------------------------------------------------------------------------------------- */
struct Mem {
    void* p = nullptr;
    size_t bytes = 0;
    void alloc(size_t b) {
        free_();
        bytes = (b + 63) / 64 * 64 + 64;
        p = std::aligned_alloc(64, bytes);
        if (!p) { std::fprintf(stderr, "out of memory (%zu bytes)\n", bytes); std::exit(2); }
    }
    void free_() { std::free(p); p = nullptr; }
    ~Mem() { free_(); }
    Mem() = default;
    Mem(const Mem&) = delete;
    Mem& operator=(const Mem&) = delete;
};

/* splitmix64 */
struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

/* Inputs: bf16 bit patterns built field by field, finite and normal. Mostly moderate exponents, with a tail of huge and tiny
 * magnitudes so that a sum's value depends on the order of the additions, and sign-flipped copies of the previous rank's word
 * (exact cancellation, then the small terms decide the result). */
void gen_inputs(std::vector<uint16_t*>& in, long n, uint64_t seed) {
    for (int r = 0; r < WS; ++r) {
        Rng g{seed * 1000003ull + (uint64_t)r * 7919ull + 1};
        uint16_t* v = in[r];
        for (long i = 0; i < n; ++i) {
            const uint64_t x = g.next();
            const unsigned k = (unsigned)(x >> 56) % 100u;
            const unsigned mant = (unsigned)(x >> 8) & 0x7fu, sign = (unsigned)x & 1u;
            unsigned e;
            if (r & 1 && k < 22) { v[i] = (uint16_t)(in[r - 1][i] ^ 0x8000u); continue; }   /* cancels the rank before */
            if (k < 60) e = 127u - 6u + (unsigned)((x >> 16) % 13u);                  /* 2^-6 .. 2^6 */
            else if (k < 76) e = 127u + 10u + (unsigned)((x >> 16) % 31u);            /* 2^10 .. 2^40 */
            else if (k < 92) e = 127u - 40u + (unsigned)((x >> 16) % 31u);            /* 2^-40 .. 2^-10 */
            else { v[i] = (uint16_t)(sign << 15); continue; }                          /* +-0 */
            v[i] = (uint16_t)((sign << 15) | (e << 7) | mant);
        }
    }
}

/* libref/ref_collective.cpp ref_all_reduce 177-181: s = 0.0f; s += x_r for r = 0..world-1 (fp32, ascending rank); stored with
 * rad_f32_to_bf16 (the dtype store, :186). Also counts the elements an other order of the same additions would change. */
long oracle(const std::vector<uint16_t*>& in, long n, uint16_t* ref) {
    long sensitive = 0;
    for (long i = 0; i < n; ++i) {
        float s = 0.0f, d = 0.0f;
        for (int r = 0; r < WS; ++r) s += rad_bf16_to_f32(in[r][i]);
        for (int r = WS - 1; r >= 0; --r) d += rad_bf16_to_f32(in[r][i]);
        ref[i] = rad_f32_to_bf16(s);
        sensitive += rad_f32_to_bf16(d) != ref[i];
    }
    return sensitive;
}

constexpr size_t kGuard = 4096;                 /* bytes of poison after scratch, output and flags */
constexpr uint8_t kScratchPoison = 0xA5, kOutPoison = 0xCD, kFlagPoison = 0xA5;
constexpr uint32_t kFlagSentinel = 0xA5A5A5A5u;
/* The same helper build() uses for its allocation, not a second formula. The test's pre-option
 * `2 * maxb * 2` check term over-reserved this area: build() and r4d_archk_word use exactly
 * 2*maxb check words (and the wide kernels use none), so it was not describing live words. */
constexpr unsigned kFlagWords = r4d_ar_flags_total_words(WS, R4D_AR_WIDE_MAX_BLOCKS);
constexpr unsigned kWakeWord = r4d_ar_wide_wake_word<WS>();
static_assert(kWakeWord == r4d_ar_wake_word(WS, R4D_AR_WIDE_MAX_BLOCKS),
              "the test and build() must use the same wake layout");
static_assert(kWakeWord < kFlagWords, "the wake word is inside the flags allocation");
static_assert(r4d_ar_wide_layout_ok_all(), "every supported world has a disjoint wake word");
constexpr unsigned kSeqWords = 2 * R4D_AR_WIDE_MAX_BLOCKS + 1;

struct Instance {
    Mem scratch[WS], flags[WS], seq[WS];
    long slot_bytes = 0;
    void init(const Plan& p) {
        slot_bytes = 2L * WS * p.stride16 * 16;
        for (int r = 0; r < WS; ++r) {
            scratch[r].alloc((size_t)slot_bytes + kGuard);
            std::memset(scratch[r].p, kScratchPoison, (size_t)slot_bytes + kGuard);
            flags[r].alloc((size_t)kFlagWords * 4 + kGuard);
            seq[r].alloc(kSeqWords * 4);
            std::memset(seq[r].p, 0, kSeqWords * 4);
        }
    }
};

/* Poison everything except the live [0, nb*WS) flags before every launch. The kernels require
 * those live words to start at zero; all unused block flags, both check slots, the wake word,
 * the rest of the tail and the post-flags guard must survive as kFlagSentinel/kFlagPoison. */
void poison_flags(Instance& I, const Plan& p) {
    for (int r = 0; r < WS; ++r) {
        std::memset(I.flags[r].p, kFlagPoison, (size_t)kFlagWords * 4 + kGuard);
        std::memset(I.flags[r].p, 0, (size_t)p.nb * WS * 4);
    }
}

/* Re-poison for a later launch on the same instance (k > 0): the live [0, nb*WS) flags stay as the
 * previous launch left them -- its monotone counters are what the next launch waits on and
 * publishes past, as on a card. Only the words no launch has written (the unused block flags, the
 * check slots, the wake word, the rest of the tail) and the post-flags guard return to their
 * poison, so a stray write by launch k is still caught. The same per rank, since only this rank's
 * kernel wrote its own flags. */
void repopulate_flags(Instance& I, const Plan& p) {
    for (int r = 0; r < WS; ++r) {
        const size_t live = (size_t)p.nb * WS * 4;
        std::memset((uint8_t*)I.flags[r].p + live, kFlagPoison, (size_t)kFlagWords * 4 + kGuard - live);
    }
}

bool guard_ok(const Mem& m, size_t used, uint8_t poison);
bool flags_ok(const Instance& I, const Plan& p, bool wake, int launch, std::string& why) {
    for (int r = 0; r < WS; ++r) {
        const uint32_t* f = (const uint32_t*)I.flags[r].p;
        for (unsigned i = (unsigned)p.nb * WS; i < kFlagWords; ++i) {
            const bool is_wake = i == kWakeWord;
            if (is_wake && wake) {
                if (f[i] == kFlagSentinel || f[i] >= (unsigned)p.nb) {
                    why = "launch " + std::to_string(launch) + " rank " + std::to_string(r) +
                          ": wake word is " + std::to_string(f[i]) + ", expected a peer block < " +
                          std::to_string(p.nb) + " (sentinel means no peer wrote it)";
                    return false;
                }
            } else if (f[i] != kFlagSentinel) {
                why = "launch " + std::to_string(launch) + " rank " + std::to_string(r) +
                      ": flag word " + std::to_string(i) + (is_wake ? " (wake off)" : "") +
                      " changed from the sentinel to " + std::to_string(f[i]);
                return false;
            }
        }
        if (!guard_ok(I.flags[r], (size_t)kFlagWords * 4, kFlagPoison)) {
            why = "launch " + std::to_string(launch) + " rank " + std::to_string(r) +
                  ": flags written past the allocation";
            return false;
        }
    }
    return true;
}

template <bool PIECED, int FORM, bool WAKE, bool NEAR, bool CHAIN>
void launch_one(const Plan& p, Instance& I, int rank, const uint16_t* in, uint16_t* out, int drain, int acq, int pub) {
    R4DArWidePeers<int4, WS - 1> peers{};
    for (int i = 0; i < WS - 1; ++i) {
        const int pr = i < rank ? i : i + 1;   /* ar_twoshot_launch: peers.rank[i] = (i < rank) ? i : i + 1 */
        peers.scratch[i] = (int4*)I.scratch[pr].p;
        peers.flags[i] = (unsigned int*)I.flags[pr].p;
        peers.rank[i] = pr;
    }
    /* The chained form is the same body between r4d_chain_wait and r4d_chain_done; on the
     * emulator both are no-ops (no engine record reaches a launch here, r4d_chain.h), so the
     * chained arm must give the plain launch's bytes. The launcher's chain branch selects only
     * the pre-option instantiations (WAKE/NEAR false), as the macro below does. */
    using KernelFn = void (*)(const int4*, R4DArWidePeers<int4, WS - 1>, const int4*,
                              unsigned int*, int4*, unsigned int*, R4DArShardOff<WS>, int, int,
                              int, int, int, long long*, unsigned int*, int, long long*);
    KernelFn kernel = CHAIN
        ? &r4dchain_ar_twoshot_wide_exact<__hip_bfloat16, 8, WS, PIECED, FORM, WAKE, NEAR>
        : &r4d_ar_twoshot_wide_exact_kernel<__hip_bfloat16, 8, WS, PIECED, FORM, WAKE, NEAR>;
    emu_emit(CHAIN ? "r4dchain_ar_twoshot_wide_exact" : "r4d_ar_twoshot_wide_exact_kernel",
             kernel, dim3((unsigned)p.nb), dim3((unsigned)p.nt), 0,
             (const int4*)in, peers, (const int4*)I.scratch[rank].p, (unsigned int*)I.flags[rank].p, (int4*)out,
             (unsigned int*)I.seq[rank].p, p.sh, (int)p.stride16, rank, drain, acq, pub,
             (long long*)nullptr, (unsigned int*)nullptr, p.np, (long long*)nullptr);
}
template <int FORM, bool WAKE, bool NEAR, bool CHAIN>
void launch_form(const Plan& p, Instance& I, int rank, const uint16_t* in, uint16_t* out, int drain, int acq, int pub) {
    if (p.pieced) launch_one<true, FORM, WAKE, NEAR, CHAIN>(p, I, rank, in, out, drain, acq, pub);
    else launch_one<false, FORM, WAKE, NEAR, CHAIN>(p, I, rank, in, out, drain, acq, pub);
}
/* The form and the two options as template arguments (the launcher's own dispatch, r4d_ar_entry.hip
 * aside: here they are arguments, so the test does not depend on the environment). A chained
 * launch takes the chain branch, which keeps the pre-option instantiations. */
#define AR8_LAUNCH_FORM(F)                                                            \
    do {                                                                              \
        if (chain) {                                                                  \
            launch_form<F, false, false, true>(p, I, rank, in, out, drain, acq, pub); \
        } else if (wake) {                                                            \
            if (near_first) launch_form<F, true, true, false>(p, I, rank, in, out, drain, acq, pub); \
            else           launch_form<F, true, false, false>(p, I, rank, in, out, drain, acq, pub); \
        } else {                                                                      \
            if (near_first) launch_form<F, false, true, false>(p, I, rank, in, out, drain, acq, pub); \
            else           launch_form<F, false, false, false>(p, I, rank, in, out, drain, acq, pub); \
        }                                                                             \
    } while (0)
void launch_rank(const Plan& p, Instance& I, int rank, const uint16_t* in, uint16_t* out, bool wake, bool near_first, bool chain) {
    /* r4d_cfg_ar's defaults (r4d_rows.cpp:12825): pub 1; drain 3 and acq 0 are the tuned rows' usual; the bits do not depend on them */
    const int drain = 3, acq = 0, pub = 1;
    switch (p.form) {
        case R4D_AR8_FORM_RING:  AR8_LAUNCH_FORM(R4D_AR8_FORM_RING); break;
        case R4D_AR8_FORM_SPLIT: AR8_LAUNCH_FORM(R4D_AR8_FORM_SPLIT); break;
        default:                 AR8_LAUNCH_FORM(R4D_AR8_FORM_LOCKSTEP); break;
    }
}
#undef AR8_LAUNCH_FORM

const char* form_name(int f) { return f == R4D_AR8_FORM_RING ? "ring" : f == R4D_AR8_FORM_SPLIT ? "split" : "lockstep"; }
const char* opt_name(bool wake, bool near_first) {
    return wake ? (near_first ? "wake+near" : "wake") : (near_first ? "near" : "default");
}
/* Cases of at most this many elements run the non-default option sets on every form: the model's
 * decode shapes, the 8192 boundary, the 64K forced forms (pieces 3 and 16, a wider slot stride, an
 * empty shard) and uneven_pieces (two pieces) -- so the split form's waits between pushes are
 * exercised with the peer order changed and with pieces > 1, not only in lockstep. */
constexpr long kOptSmallElems = 262144;

bool guard_ok(const Mem& m, size_t used, uint8_t poison) {
    const uint8_t* b = (const uint8_t*)m.p + used;
    for (size_t i = 0; i < kGuard; ++i) if (b[i] != poison) return false;
    return true;
}

/* Direct tests that do not depend on output bits: a silent NEAR fallback cannot pass the exact
 * sequence check, and the pure environment parsers can be called without the device entry. The
 * cached ar8_env_* wrappers and the host launcher's hipMemGetAddressRange extent check are not
 * emulated: the wrappers live in r4d_ar_entry.hip with the unresolved device entry, and this
 * test's HIP stub deliberately reports every extent as unavailable. */
int test_host_helpers() {
    int fails = 0;
    for (int form = R4D_AR8_FORM_LOCKSTEP; form <= R4D_AR8_FORM_SPLIT; ++form) {
        for (int near_first = 0; near_first <= 1; ++near_first) {
            for (int rank = 0; rank < WS; ++rank) {
                R4DArWidePeers<int4, WS - 1> peers{};
                for (int i = 0; i < WS - 1; ++i)
                    peers.rank[i] = i < rank ? i : i + 1;
                std::vector<int> want;
                if (near_first) {
                    // Independent expected sequence: own socket ascending, then the other socket.
                    for (int group = 0; group < 2; ++group) {
                        const int socket = (rank / (WS / 2) + group) % 2;
                        for (int owner = socket * (WS / 2); owner < (socket + 1) * (WS / 2); ++owner)
                            if (owner != rank) want.push_back(owner);
                    }
                } else if (form == R4D_AR8_FORM_LOCKSTEP) {
                    for (int i = 0; i < WS - 1; ++i) want.push_back(peers.rank[i]);
                } else {
                    for (int i = 0; i < WS - 1; ++i)
                        want.push_back(peers.rank[(i + rank) % (WS - 1)]);
                }
                bool seen[WS - 1] = {};
                std::vector<int> got;
                bool ok = true;
                for (int i = 0; i < WS - 1; ++i) {
                    const int p = r4d_ar_wide_peer_at(rank, i, WS, form, near_first != 0);
                    if (p < 0 || p >= WS - 1 || seen[p]) ok = false;
                    else seen[p] = true;
                    const int owner = p < rank ? p : p + 1;
                    if (owner == rank) ok = false;
                    got.push_back(owner);
                }
                if (!ok || got != want) {
                    std::fprintf(stderr,
                                 "ar8: peer order form=%d near=%d rank=%d mismatch (permutation=%s)\n",
                                 form, near_first, rank, ok ? "yes" : "no");
                    ++fails;
                }
            }
        }
    }
    /* Only "1" turns the wake on: empty/0 are off, and so is any other non-empty value (the entry
     * warns once for those). The off values must all read the same, so a typo cannot enable it. */
    struct WakeValue { const char* e; bool on; } wake_values[] = {
        {nullptr, false}, {"", false}, {"0", false}, {"1", true},
        {"false", false}, {"off", false}, {"2", false}, {"01", false}, {"true", false},
    };
    for (const auto& t : wake_values)
        if (r4d_ar8_wake_parse(t.e) != t.on) {
            std::fprintf(stderr, "ar8: wake parser mismatch for %s\n", t.e ? t.e : "(null)");
            ++fails;
        }
    /* r4d_ar_wake_allowed, the guard the eight-rank launch site applies (r4d_ar_entry.hip): the
     * wake needs world 8, the flag area built for R4D_AR_WIDE_MAX_BLOCKS (build()'s maxb, before
     * R4D_AR_MAX_BLOCKS caps the launch counts) and no chain. 16 is a capacity that would put the
     * fixed wake word inside the live flags; 64 is the layout's. */
    struct WakeAllowed { int world; unsigned maxb; bool chain, wake, want; } wake_allowed[] = {
        {8, 64, false, true,  true},    /* the only combination that wakes */
        {8, 64, false, false, false},  /* the switch is off */
        {8, 64, true,  true,  false},  /* chained: the gate already waited on every peer */
        {8, 64, true,  false, false},
        {8, 16, false, true,  false},  /* built for 16 blocks: the fixed word is not the wake word */
        {8, 16, true,  true,  false},
        {8, 16, false, false, false},
        {8, 0,  false, true,  false},  /* no capacity at all */
        {8, 32, false, true,  false},  /* any other capacity but 64 */
        {4, 64, false, true,  false},  /* the option is eight-rank only */
        {2, 64, false, true,  false},
    };
    for (const auto& t : wake_allowed)
        if (r4d_ar_wake_allowed(t.world, t.maxb, t.chain, t.wake) != t.want) {
            std::fprintf(stderr, "ar8: wake guard mismatch for world=%d maxb=%u chain=%d wake=%d\n",
                         t.world, t.maxb, (int)t.chain, (int)t.wake);
            ++fails;
        }
    if (!r4d_ar_wake_allowed(WS, R4D_AR_WIDE_MAX_BLOCKS, false, true) ||
        r4d_ar_wake_allowed(WS, R4D_AR_WIDE_MAX_BLOCKS / 4u, false, true)) {
        std::fprintf(stderr, "ar8: the wake guard disagrees with the flag layout constants\n");
        ++fails;
    }
    /* ar_chain's size gate (r4d_ar_entry.hip), the shared predicate: a decode-sized message at or
     * below 64 rows of 8192 (1 MiB of bf16) chains, one element above stays plain, and an empty
     * message is not a decode-sized one. */
    if (r4d_ar_chain_elems_ok(0) || !r4d_ar_chain_elems_ok(64LL * 8192) ||
        r4d_ar_chain_elems_ok(64LL * 8192 + 1) || r4d_ar_chain_elems_ok(-1)) {
        std::fprintf(stderr, "ar8: the chain size gate disagrees with ar_chain\n");
        ++fails;
    }
    /* The launch's own decision (r4d_ar_chain_ok, r4d_ar_wide.h): the row's `chain` parameter and
     * the gate, at and above the boundary. The entry that calls it needs the device (ar_setup), so
     * the predicate is what this test can reach; the dispatch it selects is launch_one's CHAIN
     * arm, which the cases above run at every size the gate admits. */
    struct ChainOk { long long chain, numel; bool want; } chain_ok[] = {
        {0, 64LL * 8192, false}, {1, 0, false},        {1, 1, true},
        {1, 64LL * 8192, true},  {1, 64LL * 8192 + 1, false}, {2, 64LL * 8192, true},
    };
    for (const auto& t : chain_ok)
        if (r4d_ar_chain_ok(t.chain, t.numel) != t.want) {
            std::fprintf(stderr, "ar8: chain decision mismatch for chain=%lld numel=%lld\n",
                         t.chain, t.numel);
            ++fails;
        }
    struct OrderValue { const char* e; int order; } order_values[] = {
        {nullptr, R4D_AR8_PEER_RANK}, {"", R4D_AR8_PEER_RANK}, {"rank", R4D_AR8_PEER_RANK},
        {"near", R4D_AR8_PEER_NEAR}, {"bad", R4D_AR8_PEER_RANK},
    };
    for (const auto& t : order_values)
        if (r4d_ar8_peer_order_parse(t.e) != t.order) {
            std::fprintf(stderr, "ar8: peer-order parser mismatch for %s\n", t.e ? t.e : "(null)");
            ++fails;
        }
    if (r4d_ar_wake_word(2, 512) != 1536 || r4d_ar_wake_word(4, 64) != 384 ||
        r4d_ar_wake_word(8, 64) != 640 || r4d_ar_flags_total_words(8, 64) != 656) {
        std::fprintf(stderr, "ar8: shared flag layout changed its numeric offsets\n");
        ++fails;
    }
    std::printf("[ar8] host helpers: peer orders, environment parsers, flag layout : %s\n",
                fails ? "FAIL" : "PASS");
    return fails;
}

/* one case on every form; returns the number of failures */
int run_case(const Case& c, int case_idx) {
    const int reps = c.n <= (1 << 20) ? 2 : 1;
    std::vector<Mem> inm((size_t)reps * WS), refm((size_t)reps);
    std::vector<std::vector<uint16_t*>> in((size_t)reps, std::vector<uint16_t*>(WS));
    std::vector<long> sensitive((size_t)reps);
    for (int k = 0; k < reps; ++k) {
        for (int r = 0; r < WS; ++r) { inm[(size_t)k * WS + r].alloc((size_t)c.n * 2); in[(size_t)k][r] = (uint16_t*)inm[(size_t)k * WS + r].p; }
        refm[(size_t)k].alloc((size_t)c.n * 2);
        gen_inputs(in[(size_t)k], c.n, 0x5eed0000ull + (uint64_t)case_idx * 16 + (uint64_t)k);
        sensitive[(size_t)k] = oracle(in[(size_t)k], c.n, (uint16_t*)refm[(size_t)k].p);
    }
    std::vector<Mem> outm(WS);
    for (int r = 0; r < WS; ++r) outm[r].alloc((size_t)c.n * 2 + kGuard);

    int fails = 0;
    /* One option set (or the chained arm) on a fresh instance: every launch must give the oracle's
     * bytes, leave the flags/scratch as the layout says, and every rank must agree. */
    auto run_set = [&](const Plan& p, bool wake, bool near_first, bool chain) {
        Instance I;
        I.init(p);
        bool ok = true;
        std::string why;
        for (int k = 0; k < reps && ok; ++k) {
            for (int r = 0; r < WS; ++r) {
                std::memset(outm[r].p, kOutPoison, (size_t)c.n * 2 + kGuard);
            }
            if (k == 0) poison_flags(I, p);   /* the first launch needs the live flags at zero */
            else        repopulate_flags(I, p);   /* later ones keep the flags the last launch left */
            const long long tmo = std::getenv("R4D_AR8_TIMEOUT_S") ? std::atoll(std::getenv("R4D_AR8_TIMEOUT_S")) : 120;
            g_deadline_ns.store(now_ns() + tmo * 1000000000ll);
            std::vector<std::thread> th;
            for (int r = 0; r < WS; ++r)
                th.emplace_back([&, r] { launch_rank(p, I, r, in[(size_t)k][r], (uint16_t*)outm[r].p, wake, near_first, chain); });
            for (auto& t : th) t.join();
            g_deadline_ns.store(0);
            if (!flags_ok(I, p, wake, k, why)) ok = false;
            const uint16_t* ref = (const uint16_t*)refm[(size_t)k].p;
            for (int r = 0; r < WS && ok; ++r) {
                const uint16_t* o = (const uint16_t*)outm[r].p;
                if (std::memcmp(o, ref, (size_t)c.n * 2) != 0) {
                    long bad = 0, first = -1;
                    for (long i = 0; i < c.n; ++i) if (o[i] != ref[i]) { if (first < 0) first = i; ++bad; }
                    char b[256];
                    std::snprintf(b, sizeof b, "launch %d rank %d: %ld of %ld words differ from the oracle, first at %ld (got %04x want %04x)",
                                  k, r, bad, c.n, first, o[first], ref[first]);
                    why = b;
                    ok = false;
                } else if (!guard_ok(outm[r], (size_t)c.n * 2, kOutPoison)) {
                    why = "launch " + std::to_string(k) + " rank " + std::to_string(r) + ": output written past its end";
                    ok = false;
                }
            }
            for (int r = 1; r < WS && ok; ++r)
                if (std::memcmp(outm[r].p, outm[0].p, (size_t)c.n * 2) != 0) {
                    why = "launch " + std::to_string(k) + ": rank " + std::to_string(r) + "'s output differs from rank 0's";
                    ok = false;
                }
            for (int r = 0; r < WS && ok; ++r)
                if (!guard_ok(I.scratch[r], (size_t)I.slot_bytes, kScratchPoison)) {
                    why = "launch " + std::to_string(k) + ": rank " + std::to_string(r) + "'s scratch written past its slots";
                    ok = false;
                }
        }
        if (c.n >= 4096 && sensitive[0] == 0) { ok = false; why += " [inputs not order sensitive: the test would not see a changed fold order]"; }
        std::printf("[ar8] %-16s n=%-8ld form=%-8s opts=%-9s kernel=<bf16,8,8,PIECED=%d,FORM=%d> pieces=%d(asked %d) nb=%d nt=%d sh_max=%ld stride16=%ld "
                    "launches=%d order_sensitive=%ld/%ld : %s%s%s\n",
                    c.name, c.n, form_name(p.form), chain ? "chained" : opt_name(wake, near_first),
                    (int)p.pieced, p.form, p.np, c.pieces ? c.pieces : prod_pieces(c.n), p.nb, p.nt,
                    p.sh_max, p.stride16, reps, sensitive[0], c.n, ok ? "PASS" : "FAIL",
                    ok ? "" : " -- ", ok ? "" : why.c_str());
        std::fflush(stdout);
        fails += ok ? 0 : 1;
    };
    for (int form = R4D_AR8_FORM_LOCKSTEP; form <= R4D_AR8_FORM_SPLIT; ++form) {
        const Plan p = plan(c, form);
        /* The option sets, in this order: the default launch, wake, near, both. Lockstep runs all
         * four on every case; ring and split (the timing forms) run the three non-default sets on
         * the smallest cases only, so the cross product does not multiply the largest cases'
         * emulator time. Every set gets a fresh instance (live flags zero, unused words poisoned). */
        const int nopt = (form == R4D_AR8_FORM_LOCKSTEP || c.n <= kOptSmallElems) ? 4 : 1;
        for (int oi = 0; oi < nopt; ++oi) {
            const bool wake = (oi & 1) != 0, near_first = (oi & 2) != 0;
            run_set(p, wake, near_first, false);
        }
        /* The chained form (r4d_chain.h) where the entry's ar_chain admits the message: the same
         * body between a wait and an add that are no-ops here, so the bytes must be the plain
         * launch's. Only the default options: the launcher's chain branch keeps the pre-option
         * instantiations. Above the size gate the entry stays plain, so there is no chained arm. */
        if (r4d_ar_chain_elems_ok(c.n)) run_set(p, false, false, true);
    }
    return fails;
}
}  // namespace

int main() {
    const char* only = std::getenv("R4D_AR8_ONLY");
    const bool skip_big = std::getenv("R4D_AR8_SKIP_BIG") && std::atoi(std::getenv("R4D_AR8_SKIP_BIG")) != 0;
    int fails = test_host_helpers(), ran = 0;
    for (size_t i = 0; i < sizeof kCases / sizeof kCases[0]; ++i) {
        const Case& c = kCases[i];
        if (only && !std::strstr(c.name, only)) continue;
        if (skip_big && c.big) continue;
        fails += run_case(c, (int)i);
        ++ran;
    }
    if (ran == 0) { std::fprintf(stderr, "no case selected\n"); return 2; }
    std::printf("%s: %d case(s) x 3 forms x up to 4 option sets + the chained arm, %d failure(s)\n", fails ? "FAIL" : "PASS", ran, fails);
    return fails ? 1 : 0;
}
