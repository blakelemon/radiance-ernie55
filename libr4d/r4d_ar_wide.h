#pragma once
// r4d_ar_wide.h: shared transport of the wide (ws>2) all-reduce family. Every wide kernel
// (one-shot exact, two-shot exact, two-shot ti8) publishes in the 2*seq flag space (the two-shots
// add the 2s-1 half-step), advances seq_ctrs[b] once per AR (a two-shot in pieces by its piece
// count, reserving the extra flag values it publishes), and lays scratch out as 2*ws slots of
// one stride (parity x source rank). The parity is the launch's, from the parity counters in
// r4d_ar_seq.h, so seq_ctrs is 2 * R4D_AR_WIDE_MAX_BLOCKS words. The constants sizing the shared
// flag/seq/scratch set are defined only here so they cannot drift apart.
//
// The 2-rank pair's transport is not here: it has an acquire-on-load spin and its own block
// ceiling. Its flag/check/wake allocation layout is nevertheless defined here because build()
// allocates one shared layout for every world.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include "r4d_ar_seq.h"
#include "r4d_ar_shards.h"

#define R4D_AR_SPIN_MAX 4000000000ULL
#define R4D_AR_WIDE_MAX_BLOCKS 64
#define R4D_AR_NB_DESIGN 16
#define R4D_AR_WIDE_MAX_PEERS 7

/* The chained two-shot's size gate (r4d_ar_entry.hip's ar_chain): a decode-sized message only,
 * 64 rows of an 8192-wide residual (1 MiB of bf16). Above it the plain launch, so a prefill chunk
 * never holds a block in the chain wait behind a long predecessor. */
constexpr long long kR4dArChainMaxElems = 64LL * 8192LL;
/* A decode-sized message, and never an empty one. ar_setup rejects numel <= 0 before any launch
 * (r4d_ar_entry.hip), but the predicate is the gate's whole contract and the host test calls it
 * directly, so it states both halves. */
inline bool r4d_ar_chain_elems_ok(long long numel) {
  return numel > 0 && numel <= kR4dArChainMaxElems;
}
/* The launch's decision (r4d_ar_entry.hip's ar_chain): the row's `chain` parameter and the size
 * gate, in one place so the entry and the host test cannot disagree. */
inline bool r4d_ar_chain_ok(long long chain, long long numel) {
  return chain != 0 && r4d_ar_chain_elems_ok(numel);
}

// R4D_AR8_PEER_ORDER's values; r4d_ar_entry.hip parses the environment into them.
enum { R4D_AR8_PEER_RANK = 0, R4D_AR8_PEER_NEAR = 1 };

// The one definition of the allocation made by r4d_ar_entry.hip's build(). At world 2 the flags
// are one word per block; at every wide world they are one word per (block, source rank). The next
// 2*maxb words are the two push-check slots: the world-2 kernels use them (r4d_ar_seq.h), while
// the wide allocation reserves but does not use them. A 64-byte (16-word) tail follows. Its first
// word is the wake word: word 3*maxb at world 2 (r4d_ar_link_wake), or the first word after the
// reserved check area at a wide world (r4d_ar_wide_wake). maxb is the allocation's block capacity,
// not the launch's block count.
constexpr unsigned r4d_ar_flag_words(int world, unsigned maxb) {
  return maxb * (unsigned)(world == 2 ? 1 : world);
}
constexpr unsigned r4d_ar_check_words(int world, unsigned maxb) {
  (void)world;  // reserved for every world; read only by the world-2 push check
  return 2u * maxb;
}
constexpr unsigned r4d_ar_wake_word(int world, unsigned maxb) {
  return r4d_ar_flag_words(world, maxb) + r4d_ar_check_words(world, maxb);
}
constexpr unsigned r4d_ar_flags_total_words(int world, unsigned maxb) {
  return r4d_ar_wake_word(world, maxb) + 16u;  // kWakeBytes / sizeof(unsigned int)
}
template <int WS>
__host__ __device__ constexpr unsigned r4d_ar_wide_wake_word() {
  return r4d_ar_wake_word(WS, R4D_AR_WIDE_MAX_BLOCKS);
}
constexpr bool r4d_ar_wide_layout_ok(int world, unsigned maxb) {
  const unsigned used = r4d_ar_flag_words(world, maxb) + r4d_ar_check_words(world, maxb);
  const unsigned wake = r4d_ar_wake_word(world, maxb);
  // wake is one past the last flag/check word, hence strictly past every one of them.
  return wake > r4d_ar_flag_words(world, maxb) && wake == used &&
         r4d_ar_flags_total_words(world, maxb) == wake + 16u;
}
constexpr bool r4d_ar_wide_layout_ok_all() {
  for (int world = 2; world <= 8; ++world)
    if (!r4d_ar_wide_layout_ok(world, world == 2 ? 512u : R4D_AR_WIDE_MAX_BLOCKS))
      return false;
  return true;
}

// The option-carrying eight-rank entry, defined in r4d_ar_twoshot_Nrank_exact.hip. Both that
// translation unit and r4d_ar_entry.hip include this header, so the 36-argument signature and the
// R4D_AR8_PEER_* values cannot drift apart. `chain` selects the chained form (r4d_chain.h) at a
// decode-sized message; the entry passes ar_chain(a, numel), so it is 0 above the size gate.
void r4d_ar_twoshot_8rank_exact_opt(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                    long peer_scratch6, long peer_flags0, long peer_flags1,
                                    long peer_flags2, long peer_flags3, long peer_flags4,
                                    long peer_flags5, long peer_flags6, long my_scratch,
                                    long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                    long out, long n_elem, long dtype, long rank, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    const int* shard_weights, long pieces, long timeline,
                                    long form, int wake, int peer_order, unsigned maxb,
                                    long chain);

// Ascending peer rank throughout; rank[] maps a spin lane to its global source rank. The
// scratch word type is the one per-family difference (int4 exact wire, char ti8 wire).
template <typename S, int NPEERS>
struct R4DArWidePeers {
  S* scratch[NPEERS];
  unsigned int* flags[NPEERS];
  int rank[NPEERS];
};

// Phase-1's peer-array index, shared by the device kernel and the emulator's direct unit test.
// near_first is the eight-rank option: own socket ascending, then the other socket ascending.
// Otherwise lockstep is ascending and ring/split rotate from rank+1, exactly as before the option.
__host__ __device__ constexpr int r4d_ar_wide_peer_at(int rank, int i, int ws, int form,
                                                       bool near_first) {
  if (near_first && ws == 8) {
    const int half = ws / 2;
    int owner;
    if (i < half - 1) {
      owner = half * (rank / half) + i;
      if (owner >= rank) ++owner;
    } else {
      owner = half * (1 - rank / half) + (i - (half - 1));
    }
    return owner < rank ? owner : owner - 1;
  }
  return form == R4D_AR8_FORM_LOCKSTEP ? i : (i + rank) % (ws - 1);
}

// Pure environment-value parsers, callable by the host test without linking the device entry.
// Empty is unset for both switches, as for R4D_AR8_CODED. The wake takes only "1": "0" and an empty
// value are off, silently, and any other non-empty value is off with a one-time warning the entry
// prints, as the peer order does. An empty R4D_AR8_PEER_ORDER silently keeps the default.
inline bool r4d_ar8_wake_parse(const char* e) {
  return e && std::strcmp(e, "1") == 0;
}
inline int r4d_ar8_peer_order_parse(const char* e) {
  if (!e || !*e) return R4D_AR8_PEER_RANK;
  return std::strcmp(e, "near") == 0 ? R4D_AR8_PEER_NEAR : R4D_AR8_PEER_RANK;
}

__device__ __forceinline__ void r4d_ar_store_sys_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void r4d_ar_store_sys_rlx(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int r4d_ar_load_sys_rlx(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* Whether a wide launch may wake its peers (r4d_ar_wide_wake), a pure host predicate so the host
 * test can reach it without a device. The device wake store is the fixed word
 * r4d_ar_wide_wake_word<WS>(), which is only the instance's wake word when build() allocated the
 * flag area with maxb == R4D_AR_WIDE_MAX_BLOCKS (r4d_ar_entry.hip's build): a flag area built for a
 * different capacity puts that word inside another block's flags or past the allocation, so the
 * launch runs without the wake instead. The chained form waits for the whole previous launch to
 * land first, which already touches every peer, so it has no idle path to wake. The eight-rank two-
 * shot is the only caller (the wake option is eight-rank only). */
inline bool r4d_ar_wake_allowed(int world, unsigned maxb, bool chain, bool wake) {
  return wake && !chain && world == 8 && maxb == R4D_AR_WIDE_MAX_BLOCKS;
}

// The wake of a wide instance (R4D_AR8_WAKE): after the chain gate and before the first push or
// wait, a block's first lane stores its own number into every peer's wake word, relaxed at system
// scope. Nothing reads the word and no handshake waits on it. The path between two cards idles
// when nothing crosses it, and a store into the peer's memory more than ~20 us after the last one
// becomes visible there ~4 us late (r4d_ar_link_wake, r4d_ar_seq.h). Every block goes on to the
// first handshake; its thread-0 release/fenced flag publish is sequenced after the wake. On real
// PCIe the emulator cannot show the data-push/flag-publish drain race, wake-store contention, or
// relaxed-store sinking; the first point is covered by that release, the others need real GPUs.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_wide_wake(const R4DArWidePeers<S, NPEERS>& peers) {
  if (threadIdx.x != 0) return;
  const unsigned int v = blockIdx.x;
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    r4d_ar_store_sys_rlx(peers.flags[p] + r4d_ar_wide_wake_word<WS>(), v);
}
__device__ __forceinline__ float r4d_ar_to_f(const float& x) { return x; }
__device__ __forceinline__ float r4d_ar_to_f(const __half& x) { return __half2float(x); }
__device__ __forceinline__ float r4d_ar_to_f(const __hip_bfloat16& x) { return (float)x; }
__device__ __forceinline__ void r4d_ar_from_f(float v, float& o) { o = v; }
__device__ __forceinline__ void r4d_ar_from_f(float v, __half& o) { o = __float2half(v); }
__device__ __forceinline__ void r4d_ar_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

// drain: 0 none, 1 all-thread threadfence_system, 2 single-thread (applied by the publisher
// inside the handshake), 3 s_wait_storecnt 0.
__device__ __forceinline__ void r4d_ar_drain(int drain) {
  if (drain == 1) __threadfence_system();
  else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
}
// acq: 0 acquire-only fence (global_inv, no writeback half), 1 full threadfence_system,
// 2 none -- fine-grained scratch only.
__device__ __forceinline__ void r4d_ar_acquire(int acq) {
  if (acq == 1) __threadfence_system();
  else if (acq != 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Publish `val` to every peer's flag word [b][rank], then wait until each of this block's own
// words has reached or passed it (peers may be a step ahead; counters only grow). One spin lane
// per source, wrap-safe monotonic compare, never equality. Every rank publishes before it waits,
// so there is no cycle; a handshake that cannot complete traps.
//
// `tl`, when not null, takes two wall-clock stamps: when the whole block has issued and drained
// its stores, and when every peer's flag has been seen. A diagnostic: the eight-rank two-shot
// passes it only for a launch asking for its timeline (r4d_ar_tl_stamp).
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_handshake(const R4DArWidePeers<S, NPEERS>& peers,
                                                 unsigned int* __restrict__ my_flags, int b,
                                                 int rank, unsigned int val, int drain, int acq,
                                                 int pub, long long* tl = nullptr) {
  r4d_ar_drain(drain);
  __syncthreads();
  const int tid = threadIdx.x;
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      // One system writeback for the whole publish, then relaxed stores. Per-peer release stores
      // would add writebacks that order nothing, since the flags go to different peers.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r4d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  r4d_ar_acquire(acq);
}

// The two halves of r4d_ar_handshake, for a kernel that tells its peers how far it has come before
// it needs to know how far they have (the eight-rank two-shot's split form). Publish: once this
// block's stores have drained, every peer's word [b][rank] takes `val`.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_publish(const R4DArWidePeers<S, NPEERS>& peers, int b,
                                               int rank, unsigned int val, int drain, int pub) {
  r4d_ar_drain(drain);
  __syncthreads();
  if (threadIdx.x == 0) {
    if (drain == 2) __threadfence_system();
    if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r4d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
}

// Await: wait until each of this block's words from every peer has reached `val`, then acquire
// what they published before it. `tl` as r4d_ar_handshake's, stamped on entry and on release.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_await(const R4DArWidePeers<S, NPEERS>& peers,
                                             unsigned int* __restrict__ my_flags, int b,
                                             unsigned int val, int acq, long long* tl = nullptr) {
  const int tid = threadIdx.x;
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r4d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  r4d_ar_acquire(acq);
}

// The two-shot timeline (layout in r4d_ar_shards.h), one stamp of the device wall clock.
static_assert(R4D_AR_TL_BLOCKS == R4D_AR_WIDE_MAX_BLOCKS, "r4d_ar_shards.h restates the ceiling");
__device__ __forceinline__ void r4d_ar_tl_stamp(long long* tl, int i) {
  if (tl && threadIdx.x == 0) tl[i] = (long long)wall_clock64();
}

// Host side: checks stride and grid against the real allocations. Every scratch, flag and seq
// pointer comes from hipMalloc / hipIpcOpenMemHandle, so the runtime can report its extent; a
// pointer it cannot size is refused.
inline void r4d_ar_check_extent(long p, long need, const char* prefix, const char* what) {
  hipDeviceptr_t base = nullptr;
  size_t sz = 0;
  hipError_t e = hipMemGetAddressRange(&base, &sz, (hipDeviceptr_t)(uintptr_t)p);
  if (e != hipSuccess)
    throw std::runtime_error(std::string(prefix) + ": " + what +
                             " is not an allocation the runtime can size (" +
                             hipGetErrorString(e) + ")");
  const long avail = (long)(((char*)base + sz) - (char*)(uintptr_t)p);
  if (avail < need)
    throw std::runtime_error(std::string(prefix) + ": " + what + " backs " +
                             std::to_string(avail) + " bytes from the given pointer, needs " +
                             std::to_string(need));
}
