/* r4d_ar_gather_chunk.h -- the all-gather's slot cap and the chunk plan it implies, host-pure.
 *
 * An all_gather instance's IPC scratch is one slot per (parity, source rank), each slot a whole
 * message (r4d_ar_entry.hip's one sizing rule for the family). A message far larger than one
 * rendezvous needs -- the ERNIE 5.5 latent partition's u8 staging gather, 86 MB at a 1M-token
 * bound -- therefore costs 2 * world slots of that size, 1.37 GB a card at TP8. The cap
 * (R4D_AG_SLOT_MAX_BYTES, default 8 MiB, 0 = the old one-slot-a-message behaviour) bounds the
 * slot; the entry then issues the gather as consecutive chunks of at most one slot each, every
 * chunk a normal complete gather (same rendezvous, flags and sequence counters) whose words land
 * at the offset they have in the single-shot layout.
 *
 * The plan is a pure function of the message's 16-byte word count and the slot's, so every rank
 * computes the same chunk count and the same boundaries from its own (identical) numel: no rank
 * can run a different number of chunks, which is what would hang the rendezvous. It is also what
 * a recorded pass needs -- the launch sequence, and each launch's grid, depend on numel alone.
 * The cap itself is an environment knob, so (as with R4D_AR_MAX_BLOCKS) a pass recorded under one
 * value is replayed under the same one: the value fixes the launch count, and the tape holds it.
 *
 * Nothing here allocates or talks to the runtime: the .hip launchers and the host test share it.
 * The placement helpers at the bottom are the kernels' own index arithmetic, so a host test holds
 * the chunked launch to the single-shot one without a card. The count helpers there are the
 * optional `counts` operand's bound (r4d_ag_count16 / r4d_ag_chunk_lim), shared by the kernels and
 * the host test for the same reason: a count changes only how many words a copy moves, never the
 * plan, the launch grid or a handshake.
 */
#ifndef R4D_AR_GATHER_CHUNK_H
#define R4D_AR_GATHER_CHUNK_H

/* The default slot ceiling, and the name of the environment variable that overrides it. Both are
 * restated in arch/ernie55/ernie55.cpp (the memory line quotes the gather scratch), which links no
 * libr4d symbol; the two must agree. */
enum { R4D_AG_SLOT_MAX_BYTES_DEFAULT = 8 * 1024 * 1024 };

/* The slot's capacity in 16-byte words for a message of `n16` words: the slot, or the whole
 * message when it fits (the old single launch). `slot16` <= 0 means no cap. */
inline long long r4d_ag_chunk_words(long long n16, long long slot16) {
    if (slot16 <= 0 || slot16 >= n16) return n16;
    return slot16;
}

/* How many launches the gather of `n16` words takes. A pure function of the two word counts. */
inline long long r4d_ag_nchunks(long long n16, long long slot16) {
    const long long c = r4d_ag_chunk_words(n16, slot16);
    return c > 0 ? (n16 + c - 1) / c : 1;
}

/* Chunk `i` of that plan: its first word `w0` and its word count `n`. The chunks tile [0, n16)
 * exactly, in order, each at most one slot; the last is the remainder (1 word when n16 % slot16
 * is 1). `i` out of range gives n = 0, which a caller never issues. */
inline void r4d_ag_chunk(long long n16, long long slot16, long long i, long long* w0, long long* n) {
    const long long c = r4d_ag_chunk_words(n16, slot16);
    if (w0) *w0 = i * c;
    if (n) {
        const long long left = n16 - i * c;
        *n = left > 0 ? (left < c ? left : c) : 0;
    }
}

/* The slot bytes a message of `msg_bytes` gets under a ceiling of `cap` bytes (0 = no cap): the
 * message rounded up to a whole 16-byte word, or the cap rounded DOWN to one (a slot is a whole
 * number of words, and the cap is a byte count a user typed). Never below one word. */
inline long long r4d_ag_slot_bytes(long long msg_bytes, long long cap) {
    long long s = (msg_bytes + 15) / 16 * 16;
    if (cap > 0) {
        const long long c = cap / 16 * 16;
        if (c > 0 && c < s) s = c;
    }
    return s > 0 ? s : 16;
}

/* Where word k of a rank's contribution lands in the [world * n] result, and where it is read:
 * `row16` is one row of the contribution in 16-byte words (0 = one row, plain concatenation),
 * `n16` the WHOLE message's words (so the one-row test is the single-shot one whatever the chunk),
 * `dp16` the output's row pitch in words, `sp16` the input's. `k` is the word's index in the whole
 * message, not in the chunk: the chunked launch adds its base before calling these, which is what
 * makes its bytes the single-shot bytes.
 *
 * Named r4d_ag_* rather than the kernels' r4d_g_* because two __device__ definitions of one name
 * in two units would violate the ODR; here they are inline in a header, so the 2-rank and the wide
 * kernels share one definition. */
#if defined(__HIPCC__) || defined(__HIP__)
#define R4D_AG_HD __host__ __device__ inline
#else
#define R4D_AG_HD inline
#endif

/* The optional `counts` operand (i32 [world]): the number of ELEMENTS of the gather's dtype (bytes
 * for a u8 gather) each rank contributes, so rank r's counted prefix is its first counts[r]
 * elements and every peer places exactly that many. A count is rounded up to whole 16-byte words, clamped to the whole message and,
 * for a row-interleaved gather, floored to a whole row, so it can never address a word past the
 * sender's slice or split a row -- on a card this is the clamp that keeps a count from writing past
 * a slot, and no count is ever refused. `counts == nullptr` (the operand absent) is the whole
 * message, byte-identical to the gather without counts.
 *
 * The bound is in 16-byte words, the kernels' unit. `cnt` is one rank's count in elements, `esize`
 * the element size, `n16` the WHOLE message's words and `row16` one row's (0 = one row). */
R4D_AG_HD long long r4d_ag_count16(long long cnt, int esize, long long n16, int row16) {
    if (cnt < 0) return n16;                       /* absent: the whole message */
    long long bytes = cnt * (long long)esize;
    if (bytes > n16 * 16) bytes = n16 * 16;
    if (row16 > 0 && row16 < n16) {                /* row-interleaved: whole rows first (row bytes are whole words) */
        const long long rb = (long long)row16 * 16;
        return bytes / rb * row16;
    }
    return (bytes + 15) / 16;                      /* plain: the counted prefix rounded UP to whole 16-byte words */
}

/* The words of the chunk [kbase, kbase + chunk16) a rank with `cnt` counted elements contributes:
 * its counted prefix clipped to the chunk, 0 when the count ends before the chunk starts. Every
 * chunk still runs its full handshake; a chunk past the count simply moves 0 bytes. */
R4D_AG_HD int r4d_ag_chunk_lim(long long cnt, int esize, long long n16, int row16, long long kbase,
                               int chunk16) {
    long long w = r4d_ag_count16(cnt, esize, n16, row16) - kbase;
    if (w < 0) w = 0;
    if (w > chunk16) w = chunk16;
    return (int)w;
}

R4D_AG_HD int r4d_ag_dst_ws(int k, int row16, int n16, int who, int dp16) {
    if (row16 <= 0 || row16 >= n16) return who * n16 + k;
    const int m = k / row16, c = k - m * row16;
    return m * dp16 + who * row16 + c;
}

R4D_AG_HD int r4d_ag_src_ws(int k, int row16, int n16, int sp16) {
    if (row16 <= 0 || row16 >= n16 || sp16 == row16) return k;
    const int m = k / row16, c = k - m * row16;
    return m * sp16 + c;
}

#endif
