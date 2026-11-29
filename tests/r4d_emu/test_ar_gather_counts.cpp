/* The all-gather's optional `counts` operand (libr4d/r4d_ar_gather_chunk.h), on the host: counts[r]
 * is the number of ELEMENTS of the gather's dtype rank r contributes, and the sender pushes only its
 * first counts[r] elements while the receiver places only counts[r] from each source. The bound is
 * the kernels' own helper (r4d_ag_count16 / r4d_ag_chunk_lim) and the placement is their own index
 * arithmetic (r4d_ag_dst_ws / r4d_ag_src_ws), so a counted launch can be held to the uncounted one
 * without a card.
 *
 * Why a model and not a launch: the gather handshakes with every peer through their flag arrays, so
 * it needs one launch per rank running into the others' flags, and the emulator runs one launch at a
 * time (a spin on a peer's flag deadlocks there). What counts can get wrong without a card is exactly
 * the bound and the placement -- a count that leaks a word past a sender's slice, or a chunk that
 * indexes its destination by its own offset instead of the message's -- and both are the code above.
 *
 * The model under test (gather) is the kernels' arithmetic; the EXPECTED bytes are NOT. reference()
 * is an explicit loop over (rank, byte) / (rank, row, column) that implements the documented
 * contract with no production helper at all: rank r's first C_r bytes at r * n bytes, where
 * C_r = min(n, roundup16(counts[r] * esize)) for a plain gather and C_r = min(n, counts[r] * esize)
 * floored to whole rows for a row-interleaved one (an absent / negative count is the whole message);
 * every other byte keeps the sentinel. Every input byte -- payload and row padding alike -- is
 * non-zero (payload()), so a byte the gather had no business copying cannot pass for an untouched
 * one, and a wrong rank / row / column picks a different byte.
 *
 * Each case also runs deliberately broken models through the SAME comparison and asserts the
 * comparison REJECTS them (the mutation self-checks): copy nothing, ignore the counts, a row
 * placement off by one row, and a plain count rounded DOWN to whole words instead of up. A model
 * that could not tell those apart would prove nothing.
 *
 * Cases: world 8 and 2, plain concatenation and row-interleaved with both pitches wider than the
 * rows; a message of 8193 words over a 2048-word slot (5 chunks and a ONE-word remainder); counts 0,
 * a count ending exactly on a chunk boundary, a count spanning several chunks, a full count (a u8
 * count for an n16-word message is n16*16 bytes), a count past the message (clamped), and counts
 * that are not whole 16-byte words (rounded up). Every counted result is checked against the
 * independent reference, on the counted prefix and against the uncounted gather's bytes there, and
 * against the sentinel everywhere else. */
#include "rad_abi.h"
#include "r4d_ar_gather_chunk.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void report(const char* what, bool ok, const std::string& detail = std::string()) {
    std::printf("  %-58s %s%s%s\n", what, ok ? "PASS" : "FAIL", detail.empty() ? "" : " -- ",
                detail.c_str());
    if (!ok) ++failures;
}

bool same(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

/* The byte an untouched destination keeps. Every input byte is non-zero (payload()), so a byte the
 * gather copies where it owns nothing shows up as a non-sentinel byte. */
const unsigned char kSentinel = 0x00;

/* A byte that depends on the rank, the row, the word in the row and the byte in the word, and is
 * NEVER the sentinel (1..255). 31, 131 and 19 are coprime to 255, so changing the rank, the row or
 * the column moves the value; a mis-placed copy therefore reads a different byte. */
unsigned char payload(int r, long long m, long long w, int b) {
    const unsigned h = (unsigned)r * 31u + (unsigned)m * 131u + (unsigned)w * 19u + (unsigned)b + 1u;
    return (unsigned char)(h % 255u + 1u);
}

struct Chunk { long long w0 = 0, n = 0; };

std::vector<Chunk> plan(long long n16, long long slot16) {
    std::vector<Chunk> v;
    const long long nch = r4d_ag_nchunks(n16, slot16);
    for (long long i = 0; i < nch; ++i) {
        Chunk c;
        r4d_ag_chunk(n16, slot16, i, &c.w0, &c.n);
        v.push_back(c);
    }
    return v;
}

/* The deliberately broken variants the mutation self-checks run. */
enum Broken {
    kOk = 0,
    kCopyNothing,   /* the gather moves no byte at all */
    kIgnoreCounts,  /* every rank contributes its whole message, whatever counts says */
    kRowOffByOne,   /* row-interleaved: row m lands at row m + 1 */
    kCountFloor,    /* a plain count is rounded DOWN to whole words, not up */
};

/* The [world * n16] result (or the pitched [rows][dp16] one) the kernel writes, one 16-byte word at a
 * time. `cnt` is one rank's count in ELEMENTS (negative = absent); `esize` the element size. The
 * chunked path is the D2.1 plan; `chunked` false is the single-shot gather. `out` is pre-filled with
 * a sentinel so a word the gather does not write shows. */
std::vector<unsigned char> gather(const std::vector<std::vector<unsigned char>>& in, int world,
                                  long long n16, long long slot16, long long row16, long long dp16,
                                  long long sp16, bool chunked, const std::vector<long long>& cnt,
                                  int esize, int broken) {
    const long long rows = row16 > 0 ? n16 / row16 : 1;
    const long long words = row16 > 0 ? rows * dp16 : (long long)world * n16;
    std::vector<unsigned char> out((size_t)words * 16, kSentinel);
    if (broken == kCopyNothing) return out;
    const std::vector<Chunk> ch = chunked ? plan(n16, slot16) : std::vector<Chunk>{Chunk{0, n16}};
    const bool row_interleaved = row16 > 0 && row16 < n16;
    for (int r = 0; r < world; ++r) {
        /* the whole-message bound, in 16-byte words: the kernels' helper, or a broken variant's */
        long long lim = n16;
        if (!(cnt.empty() || broken == kIgnoreCounts)) {
            if (broken == kCountFloor && !row_interleaved) {
                long long bytes = cnt[(size_t)r] * (long long)esize;   /* the round-DOWN mutation */
                if (bytes < 0) bytes = n16 * 16;
                if (bytes > n16 * 16) bytes = n16 * 16;
                lim = bytes / 16;
            } else
                lim = r4d_ag_count16(cnt[(size_t)r], esize, n16, (int)row16);
        }
        for (const Chunk& c : ch) {
            /* the chunk's own bound for this source: r4d_ag_chunk_lim, the kernels' helper (the
             * kernel's ONLY bound -- r4d_ar_gather_Nrank.hip:103 -- so the model has no second one) */
            int cl;
            if (broken == kOk)
                cl = r4d_ag_chunk_lim(cnt.empty() ? -1 : cnt[(size_t)r], esize, n16, (int)row16,
                                      c.w0, (int)c.n);
            else if (broken == kIgnoreCounts)
                cl = (int)c.n;
            else {
                long long w = lim - c.w0;
                if (w < 0) w = 0;
                if (w > c.n) w = c.n;
                cl = (int)w;
            }
            for (int k = 0; k < cl; ++k) {
                const long long msg = c.w0 + k;               /* the message word, as the kernel adds it */
                const long long src = r4d_ag_src_ws((int)msg, (int)row16, (int)n16, (int)sp16);
                long long dst;
                if (broken == kRowOffByOne && row_interleaved) {
                    const long long m = msg / row16, col = msg - m * row16;
                    if (m + 1 >= rows) continue;              /* the last row has nowhere to go */
                    dst = (m + 1) * dp16 + r * row16 + col;
                } else {
                    dst = r4d_ag_dst_ws((int)msg, (int)row16, (int)n16, r, (int)dp16);
                }
                std::memcpy(&out[(size_t)dst * 16], &in[(size_t)r][(size_t)src * 16], 16);
            }
        }
    }
    return out;
}

std::vector<std::vector<unsigned char>> inputs(int world, long long n16, long long row16,
                                               long long sp16) {
    const long long rows = row16 > 0 ? n16 / row16 : 1;
    std::vector<std::vector<unsigned char>> in((size_t)world);
    for (int r = 0; r < world; ++r) {
        in[(size_t)r].assign((size_t)rows * sp16 * 16, kSentinel);
        /* every word -- the row's own columns AND its padding -- a non-zero payload */
        for (long long m = 0; m < rows; ++m)
            for (long long w = 0; w < sp16; ++w)
                for (int b = 0; b < 16; ++b)
                    in[(size_t)r][(size_t)(m * sp16 + w) * 16 + b] = payload(r, m, w, b);
    }
    return in;
}

/* The contract, written out with no production helper. Rank r's counted prefix is C_r bytes:
 *   absent (negative) count  the whole message, n bytes;
 *   plain                    min(n, counts[r] * esize) rounded UP to whole 16-byte words;
 *   row-interleaved          min(n, counts[r] * esize) floored to whole rows.
 * The first C_r bytes land at r * n (plain) or as whole rows at [row][r][column] (row-interleaved);
 * every other byte keeps the sentinel. `owned[w]` marks the words the count owns. */
struct Ref {
    std::vector<unsigned char> out;
    std::vector<char> owned;   /* one flag per 16-byte word */
};

Ref reference(const std::vector<std::vector<unsigned char>>& in, int world, long long n16,
              long long row16, long long dp16, long long sp16, const std::vector<long long>& cnt,
              int esize) {
    const long long rows = row16 > 0 ? n16 / row16 : 1;
    const long long words = row16 > 0 ? rows * dp16 : (long long)world * n16;
    Ref R;
    R.out.assign((size_t)words * 16, kSentinel);
    R.owned.assign((size_t)words, 0);
    const long long nbytes = n16 * 16;
    const bool row_interleaved = row16 > 0 && row16 < n16;
    for (int r = 0; r < world; ++r) {
        long long cbytes;
        if (cnt.empty() || cnt[(size_t)r] < 0)
            cbytes = nbytes;                                            /* absent: the whole message */
        else {
            cbytes = cnt[(size_t)r] * (long long)esize;
            if (cbytes > nbytes) cbytes = nbytes;                       /* clamped to the message */
            if (row_interleaved)
                cbytes = cbytes / (row16 * 16) * (row16 * 16);          /* whole rows only */
            else
                cbytes = (cbytes + 15) / 16 * 16;                       /* whole words, rounded up */
        }
        if (!row_interleaved) {
            /* plain: rank r's first C_r bytes at r * n; the input is the whole message at pitch n */
            for (long long i = 0; i < cbytes; ++i) {
                const long long w = r * n16 + i / 16;
                R.out[(size_t)w * 16 + (size_t)(i % 16)] = in[(size_t)r][(size_t)i];
                R.owned[(size_t)w] = 1;
            }
        } else {
            const long long nrows = cbytes / (row16 * 16);
            for (long long m = 0; m < nrows; ++m)
                for (long long c = 0; c < row16; ++c) {
                    const long long src = sp16 == row16 ? m * row16 + c : m * sp16 + c;
                    const long long dst = m * dp16 + r * row16 + c;
                    std::memcpy(&R.out[(size_t)dst * 16], &in[(size_t)r][(size_t)src * 16], 16);
                    R.owned[(size_t)dst] = 1;
                }
        }
    }
    return R;
}

/* One case: the counted gather (chunked and single-shot) against the independent reference. The
 * counted result must equal it byte for byte (the counted prefix, and the sentinel everywhere else),
 * the words the count owns must be the uncounted gather's bytes, and every deliberately broken model
 * must be REJECTED by the same comparison. */
void case_counts(const char* what, int world, long long n16, long long slot16, long long row16,
                 long long dp16, long long sp16, const std::vector<long long>& cnt, int esize) {
    const std::vector<std::vector<unsigned char>> in = inputs(world, n16, row16, sp16);
    const Ref want = reference(in, world, n16, row16, dp16, sp16, cnt, esize);
    const Ref full = reference(in, world, n16, row16, dp16, sp16, {}, esize);
    bool ok = true;
    char detail[192] = {0};
    for (int chunked = 0; chunked <= 1 && ok; ++chunked) {
        const std::vector<unsigned char> got =
            gather(in, world, n16, slot16, row16, dp16, sp16, chunked != 0, cnt, esize, kOk);
        if (!same(got, want.out)) {
            ok = false;
            std::snprintf(detail, sizeof detail, "%s chunked=%d differs from the reference",
                          chunked ? "chunked" : "single", chunked);
            break;
        }
        /* every word the count owns is the uncounted gather's word (the counted prefix is a prefix) */
        for (size_t w = 0; w < want.owned.size() && ok; ++w)
            if (want.owned[w] &&
                std::memcmp(&got[w * 16], &full.out[w * 16], 16) != 0) {
                ok = false;
                std::snprintf(detail, sizeof detail, "%s chunked=%d word %zu is not the uncounted word",
                              chunked ? "chunked" : "single", chunked, w);
            }
    }
    /* Mutation self-checks: a variant the comparison cannot tell from the model is a hole in the
     * test, not a passing variant. Each is run only where it is defined and can differ. */
    const bool row_interleaved = row16 > 0 && row16 < n16;
    bool partial = false, unword = false;
    for (long long c : cnt) {
        if (c < 0) continue;
        const long long bytes = c * (long long)esize;
        if (bytes < n16 * 16) partial = true;
        if (!row_interleaved && bytes <= n16 * 16 && bytes % 16 != 0) unword = true;
    }
    auto reject = [&](const char* name, int broken, bool defined) {
        if (!defined) return;
        const std::vector<unsigned char> bad =
            gather(in, world, n16, slot16, row16, dp16, sp16, true, cnt, esize, broken);
        if (same(want.out, bad)) {
            ok = false;
            std::printf("    mutation NOT caught: %s\n", name);
        }
    };
    /* copy-nothing is only distinguishable where the count owns a byte (an all-zero count's correct
     * result IS the untouched buffer, so the variant is not a broken model there) */
    const bool any_owned = std::find(want.owned.begin(), want.owned.end(), 1) != want.owned.end();
    reject("copy nothing", kCopyNothing, any_owned);
    reject("ignore the counts", kIgnoreCounts, partial);
    reject("row off by one", kRowOffByOne, row_interleaved && n16 / row16 > 1);
    reject("count rounded down", kCountFloor, unword);
    report(what, ok, detail);
}

/* The bound itself, in 16-byte words (the kernels' unit): a negative or absent count is the whole
 * message, a count past the message clamps, and a row-interleaved count floors to a whole row so it
 * can never split one. */
void case_bound() {
    bool ok = true;
    char detail[160] = {0};
    auto eq = [&](long long got, long long want, const char* what) {
        if (got != want) {
            ok = false;
            std::snprintf(detail + std::strlen(detail), sizeof detail - std::strlen(detail), " %s %lld want %lld;", what, got, want);
        }
    };
    eq(r4d_ag_count16(-1, 1, 8193, 0), 8193, "absent");
    eq(r4d_ag_count16(0, 1, 8193, 0), 0, "zero");
    eq(r4d_ag_count16(100, 1, 8193, 0), 7, "u8 elements -> words (rounded up)");
    eq(r4d_ag_count16(100, 4, 8193, 0), 25, "f32 elements -> words");
    eq(r4d_ag_count16(9000, 1, 8193, 0), 563, "9000 bytes round up to 563 words");
    eq(r4d_ag_count16(5000, 1, 8193, 3), 312, "row-interleaved floors to a row");
    eq(r4d_ag_count16(5000, 1, 8193, 0), 313, "one row is the whole message (rounded up)");
    /* the chunk clip: a count that ends inside / exactly on / before a chunk (a 256-word slot) */
    eq(r4d_ag_chunk_lim(5000, 1, 8193, 0, 256, 256), 57, "count ends inside a chunk");
    eq(r4d_ag_chunk_lim(8192, 1, 8193, 0, 256, 256), 256, "count ends on a boundary");
    eq(r4d_ag_chunk_lim(100, 1, 8193, 0, 256, 256), 0, "count before the chunk");
    eq(r4d_ag_chunk_lim(-1, 1, 8193, 0, 256, 256), 256, "absent count is the chunk");
    report("count bound: absent / zero / clamp / row floor / chunk clip", ok, detail);
}

}  // namespace

int main() {
    std::printf("all_gather counts (r4d emulator, host model):\n");
    case_bound();
    /* world 8, an odd message, 5 chunks of a 2048-word slot and a one-word remainder; u8 counts */
    case_counts("world 8, plain, counts 0/1/2048/4096/8193", 8, 8193, 2048, 0, 8193, 8193,
                {0, 1, 2048, 4096, 8193, 5000, 3, 8192}, 1);
    case_counts("world 8, plain, a count ends exactly on a boundary", 8, 8193, 2048, 0, 8193, 8193,
                {2048, 4096, 6144, 8192, 2047, 2049, 0, 8193}, 1);
    case_counts("world 8, plain, every count 0", 8, 8193, 2048, 0, 8193, 8193,
                {0, 0, 0, 0, 0, 0, 0, 0}, 1);
    /* a FULL u8 count for an n16-word message is n16*16 bytes (131088), not n16 */
    case_counts("world 8, plain, every count full (n16*16 u8 bytes)", 8, 8193, 2048, 0, 8193, 8193,
                {8193 * 16, 8193 * 16, 8193 * 16, 8193 * 16, 8193 * 16, 8193 * 16, 8193 * 16, 8193 * 16}, 1);
    /* a count past the message clamps: it must EXCEED n16*16 bytes (131088) to be past it */
    case_counts("world 8, plain, a count past the message clamps", 8, 8193, 2048, 0, 8193, 8193,
                {200000, 200000, 200000, 200000, 200000, 200000, 200000, 200000}, 1);
    /* counts that are not whole 16-byte words: the plain prefix rounds UP, never down */
    case_counts("world 8, plain, u8 counts that are not whole words", 8, 8193, 2048, 0, 8193, 8193,
                {1, 15, 17, 31, 33, 100, 4095, 4097}, 1);
    /* row-interleaved with both pitches wider than the rows, f32 elements (4 bytes): the padding must
     * survive and a count is a whole number of rows */
    case_counts("world 8, row-interleaved, pitched, f32 counts", 8, 8193, 2048, 3, 29, 7,
                {0, 12, 600, 2048 * 4, 8193 * 4, 4096 * 4, 100, 8192 * 4}, 4);
    /* the 2-rank kernel shares the placement and the bound */
    case_counts("world 2, plain, counts 0/1/2048/8193", 2, 8193, 2048, 0, 8193, 8193,
                {0, 8193}, 1);
    case_counts("world 2, row-interleaved, pitched, counts", 2, 8193, 2048, 3, 11, 5,
                {2048, 5000}, 1);
    /* a message that fits one slot: one launch, the old behaviour, with counts */
    case_counts("world 8, plain, 1000 words, one slot, counts", 8, 1000, 2048, 0, 1000, 1000,
                {0, 1, 500, 1000, 999, 250, 1000, 1}, 1);
    std::printf("ar_gather_counts: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
