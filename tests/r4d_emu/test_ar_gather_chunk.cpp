/* The all-gather's slot cap and the chunk plan it implies (libr4d/r4d_ar_gather_chunk.h), on the
 * host: the plan is a pure function of the message's 16-byte word count and the slot's, and the
 * placement is the kernels' own index arithmetic (r4d_ag_dst_ws / r4d_ag_src_ws, which
 * r4d_ar_gather_Nrank.hip and r4d_ar_gather_2rank.hip call), so a chunked launch can be held to the
 * single-shot one without a card.
 *
 * Why a model and not a launch: the gather's kernel handshakes with every peer through their flag
 * arrays (r4d_ar_wide.h), so it needs one launch per rank running into the others' flags, and the
 * emulator runs one launch at a time (a spin on a peer's flag is a deadlock there). What the cap can
 * get wrong without a card is exactly the plan and the placement -- a chunk count that differs
 * between ranks hangs the rendezvous, and a chunk that indexes its destination by its own offset
 * instead of the message's writes the wrong bytes -- and both are the code above.
 *
 * The model under test (gather) is the kernels' arithmetic; the EXPECTED bytes are NOT. reference()
 * is an explicit loop over (rank, row, column) that implements the documented contract with no
 * production helper at all: rank r's whole message at r * n16 words (plain), or its row m at
 * [m][r][column] with the input read at its own pitch (row-interleaved), every other word the
 * sentinel. Every input byte -- payload and row padding alike -- is non-zero (payload()), so a word
 * the gather had no business copying cannot pass for an untouched one, and a wrong rank / row /
 * column picks a different byte.
 *
 * Each case also runs deliberately broken models through the SAME comparison and asserts the
 * comparison REJECTS them (the mutation self-checks): copy nothing, a chunk that indexes its
 * destination by its chunk-local offset, a plan that drops the remainder chunk, and a row
 * placement off by one row. A model that could not tell those apart would prove nothing.
 *
 * Cases: world 8 (and 2, which shares the placement) with a message of 8193 words -- odd, and 5
 * chunks of a 2048-word slot plus a ONE-word remainder -- plain concatenation and row-interleaved
 * with both pitches wider than the rows (the padding must be left alone); an exact multiple (no
 * remainder); a message that fits one slot; and the chunk count's purity table. Every case is held
 * to the single-shot gather's bytes and to the independent reference. */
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
    std::printf("  %-56s %s%s%s\n", what, ok ? "PASS" : "FAIL", detail.empty() ? "" : " -- ",
                detail.c_str());
    if (!ok) ++failures;
}

bool same(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

/* The word an untouched destination keeps. Every input byte is non-zero (payload()), so a word the
 * gather copies where it owns nothing shows up as a non-sentinel word. */
const unsigned char kSentinel = 0x00;

/* A byte that depends on the rank, the row, the word in the row and the byte in the word, and is
 * NEVER the sentinel (1..255). 31, 131 and 19 are coprime to 255, so changing the rank, the row or
 * the column moves the value; a mis-placed copy therefore reads a different byte. */
unsigned char payload(int r, long long m, long long w, int b) {
    const unsigned h = (unsigned)r * 31u + (unsigned)m * 131u + (unsigned)w * 19u + (unsigned)b + 1u;
    return (unsigned char)(h % 255u + 1u);
}

struct Chunk { long long w0 = 0, n = 0; };

/* The plan the entry issues (r4d_ar_entry.hip): one chunk per launch, from the same two functions. */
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

/* The slot index a chunk's local word k takes, and the message word it is: the kernel pushes to
 * ps[k] (the slot's own offset) and reads / writes at kbase + k. */
struct SlotWord { long long slot = -1, msg = -1; };

/* The deliberately broken variants the mutation self-checks run. */
enum Broken {
    kOk = 0,
    kCopyNothing,     /* the gather moves no byte at all */
    kChunkLocalDst,   /* a chunk indexes its destination by its own offset, not the message's */
    kDropRemainder,   /* the plan loses its last (remainder) chunk */
    kRowOffByOne,     /* row-interleaved: row m lands at row m + 1 */
};

/* The [world * n16] result the kernel writes, one 16-byte word at a time, for every source rank:
 * `chunked` false is the single-shot gather (the whole message in one launch). `in[r]` is rank r's
 * contribution at its input pitch (sp16 words a row), `out` the result at dp16 words a row; both
 * are filled so a word the gather does not write shows. Every slot index the model uses is checked
 * against the slot's capacity, which is what a chunk must stay inside. */
std::vector<unsigned char> gather(const std::vector<std::vector<unsigned char>>& in, int world,
                                  long long n16, long long slot16, long long row16, long long dp16,
                                  long long sp16, bool chunked, int broken,
                                  std::vector<SlotWord>* slots) {
    const long long rows = row16 > 0 ? n16 / row16 : 1;
    /* one row: the plain concatenation, rank r's whole slice at r * n16 (dp16 is then unused) */
    const long long words = row16 > 0 ? rows * dp16 : (long long)world * n16;
    std::vector<unsigned char> out((size_t)words * 16, kSentinel);
    if (broken == kCopyNothing) return out;
    const std::vector<Chunk> ch = chunked ? plan(n16, slot16) : std::vector<Chunk>{Chunk{0, n16}};
    for (int r = 0; r < world; ++r)
        for (size_t ci = 0; ci < ch.size(); ++ci) {
            const Chunk& c = ch[ci];
            if (broken == kDropRemainder && ch.size() > 1 && ci + 1 == ch.size()) continue;
            for (long long k = 0; k < c.n; ++k) {
                const long long msg = c.w0 + k;               /* the message word, as the kernel adds it */
                const long long src = r4d_ag_src_ws((int)msg, (int)row16, (int)n16, (int)sp16);
                long long dst;
                if (broken == kRowOffByOne && row16 > 0 && row16 < n16) {
                    const long long m = msg / row16, col = msg - m * row16;
                    if (m + 1 >= rows) continue;              /* the last row has nowhere to go */
                    dst = (m + 1) * dp16 + r * row16 + col;
                } else {
                    dst = r4d_ag_dst_ws((int)(broken == kChunkLocalDst ? k : msg), (int)row16,
                                        (int)n16, r, (int)dp16);
                }
                std::memcpy(&out[(size_t)dst * 16], &in[(size_t)r][(size_t)src * 16], 16);
                if (slots) slots->push_back(SlotWord{k, msg});
            }
        }
    return out;
}

/* The contract, written out with no production helper: rank r's whole message at r * n16 words when
 * there is one row, or its row m at [m][r][column] with the input read at its own pitch; every
 * other word keeps the sentinel. */
std::vector<unsigned char> reference(const std::vector<std::vector<unsigned char>>& in, int world,
                                     long long n16, long long row16, long long dp16, long long sp16) {
    const long long rows = row16 > 0 ? n16 / row16 : 1;
    const long long words = row16 > 0 ? rows * dp16 : (long long)world * n16;
    std::vector<unsigned char> out((size_t)words * 16, kSentinel);
    for (int r = 0; r < world; ++r)
        for (long long k = 0; k < n16; ++k) {
            long long src, dst;
            if (row16 <= 0 || row16 >= n16) {
                src = k;                       /* plain: the message word is the input word */
                dst = r * n16 + k;             /* rank r's first n16 words at r * n16 */
            } else {
                const long long m = k / row16, c = k - m * row16;
                src = sp16 == row16 ? k : m * sp16 + c;
                dst = m * dp16 + r * row16 + c;
            }
            std::memcpy(&out[(size_t)dst * 16], &in[(size_t)r][(size_t)src * 16], 16);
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

/* One case: the chunked gather against the single-shot one and the independent reference, plus the
 * padding, plus the mutation self-checks (each broken model must be REJECTED by the comparison). */
void case_gather(const char* what, int world, long long n16, long long slot16, long long row16,
                 long long dp16, long long sp16) {
    const std::vector<std::vector<unsigned char>> in = inputs(world, n16, row16, sp16);
    std::vector<SlotWord> slots;
    const std::vector<unsigned char> chunked =
        gather(in, world, n16, slot16, row16, dp16, sp16, true, kOk, &slots);
    const std::vector<unsigned char> single =
        gather(in, world, n16, slot16, row16, dp16, sp16, false, kOk, nullptr);
    const std::vector<unsigned char> ref = reference(in, world, n16, row16, dp16, sp16);
    const std::vector<Chunk> ch = plan(n16, slot16);
    /* The reference leaves the sentinel in the padding (a pitched row's tail, a wider output row),
     * so chunked == ref is also the check that no chunk wrote a word the gather does not own. */
    bool ok = same(chunked, single) && same(chunked, ref);
    /* Every chunk inside one slot, the chunks tiling the message, the last the remainder. */
    long long tiled = 0;
    for (size_t i = 0; i < ch.size(); ++i) {
        if (ch[i].w0 != tiled || ch[i].n <= 0 || ch[i].n > slot16) ok = false;
        tiled += ch[i].n;
    }
    if (tiled != n16) ok = false;
    for (const SlotWord& s : slots)
        if (s.slot < 0 || s.slot >= slot16 || s.msg < 0 || s.msg >= n16) ok = false;
    /* Mutation self-checks: a variant that the comparison cannot tell from the model is a hole in
     * the test, not a passing variant. Each is run only where it is defined and can differ. */
    auto reject = [&](const char* name, int broken, bool defined) {
        if (!defined) return;
        const std::vector<unsigned char> bad =
            gather(in, world, n16, slot16, row16, dp16, sp16, true, broken, nullptr);
        if (same(chunked, bad)) {
            ok = false;
            std::printf("    mutation NOT caught: %s\n", name);
        }
    };
    reject("copy nothing", kCopyNothing, n16 > 0);
    reject("chunk-local destination", kChunkLocalDst, ch.size() > 1 && n16 > 1);
    reject("drop the remainder chunk", kDropRemainder, ch.size() > 1);
    reject("row off by one", kRowOffByOne, row16 > 0 && row16 < n16 && n16 / row16 > 1);
    char detail[160];
    std::snprintf(detail, sizeof detail, "%zu chunk(s), last %lld word(s), %zu bytes", ch.size(),
                  ch.empty() ? 0 : ch.back().n, chunked.size());
    report(what, ok, detail);
}

/* The chunk count is a function of the message's words alone: the same n16 gives the same count at
 * every world and rank (the plan takes neither), and it moves only when n16 crosses a slot. */
void case_pure() {
    const long long slot = 2048;
    struct Row { long long n16, want; };
    const Row rows[] = { { 1, 1 }, { 2047, 1 }, { 2048, 1 }, { 2049, 2 }, { 4096, 2 }, { 4097, 3 },
                         { 8192, 4 }, { 8193, 5 }, { 131100, 65 }, { 131136, 65 } };
    bool ok = true;
    char detail[160] = { 0 };
    for (const Row& r : rows) {
        const long long got = r4d_ag_nchunks(r.n16, slot);
        if (got != r.want) {
            ok = false;
            std::snprintf(detail + std::strlen(detail), sizeof detail - std::strlen(detail),
                          " %lld->%lld want %lld;", r.n16, got, r.want);
        }
        /* every world, and every rank of it: the plan has no world or rank to differ by */
        for (int world = 2; world <= 8; ++world)
            for (int rank = 0; rank < world; ++rank)
                if (r4d_ag_nchunks(r.n16, slot) != got) ok = false;
    }
    /* no cap (slot 0) is one launch whatever the message */
    for (long long n16 : { 1LL, 8193LL, 131136LL })
        if (r4d_ag_nchunks(n16, 0) != 1) ok = false;
    report("chunk count is a pure function of numel", ok, detail);
}

}  // namespace

int main() {
    std::printf("all_gather slot cap (r4d emulator, host plan):\n");
    case_pure();
    /* world 8, an odd message, 5 chunks of a 2048-word slot and a one-word remainder */
    case_gather("world 8, plain, 8193 words, 5 chunks + 1", 8, 8193, 2048, 0, 8193, 8193);
    case_gather("world 8, row-interleaved, pitched, 5 chunks + 1", 8, 8193, 2048, 3, 29, 7);
    /* an exact multiple: no remainder, and the last chunk is a full slot */
    case_gather("world 8, plain, 8192 words, 4 chunks", 8, 8192, 2048, 0, 8192, 8192);
    /* a message that fits one slot: one launch, the old behaviour */
    case_gather("world 8, plain, 1000 words, one slot", 8, 1000, 2048, 0, 1000, 1000);
    /* the 2-rank kernel shares the placement */
    case_gather("world 2, plain, 8193 words, 5 chunks + 1", 2, 8193, 2048, 0, 8193, 8193);
    case_gather("world 2, row-interleaved, pitched, 5 chunks + 1", 2, 8193, 2048, 3, 11, 5);
    /* the slot cap's own arithmetic: a slot is whole 16-byte words, the cap rounds down */
    {
        bool ok = r4d_ag_slot_bytes(86 * 1000000, 8 * 1024 * 1024) == 8 * 1024 * 1024 &&
                  r4d_ag_slot_bytes(1000, 8 * 1024 * 1024) == 1008 &&
                  r4d_ag_slot_bytes(1000, 0) == 1008 && r4d_ag_slot_bytes(1000, 1000) == 992 &&
                  r4d_ag_slot_bytes(1, 0) == 16;
        report("slot bytes: the message, or the cap rounded down", ok);
    }
    std::printf("ar_gather_chunk: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
