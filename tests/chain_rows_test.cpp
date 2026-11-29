/* chain_rows_test.cpp -- the row count a chained launch is allowed at, by family
 * (libr4d/r4d_chain_rows.h, packet CHAINROWS).
 *
 * The gate is one predicate per family over one knob, R4D_CHAIN_MAX_ROWS, and this checks the
 * whole table:
 *
 *   - unset (and empty) every family answers 32, the limit the tree shipped, and the one-argument
 *     r4d_chain_rows_ok keeps that meaning;
 *   - "64" gives GEMM_FP8 64 (the widest its decode form serves) and FLAT 64, ROWBLOCKS and
 *     COLLECTIVE 32 (unchanged), so a chained launch is still refused above the family's limit;
 *   - a knob above 64 raises FLAT only -- the row-scaled families stay capped at 32 and the fp8
 *     GEMMs at 64;
 *   - a knob below 32 lowers every family, COLLECTIVE with them;
 *   - "0" is a limit like any other and chains nothing;
 *   - a malformed knob (a sign, a non-digit, a trailing character, a value too large for
 *     long long) warns once and reads as the default 32, never as a small limit and never as a
 *     wrapped one.
 *
 * The limit is read once per process (r4d_chain_rows.h), so each configuration is a fork of this
 * one: the child sets the variable, asks and leaves; the parent reports, and reads the child's
 * stderr to check the startup line (one line, stating the four effective limits) and the warning a
 * malformed knob owes. Nothing here touches a card or a plugin -- the header has no dependency but
 * the standard library, which is why it is a header of its own.
 */
#include "rad_test.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "libr4d/r4d_chain_rows.h"

namespace {

/* The four families, in the order the startup line prints them. */
const r4d_chain_family kFamilies[] = {
    r4d_chain_family::ROWBLOCKS, r4d_chain_family::GEMM_FP8,
    r4d_chain_family::FLAT,      r4d_chain_family::COLLECTIVE,
};
const char* const kFamilyNames[] = { "ROWBLOCKS", "GEMM_FP8", "FLAT", "COLLECTIVE" };

/* The row counts the table is asked at: either side of every limit the knob can name. */
const long long kRows[] = { 1, 8, 32, 33, 64, 65, 128, 129, 1000, 1001 };

/* One configuration, in a fork of this process: the limit is read once, so it cannot be re-read.
 * `limit[i]` is the answer family i must give; the predicate is then checked at every row count
 * against it, and the one-argument gate against the default 32. */
int check(const char* cfg, const long long* limit) {
    if (!cfg || !*cfg) unsetenv("R4D_CHAIN_MAX_ROWS");
    else setenv("R4D_CHAIN_MAX_ROWS", cfg, 1);

    int bad = 0;
    for (int i = 0; i < 4; ++i) {
        const long long got = r4d_chain_family_rows(kFamilies[i]);
        if (got != limit[i]) {
            std::fprintf(stderr, "chain rows: %s answers %lld, expected %lld\n",
                         kFamilyNames[i], got, limit[i]);
            ++bad;
        }
        for (long long rows : kRows) {
            const bool want = rows <= limit[i];
            const bool got_ok = r4d_chain_rows_ok(rows, kFamilies[i]);
            if (got_ok != want) {
                std::fprintf(stderr, "chain rows: %s at %lld rows answers %d, expected %d\n",
                             kFamilyNames[i], rows, (int)got_ok, (int)want);
                ++bad;
            }
        }
    }
    /* The one-argument gate keeps its meaning: the default 32, whatever the knob says. */
    for (long long rows : kRows) {
        const bool want = rows <= 32;
        if (r4d_chain_rows_ok(rows) != want) {
            std::fprintf(stderr, "chain rows: the default gate at %lld rows answers %d, expected %d\n",
                         rows, (int)r4d_chain_rows_ok(rows), (int)want);
            ++bad;
        }
    }
    return bad ? 1 : 0;
}

/* One configuration, in a fork of this process; the child's report is captured and reprinted by
 * the parent, so a failure carries the configuration. */
void run(const char* cfg, const long long* limit, bool malformed) {
    const std::string label = (!cfg || !*cfg) ? "unset" : cfg;
    std::fflush(nullptr);
    int fds[2];
    if (pipe(fds) != 0) {
        std::fprintf(stderr, "chain rows [%s]: pipe: %s\n", label.c_str(), std::strerror(errno));
        CHECK(false);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        close(fds[1]);
        const int rc = check(cfg, limit);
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
        std::fprintf(stderr, "chain rows [%s]: fork/waitpid: %s\n", label.c_str(),
                     std::strerror(errno));
        CHECK(false);
        return;
    }
    const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 1;
    if (rc)
        std::fprintf(stderr, "chain rows [%s]: child %s\n", label.c_str(),
                     WIFEXITED(st) ? "exited 1" : "died on a signal");
    CHECK_EQ(0, rc);

    /* The startup line: exactly one, and it states the four effective limits. */
    char want[192];
    std::snprintf(want, sizeof want,
                  "r4d: chain rows: R4D_CHAIN_MAX_ROWS %s -> ROWBLOCKS %lld, GEMM_FP8 %lld, "
                  "FLAT %lld, COLLECTIVE %lld",
                  (!cfg || !*cfg) ? "(unset: default)" : cfg, limit[0], limit[1], limit[2], limit[3]);
    CHECK(has(out, want));
    size_t lines = 0;
    for (size_t at = 0; (at = out.find("r4d: chain rows:", at)) != std::string::npos; at += 1)
        ++lines;
    CHECK(lines == 1);
    /* A malformed knob warns once, and the warning names the value. */
    CHECK(malformed == has(out, "is not a decimal row limit"));
}

}  // namespace

TEST(chain_rows_default_is_32_everywhere) {
    const long long d[] = { 32, 32, 32, 32 };
    run(nullptr, d, false);
    run("", d, false);
}

TEST(chain_rows_knob_64_is_the_widest_row_scaled) {
    /* The 64-row session: the fp8 GEMMs and FLAT to 64, the row-scaled kernels and the collectives
     * unchanged at 32 (the row-scaled cap is the shipped one -- see r4d_chain_rows.h). */
    const long long d[] = { 32, 64, 64, 32 };
    run("64", d, false);
}

TEST(chain_rows_knob_caps_the_row_scaled_at_64) {
    /* Above 64 only FLAT moves: the row-scaled kernels stay at 32, the fp8 GEMMs at 64, the
     * collectives at 32. */
    const long long d[] = { 32, 64, 128, 32 };
    run("128", d, false);
    const long long e[] = { 32, 64, 1000, 32 };
    run("1000", e, false);
}

TEST(chain_rows_knob_below_32_lowers_every_family) {
    const long long d[] = { 8, 8, 8, 8 };
    run("8", d, false);
    const long long e[] = { 1, 1, 1, 1 };
    run("1", e, false);
    const long long f[] = { 32, 33, 33, 32 };
    run("33", f, false);   /* the one knob that raises the fp8 GEMMs and FLAT past the default */
    const long long g[] = { 0, 0, 0, 0 };
    run("0", g, false);   /* a limit like any other: nothing chains */
}

TEST(chain_rows_malformed_knob_is_the_default) {
    const long long d[] = { 32, 32, 32, 32 };
    const char* const bad[] = { "abc", "-5", "12x", " 12", "0x20",
                                "99999999999999999999999", "9223372036854775808" };
    for (const char* b : bad) run(b, d, true);
}

RAD_TEST_MAIN()
