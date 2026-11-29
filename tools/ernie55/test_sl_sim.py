#!/usr/bin/env python3
"""test_sl_sim.py -- known-answer tests for sl_sim.py.

Builds synthetic SLTRACE files with answers that are true by construction and
checks the simulator against them:

  * identical slot lists at consecutive steps -> 0% new slots;
  * disjoint slot lists -> 100% new slots;
  * a 128-row window advancing 4 rows a step -> 4/128 new slots;
  * FIFO and CLOCK eviction, and the top-k / window split of a row.

Prints SLSIM ALL PASS on success.  Python 3 standard library only.
"""

import array
import os
import shutil
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sl_sim


def write_step(directory, step, records):
    """records: [(layer, n_seq, rows, slots)] with rows [(seq, pos)] and slots flat."""
    path = os.path.join(directory, "sltrace.step%d.bin" % step)
    with open(path, "wb") as f:
        for layer, n_seq, rows, slots in records:
            T = len(rows)
            W = len(slots) // T
            f.write(sl_sim.HEADER.pack(sl_sim.MAGIC, step, layer, n_seq, T, W))
            for seq, pos in rows:
                f.write(struct.pack("<II", seq, pos))
            f.write(struct.pack("<%di" % len(slots), *slots))
    return path


def sim(paths, window=sl_sim.DEFAULT_WINDOW):
    config, per_layer, overall = sl_sim.run(
        paths, window, sl_sim.DEFAULT_PAGE_SIZE, sl_sim.DEFAULT_OWNERS,
        sl_sim.DEFAULT_CACHE_SIZES, True)
    return config, per_layer, overall


def stats(data, key):
    return sl_sim.summarize(data).get(key)


def check(name, got, want, tol=1e-12):
    if want is None:
        ok = got is None
    elif got is None:
        ok = False
    else:
        ok = abs(got - want) <= tol
    if not ok:
        raise AssertionError("%s: got %r, want %r" % (name, got, want))


def test_identical(tmp):
    d = os.path.join(tmp, "identical")
    os.mkdir(d)
    paths = []
    for t in range(3):
        paths.append(write_step(d, t, [(0, 1, [(7, t)], list(range(8)))]))
    _, per_layer, _ = sim(paths)
    st = stats(per_layer[0], ("newprev", "all", 1))
    check("identical new fraction p50", st["p50"], 0.0)
    check("identical unique mean", stats(per_layer[0], ("unique", "all", 1))["mean"], 8.0)


def test_disjoint(tmp):
    d = os.path.join(tmp, "disjoint")
    os.mkdir(d)
    paths = [
        write_step(d, 0, [(0, 1, [(0, 0)], list(range(8)))]),
        write_step(d, 1, [(0, 1, [(0, 1)], list(range(8, 16)))]),
    ]
    _, per_layer, _ = sim(paths)
    st = stats(per_layer[0], ("newprev", "all", 1))
    check("disjoint new fraction p50", st["p50"], 1.0)
    check("disjoint new fraction p99", st["p99"], 1.0)


def test_window(tmp):
    d = os.path.join(tmp, "window")
    os.mkdir(d)
    paths = []
    for t in range(5):
        paths.append(write_step(d, t, [(0, 1, [(0, t)], list(range(4 * t, 4 * t + 128)))]))
    _, per_layer, _ = sim(paths)
    st = stats(per_layer[0], ("newprev", "all", 1))
    check("window new fraction p50", st["p50"], 4.0 / 128.0)
    check("window new fraction p99", st["p99"], 4.0 / 128.0)
    # the last 128 non-negative entries are the window part; all of them are new here
    # except the 4 that overlap the previous step.
    stw = stats(per_layer[0], ("newprev", "window", 1))
    check("window part new fraction p50", stw["p50"], 4.0 / 128.0)
    check("window part unique mean", stats(per_layer[0], ("unique", "window", 1))["mean"], 128.0)


def test_parts(tmp):
    d = os.path.join(tmp, "parts")
    os.mkdir(d)
    row = list(range(1, 11))          # 7 top-k + 3 window, W = 10
    paths = [write_step(d, 0, [(0, 1, [(0, 0)], row)])]
    _, per_layer, _ = sim(paths, window=3)
    check("parts top-k unique", stats(per_layer[0], ("unique", "topk", 1))["mean"], 7.0)
    check("parts window unique", stats(per_layer[0], ("unique", "window", 1))["mean"], 3.0)
    topk, win = sl_sim.split_row(array.array("i", row + [-1, -1]), 10, 3)
    if topk != list(range(1, 8)) or win != [8, 9, 10]:
        raise AssertionError("split_row: %r %r" % (topk, win))


def test_cache():
    c = sl_sim.Cache(4, "fifo")
    for x in (1, 2, 3, 4):
        c.insert(x)
    c.insert(5)
    if 1 in c or 2 not in c or 5 not in c:
        raise AssertionError("fifo eviction: %r" % (sorted(c.data),))
    c = sl_sim.Cache(3, "clock")
    for x in (1, 2, 3):
        c.insert(x)
    c.insert(4)                # every reference is cleared, then 1 is evicted
    c.touch(2)                 # 2 gets a second chance
    c.insert(5)                # 3 is evicted, 2 survives
    if 3 in c or 2 not in c or 5 not in c:
        raise AssertionError("clock eviction: %r" % (sorted(c.data),))
    c = sl_sim.Cache(3, "fifo")
    for x in (1, 2, 3):
        c.insert(x)
    c.insert(2)                # a hit must not refresh FIFO order
    c.insert(4)                # evicts 1
    if 1 in c or 2 not in c:
        raise AssertionError("fifo hit: %r" % (sorted(c.data),))


def test_eight_sequences(tmp):
    d = os.path.join(tmp, "eight")
    os.mkdir(d)
    paths = []
    for t in range(2):
        rows, slots = [], []
        for s in range(8):
            rows.append((s, t))
            slots.extend(s * 100 + i for i in range(4))
        paths.append(write_step(d, t, [(3, 8, rows, slots)]))
    _, per_layer, overall = sim(paths)
    check("eight unique mean", stats(per_layer[3], ("unique", "all", 8))["mean"], 4.0)
    check("eight new fraction", stats(per_layer[3], ("newprev", "all", 8))["p50"], 0.0)
    if ("unique", "all", 8) not in sl_sim.summarize(overall):
        raise AssertionError("overall is missing the 8-sequence group")


def main():
    tmp = tempfile.mkdtemp(prefix="slsim-test-")
    try:
        test_identical(tmp)
        test_disjoint(tmp)
        test_window(tmp)
        test_parts(tmp)
        test_cache()
        test_eight_sequences(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SLSIM ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
