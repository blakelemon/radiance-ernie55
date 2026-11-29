#!/usr/bin/env python3
"""sl_sim.py -- offline simulator for Packet SLTRACE files.

Reads the little-endian records written by the ernie55 plugin when
RADIANCE_ERNIE55_SL_TRACE=<dir> is set (arch/ernie55/ernie55.cpp, "Packet
SLTRACE"), and reports how many of a decode step's selected latent-KV slots
were also selected at recent steps.

Record format (one per (step, layer), one file per step):

    u32 magic 0x52544c53 ("SLTR" in file order)
    u64 step
    u32 layer          model layer index
    u32 n_seq          sequences in the step
    u32 T              query rows
    u32 W              slots per row (index_topk + sliding_window)
    T * (u32 seq_id, u32 position)
    T * W * i32 slot   -1 pads a short row

A slot is the paged latent cache's flat slot id, page * block_size +
(position % block_size), so the same token position keeps the same slot from
step to step (libr4d/r4d_ernie_mla.hip:760, :827, :1222).

Definitions used below (all per layer unless "overall" is stated):

  * a sample for (i) is (step, sequence); the value is the number of distinct
    slots the sequence selected at that step (the union over its rows, so a
    speculative step's rows count once);
  * a sample for (ii) is (step, sequence) with the sequence present at the
    previous step too; the value is |S_t - S_{t-1}| / |S_t|;
  * the cache samples are the same (step, sequence) pairs, against a per-layer
    cache shared by the layer's sequences and updated in row order after each
    sample; the value is the miss fraction;
  * a sample for (iii) is (step); the value is max_owner(new slots) /
    mean_owner(new slots) over the owners of the step's new slots
    (new = the step's slot union minus the previous step's).

The top-k and window parts are told apart by the layout the selection kernels
write: the kept top-k entries, then the window entries, then -1 padding
(libr4d/r4d_ernie_mla.hip:739, :1474).  The window entries are therefore the
last `window` non-negative entries of a row, whatever the row's kept count.

Python 3 standard library only.
"""

import argparse
import array
import glob
import json
import os
import struct
import sys

MAGIC = 0x52544C53
HEADER = struct.Struct("<IQIIII")   # magic, step, layer, n_seq, T, W
VIEWS = ("all", "topk", "window")
POLICIES = ("fifo", "clock")
DEFAULT_WINDOW = 128
DEFAULT_CACHE_SIZES = (32768, 65536, 131072)
DEFAULT_OWNERS = 8
DEFAULT_PAGE_SIZE = 64

if array.array("i").itemsize != 4 or array.array("I").itemsize != 4:
    raise SystemExit("sl_sim: this Python's C int is not 32 bits; the trace format is i32/u32")


# ------------------------------------------------------------------ records

class Record(object):
    __slots__ = ("step", "layer", "n_seq", "T", "W", "rows", "slots")

    def __init__(self, step, layer, n_seq, T, W, rows, slots):
        self.step = step
        self.layer = layer
        self.n_seq = n_seq
        self.T = T
        self.W = W
        self.rows = rows        # array('I'), 2*T: seq, position per row
        self.slots = slots      # array('i'), T*W


def _i32(buf):
    a = array.array("i")
    a.frombytes(buf)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def _u32(buf):
    a = array.array("I")
    a.frombytes(buf)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def read_record(path, offset, T, W):
    with open(path, "rb") as f:
        f.seek(offset)
        rows = _u32(f.read(8 * T))
        slots = _i32(f.read(4 * T * W))
    if len(rows) != 2 * T or len(slots) != T * W:
        raise ValueError("short record in %s at %d" % (path, offset))
    return rows, slots


def scan(paths):
    """Return {layer: [(step, path, body_offset, n_seq, T, W), ...]} sorted by step."""
    index = {}
    for path in paths:
        with open(path, "rb") as f:
            while True:
                hb = f.read(HEADER.size)
                if len(hb) < HEADER.size:
                    break
                magic, step, layer, n_seq, T, W = HEADER.unpack(hb)
                if magic != MAGIC:
                    raise ValueError(
                        "%s: bad magic 0x%08x (expected 0x%08x)" % (path, magic, MAGIC))
                body = f.tell()
                index.setdefault(layer, []).append((step, path, body, n_seq, T, W))
                f.seek(8 * T + 4 * T * W, os.SEEK_CUR)
    for layer in index:
        index[layer].sort(key=lambda r: r[0])
    return index


def expand_paths(args):
    paths = []
    for a in args:
        if os.path.isdir(a):
            paths.extend(sorted(glob.glob(os.path.join(a, "sltrace.*.bin"))))
        else:
            paths.append(a)
    if not paths:
        raise SystemExit("sl_sim: no trace files found")
    return paths


# ------------------------------------------------------------------ helpers

def split_row(row, W, window):
    """(top-k slots, window slots) of one row, in list order, -1 dropped.

    The window is the trailing run of non-negative entries (the kernels write
    kept top-k entries, then the window, then -1 padding), so this is exact
    for a full or a partial row alike.
    """
    nn = [x for x in row if x >= 0]
    if window <= 0:
        return nn, []
    # The indexer's top-k excludes the trailing window (the logits mask it), so a
    # row shorter than the window is window only; otherwise the window is the
    # last `window` entries.
    if len(nn) <= window:
        return [], nn
    return nn[:-window], nn[-window:]


def percentile(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    t = (len(s) - 1) * (q / 100.0)
    lo = int(t)
    hi = min(lo + 1, len(s) - 1)
    f = t - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def summarize(data):
    """{key: [values]} -> {key: {n, mean, p50, p95, p99, max}}."""
    out = {}
    for key, xs in data.items():
        if not xs:
            continue
        out[key] = {
            "n": len(xs),
            "mean": sum(xs) / len(xs),
            "p50": percentile(xs, 50),
            "p95": percentile(xs, 95),
            "p99": percentile(xs, 99),
            "max": max(xs),
        }
    return out


# ------------------------------------------------------------------ caches

class Cache(object):
    """A set of at most `cap` distinct slots with FIFO or CLOCK eviction."""

    __slots__ = ("cap", "mode", "data", "ref")

    def __init__(self, cap, mode):
        self.cap = cap
        self.mode = mode
        self.data = {}      # slot -> None, insertion order == clock order
        self.ref = set()    # CLOCK reference bits

    def __contains__(self, slot):
        return slot in self.data

    def touch(self, slot):
        if self.mode == "clock":
            self.ref.add(slot)

    def insert(self, slot):
        if slot in self.data:
            self.touch(slot)
            return
        if len(self.data) >= self.cap:
            self._evict()
        self.data[slot] = None
        if self.mode == "clock":
            self.ref.add(slot)   # a new slot starts referenced

    def _evict(self):
        if self.mode == "fifo":
            del self.data[next(iter(self.data))]
            return
        # CLOCK: advance the hand, giving a referenced slot a second chance.
        while self.data:
            k = next(iter(self.data))
            if k in self.ref:
                self.ref.discard(k)
                del self.data[k]
                self.data[k] = None      # move to the back
            else:
                del self.data[k]
                return


# ------------------------------------------------------------------ per layer

def collect_layer(records, window, cache_sizes, owners, page_size, want_cache):
    data = {}
    prev = {v: {} for v in VIEWS}          # view -> seq -> set
    caches = {}
    if want_cache:
        for v in VIEWS:
            for n in cache_sizes:
                for pol in POLICIES:
                    caches[(v, n, pol)] = Cache(n, pol)

    def add(key, value):
        data.setdefault(key, []).append(value)

    for step, path, off, n_seq, T, W in records:
        rows, slots = read_record(path, off, T, W)
        cur_sets = {v: {} for v in VIEWS}
        cur_lists = {v: {} for v in VIEWS}
        for r in range(T):
            seq = rows[2 * r]
            row = slots[r * W:(r + 1) * W]
            topk, win = split_row(row, W, window)
            for v, lst in (("all", row), ("topk", topk), ("window", win)):
                ss = cur_sets[v].get(seq)
                if ss is None:
                    ss = cur_sets[v][seq] = set()
                ll = cur_lists[v].get(seq)
                if ll is None:
                    ll = cur_lists[v][seq] = []
                for x in lst:
                    if x >= 0:
                        ss.add(x)
                        ll.append(x)

        for v in VIEWS:
            for seq, ss in cur_sets[v].items():
                add(("unique", v, n_seq), len(ss))
                p = prev[v].get(seq)
                if p is not None and ss:
                    add(("newprev", v, n_seq), len(ss - p) / float(len(ss)))
            if want_cache:
                for seq, ss in cur_sets[v].items():
                    ll = cur_lists[v][seq]
                    for n in cache_sizes:
                        for pol in POLICIES:
                            c = caches[(v, n, pol)]
                            miss = 0
                            for x in ss:
                                if x not in c:
                                    miss += 1
                            add(("cache", v, n_seq, n, pol),
                                miss / float(len(ss)) if ss else 0.0)
                            for x in ll:
                                c.insert(x)
            # owner skew, on the step's new slots
            cur_union = set()
            for ss in cur_sets[v].values():
                cur_union |= ss
            p = prev[v]
            prev_union = set()
            for ss in p.values():
                prev_union |= ss
            new = cur_union - prev_union
            for rule in ("mod", "page"):
                counts = [0] * owners
                for x in new:
                    o = (x % owners) if rule == "mod" else ((x // page_size) % owners)
                    counts[o] += 1
                mean = sum(counts) / float(owners)
                add(("skew", v, n_seq, rule),
                    (max(counts) / mean) if mean > 0.0 else 0.0)
            prev[v] = cur_sets[v]
    return data


def merge(dst, src):
    for k, xs in src.items():
        dst.setdefault(k, []).extend(xs)


# ------------------------------------------------------------------ report

def _fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%.*f" % (nd, x)).rstrip("0").rstrip(".") if x else "0"
    return str(x)


def _scope(layer):
    return "overall" if layer is None else "layer %d" % layer


def markdown(config, per_layer, overall):
    lines = []
    lines.append("# SLTRACE simulation")
    lines.append("")
    lines.append("files: %d  records: %d  steps: %d  layers: %d" % (
        config["files"], config["records"], config["steps"], config["layers"]))
    lines.append("")
    lines.append("window=%d page_size=%d owners=%d cache_sizes=%s" % (
        config["window"], config["page_size"], config["owners"],
        ",".join(str(n) for n in config["cache_sizes"])))
    lines.append("")
    scopes = [(l, per_layer[l]) for l in sorted(per_layer)] + [(None, overall)]

    lines.append("## unique slots per sequence per step")
    lines.append("")
    lines.append("| scope | seqs | part | mean | p50 | p95 | max |")
    lines.append("|---|---|---|---|---|---|---|")
    for layer, data in scopes:
        s = summarize(data)
        for v in VIEWS:
            for n_seq in sorted({k[2] for k in s if k[0] == "unique" and k[1] == v}):
                st = s[("unique", v, n_seq)]
                lines.append("| %s | %d | %s | %s | %s | %s | %s |" % (
                    _scope(layer), n_seq, v, _fmt(st["mean"]), _fmt(st["p50"]),
                    _fmt(st["p95"]), _fmt(st["max"])))
    lines.append("")

    lines.append("## new-slot fraction vs previous step")
    lines.append("")
    lines.append("| scope | seqs | part | p50 | p95 | p99 |")
    lines.append("|---|---|---|---|---|---|")
    for layer, data in scopes:
        s = summarize(data)
        for v in VIEWS:
            for n_seq in sorted({k[2] for k in s if k[0] == "newprev" and k[1] == v}):
                st = s[("newprev", v, n_seq)]
                lines.append("| %s | %d | %s | %s | %s | %s |" % (
                    _scope(layer), n_seq, v, _fmt(st["p50"]), _fmt(st["p95"]),
                    _fmt(st["p99"])))
    lines.append("")

    lines.append("## new-slot fraction vs a cache of the last N distinct slots")
    lines.append("")
    lines.append("| scope | seqs | part | N | policy | p50 | p95 | p99 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for layer, data in scopes:
        s = summarize(data)
        for v in VIEWS:
            for n_seq in sorted({k[2] for k in s if k[0] == "cache" and k[1] == v}):
                for n in config["cache_sizes"]:
                    for pol in POLICIES:
                        st = s[("cache", v, n_seq, n, pol)]
                        lines.append("| %s | %d | %s | %d | %s | %s | %s | %s |" % (
                            _scope(layer), n_seq, v, n, pol, _fmt(st["p50"]),
                            _fmt(st["p95"]), _fmt(st["p99"])))
    lines.append("")

    lines.append("## owner skew: max over owners of new slots / mean")
    lines.append("")
    lines.append("| scope | seqs | part | rule | p50 | p95 | max |")
    lines.append("|---|---|---|---|---|---|---|")
    for layer, data in scopes:
        s = summarize(data)
        for v in VIEWS:
            for n_seq in sorted({k[2] for k in s if k[0] == "skew" and k[1] == v}):
                for rule in ("mod", "page"):
                    st = s[("skew", v, n_seq, rule)]
                    lines.append("| %s | %d | %s | %s | %s | %s | %s |" % (
                        _scope(layer), n_seq, v, rule, _fmt(st["p50"]),
                        _fmt(st["p95"]), _fmt(st["max"])))
    lines.append("")
    return "\n".join(lines)


def json_report(config, per_layer, overall):
    def block(data):
        s = summarize(data)
        out = {}
        for key, st in s.items():
            kind = key[0]
            if kind in ("unique", "newprev"):
                _, v, n_seq = key
                out.setdefault(kind, {}).setdefault(v, {})[str(n_seq)] = st
            elif kind == "cache":
                _, v, n_seq, n, pol = key
                out.setdefault("cache", {}).setdefault(v, {}).setdefault(
                    str(n_seq), {}).setdefault(pol, {})[str(n)] = st
            elif kind == "skew":
                _, v, n_seq, rule = key
                out.setdefault("skew", {}).setdefault(v, {}).setdefault(
                    str(n_seq), {})[rule] = st
        return out

    return {
        "config": config,
        "layers": {str(l): block(per_layer[l]) for l in sorted(per_layer)},
        "overall": block(overall),
    }


# ------------------------------------------------------------------ main

def run(paths, window, page_size, owners, cache_sizes, want_cache):
    index = scan(paths)
    per_layer = {}
    overall = {}
    n_records = 0
    steps = set()
    for layer in sorted(index):
        recs = index[layer]
        n_records += len(recs)
        steps.update(r[0] for r in recs)
        data = collect_layer(recs, window, cache_sizes, owners, page_size, want_cache)
        per_layer[layer] = data
        merge(overall, data)
    config = {
        "files": len(paths),
        "records": n_records,
        "steps": len(steps),
        "layers": len(index),
        "window": window,
        "page_size": page_size,
        "owners": owners,
        "cache_sizes": list(cache_sizes),
    }
    return config, per_layer, overall


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", nargs="+", help="trace directory or file(s)")
    ap.add_argument("--json", metavar="FILE", help="write the full report as JSON")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="sliding-window rows at the end of a slot row (default %d)" % DEFAULT_WINDOW)
    ap.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE,
                    help="page size for owner = (slot / page_size) mod owners (default %d)" % DEFAULT_PAGE_SIZE)
    ap.add_argument("--owners", type=int, default=DEFAULT_OWNERS,
                    help="owner count (default %d)" % DEFAULT_OWNERS)
    ap.add_argument("--cache-sizes", default=",".join(str(n) for n in DEFAULT_CACHE_SIZES),
                    help="comma-separated cache capacities (default %s)" %
                         ",".join(str(n) for n in DEFAULT_CACHE_SIZES))
    ap.add_argument("--no-cache", action="store_true", help="skip the cache simulation")
    args = ap.parse_args(argv)

    cache_sizes = []
    for tok in args.cache_sizes.split(","):
        tok = tok.strip()
        if tok:
            n = int(tok)
            if n <= 0:
                ap.error("--cache-sizes must be positive")
            cache_sizes.append(n)
    if not cache_sizes:
        ap.error("--cache-sizes is empty")

    paths = expand_paths(args.trace)
    config, per_layer, overall = run(paths, args.window, args.page_size,
                                     args.owners, cache_sizes, not args.no_cache)
    sys.stdout.write(markdown(config, per_layer, overall))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(json_report(config, per_layer, overall), f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
