'use strict';
// The indexer row split (RADIANCE_ERNIE55_IDX_ROW_SPLIT=1; arch/ernie55/ernie55.cpp, commit 4b4cdb34), on the
// tiny synthetic ERNIE + DSpark checkpoint (support/dspark_ckpt.cjs) on the CPU reference kernels. Under
// tensor parallelism (world >= 2) each rank runs the DSA indexer chain (ernie_idx_logits + ernie_dsa_select,
// or ernie_dsa_topk_tiled when the model is converted with ernie55_idx_tile) for its own run of a step's rows
// and an all_gather joins the runs' slot lists for ernie_mla_sparse_attn; the key side and the query-side
// projections stay whole on every rank, so each row's selection is bit-identical to the replicated one's. A
// step splits when T >= 256 rows, or T >= 16 and T*max_ctx_len >= 2^18 (idx_split_step). The switch is off by
// default and inert at TP 1. The collectives overlap (RADIANCE_ERNIE55_AR_OVERLAP=1) now COMBINES with the split
// (ov_step's combined schedule): the slot-list gather rides lane 1 with the reduces, so case (d) checks the
// combined run equals the plain (split-only) run; case (e) checks the overlap's `overlap` 1 all_reduce param is
// declared only with the overlap switch on (the narrow lane row), and the graph is neutral with it off.
//
// The fixture is tiny (max-model-len 1024), so the "T >= 16 and T*max_ctx_len >= 2^18" rule cannot trigger
// here: with max_ctx_len <= 1024 that bound needs T >= 256, which the first rule already covers. The split is
// therefore exercised only through the T >= 256 (prefill-sized chunk) rule; the second rule is NOT forced.
//
// Cases:
//   (a) declare at TP 2, switch off (unset and '0'): no indexer all_gather, and the declared graph equals the
//       switch-unset one (graphText drops the engine log lines that float between runs).
//   (b) declare at TP 2, switch on: the log says "indexer row split on:" and the graph gains the f32 slot-list
//       all_gather(s); at TP 1 the switch is inert (no "on" line, graph unchanged).
//   (c) identity at TP 2, on vs off, tokens and top-3 logprobs bit-identical, for: (i) 256-row prefill chunks
//       (a ~700-token prompt -> 3 chunks, ragged last); (ii) an odd row count (the last rank's run is short);
//       (iii) two concurrent requests of different lengths (a multi-sequence step); (iv) the DSpark drafter on
//       (spec 7), so the verify rows pass through the indexer; (v) score tiling on (ernie55_idx_tile), the
//       ernie_dsa_topk_tiled path.
//   (d) both RADIANCE_ERNIE55_IDX_ROW_SPLIT=1 and RADIANCE_ERNIE55_AR_OVERLAP=1 at TP 2: the combined schedule runs
//       (overlap on, pieced, not declined) and the output equals the plain (split-only) run. The combined path
//       prints its own per-step trace line (pieces, rows per piece, the rows this rank indexed per piece, the
//       gather's lane, READ BACK from the runtime rather than written as a literal) next to the serial-format
//       split line, and (d) checks the per-rank rows sum to T. A 257-row prompt is pieced 128 + 129: with world 2
//       rank 0's run [0, 129) STRADDLES the cut, so it indexes 128 rows in piece A and ONE row in piece B; (d)
//       checks the per-piece counts, that the two pieces' tokens equal the serial split path's, and that the
//       pieces really ran (two prefill steps for the 257-row prompt).
//   (f) a replayed step (the same T = 257 prompt twice) gives the same tokens as the first pass and as the
//       serial split path: the combined schedule is a pure function of the step shape, so a recorded pass
//       replays the same collectives on the same lanes.
//   (e) at TP 2 the AR-overlap switch declares `overlap` 1 on every all_reduce only when on; off (unset/0) the
//       declared graph is byte-identical to the switch-unset one.
//   In (c-i..c-v) and (d) the ON arm also sets RADIANCE_ERNIE55_IDX_ROW_SPLIT_TRACE=1 and the per-rank trace is
//   checked (a T >= 256 step; r0 = rank*run and per-rank rows summing to T; in (c-ii) an odd T >= 257 with unequal
//   rows); the OFF arm sets the trace env too and must emit no trace line.
//
// Needs node, a host build of the repo (RAD_BUILD_DIR, default <repo>/build-ernie55) and the sysfs mask:
//   nosys node --test tests/ernie55/idx_row_split.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ck = require('./support/dspark_ckpt.cjs');
const {h} = ck;

const SW = 'RADIANCE_ERNIE55_IDX_ROW_SPLIT';
const AR = 'RADIANCE_ERNIE55_AR_OVERLAP';
const TR = 'RADIANCE_ERNIE55_IDX_ROW_SPLIT_TRACE';    // per-rank, per-step row-split trace (arch/ernie55/ernie55.cpp)
const NT = Number(process.env.IRS_NT || 40);          // decode rows a request
// The trace env is set in BOTH arms: the ON arm must emit per-rank trace lines, the OFF arm must emit none (the
// split branch is not taken with the switch off). The switch in OFF is set to '0' explicitly, never inherited.
const OFF = {[SW]: '0', [TR]: '1'};
const ON = {[SW]: '1', [TR]: '1'};

let _dir, _model, _tiled;
function getModel() {
  if (!_model) {
    const c = ck.buildCheckpoint('idx-row-split');
    const conv = ck.convertDspark(c.dir, 7, 'idxrs');   // max-spec 7: the drafter is available to case (c-iv)
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    _dir = c.dir;
    _model = conv.out;
  }
  return _model;
}
// The same checkpoint converted with the score-tiling key (ernie55_idx_tile=8, as score-tiling-e2e.cjs sets it),
// so ernie_dsa_topk_tiled is declared and the row split drives the tiled op (case (c-v)). Mirrors convertDspark's
// keys/rules plus the tile key.
function getTiledModel() {
  if (!_tiled) {
    getModel();
    const conv = h.convert(_dir, {
      keys: ['ernie55_quant_forward=1', 'ernie55_dspark=1', 'ernie55_attention_block=8', 'ernie55_hca_period=4', 'ernie55_idx_tile=8'],
      rules: [...h.RULES, ...ck.DSPARK_RULES], extra: ['--max-spec', '7'],
    });
    assert.equal(conv.status, 0, 'the tiled convert must work: ' + (conv.stderr || '').slice(-600));
    _tiled = conv.out;
  }
  return _tiled;
}

// `radiance --config` with debug-graph at the given tp: rank 0's declared program, printed instead of served
// (Engine::dump prints ranks_[0]->program; the host backend needs no card). `env` is merged into the spawn
// environment; the switch is removed when the caller does not pass it, so "unset" is really unset and an
// ambient RADIANCE_ERNIE55_IDX_ROW_SPLIT cannot turn an OFF run on. Memoised per (tp, env).
const _dg = new Map();
let _dgSeq = 0;
function debugGraph(tp, env = {}) {
  const key = `${tp}|${JSON.stringify(env)}`;
  if (_dg.has(key)) return _dg.get(key);
  const b = h.ensureBuilt();
  const y = path.join(h.tmpRoot, `idxdg${tp}-${_dgSeq++}.yaml`);
  fs.writeFileSync(y, ['server:', '  host: 127.0.0.1', '  port: 0', '  log: info', `  radiance-home: ${b.home}`, '  kernels: libref',
    '  debug-accept-reference-kernels: true', 'cards: all', 'models:', '  ern:', `    model: ${getModel()}`, `    tp: ${tp}`,
    '    debug-graph: true', '    max-num-seqs: 2', '    max-num-batched-tokens: 256', '    max-model-len: 1024',
    '    num-speculative-tokens: 0', ''].join('\n'));
  const spawnEnv = {...process.env, ROCR_VISIBLE_DEVICES: '99', RADIANCE_HOST_DEVICES: String(tp), RADIANCE_HOST_VRAM_MIB: '512', ...env};
  // Each switch is removed when the caller does not pass it, so "unset" is really unset and an ambient
  // value cannot turn an OFF (or a plain) run on.
  for (const k of [SW, TR, AR, 'RADIANCE_ERNIE55_AR_OVERLAP_MIN']) if (!(k in env)) delete spawnEnv[k];
  const r = h.sh(b.radiance, ['--config', y], {env: spawnEnv});
  const out = {status: r.status, text: r.stdout + r.stderr};
  _dg.set(key, out);
  return out;
}

// The declared graph only (ck.graphText): the `==== declared graph:` section with engine log lines and the
// `radiance: ` plugin notes dropped (the notes are concatenated after stdout, so slicing from the banner does
// not drop them) and the run-dependent `---- unresolved:` table sorted. Shared with dspark_kv_window.test.cjs.
const graphText = ck.graphText;
// The row split's slot-list gather moves i32 rows as f32 bytes (make_ag_max(..., "f32")); it is the only f32
// all_gather the program declares, so counting f32 all_gather op headers counts the indexer gathers.
const nF32Gather = g => (g.match(/^all_gather\b[^\n]*dtype=f32/gm) || []).length;

const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
// Tokens and top-3 logprobs only (genFull's `top` entries are "id@logprob" strings, so this is bit for bit).
// The drafter's drafted/accepted counters are wall-clock dependent and are not compared here.
function sameTokens(a, b, what) {
  assert.ok(eq(a.ids, b.ids), `${what}: tokens differ\n  off ${a.ids.join(',')}\n  on  ${b.ids.join(',')}`);
  assert.ok(eq(a.top, b.top), `${what}: top-3 logprobs differ`);
}
// One engine step's shape from RADIANCE_LOG_STEPS: `step N <phase> n_seq=K n_tok=T ...`.
const steps = log => [...log.matchAll(/step \d+ (?:prefill|decode|MIXED) n_seq=(\d+) n_tok=(\d+)/g)]
  .map(m => ({nseq: Number(m[1]), ntok: Number(m[2])}));
// Teeth that a splittable (>= 256-row) step really ran, so the ON arm exercised the split and not the serial path.
function assertSplitRan(log, what) {
  const st = steps(log);
  assert.ok(st.length > 0, `${what}: no step lines captured (RADIANCE_LOG_STEPS)`);
  assert.ok(st.some(s => s.ntok >= 256), `${what}: no step reached the 256-row split threshold (max n_tok ${Math.max(...st.map(s => s.ntok))})`);
}

// One engine step's token count from RADIANCE_LOG_STEPS, in order (`step N <phase> n_seq=K n_tok=T ...`).
const stepToks = log => [...log.matchAll(/step \d+ (?:prefill|decode|MIXED) n_seq=\d+ n_tok=(\d+)/g)].map(m => +m[1]);
// The serial (row-split-only) path's own combined-line absence, and the pieced path's step counts: a T-row
// prompt at max-num-batched-tokens 256 is one prefill step serially and two pieced (>= min_rows 16).
const assertPieced = (log, T, what) => {
  const tk = stepToks(log);
  assert.ok(tk.includes(T), `${what}: no ${T}-row prefill step ran (${tk.join(',')})`);
  assert.ok(tk.filter(t => t === T).length >= 2,
    `${what}: the ${T}-row step was not pieced (one ${T}-row step: ${tk.join(',')})`);
};

// The per-rank row-split trace (RADIANCE_ERNIE55_IDX_ROW_SPLIT_TRACE=1), one line per rank per split step:
//   radiance: ernie55: idx row split step: T=.. run=.. r0=.. rows=.. rank=.. world=..
const TRACE_RE = /idx row split step: T=(\d+) run=(\d+) r0=(\d+) rows=(\d+) rank=(\d+) world=(\d+)/g;
const traceLines = log => [...log.matchAll(TRACE_RE)].map(m => ({T: +m[1], run: +m[2], r0: +m[3], rows: +m[4], rank: +m[5], world: +m[6]}));

// The combined schedule's own per-step line (ov_step's combined branch), printed next to the serial-format line:
//   radiance: ernie55: idx row split combined step: T=.. pieces=2 piece_rows=..,.. indexed=..,.. run=.. r0=..
//     rows=.. rank=.. world=.. gather_lane=1
// `piece_rows` is the two pieces' row counts (they sum to T), `indexed` the rows of each piece this rank's run
// covers (they sum to this rank's `rows`), and `gather_lane` is the lane the slot-list all_gather was issued on.
const COMBINED_TRACE_RE = /idx row split combined step: T=(\d+) pieces=(\d+) piece_rows=(\d+),(\d+) indexed=(\d+),(\d+) run=(\d+) r0=(\d+) rows=(\d+) rank=(\d+) world=(\d+) gather_lane=(\d+)/g;
const combinedTraceLines = log => [...log.matchAll(COMBINED_TRACE_RE)].map(m => ({
  T: +m[1], pieces: +m[2], rows0: +m[3], rows1: +m[4], idx0: +m[5], idx1: +m[6],
  run: +m[7], r0: +m[8], rows: +m[9], rank: +m[10], world: +m[11], lane: +m[12],
}));

// Assert the trace teeth for an ON arm. Both ranks' stderr reaches srv.log: the host backend runs one thread per
// rank in a single process (core/device/host.cpp), so every rank's fprintf(stderr) is captured, and RADIANCE_LOG_STEPS
// (engine.cpp) is captured the same way. The per-step indexer all_gather keeps a step's `world` lines consecutive, so
// the trace chunks into per-step groups of `world`. Each group shares T and run; rank r has r0 = r*run and the rows
// sum to T across ranks 0..world-1. At least one group must reach T >= 256. With {odd}, also require an odd T >= 257
// group whose per-rank rows are unequal (the last rank's run is short).
function assertTrace(log, what, {odd = false} = {}) {
  const tl = traceLines(log);
  assert.ok(tl.length > 0, `${what}: no idx-row-split trace line captured (RADIANCE_ERNIE55_IDX_ROW_SPLIT_TRACE=1)`);
  const world = tl[0].world;
  assert.ok(world >= 2, `${what}: trace world ${world} < 2 (the split is inert at TP 1)`);
  assert.ok(tl.every(t => t.world === world), `${what}: trace lines disagree on world (${[...new Set(tl.map(t => t.world))]})`);
  assert.equal(tl.length % world, 0, `${what}: ${tl.length} trace lines is not a multiple of world ${world}`);
  let big = 0, oddBig = 0;
  for (let i = 0; i < tl.length; i += world) {
    const g = tl.slice(i, i + world), T = g[0].T, run = g[0].run;
    assert.ok(g.every(t => t.T === T && t.run === run), `${what}: a step's per-rank lines disagree on T/run: ${JSON.stringify(g)}`);
    const ranks = g.map(t => t.rank).sort((a, b) => a - b);
    assert.ok(eq(ranks, Array.from({length: world}, (_, j) => j)), `${what}: a step's ranks are not 0..${world - 1}: ${ranks}`);
    for (const t of g) assert.equal(t.r0, t.rank * run, `${what}: rank ${t.rank} r0 ${t.r0} != rank*run ${t.rank * run} (T ${T})`);
    assert.equal(g.reduce((s, t) => s + t.rows, 0), T, `${what}: per-rank rows do not sum to T ${T}: ${JSON.stringify(g)}`);
    if (T >= 256) big++;
    if (odd && (T % 2) === 1 && T >= 257) {
      oddBig++;
      assert.ok(new Set(g.map(t => t.rows)).size > 1, `${what}: odd T ${T} split into equal per-rank rows: ${JSON.stringify(g)}`);
    }
  }
  assert.ok(big > 0, `${what}: no trace step reached T >= 256 (max T ${Math.max(...tl.map(t => t.T))})`);
  if (odd) assert.ok(oddBig > 0, `${what}: no odd trace step with T >= 257 (the odd-T case did not exercise an odd split)`);
}
// The combined path's per-step trace (case (d) only: the plain split-only run never enters ov_step's combined
// branch). Same per-step grouping as assertTrace -- `world` consecutive lines share T/pieces/piece_rows -- plus the
// combined line's own teeth: the pieces' rows sum to T, this rank's per-piece indexed rows sum to its `rows`, the
// per-rank rows sum to T across ranks, each piece's indexed rows sum to that piece's row count across ranks, and the
// slot-list gather was issued on lane 1.
function assertCombinedTrace(log, what) {
  const tl = combinedTraceLines(log);
  assert.ok(tl.length > 0, `${what}: no idx-row-split combined trace line captured (the combined schedule did not run)`);
  const world = tl[0].world;
  assert.ok(world >= 2, `${what}: combined trace world ${world} < 2`);
  assert.ok(tl.every(t => t.world === world), `${what}: combined trace lines disagree on world (${[...new Set(tl.map(t => t.world))]})`);
  assert.equal(tl.length % world, 0, `${what}: ${tl.length} combined trace lines is not a multiple of world ${world}`);
  for (let i = 0; i < tl.length; i += world) {
    const g = tl.slice(i, i + world), T = g[0].T;
    assert.ok(g.every(t => t.T === T), `${what}: a step's combined lines disagree on T: ${JSON.stringify(g)}`);
    assert.ok(g.every(t => t.pieces === 2), `${what}: the combined step did not run two pieces: ${JSON.stringify(g)}`);
    assert.ok(g.every(t => t.rows0 + t.rows1 === T), `${what}: the pieces' rows do not sum to T ${T}: ${JSON.stringify(g)}`);
    assert.ok(g.every(t => t.idx0 + t.idx1 === t.rows), `${what}: a rank's per-piece indexed rows do not sum to its rows: ${JSON.stringify(g)}`);
    assert.ok(g.every(t => t.r0 === t.rank * t.run), `${what}: a combined rank's r0 is not rank*run (T ${T}): ${JSON.stringify(g)}`);
    assert.ok(g.every(t => t.lane === 1), `${what}: the combined slot-list gather was not issued on lane 1: ${JSON.stringify(g)}`);
    const ranks = g.map(t => t.rank).sort((a, b) => a - b);
    assert.ok(eq(ranks, Array.from({length: world}, (_, j) => j)), `${what}: a step's combined ranks are not 0..${world - 1}: ${ranks}`);
    assert.equal(g.reduce((s, t) => s + t.rows, 0), T, `${what}: combined per-rank rows do not sum to T ${T}: ${JSON.stringify(g)}`);
    assert.equal(g.reduce((s, t) => s + t.idx0, 0), g[0].rows0, `${what}: piece 0's per-rank indexed rows do not sum to its rows: ${JSON.stringify(g)}`);
    assert.equal(g.reduce((s, t) => s + t.idx1, 0), g[0].rows1, `${what}: piece 1's per-rank indexed rows do not sum to its rows: ${JSON.stringify(g)}`);
  }
}
// The OFF arm sets the trace env too but must emit no trace line (the split branch is not taken with the switch off).
const assertNoTrace = (log, what) => assert.equal(traceLines(log).length, 0, `${what}: the switch-OFF arm emitted an idx-row-split trace line`);

// (a) declare at TP 2 with the switch off: no indexer all_gather, and the declared program is the switch-unset one.
test('(a) TP2 declare, switch off (unset and 0): no indexer all_gather, graph equals unset', () => {
  const unset = debugGraph(2, {});
  const zero = debugGraph(2, {[SW]: '0'});
  assert.equal(unset.status, 0, unset.text.slice(-800));
  assert.equal(zero.status, 0, zero.text.slice(-800));
  assert.equal(graphText(zero.text), graphText(unset.text), 'the declared program changed with the switch set to 0');
  // The program already declares f32 all_gathers at TP 2 (the drafter's candidate gathers), so the indexer's gather is checked as a delta in case (b), not as an absolute count here.
});

// (b) declare with the switch on: TP 2 turns it on (the log line, the extra f32 gather); TP 1 is inert.
test('(b) declare, switch on: TP2 on (log line + indexer all_gather), TP1 inert and unchanged', () => {
  const off = debugGraph(2, {});
  const on = debugGraph(2, {[SW]: '1'});
  assert.equal(on.status, 0, on.text.slice(-800));
  assert.match(on.text, /^radiance: ernie55: indexer row split on: /m, 'no "indexer row split on:" line at TP2: ' + on.text.slice(-800));
  const nOff = nF32Gather(graphText(off.text)), nOn = nF32Gather(graphText(on.text));
  assert.ok(nOn > nOff, `the ON graph has no extra indexer (f32) all_gather (${nOn} on vs ${nOff} off)`);
  // At TP 1 the switch turns itself off ("it needs tensor parallel 2 or more"): no "on" line, and the declared
  // program is byte-identical to the switch unset (the "requested but off" note is before the graph banner).
  const t1off = debugGraph(1, {});
  const t1on = debugGraph(1, {[SW]: '1'});
  assert.equal(t1on.status, 0, t1on.text.slice(-800));
  assert.doesNotMatch(t1on.text, /^radiance: ernie55: indexer row split on: /m, 'the row split turned on at TP1');
  assert.equal(graphText(t1on.text), graphText(t1off.text), 'the declared program changed at TP1 with the switch on');
});

// (c-i) a ~700-token prompt at max-num-batched-tokens 256: prefill chunks 256, 256, 188 (three chunks, ragged
// last). The two 256-row chunks split (>= 256 rows); on equals off in tokens and top-3 logprobs.
test('(c-i) TP2, 256-row prefill chunks (3 chunks, ragged last): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(101, 700);
  assert.ok(P.length > 2 * 256 && P.length % 256 !== 0, 'the prompt must span >= 3 chunks with a ragged last (256-row budget)');
  const run = async env => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens: 256, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, '256-row chunks');
  assertSplitRan(off.log, 'off'); assertSplitRan(on.log, 'on');
  assertTrace(on.log, 'on (c-i)'); assertNoTrace(off.log, 'off (c-i)');
});

// (c-ii) an odd row count (257 rows, a single >= 256 chunk): rank 0 runs 129 rows, rank 1 the short 128. on == off.
test('(c-ii) TP2, odd T (last rank run short): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(202, 257);                          // odd, >= 256 -> a single 257-row chunk that splits
  const run = async env => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens: 512, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'odd T');
  assertSplitRan(off.log, 'off'); assertSplitRan(on.log, 'on');
  // odd T: a trace step with odd T >= 257 whose two ranks' rows are unequal (rank 0 the long run, rank 1 the short)
  assertTrace(on.log, 'on (c-ii)', {odd: true}); assertNoTrace(off.log, 'off (c-ii)');
});

// (c-iii) two concurrent requests of different lengths (a multi-sequence step): each request on equals the same
// request off. RADIANCE_LOG_STEPS shows a step that carried two sequences AND reached the 256-row threshold, so
// the split ran over a multi-sequence step. (Whether the two prefills share a step depends on arrival timing; the
// assertion that they did, in both arms, is what makes the on-vs-off comparison meaningful.)
test('(c-iii) TP2, two concurrent requests of different lengths (multi-sequence step): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = [ck.rnd(303, 300), ck.rnd(404, 500)];      // different lengths, both > 256 rows
  const run = async env => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 2, tokens: 512, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try {
      const res = await Promise.all(P.map(p => ck.genFull(srv, p, NT)));
      return {res, log: srv.log};
    } finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  for (let i = 0; i < P.length; i++) sameTokens(off.res[i], on.res[i], `concurrent request ${i}`);
  for (const [tag, r] of [['off', off], ['on', on]]) {
    const st = steps(r.log);
    assert.ok(st.length > 0, `${tag}: no step lines captured (RADIANCE_LOG_STEPS)`);
    assert.ok(st.some(s => s.nseq >= 2 && s.ntok >= 256),
      `${tag}: no step carried two sequences at the 256-row threshold (n_seq/n_tok: ${st.map(s => s.nseq + '/' + s.ntok).join(',')})`);
  }
  assertTrace(on.log, 'on (c-iii)'); assertNoTrace(off.log, 'off (c-iii)');
});

// (c-iv) the DSpark drafter on (spec 7): on equals off in tokens and top-3 logprobs, and the drafter really
// drafted. The 256-row prefill chunks split; the per-step verify rows (T = 1 + spec = 8) are below the 256-row
// threshold and take the serial indexer path, so this case shows the split does not disturb a drafter run.
test('(c-iv) TP2, spec 7 (DSpark drafter on): on == off in tokens and top-3 logprobs', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(505, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 7, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens: 256, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'spec 7');
  assertSplitRan(off.log, 'off'); assertSplitRan(on.log, 'on');
  assertTrace(on.log, 'on (c-iv)'); assertNoTrace(off.log, 'off (c-iv)');
  assert.ok(off.res.drafted > 0, 'spec 7 off drafted nothing');
  assert.ok(on.res.drafted > 0, 'spec 7 on drafted nothing');
});

// (c-v) score tiling on (ernie55_idx_tile=8 -> ernie_dsa_topk_tiled): on equals off, and the serve log reports a
// tiled indexer score plane, so the tiled path was the one the split drove.
test('(c-v) TP2, score tiling on (ernie55_idx_tile): on == off on the ernie_dsa_topk_tiled path', {timeout: 2400000}, async () => {
  const rad = getTiledModel();
  const P = ck.rnd(606, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens: 256, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'tiled');
  for (const [tag, r] of [['off', off], ['on', on]]) {
    assert.match(r.log, /indexer score plane[^\n]*tiled/i, `${tag}: the serve log does not report a tiled indexer score plane, so the tiled path was not taken: ` + r.log.slice(-2000));
    assertSplitRan(r.log, tag);
  }
  assertTrace(on.log, 'on (c-v)'); assertNoTrace(off.log, 'off (c-v)');
});

// (d) both switches at TP 2: the collectives overlap and the indexer row split COMBINE (ov_step's combined
// schedule -- the slot-list gather rides lane 1 with the reduces and the attention reads the gathered list).
// Two prompts: 700 rows (even pieces) and 257 rows (pieces 128 + 129, so rank 0's run [0, 129) STRADDLES the
// cut and it indexes 128 rows in piece A and ONE row in piece B). Each combined run equals the plain
// (split-only) run in tokens and top-3 logprobs; the overlap really ran (its log line, two prefill steps for
// the 257-row prompt, the pieced path) and was NOT declined.
test('(d) TP2, row split + AR overlap: combined == plain, incl. a 257-row straddling step (1-row piece)', {timeout: 3000000}, async () => {
  const rad = getModel();
  const run = async (P, env, tokens) => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  for (const [tag, P, tokens] of [['700-row', ck.rnd(707, 700), 256], ['257-row', ck.rnd(717, 257), 512]]) {
    const plain = await run(P, ON, tokens);                          // row split on, no overlap requested
    const both = await run(P, {...ON, [AR]: '1', RADIANCE_ERNIE55_AR_OVERLAP_MIN: '16'}, tokens);   // combined
    sameTokens(plain.res, both.res, `row split + overlap (combined) vs plain, ${tag}`);
    // The combined path ran: the overlap is on, the step was pieced, and it was not declined.
    assert.match(both.log, /collectives overlap on/, `the overlap did not turn on (${tag}): ` + both.log.slice(-2000));
    assert.match(both.log, /prefill step runs as two pieces/, `the pieced path did not run (${tag}): ` + both.log.slice(-2000));
    assert.doesNotMatch(both.log, /collectives overlap requested but off/,
      `the overlap was declined with both switches on (${tag}): ` + both.log.slice(-2000));
    assert.doesNotMatch(both.log, /overlap off for this program/,
      `the combined program failed ov_plan_ok (${tag}): ` + both.log.slice(-2000));
    assert.doesNotMatch(both.log, /combined indexer split \+ overlap is off/,
      `the combined schedule declined the row bands (${tag}): ` + both.log.slice(-2000));
    // The plain arm requests no overlap, so it must not print the overlap-on line.
    assert.doesNotMatch(plain.log, /collectives overlap on/,
      `the plain run (no overlap requested) printed an overlap-on line (${tag})`);
    assert.doesNotMatch(plain.log, /collectives overlap requested but off/,
      `the plain run (no overlap requested) printed an overlap-declined line (${tag})`);
    // Both runs carry the serial-format split trace (T >= 256 teeth). Only the combined run enters ov_step's
    // combined branch, so only it carries the combined line.
    assertTrace(plain.log, `plain (d, ${tag})`); assertTrace(both.log, `both (d, ${tag})`);
    assert.doesNotMatch(plain.log, /idx row split combined step/,
      `the plain run (no overlap requested) ran the combined schedule (${tag}): ` + plain.log.slice(-2000));
    assertCombinedTrace(both.log, `both (d, ${tag})`);
    if (tag === '257-row') {
      // The straddling teeth: a rank with rows > 0 indexed in BOTH pieces, and some rank's piece-B run was
      // ONE row (rank 0's run is [0, 129), the cut is at 128). Two prefill steps of 257 rows = the pieced path.
      const tl = combinedTraceLines(both.log);
      assert.ok(tl.some(t => t.idx0 > 0 && t.idx1 > 0),
        `257-row: no rank straddled the cut (indexed rows in both pieces): ${JSON.stringify(tl)}`);
      assert.ok(tl.some(t => t.idx1 === 1),
        `257-row: no rank had a 1-row piece-B indexer run: ${JSON.stringify(tl)}`);
      assertPieced(both.log, 257, '257-row combined');
    }
    // The combined line's per-rank rows are the serial line's, step for step. The two lines are printed
    // adjacently by one rank, but two ranks' stderr can interleave between them, so match per (T, rank).
    const group = tl => {
      const m = new Map();
      for (const t of tl) { const k = `${t.T}|${t.rank}`; if (!m.has(k)) m.set(k, []); m.get(k).push(t); }
      return m;
    };
    const A = group(traceLines(both.log)), B = group(combinedTraceLines(both.log));
    assert.equal(A.size, B.size, `both (d, ${tag}): the split trace has ${A.size} (T, rank) groups, the combined one ${B.size}`);
    for (const [k, arr] of A) {
      const u = B.get(k);
      assert.ok(u && u.length === arr.length,
        `both (d, ${tag}): the combined trace has ${u ? u.length : 0} lines for T/rank ${k}, the split trace ${arr.length}`);
      for (let i = 0; i < arr.length; i++)
        assert.ok(u[i].run === arr[i].run && u[i].r0 === arr[i].r0 && u[i].rows === arr[i].rows,
          `both (d, ${tag}): combined line ${i} for T/rank ${k} disagrees with the split line: ${JSON.stringify(arr[i])} vs ${JSON.stringify(u[i])}`);
    }
  }
});

// (f) a replayed step: the same 257-row prompt twice on one server. The combined schedule is a pure function
// of the step shape (idx_split_step; the key's T/max_ctx_len/pointers), so the second, identical step issues
// the same collectives on the same lanes: its tokens and top-3 logprobs equal the first pass's, and both
// equal the serial split path's (c-ii). Two 257-row prefill steps also make the step pieced (assertPieced).
test('(f) TP2, a replayed 257-row step: identical tokens (combined == plain == replay)', {timeout: 3000000}, async () => {
  const rad = getModel();
  const P = ck.rnd(727, 257);
  const run = async (prompts, env) => {
    const srv = await ck.serveX(rad, 0, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 1, tokens: 512, tp: 2});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await Promise.all(prompts.map(p => ck.genFull(srv, p, NT))), log: srv.log}; }
    finally { srv.stop(); }
  };
  const plain = await run([P], ON);                                       // the serial split path, once
  const twice = await run([P, P], {...ON, [AR]: '1', RADIANCE_ERNIE55_AR_OVERLAP_MIN: '16'});   // combined, twice
  sameTokens(plain.res[0], twice.res[0], 'replay: combined first pass vs plain');
  sameTokens(twice.res[0], twice.res[1], 'replay: combined second pass vs first');
  assertCombinedTrace(twice.log, 'replay (f)');
  const tk = stepToks(twice.log);
  assert.ok(tk.filter(t => t === 257).length >= 4,
    `replay: the 257-row step did not run pieced twice (${tk.join(',')})`);
});

// (e) declare at TP 2: the AR-overlap switch puts `overlap` 1 on every all_reduce (so the row resolves to
// the narrow lane launch, ar_twoshot_8rank_exact_lane / _4rank_exact_lane) ONLY when it is on; with it off
// (unset or 0) the declared graph is byte-identical to the switch-unset one (declared-graph neutrality).
test('(e) TP2 declare, AR overlap: overlap=1 on the all_reduces only with the switch on; graph neutral off', () => {
  const base = debugGraph(2, {});                       // both switches unset
  const zero = debugGraph(2, {[AR]: '0'});              // overlap explicitly off
  const on = debugGraph(2, {[AR]: '1'});                // overlap on (split off)
  assert.equal(base.status, 0, base.text.slice(-800));
  assert.equal(zero.status, 0, zero.text.slice(-800));
  assert.equal(on.status, 0, on.text.slice(-800));
  assert.equal(graphText(zero.text), graphText(base.text), 'the declared program changed with AR_OVERLAP=0');
  // Every all_reduce declaration must carry overlap=1 with the switch on (not merely one): count the
  // all_reduce headers and the overlap-tagged ones in the same declared graph.
  const nAr = g => (g.match(/^all_reduce\b/gm) || []).length;
  const nOverlap = g => (g.match(/all_reduce\b[^\n]*overlap=1/g) || []).length;
  const gBase = graphText(base.text), gZero = graphText(zero.text), gOn = graphText(on.text);
  assert.equal(nOverlap(gBase), 0, 'the switch-unset graph declares an overlap=1 all_reduce');
  assert.equal(nOverlap(gZero), 0, 'the AR_OVERLAP=0 graph declares an overlap=1 all_reduce');
  assert.ok(nAr(gOn) > 0, 'the ON graph declares no all_reduce at all');
  assert.equal(nOverlap(gOn), nAr(gOn),
    `AR_OVERLAP=1 tagged only ${nOverlap(gOn)} of ${nAr(gOn)} all_reduce declarations with overlap=1`);
  // Which kernel row each tagged declaration resolves to is a serve-time selection (the graph dump prints the
  // declared op, not the row); the eight-rank lane row's arithmetic is the wide row's (cArTsExact8Lane in
  // libr4d/r4d_rows.cpp), and its grid is not separately measured on eight cards (tArTs8Lane).
});
