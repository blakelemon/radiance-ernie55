'use strict';
// The MLA latent-cache partition (RADIANCE_ERNIE55_LATENT_PARTITION=1; arch/ernie55/ernie55.cpp), on the
// tiny synthetic ERNIE + DSpark checkpoint (support/dspark_ckpt.cjs) on the CPU reference kernels. Under
// tensor parallelism (world W >= 2) each rank keeps only the kv_latent rows whose slot s has s % W == r, and
// before each MLA attention the selected rows are gathered (ernie_latent_need + ernie_latent_pack + an
// all_gather with dtype u8) into a staging buffer that the unchanged ernie_mla_sparse_attn reads. It needs
// --kv-cache-dtype fp8, so every serve and declare here passes it. The switch is off by default; the output
// must be bit-identical to the switch-off run. The collectives overlap (RADIANCE_ERNIE55_AR_OVERLAP=1) is
// declined when the latent partition is on.
//
// Log lines the plugin prints (rank 0 only, prefix `radiance: ernie55: `):
//   on:  `latent partition on: kv_latent keeps 1/<W> of its rows on each rank (<n> bytes a token and layer per
//         card instead of <m>); staging <k> rows = <x> MiB`
//   off with the switch set: `latent partition requested but off: <reason>` (it needs tensor parallel 2 or more,
//         it needs --kv-cache-dtype fp8, RADIANCE_ERNIE55_KV_REPLICATED is set)
//   per rank per step, only with RADIANCE_ERNIE55_LATENT_PARTITION_TRACE=1:
//         `latent partition step: T=<T> seqs=<S> pieces=<P> cap0=<c> rank=<r> world=<W>`
//   the AR overlap declined: `collectives overlap requested but off: the latent partition is on`
// The declared graph gains, per MLA layer, ops named ernie_latent_need, ernie_latent_pack and an all_gather
// whose header line contains dtype=u8.
//
// Cases (TP 2 unless stated):
//   (a) declare, switch off (unset and '0'): no ernie_latent_need, and the '0' graph equals the unset one.
//   (b) declare, switch on at TP2: the "on" log line, the ernie_latent_need/ernie_latent_pack ops and a u8
//       all_gather; at TP1 the switch is inert ("it needs tensor parallel 2 or more") and the graph is unchanged.
//   (b2) declare at TP2, switch on with RADIANCE_ERNIE55_KV_REPLICATED=1: declined with that reason, no op.
//   (b4) declare at the production geometry (TP 8, max-model-len 1048576, 2048-row steps, no drafter): the exact
//        per-owner bound 131136 rows IS the staging bound (whole blocks, no power-of-two step), and the plugin's
//        memory line states the staging, send, need, remap and need-op scratch buffers and what the split frees,
//        all in closed form.
//   (b3) the allocator group table (debug-placement) off vs on: the kv_latent page is halved (to within the
//        allocator's 3-significant-digit print rounding), its block is unchanged, and the kv_dsa_index row is
//        unchanged; the plugin's own ON log line states the per-card bytes exactly.
//   (c) identity at TP2, on vs off, tokens and top-3 logprobs bit-identical, for: (i) 256-row prefill chunks
//       (a ~700-token prompt -> 3 chunks, ragged last); (ii) an odd row count; (iii) two concurrent requests of
//       different lengths (a multi-sequence step: on == off for both, and a traced step with seqs >= 2; no pieces
//       assertion); (iii-2) three short
//       requests decoding plus one long prompt whose second prefill chunk splits a step into pieces >= 2 (on ==
//       off for all four, a trace line with pieces >= 2); (iv) the DSpark drafter on
//       (spec 7); (v) score tiling on (ernie55_idx_tile); (vi) the prefix cache with checkpoints (a repeated
//       prompt hits in both arms); (vii) combined with the indexer row split (RADIANCE_ERNIE55_IDX_ROW_SPLIT=1).
//   (d) with RADIANCE_ERNIE55_AR_OVERLAP=1 in both arms: the overlap is declined naming the latent partition,
//       and the output equals the plain (partition-on) run.
//   In the serve cases the ON arm sets RADIANCE_ERNIE55_LATENT_PARTITION_TRACE=1 and must emit >= 1 trace line;
//   the OFF arm sets the trace env too and must emit none.
//
// Needs node, a host build of the repo (RAD_BUILD_DIR, default <repo>/build-ernie55) and the sysfs mask:
//   nosys node --test tests/ernie55/latent_partition.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ck = require('./support/dspark_ckpt.cjs');
const {groups, prefixCounters} = require('./support/kv_ckpt.cjs');
const {h} = ck;

const SW = 'RADIANCE_ERNIE55_LATENT_PARTITION';
const TR = 'RADIANCE_ERNIE55_LATENT_PARTITION_TRACE';   // per-rank, per-step latent-partition trace
const IRS = 'RADIANCE_ERNIE55_IDX_ROW_SPLIT';           // the indexer row split, combined in case (c-vii)
const KR = 'RADIANCE_ERNIE55_KV_REPLICATED';            // declines the latent partition when set (case b2)
const AR = 'RADIANCE_ERNIE55_AR_OVERLAP';               // declined when the latent partition is on (case d)
const NT = Number(process.env.LP_NT || 40);             // decode rows a request
// The trace env is set in BOTH arms: the ON arm must emit per-rank trace lines, the OFF arm must emit none (the
// partition branch is not taken with the switch off). The switch in OFF is set to '0' explicitly, never inherited.
const OFF = {[SW]: '0', [TR]: '1'};
const ON = {[SW]: '1', [TR]: '1'};
const FP8 = '    kv-cache-dtype: fp8';   // the latent partition needs an fp8 kv cache; every serve/declare adds it

let _dir, _model, _tiled;
function getModel() {
  if (!_model) {
    const c = ck.buildCheckpoint('latent-partition');
    const conv = ck.convertDspark(c.dir, 7, 'latent-partition');   // max-spec 7: the drafter is available to (c-iv)
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    _dir = c.dir;
    _model = conv.out;
  }
  return _model;
}
// The same checkpoint converted with the score-tiling key (ernie55_idx_tile=8, as score-tiling-e2e.cjs sets it),
// so ernie_dsa_topk_tiled is declared and the latent partition drives the tiled indexer (case (c-v)). Mirrors
// convertDspark's keys/rules plus the tile key.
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
// (the host backend needs no card). `env` is merged into the spawn environment; BOTH the partition switch and
// RADIANCE_ERNIE55_KV_REPLICATED are removed when the caller does not pass them, so "unset" is really unset and
// an ambient value cannot turn an OFF run on (or decline an ON run). `geo` overrides the batch/context geometry
// (case b4: the production geometry, where the staging is sized from max-model-len). Memoised per (tp, env, geo).
const _dg = new Map();
let _dgSeq = 0;
function debugGraph(tp, env = {}, geo = {}) {
  const key = `${tp}|${JSON.stringify(env)}|${JSON.stringify(geo)}`;
  if (_dg.has(key)) return _dg.get(key);
  const b = h.ensureBuilt();
  const y = path.join(h.tmpRoot, `lpdg${tp}-${_dgSeq++}.yaml`);
  fs.writeFileSync(y, ['server:', '  host: 127.0.0.1', '  port: 0', '  log: info', `  radiance-home: ${b.home}`, '  kernels: libref',
    '  debug-accept-reference-kernels: true', 'cards: all', 'models:', '  ern:', `    model: ${getModel()}`, `    tp: ${tp}`,
    '    debug-graph: true', '    max-num-seqs: 2', `    max-num-batched-tokens: ${geo.tok || 256}`,
    `    max-model-len: ${geo.len || 1024}`,
    '    num-speculative-tokens: 0', FP8, ''].join('\n'));
  const spawnEnv = {...process.env, ROCR_VISIBLE_DEVICES: '99', RADIANCE_HOST_DEVICES: String(tp), RADIANCE_HOST_VRAM_MIB: '512', ...env};
  if (!(SW in env)) delete spawnEnv[SW];
  if (!(KR in env)) delete spawnEnv[KR];
  const r = h.sh(b.radiance, ['--config', y], {env: spawnEnv});
  const out = {status: r.status, text: r.stdout + r.stderr};
  _dg.set(key, out);
  return out;
}

// The declared graph only (ck.graphText): the `==== declared graph:` section with engine log lines and the
// `radiance: ` plugin notes dropped and the run-dependent `---- unresolved:` table sorted. Shared with the other
// ernie55 declare tests.
const graphText = ck.graphText;
// An op header line of the declared graph (`ernie_latent_need`, `ernie_latent_pack`, `all_gather`), counted.
const nOp = (g, name) => (g.match(new RegExp('^' + name + '\\b', 'gm')) || []).length;
// The latent gather is the only u8 all_gather the program declares, so counting u8 all_gather op headers counts it.
const nU8Gather = g => (g.match(/^all_gather\b[^\n]*dtype=u8/gm) || []).length;

const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
// Tokens and top-3 logprobs only (genFull's `top` entries are "id@logprob" strings, so this is bit for bit). The
// drafter's drafted/accepted counters are wall-clock dependent and are not compared here.
function sameTokens(a, b, what) {
  assert.ok(eq(a.ids, b.ids), `${what}: tokens differ\n  off ${a.ids.join(',')}\n  on  ${b.ids.join(',')}`);
  assert.ok(eq(a.top, b.top), `${what}: top-3 logprobs differ`);
}

// The per-rank latent-partition trace (RADIANCE_ERNIE55_LATENT_PARTITION_TRACE=1), one line per rank per step:
//   radiance: ernie55: latent partition step: T=.. seqs=.. pieces=.. cap0=.. rank=.. world=..
const TRACE_RE = /latent partition step: T=(\d+) seqs=(\d+) pieces=(\d+) cap0=(\d+) rank=(\d+) world=(\d+)/g;
const traceLines = log => [...log.matchAll(TRACE_RE)].map(m => ({T: +m[1], seqs: +m[2], pieces: +m[3], cap0: +m[4], rank: +m[5], world: +m[6]}));
// Teeth that the ON arm really ran the partition (per-rank trace lines reached srv.log: the host backend runs one
// thread per rank in a single process, so every rank's fprintf(stderr) is captured).
const assertHasTrace = (log, what) => assert.ok(traceLines(log).length > 0,
  `${what}: no latent-partition trace line captured (RADIANCE_ERNIE55_LATENT_PARTITION_TRACE=1)`);
// The OFF arm sets the trace env too but must emit no trace line (the partition branch is not taken with it off).
const assertNoTrace = (log, what) => assert.equal(traceLines(log).length, 0,
  `${what}: the switch-OFF arm emitted a latent-partition trace line`);

// The allocator's group table (name -> {kind, layers, block, pageBytes, blocks}), read from a real server's startup
// log: the report is printed only under --debug-placement, which configure_kv emits after --debug-graph has already
// returned, so the lines come from a serve. Memoised per env.
const _sg = new Map();
async function serveGroups(env = {}) {
  const key = JSON.stringify(env);
  if (_sg.has(key)) return _sg.get(key);
  const srv = await ck.serveX(getModel(), 0, env, {seqs: 2, tokens: 64, tp: 2, extraYaml: [FP8, '    debug-placement: true']});
  assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-12).join('\n'));
  try {
    const g = groups(srv.log);
    Object.defineProperty(g, 'log', {value: srv.log, enumerable: false});   // the raw serve log (exact on-line check)
    Object.defineProperty(g, 'log', {value: srv.log, enumerable: false});
    _sg.set(key, g);
    return g;
  } finally { srv.stop(); }
}

// One named counter from /metrics (`name{labels} value`; a counter not yet published reads as 0), used to detect a
// prefix-cache hit the way dspark_kv_window.test.cjs case (c) does.
async function metric(srv, name) {
  const r = await fetch(`http://127.0.0.1:${srv.port}/metrics`);
  assert.equal(r.status, 200, '/metrics status ' + r.status);
  const m = new RegExp('^' + name + '(?:\\{[^}]*\\})?\\s+(\\S+)', 'm').exec(await r.text());
  return m ? Number(m[1]) : 0;
}

// (a) declare at TP 2 with the switch off: no ernie_latent_need, and the declared program is the switch-unset one.
test('(a) TP2 declare, switch off (unset and 0): no ernie_latent_need, graph equals unset', () => {
  const unset = debugGraph(2, {});
  const zero = debugGraph(2, {[SW]: '0'});
  assert.equal(unset.status, 0, unset.text.slice(-800));
  assert.equal(zero.status, 0, zero.text.slice(-800));
  assert.equal(nOp(graphText(unset.text), 'ernie_latent_need'), 0, 'the unset graph declares ernie_latent_need');
  assert.equal(nOp(graphText(zero.text), 'ernie_latent_need'), 0, 'the switch-0 graph declares ernie_latent_need');
  assert.equal(graphText(zero.text), graphText(unset.text), 'the declared program changed with the switch set to 0');
});

// (b) declare with the switch on: TP 2 turns it on (the log line, the ernie_latent_need/ernie_latent_pack ops and a
// u8 all_gather); TP 1 is inert ("it needs tensor parallel 2 or more") and the declared program is unchanged.
test('(b) declare, switch on: TP2 on (log line + ops + u8 all_gather), TP1 inert and unchanged', () => {
  const on = debugGraph(2, {[SW]: '1'});
  assert.equal(on.status, 0, on.text.slice(-800));
  assert.match(on.text, /latent partition on: kv_latent keeps 1\/2 of its rows/, 'no "latent partition on:" line at TP2: ' + on.text.slice(-800));
  const g = graphText(on.text);
  assert.ok(nOp(g, 'ernie_latent_need') >= 1, 'the ON graph has no ernie_latent_need op');
  assert.ok(nOp(g, 'ernie_latent_pack') >= 1, 'the ON graph has no ernie_latent_pack op');
  assert.ok(nU8Gather(g) >= 1, 'the ON graph has no dtype=u8 all_gather');
  // At TP 1 the switch turns itself off: no "on" line, and the declared program is byte-identical to the unset one
  // (the "requested but off" note is a `radiance: ` line before the graph banner, dropped by graphText).
  const t1off = debugGraph(1, {});
  const t1on = debugGraph(1, {[SW]: '1'});
  assert.equal(t1on.status, 0, t1on.text.slice(-800));
  assert.match(t1on.text, /latent partition requested but off: it needs tensor parallel 2 or more/, 'the TP1 decline line is missing: ' + t1on.text.slice(-800));
  assert.equal(graphText(t1on.text), graphText(t1off.text), 'the declared program changed at TP1 with the switch on');
});

// (b2) declare at TP 2 with the switch on and RADIANCE_ERNIE55_KV_REPLICATED=1: declined with that reason, no op.
test('(b2) TP2 declare, switch on + KV_REPLICATED: declined (reason names KV_REPLICATED), no ernie_latent_need', () => {
  const on = debugGraph(2, {[SW]: '1', [KR]: '1'});
  assert.equal(on.status, 0, on.text.slice(-800));
  assert.match(on.text, /latent partition requested but off: RADIANCE_ERNIE55_KV_REPLICATED is set/, 'the KV_REPLICATED decline line is missing: ' + on.text.slice(-800));
  assert.equal(nOp(graphText(on.text), 'ernie_latent_need'), 0, 'the declined graph still declares ernie_latent_need');
});

// (b4) declare at the PRODUCTION geometry the card run failed at: TP 8, max-model-len 1048576, 2048-row steps,
// no drafter. The exact per-owner bound is ceil(1048576 / 8) + block = 131136 rows, and that IS the staging
// bound (rounded up to whole blocks, which it already is -- no power-of-two step), so the staging is
// world * 131136 rows (656.32 MiB of the 656-byte latent row) and NOT the 1.05M rows / 656 MiB the context
// itself would need: the staging holds ONE piece's rows, and a piece is cut so its exact need fits the exact
// bound. The case pins that arithmetic in the plugin's own memory line (staging, send, need, remap, the
// need op's scratch, the total) and that the kv_latent it frees is the (W-1)/W share of the context less the
// up-to-one-block padding the kept rows carry. It also guards the declare path the card run died on: every op the
// partition declares must validate (the card's libr4d carries the store's split_world / split_rank; the host
// build's libref does too).
test('(b4) TP8 declare at the production geometry (max-model-len 1048576, 2048 rows): memory line exact', () => {
  const WORLD = 8, BS = 64, ROW = 656, W2 = 2176, T = 2048;   // ERNIE 5.5 Flash: latent 512 + 4*(512/128) + 2*64 rope
  const on = debugGraph(WORLD, {[SW]: '1'}, {tok: T, len: 1048576});
  assert.equal(on.status, 0, on.text.slice(-1200));
  assert.match(on.text, /latent partition on: kv_latent keeps 1\/8 of its rows on each rank \(82 bytes a token and layer per card instead of 656\)/,
    'the production "on" line is missing: ' + on.text.slice(-1200));
  // the bound the plugin prints: the exact per-owner bound, up to whole blocks (a no-op here)
  const bound = Math.ceil((Math.ceil(1048576 / WORLD) + BS) / BS) * BS;   // 131136
  const m = /latent partition memory a card: staging (\d+) rows = ([\d.]+) MiB \(exact bound (\d+)\); send ([\d.]+) MiB; need ([\d.]+) MiB; remap ([\d.]+) MiB; need-op scratch ([\d.]+) MiB; total ([\d.]+) MiB; kv_latent no longer replicated: ([\d.]+) MiB a layer and ([\d.]+) MiB over (\d+) layers per 1M tokens of pool \(max-model-len (\d+)\)/
    .exec(on.text);
  assert.ok(m, 'the production memory line is missing: ' + on.text.slice(-1500));
  const MiB = 1048576;
  const near = (got, want, what) => assert.ok(Math.abs(Number(got) - want) <= 0.01, `${what}: ${got} vs ${want}`);
  assert.equal(Number(m[1]), WORLD * bound, 'staging rows');
  near(m[2], WORLD * bound * ROW / MiB, 'staging MiB');
  assert.equal(Number(m[3]), bound, 'exact bound');
  near(m[4], bound * ROW / MiB, 'send MiB');
  near(m[5], WORLD * bound * 4 / MiB, 'need MiB');
  near(m[6], T * W2 * 4 / MiB, 'remap MiB');
  const NP = Math.floor((2147483647 + BS) / BS), Dmax = Math.min(T * W2, NP), a256 = n => Math.ceil(n / 256) * 256;
  const scratch = a256(4 * Math.ceil(NP / 32)) * 2 + a256(8 * Dmax) + a256(4 * Dmax) + a256(4 * WORLD * (Dmax + 1)) + 256;
  near(m[7], scratch / MiB, 'need-op scratch MiB');
  near(m[8], (WORLD * bound * ROW + bound * ROW + WORLD * bound * 4 + T * W2 * 4 + scratch) / MiB, 'total MiB');
  assert.equal(Number(m[12]), 1048576, 'max-model-len in the line');
  // The freed column, computed independently of the plugin's expression: the bytes a replicated pool holds on this
  // card (1M whole rows of ROW) less the bytes the partition keeps ((floor(1M / WORLD) + BS) rows -- the plugin
  // floors the kept rows like the allocator's whole pages, and keeps up to one block of padding). Every dropped row
  // saves its whole ROW bytes; the 1M / WORLD rows the card still owns are not replicated away.
  const baseline = 1000000 * ROW;                                  // 656000000 B = 625 MiB, replicated
  const retained = (Math.floor(1000000 / WORLD) + BS) * ROW;       // 82041984 B = 78.24 MiB, this card's share
  const free = baseline - retained;                                // 573958016 B = 547.369 MiB a layer
  near(m[9], free / MiB, 'kv_latent freed a layer (MiB)');
  near(free / MiB, 547.37, 'the production per-layer free is 547.37 MiB');
  const mla_layers = Number(m[11]);
  assert.ok(Number.isInteger(mla_layers) && mla_layers >= 1, 'no MLA layer counted');
  near(m[10], free * mla_layers / MiB, 'kv_latent freed over the layers');
  // every op the partition declares is in the graph
  const g = graphText(on.text);
  assert.ok(nOp(g, 'ernie_latent_need') >= 1 && nOp(g, 'ernie_latent_pack') >= 1 && nU8Gather(g) >= 1,
    'the production graph is missing the partition ops');
  assert.ok(nOp(g, 'ernie_mla_latent_store') >= 1, 'the fp8 checkpoint declares no ernie_mla_latent_store');
});

// (b3) the allocator group table off vs on: the kv_latent page is exactly halved (fp8, 1/W rows a rank), its block
// (tokens) is unchanged, and the kv_dsa_index row is untouched.
test('(b3) TP2 allocator table: kv_latent page halved on vs off, block and kv_dsa_index unchanged', {timeout: 2400000}, async () => {
  const goff = await serveGroups(OFF);
  const gon = await serveGroups(ON);
  assert.ok(goff.kv_latent && gon.kv_latent, 'no kv_latent group in the allocator report (off/on): ' + Object.keys(goff).join(',') + ' / ' + Object.keys(gon).join(','));
  // The allocator prints sizes to 3 significant digits (e.g. 1.56 KiB -> 1597 B for a 1600 B page), so the
  // halved page is checked to within 1% instead of exactly; the plugin's own "on" line carries the exact bytes.
  assert.ok(Math.abs(goff.kv_latent.pageBytes - 2 * gon.kv_latent.pageBytes) <= 0.01 * goff.kv_latent.pageBytes,
    `kv_latent page not halved: off ${goff.kv_latent.pageBytes} on ${gon.kv_latent.pageBytes}`);
  const mOn = /latent partition on: kv_latent keeps 1\/2 of its rows on each rank \((\d+) bytes a token and layer per card instead of (\d+)\)/.exec(gon.log);
  assert.ok(mOn, 'the ON allocator-table serve log has no "latent partition on:" line: ' + (gon.log || '').slice(-2000));
  assert.ok(Number(mOn[1]) * 2 === Number(mOn[2]),
    `the on line does not halve the per-card bytes: ${mOn[1]} vs ${mOn[2]}`);
  assert.equal(gon.kv_latent.block, goff.kv_latent.block, `kv_latent block changed: off ${goff.kv_latent.block} on ${gon.kv_latent.block}`);
  assert.ok(goff.kv_dsa_index && gon.kv_dsa_index, 'no kv_dsa_index group in the allocator report');
  assert.equal(gon.kv_dsa_index.pageBytes, goff.kv_dsa_index.pageBytes,
    `kv_dsa_index page changed: off ${goff.kv_dsa_index.pageBytes} on ${gon.kv_dsa_index.pageBytes}`);
  assert.equal(gon.kv_dsa_index.block, goff.kv_dsa_index.block, `kv_dsa_index block changed: off ${goff.kv_dsa_index.block} on ${gon.kv_dsa_index.block}`);
});
// (c-i) a ~700-token prompt at max-num-batched-tokens 256: prefill chunks 256, 256, 188 (three chunks, ragged
// last). on equals off in tokens and top-3 logprobs; the ON arm traces, the OFF arm does not.
test('(c-i) TP2, 256-row prefill chunks (3 chunks, ragged last): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(101, 700);
  assert.ok(P.length > 2 * 256 && P.length % 256 !== 0, 'the prompt must span >= 3 chunks with a ragged last (256-row budget)');
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 256, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, '256-row chunks');
  assertHasTrace(on.log, 'on (c-i)'); assertNoTrace(off.log, 'off (c-i)');
});

// (c-ii) an odd row count (257 rows, a single >= 256 chunk): on equals off.
test('(c-ii) TP2, odd row count: on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(202, 257);                          // odd length
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 512, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'odd row count');
  assertHasTrace(on.log, 'on (c-ii)'); assertNoTrace(off.log, 'off (c-ii)');
});

// (c-iii) two concurrent requests of different lengths (a multi-sequence step): each request on equals the same
// request off, the ON arm traces, and at least one traced step carried both sequences (seqs >= 2). (The pieces >= 2
// assertion lives in (c-iii-2): a fresh prefill contributes ~rows/2 rows per step and the per-owner cap is
// ceil(1024 / 2) + 8 = 520, so a two-request prefill step never splits here.)
test('(c-iii) TP2, two concurrent requests of different lengths (multi-sequence): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = [ck.rnd(303, 600), ck.rnd(404, 900)];      // different lengths, both long (summed bound > one piece)
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 2, tokens: 512, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try {
      const res = await Promise.all(P.map(p => ck.genFull(srv, p, NT)));
      return {res, log: srv.log};
    } finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  for (let i = 0; i < P.length; i++) sameTokens(off.res[i], on.res[i], `concurrent request ${i}`);
  assertHasTrace(on.log, 'on (c-iii)');
  // The point of the case: one step really carried both sequences (the trace's seqs is the step's sequence count).
  const tl = traceLines(on.log);
  const maxSeqs = tl.length ? Math.max(...tl.map(t => t.seqs)) : 0;
  assert.ok(tl.some(t => t.seqs >= 2),
    `on (c-iii): no traced step carried 2 or more sequences (max seqs seen ${maxSeqs}; ` +
    `${tl.length} trace lines)`);
  assertNoTrace(off.log, 'off (c-iii)');
});

// (c-iii-2) one long prompt whose second prefill chunk (context ~980 -> bound 490) runs while three short requests
// are decoding (12 rows each, W2 = 12): the step's summed per-sequence bound 490 + 3*12 = 526 rounds up to 528,
// past the per-owner staging cap ceil(1024 / 2) + 8 = 520, so that step plans 2 pieces. on == off for all four
// requests; a trace line must gather pieces >= 2 (if the timing instead finishes the long prompt's chunks before
// the shorts are decoding, the assertion fails with the max pieces seen and the big-T trace lines).
test('(c-iii-2) TP2, three decoding shorts + one long prefill chunk (pieces >= 2): on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const S = [ck.rnd(1201, 120), ck.rnd(1202, 120), ck.rnd(1203, 120)];   // three short requests, NT 400 each (still decoding during the long prompt's chunks)
  const L = ck.rnd(1204, 980);                                        // the long prompt: a second prefill chunk
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 4, tokens: 512, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try {
      const shorts = S.map(p => ck.genFull(srv, p, 400));               // start first: they decode while L prefills
      await new Promise(r => setTimeout(r, 300));
      const res = await Promise.all([...shorts, ck.genFull(srv, L, 30)]);
      return {res, log: srv.log};
    } finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  for (let i = 0; i < 4; i++) sameTokens(off.res[i], on.res[i], `mixed request ${i}`);
  const tl = traceLines(on.log);
  const maxPieces = tl.length ? Math.max(...tl.map(t => t.pieces)) : 0;
  const bigT = tl.filter(t => t.T >= 256).map(t => `T=${t.T} seqs=${t.seqs} pieces=${t.pieces}`).join(', ');
  assert.ok(maxPieces >= 2, `on (c-iii-2): no trace line gathered pieces >= 2 (max pieces seen ${maxPieces}; T>=256: ${bigT || 'none'})`);
  assertNoTrace(off.log, 'off (c-iii-2)');
});

// (c-iv) the DSpark drafter on (spec 7): on equals off in tokens and top-3 logprobs, and the drafter really drafted.
test('(c-iv) TP2, spec 7 (DSpark drafter on): on == off in tokens and top-3 logprobs', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(505, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 7, env, {seqs: 1, tokens: 256, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'spec 7');
  assertHasTrace(on.log, 'on (c-iv)'); assertNoTrace(off.log, 'off (c-iv)');
  assert.ok(off.res.drafted > 0, 'spec 7 off drafted nothing');
  assert.ok(on.res.drafted > 0, 'spec 7 on drafted nothing');
});

// (c-v) score tiling on (ernie55_idx_tile=8 -> ernie_dsa_topk_tiled): on equals off.
test('(c-v) TP2, score tiling on (ernie55_idx_tile): on == off', {timeout: 2400000}, async () => {
  const rad = getTiledModel();
  const P = ck.rnd(606, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 256, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  sameTokens(off.res, on.res, 'tiled');
  assertHasTrace(on.log, 'on (c-v)'); assertNoTrace(off.log, 'off (c-v)');
});

// (c-vi) the prefix cache with checkpoints: the same long prompt is sent twice (sequentially); the second request
// hits the prefix cache in BOTH arms (attn_cached advances), and on equals off for both requests.
test('(c-vi) TP2, prefix cache with checkpoints: a repeated prompt hits in both arms, on == off', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(808, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 256, tp: 2, prefix: true, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try {
      const pc0 = await prefixCounters(srv);
      assert.ok(pc0.length > 0, 'the server publishes no prefix-cache counters');
      const m0 = await metric(srv, 'radiance:attn_cached_tokens_total');
      const r1 = await ck.genFull(srv, P, NT);                       // cold: fills the cache
      const m1 = await metric(srv, 'radiance:attn_cached_tokens_total');
      const r2 = await ck.genFull(srv, P, NT);                       // the repeat: a hit
      const m2 = await metric(srv, 'radiance:attn_cached_tokens_total');
      assert.ok(m2 - m1 > 0, `the repeated prompt did not hit the prefix cache (attn_cached ${m1} -> ${m2})`);
      return {res: [r1, r2], m: [m0, m1, m2], log: srv.log};
    } finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  for (let i = 0; i < 2; i++) sameTokens(off.res[i], on.res[i], `prefix request ${i + 1}`);
  assertHasTrace(on.log, 'on (c-vi)'); assertNoTrace(off.log, 'off (c-vi)');
  console.log(`(c-vi) attn_cached off ${off.m.join(' -> ')} on ${on.m.join(' -> ')}`);
});

// (c-vii) combined with the indexer row split (RADIANCE_ERNIE55_IDX_ROW_SPLIT=1) at TP 2, tokens 256, a ~700-token
// prompt: on equals off, and the ON log also reports the indexer row split on.
test('(c-vii) TP2, latent partition + indexer row split: on == off, indexer row split on', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(909, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 256, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const off = await run({...OFF, [IRS]: '1'}), on = await run({...ON, [IRS]: '1'});
  sameTokens(off.res, on.res, 'latent + row split');
  assert.match(on.log, /indexer row split on:/, 'the ON log does not report the indexer row split on: ' + on.log.slice(-2000));
  assertHasTrace(on.log, 'on (c-vii)'); assertNoTrace(off.log, 'off (c-vii)');
});

// (d) both the latent partition and the AR overlap at TP 2: the overlap is declined because the latent partition is
// on, and the output equals the plain (partition-on) run -- the declined overlap changes nothing.
test('(d) TP2, latent partition + AR overlap: overlap declined (reason names the latent partition), output == plain', {timeout: 2400000}, async () => {
  const rad = getModel();
  const P = ck.rnd(707, 700);
  const run = async env => {
    const srv = await ck.serveX(rad, 0, env, {seqs: 1, tokens: 256, tp: 2, extraYaml: [FP8]});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try { return {res: await ck.genFull(srv, P, NT), log: srv.log}; }
    finally { srv.stop(); }
  };
  const plain = await run(ON);                          // latent partition on, no overlap requested
  const both = await run({...ON, [AR]: '1'});           // latent partition on, overlap requested (and declined)
  sameTokens(plain.res, both.res, 'latent partition + overlap vs plain');
  assert.match(both.log, /collectives overlap requested but off: the latent partition is on/,
    'the overlap was not declined with the latent-partition reason: ' + both.log.slice(-2000));
  assert.doesNotMatch(plain.log, /collectives overlap requested but off/,
    'the plain run (no overlap requested) printed an overlap-declined line');
  // (d) has no OFF arm -- both runs have the switch on -- so both must carry the trace.
  assertHasTrace(plain.log, 'plain (d)'); assertHasTrace(both.log, 'both (d)');
});


