'use strict';
// The DSpark drafter's short block (RADIANCE_ERNIE55_DRAFT_SHORT; arch/ernie55/ernie55.cpp, rad_drafter_short_block),
// on the tiny synthetic ERNIE + DSpark checkpoint (support/dspark_ckpt.cjs) on the CPU reference kernels.
//
// The switch declares a second query pass at 4 rows a sequence (DFlash2's kShortBlock), so the core may stage the
// drafter's query pass there under --draft-short-from (docs/GUIDE.md §4.6). Only the selector is declared twice: every
// other query-pass op is ranged by rows, and steps / anchor_stride are the block's rows.
//
// Cases:
//   (a) declare with the switch unset and '0': the declared graph is the switch-unset one, one dflash_select, no note.
//   (b) declare with the switch on: a second dflash_select, steps=4 and anchor_stride=4, the note, and the startup
//       line naming the short block; with draft-short-from: 0 the engine says the drafter keeps its own block.
//   (c) the switch off with draft-short-from: 2: the core warns that the drafter declares no shorter block.
//   (d) serve at spec 7, two sequences, draft-short-from: 2, switch on vs off: the short block runs (the startup
//       line), the steps complete (no "a query pass staged at a block this drafter has no ops for"), the tokens are
//       the full block's -- verification is lossless, so a different draft may not change the output. The
//       drafted/accepted counters are reported per arm, not asserted (they are wall-clock dependent).
//
// The short block is NOT the full block's prefix: the block's rows attend to each other (ernie_hca_dspark_attn is
// non-causal over the block: every row reads [anchor - window + 1, total_kv), total_kv the committed end plus the
// whole block), so a 4-row block's rows are not the 7-row block's first 4 rows and the proposals differ. This test
// asserts the verified output, which is the invariant; the proposals are not observable through the server.
//
// Needs node, a host build of the repo (RAD_BUILD_DIR, default <repo>/build-ernie55) and the sysfs mask:
//   nosys node --test tests/ernie55/draft_short.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ck = require('./support/dspark_ckpt.cjs');
const {h} = ck;

const SW = 'RADIANCE_ERNIE55_DRAFT_SHORT';
const ROWS = 4;                       // the default short block (switch value 1)
const SPEC = 7;                       // the drafter's own block
const NT = Number(process.env.DS_NT || 40);
// The switch is set explicitly in both arms, never inherited from the ambient environment.
const OFF = {[SW]: '0'};
const ON = {[SW]: '1'};
const graphText = ck.graphText;

let model;
function getModel() {
  if (!model) {
    const c = ck.buildCheckpoint('draft-short');
    const conv = ck.convertDspark(c.dir, SPEC, 'draftshort');
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    model = conv.out;
  }
  return model;
}

// `radiance --config` with debug-graph: rank 0's declared program, printed instead of served (host kernels, no card).
// `env` is merged into the spawn environment and the switch is removed when the caller does not pass it, so "unset"
// is really unset. Memoised per (yaml, env).
const _dg = new Map();
let _dgSeq = 0;
function debugGraph(env = {}, {spec = SPEC, shortFrom = null} = {}) {
  const key = `${spec}|${shortFrom}|${JSON.stringify(env)}`;
  if (_dg.has(key)) return _dg.get(key);
  const b = h.ensureBuilt();
  const y = path.join(h.tmpRoot, `dsdg${_dgSeq++}.yaml`);
  fs.writeFileSync(y, ['server:', '  host: 127.0.0.1', '  port: 0', '  log: info', `  radiance-home: ${b.home}`, '  kernels: libref',
    '  debug-accept-reference-kernels: true', 'cards: all', 'models:', '  ern:', `    model: ${getModel()}`, '    tp: 1',
    '    debug-graph: true', '    max-num-seqs: 2', '    max-num-batched-tokens: 64', '    max-model-len: 256',
    `    num-speculative-tokens: ${spec}`,
    ...(shortFrom === null ? [] : [`    draft-short-from: ${shortFrom}`]), ''].join('\n'));
  const spawnEnv = {...process.env, ROCR_VISIBLE_DEVICES: '99', RADIANCE_HOST_DEVICES: '1', RADIANCE_HOST_VRAM_MIB: '512', ...env};
  if (!(SW in env)) delete spawnEnv[SW];
  const r = h.sh(b.radiance, ['--config', y], {env: spawnEnv});
  const out = {status: r.status, text: r.stdout + r.stderr};
  _dg.set(key, out);
  return out;
}

// The declared dflash_select headers: `dflash_select M=.. steps=.. top_k=.. rank=.. n_vocab=.. anchor_stride=.. dtype=..`.
const selects = text => (text.match(/^dflash_select\b[^\n]*/gm) || [])
  .map(l => Object.fromEntries(l.split(/\s+/).slice(1).map(kv => kv.split('='))));
const shortBlockLine = text => /speculation: from (\d+) decoding sequences on, 'dspark' runs its short block of (\d+) row\(s\), (\d+) token\(s\)/.exec(text);
const noShortBlockWarn = text => /--draft-short-from \d+: 'dspark' declares no shorter block/.test(text);

test('(a) declare, switch unset and 0: the graph is the switch-unset one, one dflash_select, no note', () => {
  const unset = debugGraph({});
  const zero = debugGraph(OFF);
  assert.equal(unset.status, 0, unset.text.slice(-800));
  assert.equal(zero.status, 0, zero.text.slice(-800));
  assert.equal(graphText(zero.text), graphText(unset.text), 'the declared program changed with the switch set to 0');
  assert.equal(selects(unset.text).length, 1, `the switch-off program declares ${selects(unset.text).length} dflash_select ops`);
  assert.ok(!/a short block of/.test(unset.text), 'the switch-off declare printed a short-block note');
  assert.ok(!shortBlockLine(unset.text), 'the switch-off startup named a short block');
});

test('(b) declare, switch on: a second dflash_select at 4 rows, steps=4 and anchor_stride=4, and the note', () => {
  const off = debugGraph({});
  const on = debugGraph(ON);
  assert.equal(on.status, 0, on.text.slice(-800));
  const sel = selects(on.text);
  assert.equal(sel.length, 2, `the switch-on program declares ${sel.length} dflash_select ops, want 2`);
  const full = sel.find(s => s.steps === String(SPEC));
  const lo = sel.find(s => s.steps === String(ROWS));
  assert.ok(full, `no dflash_select at the drafter's own ${SPEC} steps: ${JSON.stringify(sel)}`);
  assert.ok(lo, `no dflash_select at the short block's ${ROWS} steps: ${JSON.stringify(sel)}`);
  assert.equal(lo.anchor_stride, String(ROWS), `the short block's anchor_stride is ${lo.anchor_stride}, want ${ROWS}`);
  assert.equal(full.anchor_stride, String(SPEC), `the full block's anchor_stride is ${full.anchor_stride}, want ${SPEC}`);
  for (const k of ['top_k', 'rank', 'n_vocab', 'dtype']) assert.equal(lo[k], full[k], `the short block's ${k} differs from the full block's`);
  assert.match(on.text, /DSpark drafter: a short block of 4 rows, 4 token\(s\)/);
  assert.notEqual(graphText(on.text), graphText(off.text), 'the switch-on program is the switch-off one');
});

test('(b2) the short block runs only under --draft-short-from: named at 2, refused at 0', () => {
  const on = debugGraph(ON, {shortFrom: 2});
  assert.equal(on.status, 0, on.text.slice(-800));
  const m = shortBlockLine(on.text);
  assert.ok(m, 'the startup did not name the short block under draft-short-from: 2');
  assert.equal(m[2], String(ROWS), `the startup named ${m[2]} rows, want ${ROWS}`);
  assert.equal(m[3], String(ROWS), `the startup named ${m[3]} tokens, want ${ROWS}`);
  const never = debugGraph(ON, {shortFrom: 0});
  assert.equal(never.status, 0, never.text.slice(-800));
  assert.ok(!shortBlockLine(never.text), 'draft-short-from: 0 still ran the short block');
  // The switch is declared but the drafter keeps its own block, and the core says so only for a positive threshold.
  assert.ok(!noShortBlockWarn(never.text), 'draft-short-from: 0 warned about a missing short block');
});

test('(c) the switch off with draft-short-from: 2: the core warns that the drafter declares no shorter block', () => {
  const off = debugGraph(OFF, {shortFrom: 2});
  assert.equal(off.status, 0, off.text.slice(-800));
  assert.ok(noShortBlockWarn(off.text), 'no "declares no shorter block" warning with the switch off');
  assert.ok(!shortBlockLine(off.text), 'the switch-off startup named a short block');
});

test('(d) spec 7, two sequences, draft-short-from: 2: the short block runs and the output is the full block\'s', {timeout: 1800000}, async () => {
  const rad = getModel();
  const P = [ck.rnd(303, 120), ck.rnd(404, 200)];      // two concurrent requests, so two sequences decode
  const run = async env => {
    const srv = await ck.serveX(rad, SPEC, {...env, RADIANCE_LOG_STEPS: '1'}, {seqs: 2, tokens: 512, extraYaml: ['    draft-short-from: 2']});
    assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
    try {
      const res = await Promise.all(P.map(p => ck.genFull(srv, p, NT)));
      return {res, log: srv.log};
    } finally { srv.stop(); }
  };
  const off = await run(OFF), on = await run(ON);
  for (const [tag, r] of [['off', off], ['on', on]]) {
    assert.ok(!/a query pass staged at a block this drafter has no ops for/.test(r.log), `${tag}: the query pass was staged at a block with no ops`);
  }
  assert.ok(shortBlockLine(on.log), 'the ON arm did not run the short block (draft-short-from: 2, two sequences)');
  assert.ok(!shortBlockLine(off.log), 'the OFF arm ran a short block');
  for (let i = 0; i < P.length; i++) {
    assert.ok(off.res[i].ids.length === NT && on.res[i].ids.length === NT, `request ${i}: short output`);
    assert.deepEqual(on.res[i].ids, off.res[i].ids,
      `request ${i}: the short block changed the verified tokens\n  off ${off.res[i].ids.join(',')}\n  on  ${on.res[i].ids.join(',')}`);
  }
  // Reported, not asserted: the short block's proposals are not the full block's first 4 (the block attends across
  // itself), so the counters move; only the verified output is fixed.
  for (const [tag, r] of [['full block', off], ['short block', on]]) {
    const drafted = r.res.reduce((a, g) => a + g.drafted, 0), accepted = r.res.reduce((a, g) => a + g.accepted, 0);
    console.log(`draft-short: ${tag}: drafted ${drafted}, accepted ${accepted}`);
  }
});
