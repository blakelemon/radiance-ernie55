'use strict';
// The all-reduce wire switch (RADIANCE_ERNIE55_AR_WIRE / RADIANCE_ERNIE55_AR_WIRE_MIN;
// arch/ernie55/ernie55.cpp, make_ar + ar_wire_* helpers + ar_pick). With the switch unset or "exact" the
// declared graph is byte-identical to before the switch existed (every all_reduce declares exact=1, no
// min_bytes, one op a site). With RADIANCE_ERNIE55_AR_WIRE=ti8 at world 8 every all_reduce SITE declares TWO
// ops (packet TI8-TWOOP): the unchanged exact op, and a second op for the lossy tiered-int8 two-shot
// (exact=0 with a min_bytes floor, the attributes rad::arch::decl_all_reduce's lossy form uses) over the
// message sizes that row encodes -- so each op resolves to one kernel family and no instance carries a
// run-time size dispatch. A step issues the ti8 op for a message at or above the floor and the exact op for
// everything else (ar_pick, a pure function of the step's message size). At any other world ti8 is inert and
// the graph is the exact one (a "world 8 only" note is printed). A bad RADIANCE_ERNIE55_AR_WIRE value warns
// once and stays exact; a bad RADIANCE_ERNIE55_AR_WIRE_MIN warns once and keeps the default floor.
//
// The fixture (support/dspark_ckpt.cjs) is the tiny synthetic ERNIE + DSpark checkpoint. This test
// builds it with 8 attention heads and 8 HCA groups, so the same checkpoint declares at TP 2/4/8 and
// the TP-8 arm runs by default. AR_WIRE_TP8_MODEL can still name an external converted model.
//
// Needs node, a host build of the repo (RAD_BUILD_DIR, default <repo>/build-ernie55) and the sysfs mask:
//   nosys node --test tests/ernie55/ar_wire.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ck = require('./support/dspark_ckpt.cjs');
const {h} = ck;

const WIRE = 'RADIANCE_ERNIE55_AR_WIRE';
const WMIN = 'RADIANCE_ERNIE55_AR_WIRE_MIN';
const graphText = ck.graphText;

let _model;
function getModel() {
  if (!_model) {
    const c = ck.buildCheckpoint('ar-wire', {heads: 8}, {heads: 8, groups: 8});
    const conv = ck.convertDspark(c.dir, 7, 'arwire');
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    _model = conv.out;
  }
  return _model;
}

// `radiance --config` with debug-graph at the given tp: rank 0's declared program, printed instead of served
// (the host backend needs no card). The switch envs are removed when the caller does not pass them, so "unset"
// is really unset. Memoised per (tp, env).
const _dg = new Map();
let _dgSeq = 0;
function debugGraph(tp, env = {}, model, maxTok = 256) {
  const key = `${tp}|${JSON.stringify(env)}|${model || ''}|${maxTok}`;
  if (_dg.has(key)) return _dg.get(key);
  const b = h.ensureBuilt();
  const y = path.join(h.tmpRoot, `arwdg${tp}-${_dgSeq++}.yaml`);
  fs.writeFileSync(y, ['server:', '  host: 127.0.0.1', '  port: 0', '  log: info', `  radiance-home: ${b.home}`,
    '  kernels: libref', '  debug-accept-reference-kernels: true', 'cards: all', 'models:', '  ern:',
    `    model: ${model || getModel()}`, `    tp: ${tp}`, '    debug-graph: true', '    max-num-seqs: 2',
    `    max-num-batched-tokens: ${maxTok}`, `    max-model-len: ${maxTok > 1000000 ? 256 : maxTok > 256 ? 512 : 1024}`,
    '    num-speculative-tokens: 0', ''].join('\n'));
  const spawnEnv = {...process.env, ROCR_VISIBLE_DEVICES: '99', RADIANCE_HOST_DEVICES: String(tp),
    RADIANCE_HOST_VRAM_MIB: '512', ...env};
  if (!(WIRE in env)) delete spawnEnv[WIRE];
  if (!(WMIN in env)) delete spawnEnv[WMIN];
  const r = h.sh(b.radiance, ['--config', y], {env: spawnEnv});
  const out = {status: r.status, text: r.stdout + r.stderr};
  _dg.set(key, out);
  return out;
}

// all_reduce op headers in the declared graph, and whether each carries exact=0 / a min_bytes floor.
const arLines = g => (g.match(/^all_reduce\b[^\n]*/gm) || []);
const nLossy = g => arLines(g).filter(l => /\bexact=0\b/.test(l)).length;
const nFloor = g => arLines(g).filter(l => /\bmin_bytes=\d+/.test(l)).length;
const nExact = g => arLines(g).filter(l => /\bexact=1\b/.test(l)).length;
// The band lines under each all_reduce header: the kernels the op resolves to, one per band. The declared
// graph prints a ranged op's bands as "    numel <= <hi>  ->  <kernel> (...)" and nothing else, so this is
// the op's kernel family (one line for a single-band op, several for the exact op at world 8).
const arBands = g => {
  const out = [];
  let cur = null;
  for (const l of g.split('\n')) {
    if (/^all_reduce\b/.test(l)) { cur = {header: l, bands: []}; out.push(cur); continue; }
    if (cur === null) continue;
    if (/^\S/.test(l)) { cur = null; continue; }   // the next op's header ends this block
    const m = l.match(/^\s+numel <= \s*(\d+)\s+->\s+(\S+)/);
    if (m) cur.bands.push({hi: Number(m[1]), kernel: m[2]});
  }
  return out;
};

// (a) unset, exact and ti8 all give the byte-identical exact graph at a world below 8 (the switch is inert there):
// the all_reduce lines all declare exact=1 and none carries min_bytes, and the whole declared program is unchanged.
test('(a) TP2/TP4: unset == exact == ti8 (ti8 inert below world 8), graph byte-identical', () => {
  for (const tp of [2, 4]) {
    const unset = debugGraph(tp, {});
    const exact = debugGraph(tp, {[WIRE]: 'exact'});
    const ti8 = debugGraph(tp, {[WIRE]: 'ti8'});
    for (const r of [unset, exact, ti8]) assert.equal(r.status, 0, `tp ${tp}: ${r.text.slice(-800)}`);
    const g = graphText(unset.text);
    assert.equal(graphText(exact.text), g, `tp ${tp}: exact changed the declared program`);
    assert.equal(graphText(ti8.text), g, `tp ${tp}: ti8 changed the declared program below world 8`);
    assert.ok(arLines(g).length > 0, `tp ${tp}: no all_reduce in the declared graph`);
    assert.equal(nLossy(g), 0, `tp ${tp}: an all_reduce declared exact=0 with the switch unset`);
    assert.equal(nFloor(g), 0, `tp ${tp}: an all_reduce declared min_bytes with the switch unset`);
    // ti8 below world 8 prints the "world 8 only" note (a radiance: line, dropped from graphText).
    assert.match(ti8.text, /RADIANCE_ERNIE55_AR_WIRE=ti8 applies at world 8 only/,
      `tp ${tp}: no "world 8 only" note for ti8 below world 8: ` + ti8.text.slice(-800));
    assert.doesNotMatch(unset.text, /all-reduce wire: tiered-int8/,
      `tp ${tp}: the unset run printed the ti8 wire-in-use line`);
    assert.match(r.text, new RegExp(`all-reduce wire settings: slot=0 rank=0/${tp} `
      + 'RADIANCE_ERNIE55_AR_WIRE=exact effective=exact RADIANCE_ERNIE55_AR_WIRE_MIN=16384\\b'),
      `tp ${tp}: missing per-rank resolved wire settings: ` + r.text.slice(-800));
  }
});

// (b) a bad wire value warns once and stays exact (byte-identical at TP 2); a bad min warns once and keeps
// the default floor (at TP 2 ti8 is inert, so the graph is the exact one either way).
test('(b) bad RADIANCE_ERNIE55_AR_WIRE / _MIN warn and stay exact', () => {
  const unset = debugGraph(2, {});
  const g = graphText(unset.text);
  const badWire = debugGraph(2, {[WIRE]: 'lossy'});
  assert.equal(badWire.status, 0, badWire.text.slice(-800));
  assert.equal(graphText(badWire.text), g, 'a bad RADIANCE_ERNIE55_AR_WIRE changed the graph');
  assert.match(badWire.text, /RADIANCE_ERNIE55_AR_WIRE="lossy" not recognized/,
    'no warning for a bad RADIANCE_ERNIE55_AR_WIRE: ' + badWire.text.slice(-800));
  const badMin = debugGraph(2, {[WIRE]: 'ti8', [WMIN]: 'notanint'});
  assert.equal(badMin.status, 0, badMin.text.slice(-800));
  assert.equal(graphText(badMin.text), g, 'a bad RADIANCE_ERNIE55_AR_WIRE_MIN changed the graph (ti8 inert at TP2)');
});

// (c) TP 8 + ti8: every all_reduce SITE declares two ops -- the exact op (exact=1, no floor, the same three
// bands as unset) and the lossy one (exact=0 with a min_bytes floor, every band the ti8 kernel); unset TP 8
// declares exact=1 alone; RADIANCE_ERNIE55_AR_WIRE_MIN sets the floor (elements -> bytes, bf16 esize 2) and
// the wire-in-use line reports it. The synthetic fixture has eight heads, so this runs by default.
// The lossy op's range is cut at 524288 by the exact two-shot rows' C_GE(numel, 524289) (build_bands
// takes an edge from every candidate row of the op), so it can have more than one band; what matters is
// that every band is the ti8 kernel and the band upper bounds are a subset of the exact op's, so the
// per-band init() reuses the exact op's all-reduce instances (r4d_ar_entry.hip's CacheKey).
test('(c) TP8 + ti8: every all_reduce declares an exact op and a lossy op; unset declares exact only', () => {
  const model = process.env.AR_WIRE_TP8_MODEL || getModel();
  const unset = debugGraph(8, {}, model);
  assert.equal(unset.status, 0, 'TP8 unset declare failed: ' + unset.text.slice(-800));
  const gu = graphText(unset.text);
  assert.ok(arLines(gu).length > 0, 'TP8 unset: no all_reduce in the declared graph');
  assert.equal(nLossy(gu), 0, 'TP8 unset: an all_reduce declared exact=0');
  assert.equal(nFloor(gu), 0, 'TP8 unset: an all_reduce declared min_bytes');
  const ub = arBands(gu);
  assert.ok(ub.every(b => b.bands.length >= 2), 'TP8 unset: an all_reduce has a single band: '
    + JSON.stringify(ub));

  const MIN_ELEMS = 16384;   // the default; the floor in bytes is MIN_ELEMS * 2 (bf16)
  const ti8 = debugGraph(8, {[WIRE]: 'ti8'}, model);
  assert.equal(ti8.status, 0, 'TP8 ti8 declare failed: ' + ti8.text.slice(-800));
  const gt = graphText(ti8.text);
  const ar = arLines(gt);
  assert.ok(ar.length > 0, 'TP8 ti8: no all_reduce in the declared graph');
  // Two ops a site: as many exact ops as unset declared, and one lossy op beside each.
  assert.equal(nExact(gt), arLines(gu).length,
    `TP8 ti8: ${nExact(gt)} exact ops against ${arLines(gu).length} all_reduce sites: ` + ar.join('\n'));
  assert.equal(nLossy(gt), nExact(gt), `TP8 ti8: not one lossy op per site (${nLossy(gt)}/${nExact(gt)})`);
  assert.equal(nFloor(gt), nLossy(gt), `TP8 ti8: not every lossy op carries min_bytes (${nFloor(gt)}/${nLossy(gt)})`);
  assert.ok(ar.filter(l => /\bexact=0\b/.test(l)).every(l => new RegExp(`\\bmin_bytes=${MIN_ELEMS * 2}\\b`).test(l)),
    'TP8 ti8: a lossy op\'s floor is not the default 16384 elements (32768 bytes): ' + ar.join('\n'));
  // The exact ops are the unset ones, unchanged: same header, same bands, same kernels.
  assert.deepEqual(ar.filter(l => /\bexact=1\b/.test(l)), arLines(gu),
    'TP8 ti8: an exact op changed against the unset declaration');
  const tb = arBands(gt);
  const lossy = tb.filter(b => /\bexact=0\b/.test(b.header));
  assert.equal(lossy.length, nLossy(gt), 'TP8 ti8: a lossy op is missing from the band table');
  assert.ok(lossy.every(b => b.bands.length >= 1
    && b.bands.every(x => x.kernel === 'ar_twoshot_8rank_ti8')),
    'TP8 ti8: a lossy op does not resolve to ar_twoshot_8rank_ti8 in every band: ' + JSON.stringify(lossy));
  assert.deepEqual(tb.filter(b => /\bexact=1\b/.test(b.header)).map(b => b.bands), ub.map(b => b.bands),
    'TP8 ti8: an exact op\'s bands changed against unset');
  assert.match(ti8.text, /all-reduce wire: tiered-int8 \(lossy\) at world 8, min_elems=16384 \(32768 bytes\)/,
    'no wire-in-use line at TP8 ti8: ' + ti8.text.slice(-800));
  // The declared program differs from unset only by the added lossy ops, never in shape.
  assert.notEqual(gt, gu, 'TP8 ti8 graph equals the exact graph (the lossy wire was not declared)');

  // A custom floor is reflected in the declared min_bytes (elements -> bytes).
  const ti8min = debugGraph(8, {[WIRE]: 'ti8', [WMIN]: '4096'}, model);
  assert.equal(ti8min.status, 0, ti8min.text.slice(-800));
  assert.ok(arLines(graphText(ti8min.text)).filter(l => /\bexact=0\b/.test(l)).every(l => /\bmin_bytes=8192\b/.test(l)),
    'TP8 ti8: RADIANCE_ERNIE55_AR_WIRE_MIN=4096 did not set min_bytes=8192: ' + ti8min.text.slice(-800));
  assert.match(ti8min.text, /min_elems=4096 \(8192 bytes\)/,
    'no wire-in-use line for the custom floor: ' + ti8min.text.slice(-800));

  // MIN=0 is valid input, but declaration must clamp the first band to the site width rather than
  // declaring numel >= 0. A successful TP8 declare with lossy ops and min_bytes=0 covers the old
  // declaration failure; the resolved startup line also gives a log-scan comparison point.
  const ti8zero = debugGraph(8, {[WIRE]: 'ti8', [WMIN]: '0'}, model);
  assert.equal(ti8zero.status, 0, 'TP8 ti8 MIN=0 declare failed: ' + ti8zero.text.slice(-800));
  const gz = graphText(ti8zero.text);
  assert.ok(arLines(gz).some(l => /\bexact=0\b/.test(l)), 'MIN=0 declared no lossy op');
  assert.ok(arLines(gz).filter(l => /\bexact=0\b/.test(l)).every(l => /\bmin_bytes=0\b/.test(l)),
    'MIN=0 did not reach the lossy declarations as min_bytes=0: ' + arLines(gz).join('\n'));
  assert.match(ti8zero.text, /all-reduce wire settings: slot=0 rank=0\/8 .*RADIANCE_ERNIE55_AR_WIRE_MIN=0\b/,
    'no resolved MIN=0 startup line: ' + ti8zero.text.slice(-800));

  // The cap boundary, and the instance the lossy op shares with the exact one. A lossy op declares
  // the SAME upper bound as the exact op declared just before it (make_ar's T*width), and every
  // lossy band's upper bound is one of the exact op's band bounds: init() runs per band with that
  // band's frozen geometry and the all-reduce cache keys on it (r4d_ar_entry.hip, CacheKey), so
  // equal bounds are one instance and no extra scratch, while a bound capped at the two-shot's 2^28
  // would split the key and size a second, message-sized instance beside the exact one. At
  // maxTok = cap/w the w-wide site's largest message is exactly the cap (the lossy wire at the cap);
  // one token above it that message is over the cap, the site declares no lossy op, and the exact op
  // beside it serves it -- the selection the issue path makes (ar_pick), decided here by the
  // declaration.
  const CAP = 268435456;
  const lossyOf = g => arBands(g).filter(b => /\bexact=0\b/.test(b.header));
  const checkShared = (g, what) => {
    const t = arBands(g);
    for (let i = 1; i < t.length; i++) {
      if (!/\bexact=0\b/.test(t[i].header)) continue;
      const ex = t[i - 1];
      assert.ok(/\bexact=1\b/.test(ex.header),
        `${what}: a lossy op is not preceded by its exact op: ` + t[i].header);
      assert.ok(t[i].bands.length >= 1,
        `${what}: a lossy op has no bands: ` + JSON.stringify(t[i]));
      assert.ok(t[i].bands.every(b => b.kernel === 'ar_twoshot_8rank_ti8'),
        `${what}: a lossy band is not the ti8 kernel: ` + JSON.stringify(t[i]));
      const exHi = Math.max(...ex.bands.map(b => b.hi));
      const lossyHi = Math.max(...t[i].bands.map(b => b.hi));
      assert.equal(lossyHi, exHi,
        `${what}: the lossy bound ${lossyHi} != the exact op's ${exHi}: the instance key splits`);
      // Every lossy band's upper bound is one the exact op already has, so the per-band init()
      // reuses that instance instead of sizing a second one (r4d_ar_entry.hip's CacheKey).
      const exHis = new Set(ex.bands.map(b => b.hi));
      assert.ok(t[i].bands.every(b => exHis.has(b.hi)),
        `${what}: a lossy band bound is not one of the exact op's: ` + JSON.stringify(t[i]));
      assert.ok(lossyHi <= CAP,
        `${what}: a lossy bound is over the two-shot cap: ` + JSON.stringify(t[i]));
    }
  };
  if (!process.env.AR_WIRE_TP8_MODEL) {
    // The site widths, read off an uncapped declare (there every lossy band's upper bound is T*width).
    const small = lossyOf(graphText(debugGraph(8, {[WIRE]: 'ti8'}, model, 256).text));
    assert.ok(small.length > 0, 'no lossy op at maxTok=256');
    const widths = [...new Set(small.map(b => Math.max(...b.bands.map(x => x.hi)) / 256))]
      .filter(w => w >= 256 && CAP % w === 0).sort((a, b) => a - b);
    assert.ok(widths.length > 0,
      'no all_reduce width tiles the two-shot cap exactly: ' + JSON.stringify(small));
    const w = widths[0], capTok = CAP / w;
    const atCap = debugGraph(8, {[WIRE]: 'ti8'}, model, capTok);
    assert.equal(atCap.status, 0, `TP8 ti8 cap declare failed at maxTok=${capTok}: ` + atCap.text.slice(-800));
    const atCapG = graphText(atCap.text), atCapLossy = lossyOf(atCapG);
    assert.ok(atCapLossy.some(b => Math.max(...b.bands.map(x => x.hi)) === CAP),
      `no lossy op at the cap (maxTok=${capTok}, width ${w}): ` + JSON.stringify(atCapLossy));
    checkShared(atCapG, `maxTok=${capTok}`);
    const above = debugGraph(8, {[WIRE]: 'ti8'}, model, capTok + 1);
    assert.equal(above.status, 0,
      `TP8 ti8 declare failed above the cap at maxTok=${capTok + 1}: ` + above.text.slice(-800));
    const aboveG = graphText(above.text), aboveLossy = lossyOf(aboveG);
    assert.ok(aboveLossy.length < atCapLossy.length,
      `the ${w}-wide site still declares a lossy op above the cap (maxTok=${capTok + 1}): `
      + JSON.stringify(aboveLossy));
    checkShared(aboveG, `maxTok=${capTok + 1}`);
  }

  // A malformed floor at TP 8 (where the parser actually runs) warns and keeps the default 16384.
  const badMin8 = debugGraph(8, {[WIRE]: 'ti8', [WMIN]: 'notanint'}, model);
  assert.equal(badMin8.status, 0, badMin8.text.slice(-800));
  assert.match(badMin8.text, /RADIANCE_ERNIE55_AR_WIRE_MIN="notanint" must be a non-negative integer/,
    'no warning for a bad floor at TP8: ' + badMin8.text.slice(-800));
  assert.ok(arLines(graphText(badMin8.text)).filter(l => /\bexact=0\b/.test(l))
    .every(l => new RegExp(`\\bmin_bytes=${MIN_ELEMS * 2}\\b`).test(l)),
    'a bad floor did not fall back to the default 32768 bytes: ' + badMin8.text.slice(-800));
  // A negative floor is refused the same way (it would otherwise put decode on the lossy wire).
  const negMin8 = debugGraph(8, {[WIRE]: 'ti8', [WMIN]: '-1'}, model);
  assert.equal(negMin8.status, 0, negMin8.text.slice(-800));
  assert.match(negMin8.text, /RADIANCE_ERNIE55_AR_WIRE_MIN="-1" must be a non-negative integer/,
    'no warning for a negative floor: ' + negMin8.text.slice(-800));
});
