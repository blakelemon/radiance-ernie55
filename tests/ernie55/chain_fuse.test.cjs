'use strict';
// The launch-latency switches of the ernie55 plugin (arch/ernie55/ernie55.cpp), on the tiny synthetic ERNIE +
// DSpark checkpoint (support/dspark_ckpt.cjs) on the CPU reference kernels:
//   RADIANCE_ERNIE55_CHAIN=1     the probe answers RAD_CHAIN_ALWAYS (the engine's "chained launches" decision)
//   RADIANCE_ERNIE55_FUSE_NORMQ=1 `rmsnorm` + `quant_act_fp8` on one value, with no other reader of the bf16 norm
//                                output and no consumer that can read it on the a16 path, declared as the one fused
//                                `rmsnorm_quant_fp8`
//   RADIANCE_ERNIE55_FUSE_GATEQ=1 the HCA/MLA gate's `act_mul` (sigmoid) + `quant_act_fp8` on the same product,
//                                declared as the one fused `gate_quant_fp8` (mode 1). The bf16 product is bit-identical
//                                to act_mul's, so it is written (out_bf16) and the a16 path may read it; the op chains.
// All are off by default, and with them unset the declared graph and the probe's answer must be what they are
// today; (a) checks that, and (b)..(l) check what each switch changes.
//
// ERNIE_A16_MAX is the plugin's row-band pin (arch/ernie55/ernie55_pins.h): the largest step that may read a bf16
// activation on the fp8a16f32 path. It defaults to 8 without a drafter and to 0 with one, and a fused norm+quantiser
// is declared only where no consumer can take that path (decl_normq's a16_reader), so the FUSE_NORMQ cases pin it to 0
// and case (g) is the pin's own on/off comparison.
//
// Cases:
//   (a) declare at TP 2 with the switches unset and with each set to '0': the declared graph is byte-identical.
//   (b) FUSE_NORMQ=1 at ERNIE_A16_MAX=0: the graph gains `rmsnorm_quant_fp8` ops and loses exactly that many
//       `quant_act_fp8` ones; every fused op carries group=128, dtype=bf16 and an n that is a multiple of 4 (the
//       fused kernel's shape rule).
//   (c) the drafter's two quantise ops keep the declared M range they had before the fused form existed -- the norm's
//       qrows, the quantiser's T: with every switch unset no `quant_act_fp8` is declared at the drafter's row count.
//   (d) CHAIN=1: the startup report's "chained launches" line changes from "no drafter ..." to "the device backend
//       does not chain" -- on the host (libref) backend the engine cannot chain, so this is the probe's answer, not a
//       device effect.
//   (e) a short decode at TP 2 with FUSE_NORMQ on and off: tokens and top-3 logprobs bit-identical (libref serves
//       rmsnorm_quant_fp8, and its codes are the bf16-rounded norm output's, as the pair's are).
//   (f) the review's (i): a TP 2 run with T > 1 rows through the routed FFN -- a prefill chunk and a two-sequence
//       decode -- with FUSE_NORMQ on against off, bit for bit.
//   (g) the review's (ii): ERNIE_A16_MAX above 0 (the a16 path is live) with FUSE_NORMQ on against off, bit for bit.
//   (h) the review's (iii): the drafter on (spec 7), FUSE_NORMQ on against off, bit for bit.
//
// Needs node, a host build of the repo (RAD_BUILD_DIR, default <repo>/build-ernie55) and the sysfs mask:
//   nosys node --test tests/ernie55/chain_fuse.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ck = require('./support/dspark_ckpt.cjs');
const {h} = ck;

const CHAIN = 'RADIANCE_ERNIE55_CHAIN';
const NQ = 'RADIANCE_ERNIE55_FUSE_NORMQ';
const GQ = 'RADIANCE_ERNIE55_FUSE_GATEQ';
const A16 = 'ERNIE_A16_MAX';
const SW = [CHAIN, NQ, GQ];
const NT = Number(process.env.CF_NT || 24);          // decode rows a request
const TP = 2;                                        // every case here is a TP 2 program

let _model, _dmodel;
// The plain target program (no drafter: max-spec 0) and the same checkpoint with the drafter (max-spec 7).
function getModel() {
  if (!_model) {
    const c = ck.buildCheckpoint('chain-fuse');
    const conv = ck.convertDspark(c.dir, 0, 'cf');   // no drafter: the plain target program
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    _model = conv.out;
  }
  return _model;
}
function getDraftModel() {
  if (!_dmodel) {
    const c = ck.buildCheckpoint('chain-fuse-d');
    const conv = ck.convertDspark(c.dir, 7, 'cfd');  // max-spec 7: the drafter is in the program
    assert.equal(conv.status, 0, 'convert must work: ' + (conv.stderr || '').slice(-600));
    _dmodel = conv.out;
  }
  return _dmodel;
}

// `radiance --config` with debug-graph at the given tp: rank 0's declared program, printed instead of served. The
// switches are removed from the spawn environment when the caller does not pass them, so "unset" is really unset,
// and so is ERNIE_A16_MAX (an ambient pin must not leak into an arm that does not name it).
const _dg = new Map();
let _dgSeq = 0;
function debugGraph(tp, env = {}, {spec = 0, tokens = 256, seqs = 2, draft = false} = {}) {
  const key = `${tp}|${spec}|${tokens}|${seqs}|${draft ? 'd' : 't'}|${JSON.stringify(env)}`;
  if (_dg.has(key)) return _dg.get(key);
  const b = h.ensureBuilt();
  const y = path.join(h.tmpRoot, `cfd${tp}-${_dgSeq++}.yaml`);
  fs.writeFileSync(y, ['server:', '  host: 127.0.0.1', '  port: 0', '  log: info', `  radiance-home: ${b.home}`, '  kernels: libref',
    '  debug-accept-reference-kernels: true', 'cards: all', 'models:', '  ern:', `    model: ${draft ? getDraftModel() : getModel()}`,
    `    tp: ${tp}`, '    debug-graph: true', `    max-num-seqs: ${seqs}`, `    max-num-batched-tokens: ${tokens}`,
    '    max-model-len: 1024', `    num-speculative-tokens: ${spec}`, ''].join('\n'));
  const spawnEnv = {...process.env, ROCR_VISIBLE_DEVICES: '99', RADIANCE_HOST_DEVICES: String(tp), RADIANCE_HOST_VRAM_MIB: '512', ...env};
  for (const s of SW) if (!(s in env)) delete spawnEnv[s];
  if (!(A16 in env)) delete spawnEnv[A16];
  const r = h.sh(b.radiance, ['--config', y], {env: spawnEnv});
  const out = {status: r.status, text: r.stdout + r.stderr};
  _dg.set(key, out);
  return out;
}

// The declared graph only (ck.graphText): the `==== declared graph:` section with engine log lines and plugin notes
// dropped and the run-dependent `---- unresolved:` table sorted.
const graphText = ck.graphText;
// The program's op blocks: a header line (`op k=v ...`) followed by indented lines, blocks separated by blank lines.
const blocks = text => text.split(/\n\s*\n/).map(b => b.split("\n")).filter(b => /^[a-z_0-9]+  /.test(b[0]));
const params = header => Object.fromEntries(header.split(/\s+/).slice(1).filter(x => x.includes("=")).map(kv => { const i = kv.indexOf("="); return [kv.slice(0, i), kv.slice(i + 1)]; }));
const ops = (g, name) => blocks(g).filter(b => b[0].split(/\s+/)[0] === name);
// The declared row band of an op block (`    M <=  256  ->  kernel`), or null when it is unbounded. An op may list
// several bands (one per kernel); the declared range is the widest, so the largest bound is the one to read.
const bandM = b => {
  const m = [...b.join('\n').matchAll(/M <=\s*(\d+)/g)].map(x => Number(x[1]));
  return m.length ? Math.max(...m) : null;
};
// `max_tok` / `max_seqs` of the declared program: the row count T every op of the target program is declared over, and
// the drafter's own row count, S * dspark_block_size.
const maxTok = text => { const m = /max_tok (\d+)/.exec(text); assert.ok(m, 'no max_tok in the declared graph'); return Number(m[1]); };
const maxSeqs = text => { const m = /max_seqs (\d+)/.exec(text); assert.ok(m, 'no max_seqs in the declared graph'); return Number(m[1]); };
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

// (a) unset and '0' are the same program, for each switch alone and for both.
test('(a) TP2 declare: unset and 0 give the same declared graph (every switch)', () => {
  const unset = debugGraph(TP, {});
  assert.equal(unset.status, 0, unset.text.slice(-800));
  for (const s of SW) {
    const zero = debugGraph(TP, {[s]: '0'});
    assert.equal(zero.status, 0, zero.text.slice(-800));
    assert.equal(graphText(zero.text), graphText(unset.text), `the declared program changed with ${s}=0`);
  }
  const all0 = debugGraph(TP, {[CHAIN]: '0', [NQ]: '0'});
  assert.equal(graphText(all0.text), graphText(unset.text), 'the declared program changed with both at 0');
});

// (b) FUSE_NORMQ=1 at ERNIE_A16_MAX=0: one fused op per fused pair, and exactly one fewer quantiser.
test('(b) FUSE_NORMQ=1 (ERNIE_A16_MAX=0): rmsnorm_quant_fp8 replaces rmsnorm + quant_act_fp8, one for one', () => {
  const off = debugGraph(TP, {[A16]: '0'}), on = debugGraph(TP, {[NQ]: '1', [A16]: '0'});
  assert.equal(on.status, 0, on.text.slice(-800));
  const gOff = graphText(off.text), gOn = graphText(on.text);
  const nOff = ops(gOff, 'rmsnorm_quant_fp8').length, nOn = ops(gOn, 'rmsnorm_quant_fp8').length;
  assert.equal(nOff, 0, 'the switch-off graph already has a fused norm/quant op');
  assert.ok(nOn > 0, 'the switch-on graph has no rmsnorm_quant_fp8 (no pair qualified?)');
  const qOff = ops(gOff, 'quant_act_fp8').length, qOn = ops(gOn, 'quant_act_fp8').length;
  assert.equal(qOff - qOn, nOn, `quant_act_fp8 count ${qOff} -> ${qOn} against ${nOn} fused ops`);
  assert.equal(ops(gOn, 'rmsnorm').length, ops(gOff, 'rmsnorm').length - nOn,
    'the fused op must replace the norm too, not sit beside it');
  for (const b of ops(gOn, 'rmsnorm_quant_fp8')) {
    const p = params(b[0]);
    assert.equal(p.group, '128', b[0]);
    assert.equal(p.dtype, 'bf16', b[0]);
    assert.ok(Number(p.n) > 0 && Number(p.n) % 4 === 0, `n must be a multiple of 4: ${b[0]}`);
    assert.ok(p.eps !== undefined, `the fused op must carry the norm's eps: ${b[0]}`);
  }
});

// (c) The drafter's quantise ops keep the M range they were declared with before the fused form existed. The drafter's
// norm is declared over the block's qrows (as every other drafter op is) and its quantiser over the target's T; the
// fused op has one M, so with the switch off the pair must be the pair, unchanged.
test('(c) the drafter quantise ops keep the T range they had (no quant_act_fp8 at the block row count)', () => {
  const off = debugGraph(TP, {}, {spec: 7, draft: true});
  assert.equal(off.status, 0, off.text.slice(-800));
  const g = graphText(off.text);
  const T = maxTok(off.text), qrows = maxSeqs(off.text) * ck.BLOCK;   // the drafter's S * dspark_block_size
  assert.ok(qrows < T, `the drafter's row count ${qrows} must be below T ${T} for this to mean anything`);
  const qs = ops(g, 'quant_act_fp8');
  assert.ok(qs.length > 0, 'no quant_act_fp8 in the drafter program');
  // the drafter really is in this program, and its ops really are declared at qrows (the norms are; the quants must not be)
  assert.ok(ops(g, 'ernie_hca_dspark_attn').length > 0, 'the drafter is not in the declared program');
  assert.ok(ops(g, 'rmsnorm').some(b => bandM(b) === qrows),
    `no rmsnorm declared at the drafter's qrows ${qrows}: the drafter's ops are not at the block row count`);
  const atQ = qs.filter(b => bandM(b) === qrows);
  assert.equal(atQ.length, 0,
    `${atQ.length} quant_act_fp8 op(s) declared at the drafter's qrows ${qrows}: ${atQ.map(b => b[0]).join(' | ')}`);
  assert.ok(qs.some(b => bandM(b) === T), `no quant_act_fp8 declared at T ${T}: ${qs.map(b => b[0]).join(' | ')}`);
  // and the fused form is not what keeps them there: with the switch unset there is none.
  assert.equal(ops(g, 'rmsnorm_quant_fp8').length, 0, 'a fused norm/quant op appeared with the switch unset');
});

// (d) CHAIN=1: the probe's answer, as the startup report prints it. The host backend does not chain, so the ON arm says
// so; the OFF arm says no drafter measured a gain (num-speculative-tokens 0).
test('(d) CHAIN=1: the probe answers RAD_CHAIN_ALWAYS (the report says the backend does not chain)', () => {
  const off = debugGraph(TP, {}), on = debugGraph(TP, {[CHAIN]: '1'});
  assert.equal(on.status, 0, on.text.slice(-800));
  assert.match(off.text, /chained launches: off -- no drafter /, 'the OFF arm must not claim a measured gain');
  assert.match(on.text, /chained launches: off -- the device backend does not chain/,
    'the ON arm must reach the "pays" branch: ' + on.text.slice(-800));
  /* The switch is a launch-time parameter (core/plugin/select.cpp sets `chain` on a chainable row),
   * not a declaration: the declared graph must be byte-identical. Which rows are chainable is
   * libr4d's rad_kernel_chain table (tests/shipped_plugins_test.cpp), and the eight-rank two-shot's
   * size gate is ar_chain (tests/r4d_emu/test_ar8_twoshot.cpp). */
  assert.equal(graphText(on.text), graphText(off.text),
    'CHAIN=1 must not change the declared graph');
});

// A server over `rad` and the generations of `prompts`, one request each, all in flight together (so a decode step has
// as many rows as there are prompts). The env is the whole environment of the run: the OFF arm passes the switch as
// '0' explicitly, the ON arm as '1'.
async function genAt(rad, env, {nspec = 0, seqs = 1, tokens = 64, prompts, n = NT, tp = TP} = {}) {
  const srv = await ck.serveX(rad, nspec, env, {seqs, tokens, tp});
  assert.ok(!srv.failed, `server did not start:\n` + (srv.log || '').split('\n').slice(-20).join('\n'));
  try { return await Promise.all(prompts.map(p => ck.genFull(srv, p, n))); }
  finally { srv.stop(); }
}
const both = (a, b) => a.length === b.length && a.every((x, i) => eq(x.ids, b[i].ids) && eq(x.top, b[i].top));

// (e) a short decode at TP 2, FUSE_NORMQ on against off: tokens and top-3 logprobs bit for bit.
test('(e) TP2 decode: FUSE_NORMQ on == off, bit for bit', {timeout: 2400000}, async () => {
  const rad = getModel();
  const off = await genAt(rad, {[NQ]: '0', [CHAIN]: '0', [A16]: '0'}, {prompts: [ck.rnd(909, 40)]});
  const on = await genAt(rad, {[NQ]: '1', [CHAIN]: '0', [A16]: '0'}, {prompts: [ck.rnd(909, 40)]});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (f) the review's (i): T > 1 rows through the routed FFN, which is where the fused norm's input is a strided column
// slice under tensor parallelism. A prefill chunk (T = the prompt's tokens) and a two-sequence decode (T = 2).
test('(f) TP2, T > 1 through the routed FFN: FUSE_NORMQ on == off (prefill chunk and 2-sequence decode)', {timeout: 3600000}, async () => {
  const rad = getModel();
  const env = {[CHAIN]: '0', [A16]: '0'};
  const prompts = [ck.rnd(4242, 40), ck.rnd(5151, 40)];
  // the pair really fused here, or the two arms are the same unfused program and the comparison is vacuous
  const gOn = graphText(debugGraph(TP, {...env, [NQ]: '1'}).text);
  assert.ok(ops(gOn, 'rmsnorm_quant_fp8').length > 0,
    'no rmsnorm_quant_fp8 in the ON graph: the routed-FFN pair did not fuse at ERNIE_A16_MAX=0');
  const off = await genAt(rad, {...env, [NQ]: '0'}, {seqs: 2, prompts});
  const on = await genAt(rad, {...env, [NQ]: '1'}, {seqs: 2, prompts});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (g) the review's (ii): the a16 path live (ERNIE_A16_MAX above 0, so a step of at most that many rows reads the bf16
// activation) with FUSE_NORMQ on against off. A fused op must not be declared for such a consumer, so the two arms are
// the same program; the two-sequence decode is the shape that takes the a16 path.
test('(g) TP2, ERNIE_A16_MAX=4: FUSE_NORMQ on == off, bit for bit', {timeout: 3600000}, async () => {
  const rad = getModel();
  const env = {[CHAIN]: '0', [A16]: '4'};
  const prompts = [ck.rnd(6161, 40), ck.rnd(7171, 40)];
  // the graph arm: with the a16 path live no fused op may be declared, so the two arms must be one program
  const gOff = graphText(debugGraph(TP, {...env, [NQ]: '0'}).text);
  const gOn = graphText(debugGraph(TP, {...env, [NQ]: '1'}).text);
  assert.equal(ops(gOn, 'rmsnorm_quant_fp8').length, 0,
    'a fused norm/quant op was declared with ERNIE_A16_MAX=4: an a16-capable consumer reads the bf16 norm output');
  assert.equal(gOn, gOff, 'the declared program changed with FUSE_NORMQ=1 at ERNIE_A16_MAX=4');
  const off = await genAt(rad, {...env, [NQ]: '0'}, {seqs: 2, prompts});
  const on = await genAt(rad, {...env, [NQ]: '1'}, {seqs: 2, prompts});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (h) the review's (iii): the drafter on (spec 7), FUSE_NORMQ on against off. The drafter's own two quantise ops are
// declared through the same helper, so this is the arm that covers them.
test('(h) TP2 spec 7 (drafter on): FUSE_NORMQ on == off, bit for bit', {timeout: 3600000}, async () => {
  const rad = getDraftModel();
  const env = {[CHAIN]: '0', [A16]: '0'};
  const prompts = [ck.rnd(8181, 40)];
  // the drafter's own pairs must fuse too (its norm and quantiser go through the same helper)
  const gOn = graphText(debugGraph(TP, {...env, [NQ]: '1'}, {spec: 7, draft: true}).text);
  assert.ok(ops(gOn, 'rmsnorm_quant_fp8').length > 0,
    'no rmsnorm_quant_fp8 in the drafter ON graph: the drafter pairs did not fuse');
  const off = await genAt(rad, {...env, [NQ]: '0'}, {nspec: 7, seqs: 1, prompts});
  const on = await genAt(rad, {...env, [NQ]: '1'}, {nspec: 7, seqs: 1, prompts});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (i) FUSE_GATEQ=1: one gate_quant_fp8 per gate site, and exactly one fewer act_mul and quant_act_fp8. The gate is
// the only act_mul in the program (the FFN's gated product is silu_mul_bf16), so the act_mul count is the gate count.
test('(i) FUSE_GATEQ=1: gate_quant_fp8 replaces act_mul + quant_act_fp8, one for one', () => {
  const off = debugGraph(TP, {}), on = debugGraph(TP, {[GQ]: '1'});
  assert.equal(on.status, 0, on.text.slice(-800));
  const gOff = graphText(off.text), gOn = graphText(on.text);
  const nOn = ops(gOn, 'gate_quant_fp8').length;
  assert.ok(nOn > 0, 'the switch-on graph has no gate_quant_fp8 (no gate qualified?)');
  assert.equal(ops(gOff, 'gate_quant_fp8').length, 0, 'the switch-off graph already has a fused gate op');
  const mOff = ops(gOff, 'act_mul').length, mOn = ops(gOn, 'act_mul').length;
  assert.equal(mOff - mOn, nOn, `act_mul count ${mOff} -> ${mOn} against ${nOn} fused ops`);
  const qOff = ops(gOff, 'quant_act_fp8').length, qOn = ops(gOn, 'quant_act_fp8').length;
  assert.equal(qOff - qOn, nOn, `quant_act_fp8 count ${qOff} -> ${qOn} against ${nOn} fused ops`);
  for (const b of ops(gOn, 'gate_quant_fp8')) {
    const p = params(b[0]);
    assert.equal(p.group, '128', b[0]);
    assert.equal(p.dtype, 'bf16', b[0]);
    assert.equal(p.act, 'sigmoid', b[0]);
    assert.ok(Number(p.n) > 0 && Number(p.n) % 4 === 0, `n must be a multiple of 4: ${b[0]}`);
  }
});

// (j) a short decode at TP 2, FUSE_GATEQ on against off: tokens and top-3 logprobs bit for bit (libref serves
// gate_quant_fp8, whose codes and bf16 product are act_mul + quant_act_fp8's).
test('(j) TP2 decode: FUSE_GATEQ on == off, bit for bit', {timeout: 2400000}, async () => {
  const rad = getModel();
  const gOn = graphText(debugGraph(TP, {[GQ]: '1'}).text);
  assert.ok(ops(gOn, 'gate_quant_fp8').length > 0, 'no gate_quant_fp8 in the ON graph: the gate pair did not fuse');
  const off = await genAt(rad, {[GQ]: '0', [CHAIN]: '0', [A16]: '0'}, {prompts: [ck.rnd(909, 40)]});
  const on = await genAt(rad, {[GQ]: '1', [CHAIN]: '0', [A16]: '0'}, {prompts: [ck.rnd(909, 40)]});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (k) the a16 path live (ERNIE_A16_MAX=4): the gate's bf16 product is read on the fp8a16f32 path, so this is the arm
// that exercises the fused op's out_bf16. Unlike FUSE_NORMQ the gate fusion is NOT suppressed here (its product is
// bit-identical to act_mul's), so the fused op is still declared and the two arms must match bit for bit.
test('(k) TP2, ERNIE_A16_MAX=4: FUSE_GATEQ on == off, bit for bit (out_bf16 on the a16 path)', {timeout: 3600000}, async () => {
  const rad = getModel();
  const env = {[CHAIN]: '0', [A16]: '4'};
  const prompts = [ck.rnd(6161, 40), ck.rnd(7171, 40)];
  const gOn = graphText(debugGraph(TP, {...env, [GQ]: '1'}).text);
  assert.ok(ops(gOn, 'gate_quant_fp8').length > 0,
    'no gate_quant_fp8 with ERNIE_A16_MAX=4: the gate fusion must not be suppressed on the a16 path');
  const off = await genAt(rad, {...env, [GQ]: '0'}, {seqs: 2, prompts});
  const on = await genAt(rad, {...env, [GQ]: '1'}, {seqs: 2, prompts});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});

// (l) the drafter on (spec 7), FUSE_GATEQ on against off. The drafter declares its own HCA gate through the same
// fused branch (its act_mul over qrows, its quantiser over T), so this is the arm that covers it.
test('(l) TP2 spec 7 (drafter on): FUSE_GATEQ on == off, bit for bit', {timeout: 3600000}, async () => {
  const rad = getDraftModel();
  const env = {[CHAIN]: '0', [A16]: '0'};
  const prompts = [ck.rnd(8181, 40)];
  const gOn = graphText(debugGraph(TP, {...env, [GQ]: '1'}, {spec: 7, draft: true}).text);
  assert.ok(ops(gOn, 'gate_quant_fp8').length > 0,
    'no gate_quant_fp8 in the drafter ON graph: the drafter gate did not fuse');
  const off = await genAt(rad, {...env, [GQ]: '0'}, {nspec: 7, seqs: 1, prompts});
  const on = await genAt(rad, {...env, [GQ]: '1'}, {nspec: 7, seqs: 1, prompts});
  assert.ok(both(off, on), `tokens or logprobs differ\n  off ${JSON.stringify(off)}\n  on  ${JSON.stringify(on)}`);
});
