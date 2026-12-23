const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get } = require("./board-lab.cjs")("da");

test("without losses the gain is n gm Z / 2 and the lines are matched", () => {
  const r = get("(() => { const r = daRun({ n: 8, w: 20, vgs: .95, casc: true, pad: 1, lift: 1, ideal: true }); return { s21: 10 ** (r.gain / 20), gm: r.gm, s11: r.s11[20], s22: r.s22[20] }; })()");
  assert.ok(Math.abs(r.s21 / (8 * r.gm * 25) - 1) < .1, `${r.s21} against ${8 * r.gm * 25}`);
  assert.ok(r.s11 < -20 && r.s22 < -20);
});

test("the contributions of all cells add up to the output, but for what bypasses them", () => {
  const off = get(`(() => { const r = daRun({ ...DA_START, casc: true }), at = i => Math.hypot(...r.cells(i).add.reduce(labCx.add)) / 10 ** (r.s21[i] / 20) - 1;
    return [at(0), at(DA_SPOT)]; })()`);
  assert.ok(Math.abs(off[0]) < .06 && Math.abs(off[1]) < .15, off.join());
});

test("the noise of the gate line's end is as loud as the source at first, then cancels", () => {
  const e = get("daRun({ n: 10, w: 40, vgs: .95, casc: false, pad: 1, lift: 1 }).nf.map(q => q['gate end'])");
  assert.ok(Math.abs(e[0] - 1) < .1 && Math.min(...e) < .05);
});

test("cutting one transistor into cells more than doubles its bandwidth at the same power", () => {
  const [one, many] = get("[daLump(320), daGo({ ...DA_START, view: 'cut', cut: 8 })].map(r => ({ bw: r.bw, gain: r.gain, watts: r.watts }))");
  assert.ok(many.bw > 2.5 * one.bw && Math.abs(many.gain - one.gain) < .2 && Math.abs(many.watts / one.watts - 1) < 1e-9);
});

test("drain loading retunes the inductance to preserve nominal impedance", () => {
  const [a, b] = get("[0, 1].map(pad => daRun({ ...DA_START, pad }))");
  assert.ok(b.ld > a.ld);
  for (const r of [a, b]) assert.ok(Math.abs(Math.sqrt(r.ld / (r.cd + r.extra)) - 50) < 1e-6);
});

test("a ring that defeats every single transistor takes the lines, and a small ring needs them less", () => {
  const best = get("[0, 4].map(cells => [300, 100].map(ring => dvBest(cells, ring).eye))");
  assert.ok(best[1][0] > 1.6 * best[0][0] && best[1][1] < 1.3 * best[0][1], JSON.stringify(best));
});

test("every design of the ring driver settles, and none meets the targets without lines", () => {
  const all = get(`DA_KNOBS.ring.values.flatMap(ring => DA_KNOBS.rd.values.flatMap(rd => [0, 2, 4].map(cells => {
    const now = dvRun({ cells, rd, ring });
    return { good: now.good, cells, ring, rd, met: DA_CHAPTERS.at(-1).goal({ now, tried: new Set([now]) })[0] };
  })))`);
  assert.ok(all.every(r => r.good));
  const met = all.filter(r => r.met);
  assert.ok(met.length > 1 && met.every(r => r.cells && r.ring === 300 && r.rd >= 35), JSON.stringify(met));
});
