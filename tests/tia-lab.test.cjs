const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get } = require("./board-lab.cjs")("tia");

test("the closed form agrees with nodal analysis, gain and noise", () => {
  const worst = get(`(() => {
    const o = { w: 30, rf: 800, lin: 4e-10 }, m = tiDevice({}), f = tiFront(o);
    const net = fetAc({ nodes: ["pd", "in", "out"], fets: [{ w: o.w, d: "out", g: "in", s: "0", m }],
      parts: [{ c: TI.cpd, a: "pd", b: "0" }, { l: o.lin, rs: .5, a: "pd", b: "in" }, { r: o.rf, a: "in", b: "out" }, { c: TI.cl, a: "out", b: "0" }] });
    let worst = 0;
    for (const i of [1, 10, 26, 60, 120]) {
      net.at(TI_HZ[i], { pd: 1 });
      worst = Math.max(worst, Math.hypot(net.re[2] - f.re[i], net.im[2] - f.im[i]) / tiMag(f, i));
      const n = net.noise(TI_HZ[i], "out");
      worst = Math.max(worst, Math.abs(n.resistors / f.noise.rf[i] - 1), Math.abs(n.transistors / f.noise.fet[i] - 1));
    }
    return worst; })()`);
  assert.ok(worst < 1e-3, String(worst));
});

test("the error rate at the least light is the target, by brute force over the bits", () => {
  // Every pattern of the eleven cursors around the main one, for a receiver whose other cursors are tiny.
  const [log, isi] = get(`(() => {
    const r = tiRun({ ...TI_START, w: 30, rf: 1500, ffe: 3, dfe: 1 }), b = r.best, c = b.rest.slice(0, 13).filter(x => Math.abs(x) > 1e-4 * b.h).slice(0, 13).map(x => x * r.amps);
    let p = 0;
    for (let m = 0; m < 1 << c.length; m++) { let v = b.h * r.amps; for (let j = 0; j < c.length; j++) v += m >> j & 1 ? c[j] : -c[j]; p += eqTail(v / b.sigma); }
    return [Math.log10(p / (1 << c.length)), c.length]; })()`);
  assert.ok(Math.abs(log + 12) < .3, `10^${log} with ${isi} cursors`);
});

test("noise, delay and equalization move the way the text says", () => {
  const r = o => get("o => tiRun({ ...TI_START, ...o })")(o);
  assert.ok(Math.abs(r({ rf: 400, gd: 40e-12 }).hiss / r({ rf: 400 }).hiss - 1) < 1e-9);
  assert.ok(Math.abs(r({ rf: 400, gd: 40e-12 }).bw / r({ rf: 400 }).bw - 1) < 1e-9);
  assert.ok(r({ rf: 500, gd: 60e-12 }).dbm - r({ rf: 500 }).dbm > 1.5);
  const best = ffe => get("ffe => tiLess(tiAll({ r: 0, lin: 0, gd: 0, ffe, dfe: 0 }))")(ffe);
  assert.ok(best(5).bw < .7 * best(0).bw && best(5).dbm < best(0).dbm - 2);
});

test("the best front end depends on the DSP after it and on the error rate", () => {
  const best = (dsp, fec) => get("(dsp, fec) => tiLess(tiAll({ r: 0, lin: 0, gd: 0, ffe: dsp ? 5 : 0, dfe: dsp ? 2 : 0, fec }))")(dsp, fec);
  assert.ok(best(true, false).bw < .5 * best(false, false).bw);
  // Without interference, the error rate alone would be worth 10 log10(7.03 / 3.49) = 3.0 dB.
  const gain = best(false, false).dbm - best(false, true).dbm;
  assert.ok(gain > 3 && gain < 4.5, String(gain));
});

test("antisymmetric taps change delay with second-order magnitude ripple", () => {
  const f = get("(taps, hz) => tiFilter(taps, 1, hz)");
  assert.ok(Math.abs(f([-.4, 1, .4], 6.25e9).db - 2.1484) < .001);
  for (const hz of [1e9, 5e9, 11e9]) assert.ok(Math.abs(f([-.05, 1, .05], hz).db) < .05);
  assert.ok(Math.abs((f([-.05, 1, .05], 0).delay - f([-.05, 1, .05], 12.5e9).delay) / (4 * .05 * 40e-12) - 1) < 1e-6);
  assert.ok(Math.abs(f([.05, 1, .05], 3e9).delay) < 1e-18);
  const open = get("(gd, early, late) => tiLink({ gd, early, late }).open");
  assert.ok(open(0, 0, 0) > .99 && open(60e-12, -.24, .2) > open(60e-12, 0, 0) + .2);
  const taps = gd => get("gd => { const b = tiRun({ ...TI_START, ffe: 5, gd }).best; return [-1, 1].map(k => b.taps[b.pre + k]); }")(gd), [a, b] = taps(0), [c, d] = taps(60e-12);
  assert.ok(c < a - .2 && d > b + .2, [a, b, c, d].join());
});

test("the delay slider leaves the magnitude alone", () => {
  const [a, b] = get("[0, 60e-12].map(gd => Array.from(tiRun({ ...TI_START, gd }).db))");
  assert.ok(a.every((x, i) => Math.abs(x - b[i]) < 1e-9));
});

test("DSP comparison holds the coding condition fixed", () => {
  const goal = get(`(i, before, after) => {
    const c = TI_CHAPTERS[i], run = o => tiSet({ ...c.start, ...o });
    const now = run(after);
    return c.goal({ now, tried: new Set([run(before), now]) })[0];
  }`);
  const plain = { w: 40, rf: 500 }, dsp = { w: 20, rf: 3000, dsp: true };
  assert.equal(goal(4, plain, { ...dsp, fec: true }), false);
  assert.equal(goal(4, plain, dsp), true);
});
