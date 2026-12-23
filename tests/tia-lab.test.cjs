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
    const r = tiRun({ ...TI_START, w: 30, rf: 1500, eq: "both" }), b = r.best, c = b.rest.slice(0, 13).filter(x => Math.abs(x) > 1e-4 * b.h).slice(0, 13).map(x => x * r.amps);
    let p = 0;
    for (let m = 0; m < 1 << c.length; m++) { let v = b.h * r.amps; for (let j = 0; j < c.length; j++) v += m >> j & 1 ? c[j] : -c[j]; p += eqTail(v / b.sigma); }
    return [Math.log10(p / (1 << c.length)), c.length]; })()`);
  assert.ok(Math.abs(log + 12) < .3, `10^${log} with ${isi} cursors`);
});

test("noise, delay and equalization move the way the text says", () => {
  const r = o => get("o => tiRun({ ...TI_START, ...o })")(o);
  assert.equal(r({ rf: 400, gd: 40e-12 }).hiss, r({ rf: 400 }).hiss);
  assert.equal(r({ rf: 400, gd: 40e-12 }).bw, r({ rf: 400 }).bw);
  assert.ok(r({ rf: 400, gd: 40e-12 }).dbm - r({ rf: 400 }).dbm > 1.5);
  const best = eq => get("eq => tiLess(tiAll({ r: 0, lin: 0, gd: 0, eq }))")(eq);
  assert.ok(best("ffe5").bw < .7 * best("none").bw && best("ffe5").dbm < best("none").dbm - 2);
});

test("the best front end depends on the DSP after it and on the error rate", () => {
  const best = (eq, fec) => get("(eq, fec) => tiLess(tiAll({ r: 0, lin: 0, gd: 0, eq, fec }))")(eq, fec);
  assert.ok(best("all", false).bw < .5 * best("none", false).bw);
  // Without interference, the error rate alone would be worth 10 log10(7.03 / 3.49) = 3.0 dB.
  const gain = best("none", false).dbm - best("none", true).dbm;
  assert.ok(gain > 3 && gain < 4.5, String(gain));
});
