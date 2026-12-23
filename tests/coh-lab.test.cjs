const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open } = require("./board-lab.cjs")("coh");
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
const start = { ...get("CO_START"), pilots: true };

test("errors match the theory for plain noise", () => {
  for (const snr of [12, 14, 16]) {
    const { ber } = run({ ...start, tx: 0, lo: 0, snr, win: 257 }).clean;
    near(ber / get("coTheory")(snr), 1, .15, `${snr} dB`);
  }
});

test("the angle error follows the window formula", () => {
  for (const [tx, lo, snr, win] of [[1e4, 1e4, 16, 33], [3e6, 3e6, 16, 33], [3e6, 3e6, 16, 129], [5e6, 0, 20, 65]]) {
    const want = Math.sqrt(get("coNoiseVar")(snr, win) + get("coWalkVar")(tx + lo, start.baud, win));
    near(run({ ...start, tx, lo, snr, win }).clean.wander / want, 1, .12, `${tx} ${lo} ${snr} ${win}`);
  }
});

test("the local oscillator's phase becomes the noise that the formula gives, the transmitter's does not", () => {
  // with the lasers' own phase taken off, not the one that the search finds
  const noise = get(`o => { const r = coPlay(o), e = r.clean.edge; let s = 0;
    for (let k = e; k < CO_N - e; k++) { const c = Math.cos(r.light.phase[k]), d = Math.sin(r.light.phase[k]);
      s += (r.light.re[k] * c + r.light.im[k] * d - coSent[0][k]) ** 2 + (r.light.im[k] * c - r.light.re[k] * d - coSent[1][k]) ** 2; }
    return -labDb(s / (CO_N - 2 * e)); }`);
  for (const [baud, km, lo] of [[64e9, 500, 1e6], [64e9, 1000, 1e6], [64e9, 2000, 1e5], [32e9, 2000, 1e6], [128e9, 1000, 1e6]])
    near(noise({ ...start, baud, km, lo, tx: 0, snr: 60 }), -get("labDb")(get("coEepn")(km, baud, lo)), .8, `${baud} ${km} ${lo}`);
  assert.ok(noise({ ...start, km: 1000, tx: 1e6, lo: 0, snr: 60 }) > 35);
});

test("a design reaches the circuit", () => {
  const { instances, globals } = open("61_coherent_two_lasers", { tx: 3e6, lo: 3e5, baud: 96e9 });
  assert.deepEqual([instances.LTX.settings.linewidth_hz, instances.LO.settings.linewidth_hz, globals.baud], [3e6, 3e5, 96e9]);
});
