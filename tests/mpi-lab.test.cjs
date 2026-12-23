const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, open } = require("./board-lab.cjs")("mpi");

// Errors counted over random phases, symbols and noise.
const count = get(`(rhos, er, track, sigma, n) => {
  const L = mpLevels(er), roots = L.map(Math.sqrt), mean = labMean(roots), rand = labRandom(5), noise = labNormals(n, 6), { cos, PI } = Math;      // locals only: looking up globals is slow in this sandbox
  let bad = 0;
  for (let k = 0; k < n; k++) {
    const i = k % 4;
    let x = sigma * noise[k];
    for (const r of rhos) {
      const c = cos(2 * PI * rand()), d = roots[4 * rand() | 0];
      x += 2 * r * roots[i] * (track === null ? d * c : (d - mean) * c + track * mean * cos(2 * PI * rand()));
    }
    if (i < 3 && x > 1 / 6 || i > 0 && x < -1 / 6) bad++;
  }
  return bad / n / 2;
}`);

test("error rates match counted errors", () => {
  const n = 3e5;
  for (const [refl, conn, er, track] of [[-20, 4, 4, null], [-20, 2, 3, null], [-19, 6, 4, 0], [-22, 6, 4, .5]]) {
    const rhos = get("mpPairs")(Array(conn).fill(refl)).map(p => p.rho), sigma = .06, want = get("mpBer")(rhos, er, track, sigma).ber;
    const got = count(rhos, er, track, sigma, n), spread = Math.sqrt(want * 2 / n) / 2;
    assert.ok(Math.abs(got - want) < 4 * spread + .01 * want, `${refl} dB, ${conn}, tracking ${track}: counted ${got}, computed ${want}`);
  }
});

test("the spectrum adds up, and the simulated laser follows it", () => {
  const rho = .0025;
  for (const [width, metres] of [[1e6, 10], [1e6, 200], [1e5, 100]]) {
    const delay = get("mpDelay")(metres), S = f => get("mpSpectrum")(rho, width, delay, f), w = get("mpWalk")({ rho, width, metres });
    let sum = 0;
    for (let x = -8; x < 14; x += .0005) sum += S(width * Math.exp(x)) * width * Math.exp(x) * .0005;
    const all = 2 * rho ** 2 * (1 - Math.exp(-4 * Math.PI * width * delay));
    assert.ok(Math.abs(sum / all - 1) < .01, `${width}, ${metres}: ${sum} against ${all}`);
    const band = f => f.reduce((a, b) => a + b, 0), bins = [...Array(80).keys()].map(k => k + 3);
    const ratio = band(bins.map(k => w.power[k])) / band(bins.map(k => S(w.bins[k])));
    assert.ok(Math.abs(ratio - 1) < .15, `${width}, ${metres}: simulated over formula ${ratio}`);
  }
});

test("a design reaches the circuit", () => {
  const { C1, C2, FIB } = open("60_mpi_two_connectors", { refl: -20, metres: 5 }).instances;
  assert.deepEqual([C1.settings.R, C2.settings.R, FIB.settings.length_m], [.01, .01, 5]);
});
