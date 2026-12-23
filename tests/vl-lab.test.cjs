const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, open } = require("./board-lab.cjs")("vl");

// A laser stepped through time: chip gain that answers the light, an index that follows the
// gain, one delay, a pair of one-line rings and spontaneous noise (`boost` times too much,
// to shorten the run). Returns its linewidth [Hz], frequency error [Hz] and gain [Np].
const simulate = get(`(o, boost, micro) => {
  const r = vlRun(o), D = VL_IN + VL_OUT, n = 40, dt = D / n, w0 = 2 * Math.PI * r.main.f * 1e9, Cx = labCx;
  const rings = [[VL_R1, o.h1 + o.both], [o.r2, o.h2 + o.both]].map(([R, heat]) => {
    const { delay, power } = vlRing(R, o.kappa, 0), a = dt / 2, rate = [1 / delay, w0 + 2 * Math.PI * heat * 1e9];      // trapezoidal step of x' = (in - x) rate
    const den = [1 + a * rate[0], a * rate[1]];
    return { power, keep: Cx.div([1 - a * rate[0], -a * rate[1]], den), take: Cx.div([a / delay, 0], den) };
  });
  const least = -Math.log(VL_CHIP.front * rings[0].power * rings[1].power) + VL_JOIN * Math.LN10 / 10;
  const kick = Math.sqrt(r.kicks / r.photons * boost / 2 * VL_IN ** 2 / dt), steps = Math.round(micro * 1e-6 / dt), { exp, cos, sin, atan2, sqrt, log, round, imul, PI } = Math;
  let seed = 9;                          // locals only: looking up globals is slow in this sandbox
  const rand = () => { seed = seed + 0x6D2B79F5 | 0; let t = imul(seed ^ seed >>> 15, 1 | seed); t = t + imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const re = new Float64Array(n).fill(1), im = new Float64Array(n), turn = -w0 * D - o.phi * Math.PI / 180;
  let s = [1, 0];                        // start with full rings, as the laser would have them
  const state = rings.map(q => { const was = s, x = Cx.div(Cx.mul(q.take, [2 * s[0], 2 * s[1]]), Cx.sub([1, 0], q.keep)); s = x; return [...x, ...was]; });
  let g = r.main.loss, phase = 0, last = null;
  const g0 = 2 * g, { alpha } = o, every = Math.round(1e-7 / dt), marks = [];
  for (let k = 0; k < steps; k++) {
    let u = re[k % n], v = im[k % n];
    for (let i = 0; i < 2; i++) {
      const { keep: a, take: b } = rings[i], q = state[i], x = u + q[2], y = v + q[3];
      q[2] = u; q[3] = v;
      u = a[0] * q[0] - a[1] * q[1] + b[0] * x - b[1] * y;
      v = a[0] * q[1] + a[1] * q[0] + b[0] * y + b[1] * x;
      q[0] = u; q[1] = v;
    }
    const p = atan2(v, u);
    if (last !== null) phase += p - last - 2 * PI * round((p - last) / 2 / PI);
    last = p;
    if (k % every === 0) marks.push(phase);
    const m = exp((g - least) / 2), a = turn + alpha / 2 * (g - least), c = m * cos(a), d = m * sin(a), size = kick * sqrt(-2 * log(1 - rand())), way = 2 * PI * rand();
    const x = u * c - v * d + size * cos(way), y = u * d + v * c + size * sin(way);
    re[k % n] = x; im[k % n] = y;
    g += dt / .3e-9 * (g0 - g * (1 + x * x + y * y));
  }
  const by = marks.slice(11).map((p, i) => p - marks[i + 10]), mean = labMean(by), T = every * dt;
  return { width: labMean(by.map(x => (x - mean) ** 2)) / 2 / Math.PI / T / boost, off: mean / 2 / Math.PI / T, gain: g };
}`);

test("a laser simulated in time has the predicted frequency, gain and linewidth", () => {
  for (const o of [{}, { phi: 120 }, { alpha: 0 }, { kappa: .05 }, { h2: 2, phi: 40 }]) {      // peak, red side, no index change, slower rings, blue side of ring 2
    const design = { ...get("VL_START"), ...o }, { hold, ...plain } = design, want = get("vlRun")(plain), got = simulate(plain, 20, 24), what = JSON.stringify(o);
    assert.ok(Math.abs(got.off) < 2e7, `${what}: off by ${got.off} Hz`);
    assert.ok(Math.abs(got.gain / want.main.loss - 1) < .01, `${what}: gain ${got.gain}, loss ${want.main.loss}`);
    assert.ok(Math.abs(got.width / want.width - 1) < .3, `${what}: simulated ${got.width} Hz, predicted ${want.width} Hz`);       // 240 steps of a random walk: 9% rms
  }
});

test("a design reaches the circuit", () => {
  const i = open("vl", { r2: 103, kappa: .05 }).instances;
  assert.equal(i.R2C1.settings.coupling, .05);
  assert.ok(Math.abs(i.R2WA.settings.length_m + i.R2WB.settings.length_m - 2 * Math.PI * 103e-6) < 1e-12);
  const waves = 2 * i.R2WA.settings.length_m * i.R2WA.settings.neff / 1310e-9;
  assert.ok(Math.abs(waves - Math.round(waves)) < 1e-9, `${waves} waves around ring 2`);
});

test("a mode that sits on the search grid is found, and a laser below threshold says so", () => {
  for (const kappa of get("VL_KNOBS").kappa.values) assert.ok(Math.abs(get("vlPlay")({ ...get("VL_START"), kappa }).main.f) < .01, `${kappa}`);
  const now = get("vlPlay")({ ...get("VL_START"), r2: 104, kappa: .02, current: 26 });
  assert.match(get("VL_CHAPTERS")[9].goal({ now })[1], /Below threshold/);
});
