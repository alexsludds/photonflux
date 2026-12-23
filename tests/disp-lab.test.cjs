const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open } = require("./board-lab.cjs")("disp");
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
const start = get("DS_START"), values = get("DS_KNOBS");

test("the photodiode's response follows the formula, with and without chirp", () => {
  for (const [km, alpha] of [[2.5, 0], [5, 0], [4, -.5], [4, .5], [20, 0]]) {
    const { rx, spread } = run({ ...start, km, alpha });
    for (const [f, g] of get("dsSeen")({ spread: rx.spread, alpha }).filter(([f]) => f < .6)) near(g, get("dsFade")(spread, f, alpha), .1, `${km} km, chirp ${alpha}, ${f}`);
    near(get("dsFade")(spread, get("dsNull")(spread, alpha), alpha), 0, 1e-9, "null");
  }
});

test("the drawn pulse matches a pulse sent through the simulated fiber", () => {
  const sent = get(`spread => {
    const re = Float64Array.from({ length: DS_LEN }, (_, i) => Math.exp(-2 * Math.LN2 * ((i < DS_LEN / 2 ? i : i - DS_LEN) / DS_OSR / .6) ** 2)), im = new Float64Array(DS_LEN);
    labFft(re, im); dsFiber(re, im, spread); labFft(re, im, true);
    return t => { const i = (t * DS_OSR + DS_LEN) % DS_LEN; return re[i] ** 2 + im[i] ** 2; };
  }`);
  for (const spread of [0, .4, -1.2, 3.8, 30]) {
    const power = sent(spread);
    for (const [t, p] of get("dsPulse")(spread)) if (Number.isInteger(4 * t)) near(p, power(t), 1e-3, `spread ${spread}, ${t}`);
  }
});

test("the derivations' closed forms agree with the lab", () => {
  for (const alpha of [0, -1, .5]) near(get("dsNull")(2 - 4 / Math.PI * Math.atan(alpha), alpha), .5, 1e-9, "null at half the symbol rate");
  // BER = 3/4 Q(sqrt(SNR / 5)) for PAM4. It takes the little interference left for Gaussian noise, so allow a tenth of a decade.
  for (const snr of [10, 14]) { const r = run({ ...start, taps: 9, snr }); near(Math.log10(.75 * get("eqTail")(Math.sqrt(10 ** (r.snr / 10) / 5)) / r.ber), 0, .1, `PAM4 at ${snr} dB`); }
  for (const qam of [4, 16, 64]) {
    const r = run({ ...start, taps: 31, field: true, complex: true, qam, rate: start.baud, snr: 14 }), tail = get("eqTail")(Math.sqrt(3 * 10 ** (r.snr / 10) / (qam - 1)));
    near(Math.log10(4 * (1 - 1 / Math.sqrt(qam)) / Math.log2(qam) * tail / r.ber), 0, .05, `${qam} points`);
  }
});

test("dispersion of the other sign acts like chirp of the other sign", () => {
  const at = (spread, alpha) => get("dsReceive")({ ...run(start).rx, spread, alpha }).ber;
  for (const [s, a] of [[1.2, -.5], [1.2, .5], [.8, 1]]) near(Math.log10(at(-s, -a) / at(s, a)), 0, 1e-6, `${s} ${a}`);
});

test("counted errors match the error rates, with noise drawn for every symbol", () => {
  const noisy = get(`o => { const r = dsRun(o), x = dsDetect({ spread: r.rx.spread, alpha: r.rx.alpha, qam: r.rx.qam, field: r.rx.field }), { re, im } = { re: x.re.slice(), im: x.im.slice() }, s = Math.sqrt(dsPower(o));
    // white noise through the receiver's own filter
    const a = labNormals(DS_LEN, 7), b = labNormals(DS_LEN, 8), gate = Math.sqrt(labMean(labRange(-2, 2, 4001).map(f => dsGate(f, o.field) ** 2)));
    labFft(a, b); dsTimes(a, b, f => dsGate(f, o.field) / gate); labFft(a, b, true);
    for (let i = 0; i < DS_LEN; i++) { re[i] += s * a[i]; if (o.field) im[i] += s * b[i]; }
    const y = Array.from({ length: DS_N }, (_, k) => dsTap(r.w, { re, im }, DS_OSR * k + r.lag)), p = y.map(([u, v]) => o.field ? u * u + v * v : u), sent = r.o.qam ? null : dsSent({ qam: 0 });
    const mean = [0, 1, 2, 3].map(l => labMean(p.filter((_, k) => sent[k] === l))), cuts = [0, 1, 2].map(l => (mean[l] + mean[l + 1]) / 2);
    return { counted: labMean(p.map((v, k) => Math.abs(cuts.filter(c => v > c).length - sent[k]))) / 2, ber: r.ber }; }`);
  for (const o of [{ km: 3, snr: 18 }, { km: 5, taps: 15 }, { km: 4, alpha: -.5, snr: 16 }, { km: 20, taps: 31, field: true, complex: true, snr: 14 }]) {
    const { counted, ber } = noisy({ ...start, ...o });
    near(counted / ber, 1, .2, JSON.stringify(o));
  }
});

test("a photodiode's FFE fails beyond a few kilometers at every setting, and a complex FFE on the field does not", () => {
  for (const km of values.km.values.filter(v => v >= 5)) for (const taps of [31, 129]) assert.ok(run({ ...start, km, taps }).ber > get("DS_FEC"), `${km} km, ${taps} taps`);
  assert.ok(run({ ...start, km: 20, taps: 129, quiet: true }).ber > 10 * get("DS_FEC"));
  const clear = run({ ...start, taps: 31, field: true, complex: true }).snr;
  for (const km of values.km.values) near(run({ ...start, km, taps: 129, field: true, complex: true }).snr, clear, .1, `${km} km`);
  for (const km of [10, 20, 80]) assert.ok(run({ ...start, km, taps: 129, field: true }).ber > .01);
});

test("taps are one symbol apart behind a photodiode and half a symbol apart on a field", () => {
  for (const [o, gap] of [[{ km: 3, taps: 9 }, 1], [{ km: 3, taps: 9, field: true, complex: true }, .5]]) {
    const { w } = run({ ...start, ...o });
    assert.equal(w.step / get("DS_OSR"), gap);
    const at = f => Math.hypot(...get("dsTapGain")(w, f));
    near(at(.2 + 1 / gap), at(.2), 1e-9, "the response repeats");
  }
});

test("a design reaches the circuit with its whole length of fiber", () => {
  for (const [qam, baud, km] of [[16, 53.125e9, 80], [4, 106.25e9, 80], [64, 26.5625e9, 80]]) {
    const { instances: i, wires, globals } = open("64_coherent_long_fiber", { qam, baud, km, taps: 65 }), spans = Object.values(i).filter(c => c.type === "fiber_cd");
    near(spans.reduce((s, f) => s + f.settings.length_km, 0), km, 1e-9, "length");
    assert.deepEqual([globals.baud, i.RX.settings.ffe_taps, i.SI.settings.qam, i.SQ.settings.qam], [baud, 65, qam === 4 ? "qpsk" : "qam" + qam, i.SI.settings.qam]);
    let at = "MOD,pout", n = 0;                                          // follow the light
    for (;;) { const w = wires.filter(w => w.from === at); assert.equal(w.length, 1, at); if (w[0].to === "RX,sig") break; n++; at = w[0].to.replace("p1", "p2"); }
    assert.equal(n, spans.length);
  }
});
