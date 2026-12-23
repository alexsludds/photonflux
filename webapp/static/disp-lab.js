// "Dispersion in long fiber": a full-screen lab on chromatic dispersion in long fiber.
//
// Every number comes from a link simulated here. A Mach-Zehnder modulator with a chosen chirp
// makes PAM4 light, the fiber turns each frequency by its own angle, and a photodiode or a
// coherent receiver detects it. A least-squares FFE follows, with taps one UI apart behind a photodiode
// and half a UI apart in a coherent receiver, as is usual for each. The
// error rates add Gaussian noise to each of the simulated symbols. tests/test_disp_lab.py compares
// the light with the circuit solver. Needs lab-stage.js, lab-kit.js and eq-lab.js.

const DS_C = 299792458, DS_ZERO = 1310, DS_SLOPE = .092;                 // m/s, nm, ps/nm^2/km: G.652 fiber
const DS_N = 8192, DS_OSR = 4, DS_LEN = DS_N * DS_OSR;                   // symbols in the record, samples in each
const DS_EDGE = .6, DS_ROLL = .1;                                        // edge time [symbols], roll-off of the QAM pulses
const DS_ER = 5, DS_FEC = 2.4e-4, DS_FEC_QAM = 2e-2;                     // dB, bit error rates
const DS_PAM = [-3, -1, 1, 3];

// Dispersion [ps/nm/km] at a wavelength [nm].
const dsD = nm => DS_SLOPE / 4 * (nm - DS_ZERO ** 4 / nm ** 3);
// beta2 times length [s^2].
const dsBeta = ({ nm, km }) => -dsD(nm) * 1e-6 * (nm * 1e-9) ** 2 / (2 * Math.PI * DS_C) * km * 1e3;
// Symbols over which dispersion spreads a symbol, with the sign of D.
const dsSpread = o => dsD(o.nm) * 1e-6 * o.km * 1e3 * (o.nm * 1e-9) ** 2 / DS_C * o.baud ** 2;
// Response of the intensity to a small modulation at `f` [symbol rates]: the angle, and the gain with chirp.
const dsTheta = (spread, f) => Math.PI * spread * f * f;
const dsFade = (spread, f, alpha) => Math.cos(dsTheta(spread, f)) - alpha * Math.sin(dsTheta(spread, f));
// The first frequency [symbol rates] that the photodiode cannot see.
const dsNull = (spread, alpha) => Math.sqrt((spread < 0 ? Math.PI / 2 + Math.atan(alpha) : Math.PI / 2 - Math.atan(alpha)) / Math.PI / Math.abs(spread));

// ---------------- the link ----------------
const dsData = (() => { const rand = labRandom(5); return [0, 1].map(() => Uint8Array.from({ length: DS_N }, () => Math.floor(rand() * 256))); })();
const DS_LEVELS = (() => { const r = 10 ** (DS_ER / 10), lo = 1 / (1 + r); return DS_PAM.map(a => .5 + a / 3 * (.5 - lo)); })();   // share of full light
const dsMean = labMean(DS_LEVELS), dsVar = labMean(DS_LEVELS.map(p => (p - dsMean) ** 2));
const dsF = k => (k < DS_LEN / 2 ? k : k - DS_LEN) / DS_N;               // [symbol rates]
// Field behind the modulator at drive angle `u`, where cos^2 u is the light and quadrature is u = pi/4.
// A phase in step with the intensity is the chirp: 2 P dphi/dP = alpha at quadrature.
const dsField = (u, alpha) => { const a = Math.cos(u), p = alpha * (Math.PI / 4 - u); return [a * Math.cos(p), a * Math.sin(p)]; };
const dsShape = f => { const a = Math.abs(f), lo = (1 - DS_ROLL) / 2, hi = (1 + DS_ROLL) / 2; return a <= lo ? 1 : a >= hi ? 0 : Math.cos(Math.PI / 2 * (a - lo) / DS_ROLL); };
// Filter in front of the samples: 0.65 symbol rates wide behind a photodiode. A field gets 0.9, so
// that noise fills the band that taps half a symbol apart can reach. Without noise there, they could use it for free.
const dsGate = (f, field) => field ? 1 / Math.sqrt(1 + (f / .9) ** 16) : 1 / Math.sqrt(1 + (f / .65) ** 8);
function dsTimes(re, im, gain) {          // a spectrum times a real gain
  for (let k = 0; k < DS_LEN; k++) { const g = gain(dsF(k)); re[k] *= g; im[k] *= g; }
}
function dsFiber(re, im, spread) {        // exp(-j beta2 L w^2 / 2) = exp(+j pi spread f^2)
  for (let k = 0; k < DS_LEN; k++) {
    const a = dsTheta(spread, dsF(k)), c = Math.cos(a), s = Math.sin(a), x = re[k];
    re[k] = x * c - im[k] * s;
    im[k] = x * s + im[k] * c;
  }
}
const dsQamSide = m => Math.sqrt(m), dsQam = m => { const n = dsQamSide(m), scale = Math.sqrt(3 / (2 * (m - 1))); return v => (2 * (v % n) - n + 1) * scale; };
// Levels sent: indices of the PAM4 levels, or the two coordinates of the QAM points.
const dsSent = labMemo(({ qam }) => qam ? dsData.map(d => Float64Array.from(d, dsQam(qam))) : dsData[0].map(v => v % 4));
// Spectrum of the light at the transmitter: four samples per symbol, symbols at multiples of four.
function dsModulate(sent, alpha, qam) {
  const re = new Float64Array(DS_LEN), im = new Float64Array(DS_LEN);
  if (qam) {
    for (let k = 0; k < DS_N; k++) { re[DS_OSR * k] = DS_OSR * sent[0][k]; im[DS_OSR * k] = DS_OSR * sent[1][k]; }
    labFft(re, im);
    dsTimes(re, im, dsShape);
    return { re, im };
  }
  const angle = DS_LEVELS.map(p => Math.acos(Math.sqrt(p)));
  for (let i = 0; i < DS_LEN; i++) {      // raised-cosine edges, halfway between symbols
    const k = Math.floor(i / DS_OSR), at = (i / DS_OSR - k - .5) / DS_EDGE + .5, w = at <= 0 ? 0 : at >= 1 ? 1 : (1 - Math.cos(Math.PI * at)) / 2;
    [re[i], im[i]] = dsField(angle[sent[k]] * (1 - w) + angle[sent[(k + 1) % DS_N]] * w, alpha);
  }
  labFft(re, im);
  return { re, im };
}
const dsLaunch = labMemo(({ qam, alpha }) => dsModulate(dsSent({ qam }), alpha, qam), 12);
// Light at the end of the fiber.
function dsArrive(o, sent = dsLaunch({ qam: o.qam, alpha: o.alpha })) {
  const re = sent.re.slice(), im = sent.im.slice();
  dsFiber(re, im, o.spread);
  labFft(re, im, true);
  return { re, im };
}
// What the receiver samples: a current, or a field.
const dsDetect = labMemo(o => {
  const { re, im } = dsArrive(o);
  if (!o.field) for (let k = 0; k < DS_LEN; k++) { re[k] = re[k] * re[k] + im[k] * im[k]; im[k] = 0; }
  labFft(re, im);
  dsTimes(re, im, f => dsGate(f, o.field));
  labFft(re, im, true);
  return { re, im };
}, 24);
// Correlation of the filtered noise between samples `half` half-symbols apart.
const dsNoise = labMemo(({ field }) => {
  const f = labRange(-2, 2, 4001), g = f.map(x => dsGate(x, field) ** 2), sum = g.reduce((s, x) => s + x, 0);
  return Array.from({ length: 300 }, (_, half) => g.reduce((s, x, i) => s + x * Math.cos(Math.PI * f[i] * half), 0) / sum);
});
const DS_WIDE = labRange(-2, 2, 4001).reduce((s, f) => s + dsGate(f, true) ** 2, 0) / 1000;      // noise bandwidth for a field [symbol rates]
// Noise power of one real part of a sample. Without fiber, either receiver then has about the chosen
// signal-to-noise ratio in its decisions. A field's noise is counted in one symbol rate, as its taps will do.
const dsPower = o => (o.qam ? .5 * DS_WIDE : o.field ? dsVar / (4 * dsMean) * DS_WIDE : dsVar) * 10 ** (-o.snr / 10) * (o.quiet ? 1e-9 : 1);

// Samples between taps: one symbol for a current, half a symbol for a field.
const dsStep = field => field ? DS_OSR / 2 : DS_OSR;
// Least-squares taps. Real taps treat the two parts of a field alike.
function dsSolve(o, x, want, lag) {
  const M = o.taps, half = M >> 1, S = DS_LEN, turn = o.field && o.complex, step = dsStep(o.field), odds = DS_OSR / step, noise = dsPower(o) * (o.field ? 2 : 1), rho = dsNoise({ field: o.field });
  const at = (k, i) => (DS_OSR * k + lag + step * (half - i) + S) % S;
  // The signal repeats every symbol, so the correlation depends on the distance and, for half-symbol steps, on odd or even.
  const corr = (i, d) => {
    let a = 0, b = 0;
    for (let k = 0, p = at(0, i), q = at(0, i + d); k < DS_N; k++, p += DS_OSR, q += DS_OSR) {
      if (p >= S) p -= S;
      if (q >= S) q -= S;
      a += x.re[p] * x.re[q] + x.im[p] * x.im[q];
      b += x.re[p] * x.im[q] - x.im[p] * x.re[q];
    }
    return [a / DS_N, b / DS_N];
  };
  const kinds = Array.from({ length: odds }, (_, odd) => Array.from({ length: M - odd }, (_, d) => odd + d < M ? corr(odd, d) : [0, 0]));
  const size = (turn ? 2 : 1) * M + (o.field ? 0 : 1), A = Array.from({ length: size }, () => new Float64Array(size)), b = new Float64Array(size);
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
    const lo = Math.min(i, j), d = Math.abs(i - j), [r, m] = kinds[lo % odds][d] || corr(lo, d), im = i <= j ? m : -m;
    A[i][j] = r + noise * rho[d * step / 2];
    if (turn) { A[M + i][M + j] = A[i][j]; A[i][M + j] = -im; A[M + i][j] = im; }
  }
  for (let i = 0; i < M; i++) {
    let r = 0, m = 0, sr = 0;
    for (let k = 0, p = at(0, i); k < DS_N; k++, p += DS_OSR) {
      if (p >= S) p -= S;
      r += x.re[p] * want.re[k] + x.im[p] * want.im[k];
      m += x.re[p] * want.im[k] - x.im[p] * want.re[k];
      sr += x.re[p];
    }
    b[i] = r / DS_N;
    if (turn) b[M + i] = m / DS_N;
    if (!o.field) A[i][M] = A[M][i] = sr / DS_N;
  }
  if (!o.field) { A[M][M] = 1; b[M] = labMean(want.re); }
  const w = eqSolve(A, b);
  return { step, re: Float64Array.from(w.slice(0, M)), im: turn ? Float64Array.from(w.slice(M, 2 * M)) : new Float64Array(M), offset: o.field ? 0 : w[M] };
}
// The taps applied at sample `i`.
function dsTap(w, x, i) {
  const M = w.re.length, half = M >> 1;
  let a = w.offset, b = 0;
  for (let t = 0; t < M; t++) {
    const p = (i + w.step * (half - t) + 2 * DS_LEN) % DS_LEN, u = x.re[p], v = x.im[p], c = w.re[t], s = w.im[t];
    a += u * c - v * s;
    b += u * s + v * c;
  }
  return [a, b];
}
// Everything depends on the fiber, the wavelength and the symbol rate through the spread alone.
const dsLink = o => ({ spread: +dsSpread(o).toFixed(6), alpha: o.qam ? 0 : o.alpha, qam: o.qam, field: o.field });
const dsReceive = labMemo(o => {
  const x = dsDetect({ spread: o.spread, alpha: o.alpha, qam: o.qam, field: o.field }), sent = dsSent({ qam: o.qam });
  // what the taps should produce: points, the field that was sent, or its power
  const ideal = o.qam ? null : DS_LEVELS.map(p => o.field ? dsField(Math.acos(Math.sqrt(p)), o.alpha) : [p, 0]);
  const want = o.qam ? { re: sent[0], im: sent[1] } : { re: Float64Array.from(sent, l => ideal[l][0]), im: Float64Array.from(sent, l => ideal[l][1]) };
  let best = null;
  for (const lag of o.field && o.taps > 1 ? [0] : [-1, 0, 1]) {          // taps a symbol apart cannot shift the samples: take them where they work best
    const w = dsSolve(o, x, want, lag), { snr, ber, isi, noise, re, im } = dsJudge(o, x, w, lag, sent);
    if (!best || snr > best.snr) best = { w, lag, snr, ber, isi, noise, ...o.qam ? { dots: Array.from({ length: 3000 }, (_, k) => [re[k], im[k]]) } : {} };
  }
  return best;
}, 600);
const dsRxOf = o => ({ ...dsLink(o), taps: o.taps, snr: o.snr, quiet: o.quiet, complex: o.field && o.complex });
const dsRun = labMemo(o => { const rx = dsRxOf(o); return { o, rx, spread: rx.spread, ...dsReceive(rx) }; }, 600);
// Signal-to-noise ratio and error rate of the equalized symbols.
function dsJudge(o, x, w, lag, sent) {
  const rho = dsNoise({ field: o.field }), M = w.re.length, re = new Float64Array(DS_N), im = new Float64Array(DS_N);
  let gain = 0;                           // of the noise through the taps
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) gain += (w.re[i] * w.re[j] + w.im[i] * w.im[j]) * rho[Math.abs(i - j) * w.step / 2];
  const power = dsPower(o) * gain;
  for (let k = 0; k < DS_N; k++) [re[k], im[k]] = dsTap(w, x, DS_OSR * k + lag);
  if (o.qam) {
    const side = dsQamSide(o.qam), scale = Math.sqrt(3 / (2 * (o.qam - 1))), sigma = Math.sqrt(power);
    let dot = 0, left = 0, wrong = 0;
    for (let k = 0; k < DS_N; k++) dot += re[k] * sent[0][k] + im[k] * sent[1][k];
    dot /= DS_N;                          // the taps shrink the points a little: undo it
    for (const [v, a] of [[re, sent[0]], [im, sent[1]]]) for (let k = 0; k < DS_N; k++) {
      const e = (v[k] /= dot) - a[k], edge = Math.abs(a[k]) > (side - 1.5) * scale;
      left += e * e;
      wrong += (edge && a[k] > 0 ? 0 : eqTail((scale - e) / sigma * dot)) + (edge && a[k] < 0 ? 0 : eqTail((scale + e) / sigma * dot));
    }
    const isi = left / DS_N, noise = 2 * power / dot ** 2;
    return { re, im, isi, noise, snr: -labDb(isi + noise), ber: Math.min(.5, wrong / DS_N / Math.log2(o.qam)) };
  }
  // PAM4 is decided on the light's power, so a field is squared here, after the taps
  const spread = new Float64Array(DS_N).fill(power), y = re.slice();
  if (o.field) for (let k = 0; k < DS_N; k++) { y[k] = re[k] ** 2 + im[k] ** 2; spread[k] = 4 * y[k] * power; }
  const sum = [0, 0, 0, 0], count = [0, 0, 0, 0];
  let sy = 0, sa = 0, say = 0, noise = 0;
  for (let k = 0; k < DS_N; k++) { const l = sent[k], a = DS_LEVELS[l] - dsMean; sum[l] += y[k]; count[l]++; sy += y[k]; sa += a * a; say += a * y[k]; noise += spread[k]; }
  const g = say / sa, my = sy / DS_N, cuts = [0, 1, 2].map(l => (sum[l] / count[l] + sum[l + 1] / count[l + 1]) / 2);
  let left = 0, wrong = 0;
  for (let k = 0; k < DS_N; k++) {
    const l = sent[k], s = Math.sqrt(spread[k]);
    left += (y[k] - my - g * (DS_LEVELS[l] - dsMean)) ** 2;
    if (l < 3) wrong += eqTail((cuts[l] - y[k]) / s);
    if (l > 0) wrong += eqTail((y[k] - cuts[l - 1]) / s);
  }
  const unit = g * g * dsVar;
  return { re, im, isi: left / DS_N / unit, noise: noise / DS_N / unit, snr: labDb(unit * DS_N / (left + noise)), ber: Math.min(.5, wrong / DS_N / 2) };
}

// The equalized light over 256 symbols at LAB_OSR samples each, without its noise.
const DS_SINC = (() => { const up = LAB_OSR / DS_OSR; return Array.from({ length: up }, (_, p) => Array.from({ length: 16 }, (_, j) => { const t = j - 7 - p / up; return (t ? Math.sin(Math.PI * t) / (Math.PI * t) : 1) * Math.cos(Math.PI * t / 17) ** 2; })); })();
const dsEye = labMemo(o => {
  const { spread, alpha, qam, field } = o, { w } = dsReceive(o), x = dsDetect({ spread, alpha, qam, field }), n = 256 * DS_OSR, y = Array.from({ length: n + 16 }, (_, i) => dsTap(w, x, i - 7)), out = new Float64Array(256 * LAB_OSR);
  for (let i = 0; i < n; i++) DS_SINC.forEach((c, p) => {
    let a = 0, b = 0;
    for (let j = 0; j < 16; j++) { a += c[j] * y[i + j][0]; b += c[j] * y[i + j][1]; }
    out[i * DS_SINC.length + p] = field ? a * a + b * b : a;
  });
  return out;
}, 12);
// How the current follows the sent intensity at each frequency: [symbol rates, gain], as a photodiode sees it.
const dsSeen = labMemo(({ spread, alpha }) => {
  const launch = dsLaunch({ qam: 0, alpha }), a = launch.re.slice(), b = launch.im.slice(), got = dsDetect({ spread, alpha, qam: 0, field: false }), c = got.re.slice(), d = new Float64Array(DS_LEN), out = [], group = DS_N / 64;
  labFft(a, b, true);
  for (let k = 0; k < DS_LEN; k++) { a[k] = a[k] * a[k] + b[k] * b[k]; b[k] = 0; }
  labFft(a, b);
  labFft(c, d);
  for (let g = 0; g < 54; g++) {
    let top = 0, all = 0;
    for (let k = g * group + 1; k <= (g + 1) * group; k++) { top += (a[k] * c[k] + b[k] * d[k]) / dsGate(k / DS_N, false); all += a[k] ** 2 + b[k] ** 2; }
    out.push([(g + .5) / 64, top / all]);
  }
  return out;
}, 20);
// Response of the taps at `f` [symbol rates].
function dsTapGain(w, f) {
  const half = w.re.length >> 1;
  let a = 0, b = 0;
  for (let t = 0; t < w.re.length; t++) { const p = -2 * Math.PI * f * (t - half) * w.step / DS_OSR, c = Math.cos(p), s = Math.sin(p); a += w.re[t] * c - w.im[t] * s; b += w.re[t] * s + w.im[t] * c; }
  return [a, b];
}

// ---------------- the lab ----------------
const dsKm = v => `${v} km`, dsGbd = v => `${+(v / 1e9).toFixed(1)} GBd`, dsDb = v => `${labSign(v, 1)} dB`, dsHz = v => `${(v / 1e9).toFixed(1)} GHz`;
const DS_KNOBS = {
  nm: { label: "Wavelength", values: [1271, 1291, 1311, 1331, 1550], show: v => `${v} nm` },
  baud: { label: "Symbol rate", values: [26.5625e9, 53.125e9, 106.25e9], show: dsGbd },
  qam: { label: "Points in the constellation", values: [4, 16, 64], show: v => `${v}, ${Math.log2(v)} bits` },
  rate: { label: "Symbol rate", values: [26.5625e9, 212.5e9 / 6, 53.125e9, 106.25e9], show: dsGbd },
  alpha: { label: "Chirp α of the transmitter", values: labRange(-1.5, 1.5, 13), show: v => labSign(v, 2) },
  km: { label: "Fiber", values: [0, .6, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 40, 80], show: dsKm },
  field: { label: "Coherent receiver", values: [false, true] },
  complex: { label: "Complex taps", values: [false, true] },
  taps: { label: "FFE taps", values: [1, 3, 5, 9, 15, 31, 45, 65, 81, 97, 129], show: v => v === 1 ? "none" : `${v}` },
  quiet: { label: "Switch all noise off", values: [false, true] },
};
const DS_START = { nm: 1550, baud: 53.125e9, km: 0, alpha: 0, taps: 1, qam: 0, field: false, complex: false, quiet: false, snr: 22 };
// `rate` is the symbol rate of the last chapter, which offers other steps.
const dsPlay = ({ rate, ...o }) => dsRun(o.qam ? { ...o, baud: rate } : o);
const dsPass = r => r.ber <= (r.o.qam ? DS_FEC_QAM : DS_FEC);
const dsRxAt = (r, change) => dsReceive({ ...r.rx, ...change });
const dsAtKm = (r, km) => dsRxAt(r, { spread: dsLink({ ...r.o, km }).spread });
const dsBits = o => Math.log2(o.qam || 4) * o.baud;
const dsNullHz = r => dsNull(r.spread, r.rx.alpha) * r.o.baud;
const dsTexNum = (x, digits) => labSign(x, digits).replace("−", "-");
const dsTexErr = b => labErr(b).replace("×10", " × 10");

// Error rate against the fiber's length for this link with other settings, up to a spread of 2.4 symbols.
const dsReach = labMemo(({ sign, ...rx }) => labRange(0, 2.4, 17).map(s => [s, Math.max(1.2e-8, dsReceive({ ...rx, spread: +(sign * s).toFixed(6) }).ber)]));
const dsReachKm = (r, { baud = r.o.baud, ...change } = {}) => {
  const each = dsSpread({ ...r.o, baud, km: 1 }), { spread, ...rx } = r.rx;
  return dsReach({ ...rx, ...change, sign: Math.sign(each) }).map(([s, b]) => [s / Math.abs(each), b]);
};
const DS_ERRORS = { from: 1e-8, to: 1, log: true, ticks: labTens(-8, -6, -4, -2, 0), name: "Bit error rate" };
const dsNow = (x, r) => ({ x, y: Math.max(1.2e-8, r.ber), k: "ink", r: 6 });
const dsFigReach = (legend, lines) => ({ name: "Error rate by length", wide: true, legend: [...legend, ["ok", "error limit"], ["ink", "now"]],
  draw(svg, { now: r, tried }) {
    labPlot(svg, { x: { from: 0, to: 6.2, name: "Fiber (km)" }, y: DS_ERRORS, marks: [{ y: DS_FEC, k: "ok" }], lines: lines(r).map(([k, change]) => ({ at: dsReachKm(r, change), k, wide: true })),
      dots: [...[...tried].filter(t => t !== r).map(t => ({ ...dsNow(t.o.km, t), k: "ref", r: 3 })), dsNow(r.o.km, r)].filter(d => d.x <= 6.2) });
  } });
const dsFigEye = (name, change = {}, k = "a") => ({ name, canvas: true, draw(canvas, { now }) { const rx = { ...now.rx, ...change }; labDrawEye(canvas, dsEye(rx), dsReceive(rx).lag * LAB_OSR / DS_OSR, [-.12, 1.3], LAB_INKS[k], [], .16); } });
const dsFigGot = dsFigEye("Eye after the fiber"), dsFigSent = dsFigEye("Eye without fiber", { spread: 0 }, "ref"), dsFigPlain = dsFigEye("Eye without chirp", { alpha: 0 }, "ref"), dsFigChirped = dsFigEye("Eye with your chirp"), dsFigFfe = dsFigEye("Eye after the FFE"), dsFigPower = dsFigEye("Eye of the restored power");
const dsFigFade = { name: "What the photodiode sees of each frequency", legend: [["a", "simulated"], ["b", "formula"], ["ink", "half the symbol rate"]],
  draw(svg, { now: r }) {
    const { alpha } = r.rx, giga = r.o.baud / 1e9, f = labRange(0, .84, 170), line = a => f.map(x => [x * giga, Math.abs(dsFade(r.spread, x, a))]);
    labPlot(svg, { x: { from: 0, to: .84 * giga, name: "Frequency (GHz)" }, y: { from: 0, to: Math.max(1.3, Math.hypot(1, alpha) * 1.1), name: "Response" }, marks: [{ x: giga / 2, k: "ink" }],
      lines: [...alpha ? [{ at: line(0), k: "ref", dash: true }] : [], { at: line(alpha), k: "b", wide: true }], dots: dsSeen({ spread: r.rx.spread, alpha }).map(([x, g]) => ({ x: x * giga, y: Math.abs(g), k: "a", r: 2.5 })) });
  } };
const dsFigFadeChirp = { ...dsFigFade, legend: [...dsFigFade.legend, ["ref", "without chirp"]] };
// Light at the other sign of dispersion behaves like light with the other sign of chirp, so one sweep draws both.
const dsFigChirp = { name: "Error rate by chirp", legend: [["a", "this fiber"], ["ref", "dispersion of the other sign"], ["ok", "error limit"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const at = DS_KNOBS.alpha.values.map(alpha => [alpha, dsRxAt(r, { alpha }).ber]);
    labPlot(svg, { x: { from: -1.5, to: 1.5, ticks: [-1.5, -1, -.5, 0, .5, 1, 1.5], name: "Chirp α" }, y: DS_ERRORS, marks: [{ y: DS_FEC, k: "ok" }], lines: [{ at: at.map(([a, b]) => [-a, b]), k: "ref", dash: true }, { at, k: "a", wide: true }], dots: [dsNow(r.o.alpha, r)] });
  } };
const dsFigTaps = { name: "Taps of the FFE", wide: true, legend: [["a", "real part"], ["b", "imaginary part"]],
  draw(svg, { now: r }) {
    const { re, im } = r.w, half = re.length >> 1, top = Math.max(...re.map(Math.abs), ...im.map(Math.abs)), gap = r.w.step / DS_OSR, w = Math.max(2, half * gap + .5), at = (v, shift) => Array.from(v, (x, t) => [(t - half + shift) * gap, x / top]);
    labPlot(svg, { x: { from: -w, to: w, name: "Delay (symbols)" }, y: { from: -1.1, to: 1.1, name: "Weight, largest = 1" }, marks: [{ y: 0 }], stems: [{ at: at(re, 0), k: "a" }, ...r.rx.complex ? [{ at: at(im, .35), k: "b" }] : []] });
  } };
// The angle that the fiber gives each frequency, and the one that the taps add.
const dsFigTurn = { name: "Turn of each frequency", legend: [["b", "fiber"], ["a", "FFE"], ["ok", "sum"]],
  draw(svg, { now: r }) {
    const n = 161, mid = n >> 1, f = labRange(-.5, .5, n), fiber = f.map(x => dsTheta(r.spread, x)), taps = Array(n).fill(0), raw = f.map(x => { const [a, b] = dsTapGain(r.w, x); return Math.atan2(b, a); });
    for (const step of [1, -1]) for (let i = mid + step; i >= 0 && i < n; i += step) {      // whole turns, by what is expected from the last point
      const want = taps[i - step] - (r.rx.complex ? fiber[i] - fiber[i - step] : 0), v = raw[i] - raw[mid];
      taps[i] = v + 2 * Math.PI * Math.round((want - v) / 2 / Math.PI);
    }
    const y = Math.max(.6, Math.abs(r.spread) / 8 * 1.15), line = v => v.map((a, i) => [f[i] * r.o.baud / 1e9, a / 2 / Math.PI]);
    labPlot(svg, { x: { from: -r.o.baud / 2e9, to: r.o.baud / 2e9, name: "Distance from the laser's frequency (GHz)" }, y: { from: -y, to: y, name: "Turns" },
      lines: [{ at: line(fiber), k: "b", wide: true }, ...r.o.field ? [{ at: line(taps), k: "a", wide: true }, { at: line(taps.map((t, i) => t + fiber[i])), k: "ok" }] : []] });
  } };
const dsNeed = r => Math.max(1, Math.ceil(2.2 * Math.abs(r.spread)));
const dsFigCount = { name: "Signal-to-noise ratio by number of taps", legend: [["b", "this fiber"], ["ref", "half as long"], ["a", "estimate"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const of = spread => DS_KNOBS.taps.values.slice(1).map(taps => [taps, dsRxAt(r, { taps, spread: +spread.toFixed(6) }).snr]), need = dsNeed(r);
    labPlot(svg, { x: { from: 0, to: 132, name: "Taps" }, y: { from: -8, to: 24, name: "SNR (dB)" }, marks: [{ x: need, k: "a", text: `${need}` }], lines: [{ at: of(r.spread / 2), k: "ref", dash: true }, { at: of(r.spread), k: "b", wide: true }], dots: [{ x: r.o.taps, y: r.snr, k: "ink", r: 6 }] });
  } };
const dsQamIdeal = m => { const n = dsQamSide(m), at = dsQam(m); return Array.from({ length: m }, (_, i) => [at(i % n), at(i / n | 0)]); };
const dsLuck = [labNormals(3000, 21), labNormals(3000, 22)];
const dsFigCloud = { name: "Constellation after the FFE", canvas: true,
  draw(canvas, { now: r }) { const s = Math.sqrt(r.noise / 2); labCloud(canvas, [{ at: r.dots.map(([x, y], k) => [x + s * dsLuck[0][k], y + s * dsLuck[1][k]]), k: "a", alpha: .4 }], { span: 1.6, ideal: dsQamIdeal(r.o.qam) }); } };
// Power of one Gaussian pulse, 0.6 symbols wide, after the fiber. The field exp(-a t^2) stays Gaussian, so this is exact.
const dsPulse = spread => {
  const a = 2 * Math.LN2 / .6 ** 2, grow = 1 + (a * spread / Math.PI) ** 2;
  return labRange(-8, 8, 513).map(t => [t, Math.exp(-2 * a * t * t / grow) / Math.sqrt(grow)]);
};

const DS_CHAPTERS = [
  {
    name: "Colors drift apart", start: { ...DS_START, km: 10 }, knobs: ["nm", "km"],
    text: `Glass carries different wavelengths at different speeds. A modulated laser is never one wavelength: its data spreads it over a band about as wide as the symbol rate. After enough fiber, the two edges of that band arrive at
      different times.`,
    math: ({ now: r }) => String.raw`<p>In standard fiber the dispersion is</p>
      $$D(\lambda)=\tfrac{S_0}{4}\Big(\lambda-\tfrac{\lambda_0^4}{\lambda^3}\Big)=${dsTexNum(dsD(r.o.nm), 1)}\ \tfrac{\text{ps}}{\text{nm km}}$$
      <p>It is zero at $\lambda_0=1310\ \text{nm}$. A band as wide as the symbol rate $R_s$ covers</p>
      $$\Delta\lambda=\tfrac{\lambda^2}{c}R_s=${((r.o.nm * 1e-9) ** 2 / DS_C * r.o.baud * 1e9).toFixed(2)}\ \text{nm}$$
      <p>and its edges drift apart by $D L\,\Delta\lambda$. In symbols, that is the spread</p>
      $$S=\frac{D L\lambda^2}{c}R_s^2=${dsTexNum(r.spread, 2)}$$
      <p>The whole lab turns on this number.</p>`,
    derive: String.raw`<h4>The curve D(λ)</h4>
      <p>Fit the delay per length with a standard form, and differentiate:</p>
      $$\begin{aligned}\tau(\lambda)&=A+B\lambda^2+C\lambda^{-2}\\D=\tfrac{d\tau}{d\lambda}&=2B\lambda-2C\lambda^{-3}\end{aligned}$$
      <p>$D=0$ at $\lambda_0$ gives $C=B\lambda_0^4$. The slope there is $S_0=2B+6B=8B$. Put both in:</p>
      $$D=\tfrac{S_0}{4}\Big(\lambda-\tfrac{\lambda_0^4}{\lambda^3}\Big)$$
      <h4>The fiber as a filter</h4>
      <p>Light at $\omega$ from the carrier collects the phase $-\beta(\omega)L$, with</p>
      $$\beta=\beta_0+\beta_1\omega+\tfrac12\beta_2\omega^2$$
      <p>$\beta_0$ is a constant phase and $\beta_1$ a plain delay. Drop both:</p>
      $$H=e^{-j\beta_2L\omega^2/2}$$
      <p>The delay per length is $d\beta/d\omega$, and $\omega=2\pi c/\lambda$, so</p>
      $$D=\beta_2\frac{d\omega}{d\lambda}=-\frac{2\pi c}{\lambda^2}\beta_2$$
      <p>Solve for $\beta_2$, and count frequency in symbol rates, $\omega=2\pi fR_s$:</p>
      $$\begin{aligned}-\tfrac12\beta_2L\omega^2&=\frac{D\lambda^2L}{4\pi c}\,4\pi^2f^2R_s^2\\&=\pi S f^2\end{aligned}$$
      $$H(f)=e^{j\pi Sf^2},\quad S=\frac{DL\lambda^2}{c}R_s^2$$
      <h4>Why S is the spread</h4>
      <p>A phase $\varphi(f)$ delays by $-\varphi'/2\pi$, in symbols:</p>
      $$\tau(f)=-\frac{1}{2\pi}\frac{d(\pi Sf^2)}{df}=-Sf$$
      <p>Frequencies one symbol rate apart arrive $|S|$ symbols apart.</p>
      <h4>The pulse in the plot</h4>
      <p>Send $E=e^{-at^2}$. Its power has half its peak at $t=\pm w/2$ if</p>
      $$a=\frac{2\ln2}{w^2},\quad w=0.6$$
      <p>Its spectrum, times the fiber, is still a Gaussian:</p>
      $$e^{-\pi^2f^2/a}\,e^{j\pi Sf^2}=e^{-\pi^2f^2/a'}$$
      $$\frac1{a'}=\frac1a-\frac{jS}{\pi}$$
      <p>Transform back:</p>
      $$E=\sqrt{\tfrac{a'}{a}}\,e^{-a't^2},\quad\frac{a'}{a}=\frac{1}{1-jaS/\pi}$$
      <p>With $G=1+(aS/\pi)^2$, $|a'/a|=1/\sqrt G$ and $\text{Re}\,a'=a/G$:</p>
      $$|E|^2=\frac{1}{\sqrt G}\,e^{-2at^2/G}$$
      <p>The pulse gets $\sqrt G$ times wider and lower. Its energy stays.</p>`,
    ask: "Find a wavelength that carries 53 GBd over 10 km or more without smearing its symbols.",
    goal({ now: r, tried }) {
      const ok = r.o.km >= 10 && Math.abs(r.spread) < .15;
      return [ok, ok ? "Near 1310 nm the pulse survives, which is why short links use the O band. But at 1550 nm fiber loses about half as much power per kilometer, and amplifiers work best there. So long fiber plants run at 1550 nm and must live with the dispersion."
        : tried.size > 1 ? r.o.km < 10 ? "The plant is at least 10 km long." : `The edges still arrive ${Math.abs(r.spread).toFixed(1)} symbols apart.` : ""];
    },
    figs: [{ name: "Dispersion of standard fiber", legend: [["b", "D"], ["ink", "your laser"]],
      draw(svg, { now: r }) { labPlot(svg, { x: { from: 1250, to: 1600, name: "Wavelength (nm)" }, y: { from: -8, to: 22, name: "D (ps/nm/km)" }, marks: [{ y: 0 }], lines: [{ at: labRange(1250, 1600, 60).map(x => [x, dsD(x)]), k: "b", wide: true }], dots: [{ x: r.o.nm, y: dsD(r.o.nm), k: "ink", r: 6, text: labSign(dsD(r.o.nm), 1) }] }); } },
    { name: "One pulse of light", legend: [["ref", "sent"], ["a", "received"]],
      draw(svg, { now: r }) { labPlot(svg, { x: { from: -8, to: 8, name: "Time (symbols)" }, y: { from: 0, to: 1.1, name: "Power" }, bands: [{ x: [-.5, .5], k: "ref" }], lines: [{ at: dsPulse(0), k: "ref", dash: true }, { at: dsPulse(r.rx.spread), k: "a", wide: true }] }); } }],
  },
  {
    name: "The eye closes", start: { ...DS_START, km: 6 }, knobs: ["km"],
    text: "Here is a 106 Gb/s PAM4 link at 1550 nm. The modulator adds no chirp, the receiver has no equalizer, and the light arrives equally strong at every length. Dispersion is the only thing the fiber adds.",
    math: ({ now: r }) => String.raw`<p>The fiber turns each frequency $\omega$ of the light by its own angle:</p>
      $$H(\omega)=e^{-j\beta_2L\,\omega^2/2},\quad\beta_2=-\frac{D\lambda^2}{2\pi c}$$
      <p>No power is lost, because $|H|=1$. Only the timing of the frequencies changes, and neighboring symbols interfere where they overlap.</p>
      $$S=${dsTexNum(r.spread, 2)}\ \text{symbols}$$
      <p>At the decisions, interference is ${(100 * Math.sqrt(r.isi)).toFixed(0)}% of the signal and noise is ${(100 * Math.sqrt(r.noise)).toFixed(0)}%.</p>
      <p>More light lowers the noise but not the interference, which grows with it. From 3.5 km on, interference alone breaks this link.</p>`,
    derive: String.raw`<h4>No power is lost</h4>
      <p>Power is the same in time and in frequency, and $|H|=1$:</p>
      $$\int|E_\text{out}|^2dt=\int|H\hat E|^2df=\int|E|^2dt$$
      <h4>From samples to errors</h4>
      <p>A sample is the sent level $P_k$, interference $e_k$ and noise $n_k$:</p>
      $$y_k=g\,P_k+e_k+n_k$$
      $$\text{SNR}=\frac{g^2\,\overline{(P_k-\bar P)^2}}{\overline{e_k^2}+\sigma^2}$$
      <p>Gaussian noise crosses a threshold at distance $d$ with probability</p>
      $$Q\Big(\frac d\sigma\Big)=\int_{d/\sigma}^\infty\frac{e^{-x^2/2}}{\sqrt{2\pi}}\,dx$$
      <p>The lab adds this up for every simulated symbol and each threshold $c$ next to its level. The distance $d_{k,c}$ is negative if interference has already pushed the sample across. With Gray coding, one wrong step is one wrong bit of two:</p>
      $$\text{BER}=\frac{1}{2N}\sum_k\sum_{c}Q\Big(\frac{d_{k,c}}{\sigma}\Big)$$
      <h4>The SNR that this needs</h4>
      <p>Take four levels at $\pm d$ and $\pm3d$. Their power is $5d^2$, and a symbol has $\tfrac32$ thresholds beside it on average:</p>
      $$\text{BER}\approx\tfrac34\,Q\Big(\sqrt{\text{SNR}/5}\Big)$$
      <p>For $2.4\times10^{-4}$ that is 17.7 dB. The simulated links need about 17.5 dB, because their interference is bounded and Gaussian noise is not.</p>`,
    ask: "Find the longest fiber that keeps the error rate below 2.4×10⁻⁴, the limit of the usual error correction.",
    goal: ({ now: r, tried }) => [r.o.km === 2.5, r.o.km === 2.5 ? `${labErr(r.ber)} at 2.5 km. One step further it is ${labErr(dsAtKm(r, 3).ber)}, and at 4 km ${labErr(dsAtKm(r, 4).ber)}. Dispersion does not fade a link out. It is a wall.` : tried.size > 1 ? dsPass(r) ? "That works. It can go further." : `${labErr(r.ber)} is too many.` : ""],
    figs: [dsFigSent, dsFigGot, dsFigReach([["a", "simulated"]], () => [["a"]])],
  },
  {
    name: "Twice as fast, a quarter as far", start: { ...DS_START, km: 2.5, baud: 106.25e9 }, knobs: ["baud", "km"],
    text: "Double the symbol rate and two things happen. The band gets twice as wide, so its edges drift twice as far apart. And each symbol has half the time.",
    math: ({ now: r }) => String.raw`<p>Both factors are in the spread:</p>
      $$S=\frac{D\lambda^2}{c}\,L\,R_s^2=${dsTexNum(r.spread, 2)}$$
      <p>Links with equal $S$ suffer equally. This one, PAM4 without help, tolerates about $S=1$, so</p>
      $$L_\text{max}\approx\frac{c}{D\lambda^2R_s^2}=${(1 / dsSpread({ ...r.o, km: 1 })).toFixed(1)}\ \text{km}$$
      <p>With each doubling, a 10 km link becomes a 2.5 km link and then a 600 m link.</p>`,
    derive: String.raw`<h4>One factor from the band</h4>
      <p>From $f=c/\lambda$, a band of $R_s$ covers</p>
      $$\Delta\lambda=\frac{\lambda^2}{c}R_s$$
      <p>Its edges drift apart by</p>
      $$\Delta t=DL\,\Delta\lambda=\frac{DL\lambda^2}{c}R_s$$
      <h4>One from the symbol</h4>
      <p>A symbol lasts $T=1/R_s$. Counted in symbols:</p>
      $$S=\frac{\Delta t}{T}=\frac{DL\lambda^2}{c}R_s^2$$
      <h4>Why only S counts</h4>
      <p>Measure time in symbols and frequency in symbol rates. The data then look the same at any rate, and the fiber is</p>
      $$H(f)=e^{j\pi Sf^2}$$
      <p>The receiver's bandwidth here grows with the symbol rate, and its signal-to-noise ratio is fixed. So $S$ is all that is left, and one $S_\text{max}$ gives</p>
      $$L_\text{max}=\frac{c\,S_\text{max}}{D\lambda^2R_s^2}\;\propto\;\frac1{R_s^2}$$`,
    ask: "How far does 106 GBd reach? Find its longest fiber.",
    goal({ now: r, tried }) {
      const ok = r.o.baud === 106.25e9 && r.o.km === .6;
      return [ok, ok ? "600 m, about a quarter of the 2.5 km at 53 GBd. Drawn against the spread, all three rates fall on one curve." : tried.size > 1 ? r.o.baud !== 106.25e9 ? "Now do this at 106 GBd." : dsPass(r) ? "It can go further." : `${labErr(r.ber)} is too many.` : ""];
    },
    figs: [dsFigGot, { name: "Error rate by spread", legend: [["d", "every rate"], ["ink", "now"]],
      draw(svg, { now: r }) { labPlot(svg, { x: { from: 0, to: 2.5, name: "Spread S (symbols)" }, y: DS_ERRORS, marks: [{ y: DS_FEC, k: "ok" }], lines: [{ at: dsReachKm(r).map(([x, b]) => [x * dsSpread({ ...r.o, km: 1 }), b]), k: "d", wide: true }], dots: r.spread < 2.5 ? [dsNow(r.spread, r)] : [] }); } },
    { name: "Error rate by length", wide: true, legend: [["b", "106.3"], ["a", "53.1"], ["c", "26.6 GBd"], ["ok", "error limit"], ["ink", "now"]],
      draw(svg, { now: r }) { labPlot(svg, { x: { from: .3, to: 25, log: true, ticks: [.5, 1, 2, 5, 10, 20], name: "Fiber (km)" }, y: DS_ERRORS, marks: [{ y: DS_FEC, k: "ok" }], lines: DS_KNOBS.baud.values.map((baud, i) => ({ at: dsReachKm(r, { baud }).slice(1), k: "cab"[i], wide: true })), dots: r.o.km && r.o.km <= 25 ? [dsNow(r.o.km, r)] : [] }); } }],
  },
  {
    name: "Frequency nulls", start: { ...DS_START, km: 2.5 }, knobs: ["km"],
    text: "The fiber removes nothing, but the photodiode does. It measures power, which comes from the beat of the laser's line with the data on each side of it. The fiber turns the two sides against that line. At some frequency the two beats cancel.",
    math: ({ now: r }) => String.raw`<p>Modulation at $f$ makes sidebands at $\pm f$. Both turn by</p>
      $$\theta=\frac{\pi D L\lambda^2f^2}{c}$$
      <p>The photodiode adds their beats, and for small modulation</p>
      $$\frac{I(f)}{P(f)}=\cos\theta$$
      <p>At $\theta=90^\circ$ all of the intensity modulation has become phase modulation, which a photodiode cannot see. The first null is at</p>
      $$f_0=\sqrt{\frac{c}{2D L\lambda^2}}=${r.o.km ? (dsNullHz(r) / 1e9).toFixed(1) + "\\ \\text{GHz}" : "\\infty"}$$
      <p>Past it the response is negative: those frequencies arrive upside down.</p>`,
    derive: String.raw`<h4>Two sidebands</h4>
      <p>Modulate the power weakly, by $m$ at frequency $f$:</p>
      $$P=P_0\,(1+m\cos2\pi ft)$$
      <p>The field is its square root, a carrier and two sidebands:</p>
      $$\begin{aligned}E&\approx\sqrt{P_0}\,\big(1+\tfrac m2\cos2\pi ft\big)\\&=\sqrt{P_0}\,\big(1+\tfrac m4e^{j2\pi ft}+\tfrac m4e^{-j2\pi ft}\big)\end{aligned}$$
      <h4>Through the fiber</h4>
      <p>$H=e^{j\pi Sf^2}$ is the same at $+f$ and $-f$. Both turn by $\theta=\pi Sf^2$, and the carrier does not:</p>
      $$E\to\sqrt{P_0}\,\big(1+\tfrac m2e^{j\theta}\cos2\pi ft\big)$$
      <h4>In the photodiode</h4>
      <p>Use $|1+z|^2\approx1+2\,\text{Re}\,z$ for small $z$:</p>
      $$I\approx P_0\,\big(1+m\cos\theta\cos2\pi ft\big)$$
      <p>The modulation is multiplied by $\cos\theta$.</p>
      <h4>The first null</h4>
      <p>$\cos\theta=0$ first at $\theta=\pi/2$:</p>
      $$\pi|S|f^2=\tfrac\pi2\;\Rightarrow\;f=\frac{1}{\sqrt{2|S|}}$$
      <p>Times $R_s$, with $S$ written out, this is $f_0$. The symbol rate cancels. The null is at half of it when $S=2$.</p>`,
    ask: "Data at this rate needs the frequencies up to 26.6 GHz, half its symbol rate. How much fiber puts the first null right there?",
    goal: ({ now: r, tried }) => [r.o.km === 5, r.o.km === 5 ? `${dsHz(dsNullHz(r))} at 5 km. The simulated link follows the formula closely. Remember this null, because every equalizer behind the photodiode will meet it.` : tried.size > 1 && r.o.km ? `The null is at ${dsHz(dsNullHz(r))}.` : ""],
    figs: [dsFigFade, dsFigGot],
  },
  {
    name: "Chirp that helps", start: { ...DS_START, km: 4 }, knobs: ["alpha"],
    text: `Many transmitters also shift the light's phase while they change its power. A phase that moves is a change of frequency, so each edge of the data gets its own color. This is chirp. At 1550 nm, higher frequencies travel faster. A transmitter
      that makes its rising edges redder and its falling edges bluer squeezes the pulses before the fiber stretches them.`,
    math: ({ now: r }) => String.raw`<p>The chirp parameter compares phase and power:</p>
      $$\alpha=2P\,\frac{d\phi}{dP}=${dsTexNum(r.o.alpha, 2)}$$
      <p>A balanced Mach-Zehnder modulator has $\alpha=0$. Driven on one arm only, it has $+1$ or $-1$. The response behind the photodiode becomes</p>
      $$\begin{aligned}&\cos\theta-\alpha\sin\theta\\&=\sqrt{1+\alpha^2}\,\cos(\theta+\arctan\alpha)\end{aligned}$$
      <p>The first null moves from $\theta=90^\circ$ to $${(90 - Math.atan(r.o.alpha) * 180 / Math.PI).toFixed(0)}^\circ$:</p>
      $$f_0=${(dsNullHz(r) / 1e9).toFixed(1)}\ \text{GHz}$$`,
    derive: String.raw`<h4>Where α = ±1 comes from</h4>
      <p>A Mach-Zehnder modulator adds two arms with phases $\phi_1$ and $\phi_2$:</p>
      $$\tfrac12\big(e^{j\phi_1}+e^{j\phi_2}\big)=\cos\tfrac{\phi_1-\phi_2}{2}\;e^{j(\phi_1+\phi_2)/2}$$
      <p>Driven in opposite directions, the phase stays and $\alpha=0$. Drive only $\phi_1=2u$:</p>
      $$P=\cos^2u,\quad\phi=u$$
      <p>At half power, $u=\pi/4$ and $dP/du=-\sin2u=-1$:</p>
      $$\alpha=2P\frac{d\phi/du}{dP/du}=2\cdot\tfrac12\cdot\frac{1}{-1}=-1$$
      <p>On the other slope it is $+1$.</p>
      <h4>The response with chirp</h4>
      <p>For weak modulation, $d\phi=\tfrac\alpha2\,dP/P$ gives</p>
      $$\phi=\tfrac\alpha2\,m\cos2\pi ft$$
      <p>Power and phase together:</p>
      $$E\approx\sqrt{P_0}\,\big(1+\tfrac m2(1+j\alpha)\cos2\pi ft\big)$$
      <p>The fiber turns the sidebands by $\theta$, and the photodiode keeps the real part:</p>
      $$\begin{aligned}\frac{I(f)}{P(f)}&=\text{Re}\big[(1+j\alpha)\,e^{j\theta}\big]\\&=\cos\theta-\alpha\sin\theta\end{aligned}$$
      <h4>The null moves</h4>
      <p>Write $1+j\alpha=\sqrt{1+\alpha^2}\,e^{j\arctan\alpha}$:</p>
      $$\sqrt{1+\alpha^2}\,\cos(\theta+\arctan\alpha)$$
      <p>This is zero at $\theta=90^\circ-\arctan\alpha$. A negative $\alpha$ moves the null to a higher frequency.</p>`,
    ask: "This link is 4 km long and fails. Leave the receiver alone and repair it with chirp.",
    goal: ({ now: r, tried }) => [dsPass(r), dsPass(r) ? `${labErr(r.ber)}, down from ${labErr(dsRxAt(r, { alpha: 0 }).ber)}. On the way, the fiber turns some of the phase modulation into power, and that fills in what it took.`
      : tried.size > 1 ? r.o.alpha > 0 ? "Worse. This sign stretches the pulses even faster." : r.o.alpha < -.75 ? `${labErr(r.ber)}. That is too much chirp for this distance.` : `${labErr(r.ber)}.` : ""],
    figs: [dsFigPlain, dsFigChirped, dsFigFadeChirp, dsFigChirp],
  },
  {
    name: "Chirp that hurts", start: { ...DS_START, nm: 1271, baud: 106.25e9, km: 6, alpha: -.5 }, knobs: ["alpha"],
    text: "You reuse that transmitter setting in another product: 106 GBd at 1271 nm over 6 km, one lane of a four-wavelength O band link. Below 1310 nm the dispersion has the other sign. Higher frequencies now travel slower.",
    math: ({ now: r }) => String.raw`<p>At 1271 nm</p>
      $$\begin{aligned}D&=${dsTexNum(dsD(r.o.nm), 1)}\ \tfrac{\text{ps}}{\text{nm km}}\\S&=${dsTexNum(r.spread, 2)}\end{aligned}$$
      <p>so $\theta$ is negative, and in</p>
      $$\cos\theta-\alpha\sin\theta$$
      <p>the second term changes sign. Only the product counts:</p>
      $$\begin{aligned}\alpha\,D&\lt0\quad\text{can help}\\\alpha\,D&\gt0\quad\text{hurts}\end{aligned}$$
      <p>Here $\alpha D=${dsTexNum(r.o.alpha * dsD(r.o.nm), 1)}$.</p>
      <p>Directly modulated lasers have $\alpha$ of about $+2$ to $+5$. That is why they struggle at 1550 nm.</p>`,
    derive: String.raw`<h4>Why only the product counts</h4>
      <p>Take the complex conjugate of the light everywhere. The power is the same, but each phase changes sign:</p>
      $$|E^*|^2=|E|^2,\quad\alpha\to-\alpha$$
      <p>The spectrum of $E^*$ is $\hat E^*(-f)$. After the fiber:</p>
      $$\big[H(-f)\,\hat E(-f)\big]^*=e^{-j\pi Sf^2}\,\hat E^*(-f)$$
      <p>That is the light with $-\alpha$ after a fiber with $-S$. Both give the same current:</p>
      $$I(S,\alpha)=I(-S,-\alpha)$$
      <p>This holds for any modulation, not only for a weak one. So 1271 nm with $\alpha$ acts like a longer wavelength with $-\alpha$.</p>
      <h4>The null below 1310 nm</h4>
      <p>With $\theta=-|\theta|$:</p>
      $$\cos|\theta|+\alpha\sin|\theta|=0$$
      $$|\theta|=90^\circ+\arctan\alpha$$
      <p>Now a positive $\alpha$ moves the null up.</p>`,
    ask: "Find the chirp that this wavelength needs.",
    goal: ({ now: r, tried }) => [dsPass(r), dsPass(r) ? `${labErr(r.ber)}. With α = −0.5 it was ${labErr(dsRxAt(r, { alpha: -.5 }).ber)}, worse than the ${labErr(dsRxAt(r, { alpha: 0 }).ber)} without chirp. A link with lanes on both sides of 1310 nm wants a different chirp in each.` : tried.size > 1 ? `${labErr(r.ber)}.` + (r.o.alpha < 0 ? " Still the wrong direction." : "") : ""],
    figs: [dsFigPlain, dsFigChirped, dsFigFadeChirp, dsFigChirp],
  },
  {
    name: "Chirp for one distance", start: { ...DS_START, km: 4, alpha: -.5 }, knobs: ["alpha", "km"],
    text: "Chirp gives the pulses a head start in the opposite direction. It is a fixed amount, while the fiber's dispersion grows with every kilometer. Back at 1550 nm and 53 GBd, see how far chirp can take you.",
    math: ({ now: r }) => String.raw`<p>With chirp, the first null comes at</p>
      $$\theta=90^\circ-\arctan\alpha$$
      <p>which never exceeds 180°, so more chirp buys less and less. It also lifts some frequencies by up to</p>
      $$\sqrt{1+\alpha^2}=${Math.hypot(1, r.o.alpha).toFixed(2)}$$
      <p>After a short fiber that peak lies in the signal's band and distorts it.</p>
      <p>The error rate of this transmitter is ${dsTexErr(dsAtKm(r, 2).ber)} at 2 km and ${dsTexErr(dsAtKm(r, 5).ber)} at 5 km.</p>`,
    derive: String.raw`<h4>The length for a given null</h4>
      <p>Put the null at half the symbol rate, $f=\tfrac12$:</p>
      $$\theta=\pi S\big(\tfrac12\big)^2=\tfrac\pi2-\arctan\alpha$$
      $$S=2-\frac4\pi\arctan\alpha$$
      <p>This gives $S=2$ for $\alpha=0$ and $S=3$ for $\alpha=-1$. No chirp gets beyond $S=4$.</p>
      <h4>The peak before it</h4>
      <p>The response is largest where its slope is zero:</p>
      $$\frac{d}{d\theta}(\cos\theta-\alpha\sin\theta)=0\;\Rightarrow\;\tan\theta=-\alpha$$
      <p>There it is $\sqrt{1+\alpha^2}$. For $\alpha\lt0$ this lies at</p>
      $$f=\sqrt{\frac{\arctan|\alpha|}{\pi S}}$$
      <p>A shorter fiber moves the peak up in frequency. The whole band is flat only without fiber, where $\theta=0$.</p>`,
    ask: "Find the longest fiber that any chirp can carry below the error limit.",
    goal({ now: r, tried }) {
      const ok = dsPass(r) && r.o.km >= 5;
      return [ok, ok ? `${r.o.km} km with α = ${labSign(r.o.alpha, 0)}, twice the reach without chirp. But the same transmitter fails at 2 km, with ${labErr(dsAtKm(r, 2).ber)}. Chirp has to be matched to the distance, and it cannot remove the dispersion.` : tried.size > 1 ? dsPass(r) ? "That works. Go further." : `${labErr(r.ber)}.` : ""];
    },
    figs: [dsFigFadeChirp, dsFigGot, dsFigReach([["ref", "α = 0"], ["a", "α = −0.5"], ["b", "α = −1"]], () => [["ref", { alpha: 0 }], ["a", { alpha: -.5 }], ["b", { alpha: -1 }]])],
  },
  {
    name: "Adding Rx FFE", start: { ...DS_START, km: 3.5 }, knobs: ["taps", "km"],
    text: "Take the chirp away again and work at the receiver. A standard feed-forward equalizer (FFE) adds delayed copies of the photodiode's current, each with its own weight. It undoes the slow filters of cables and circuits well.",
    math: ({ now: r }) => String.raw`<p>With $M=${r.o.taps}$ taps, one symbol or unit interval (UI) apart:</p>
      $$y_k=\sum_{m}w_m\,I\big((k-m)\,T\big)$$
      <p>The weights are real, because the current is. They are chosen to minimize</p>
      $$\overline{(y_k-P_k)^2}$$
      <p>To restore the signal, the FFE must amplify what the photodiode lost. Up to half the symbol rate:</p>
      $$W(f)\approx\frac1{\cos\theta(f)}$$
      <p>Above that $W$ repeats, because one sample per UI cannot tell $f$ from $R_s-f$.</p>
      <p>${r.o.km ? `The first null is at ${dsHz(dsNullHz(r))}.` : "Without fiber there is no null."} Beside a null, $W$ amplifies noise. In the null itself there is nothing to amplify.</p>`,
    derive: String.raw`<h4>The best weights</h4>
      <p>Collect the current at the $M$ taps in a vector $\mathbf x_k$, with the averages removed. Noise of covariance $\mathbf N$ comes on top. The mean squared error is</p>
      $$J=\overline{(\mathbf w^T\mathbf x_k-P_k)^2}+\mathbf w^T\mathbf N\mathbf w$$
      <p>Set its derivative to zero:</p>
      $$\tfrac12\frac{\partial J}{\partial\mathbf w}=\overline{\mathbf x_k(\mathbf x_k^T\mathbf w-P_k)}+\mathbf N\mathbf w=0$$
      $$\big(\overline{\mathbf x_k\mathbf x_k^T}+\mathbf N\big)\,\mathbf w=\overline{\mathbf x_kP_k}$$
      <p>The lab solves these $M$ equations.</p>
      <h4>The same per frequency</h4>
      <p>Samples one UI apart add up all frequencies that differ by $R_s$. In symbol rates, with $G$ for the pulse and the receiver:</p>
      $$C(f)=\sum_n G(f-n)\cos\theta(f-n)$$
      <p>With many taps, each frequency has its own error:</p>
      $$|WC-1|^2\,\sigma_P^2+|W|^2\,\sigma_n^2$$
      <p>It is smallest for</p>
      $$W=\frac{C^*}{|C|^2+\sigma_n^2/\sigma_P^2}$$
      <p>With little noise and little overlap, $W\approx1/C\approx1/\cos\theta$ where $G\approx1$. In a null, $C=0$ and so $W=0$: amplifying would only add noise.</p>`,
    ask: "Extend the reach to 3.5 km with the FFE. Then go to 5 km and try to repair that with 31 taps or more.",
    goal({ now: r, tried }) {
      const near = [...tried].some(t => t.o.km === 3.5 && dsPass(t)), five = [...tried].some(t => t.o.km === 5 && t.o.taps >= 31);
      return [near && five, near && five ? `The FFE turned 2.5 km into 3.5 km, and a few taps were enough. But at 5 km even 129 taps leave ${labErr(dsReceive(dsRxOf({ ...r.o, km: 5, taps: 129 })).ber)}, because the null sits right at half the symbol rate, the worst place. At 6 km it has moved on and the FFE does better, but the link still fails.` : near ? r.o.km === 5 ? "Give it more taps." : "3.5 km works. Now try 5 km." : tried.size > 1 ? `${labErr(r.ber)}.` : ""];
    },
    figs: [{ name: "Gain at each frequency", legend: [["b", "fiber and photodiode"], ["a", "FFE"], ["ok", "together"], ["ink", "half the symbol rate"]],
      draw(svg, { now: r }) {
        const giga = r.o.baud / 1e9, f = labRange(0, .8, 160), sees = x => dsFade(r.spread, x, 0) * dsGate(x, false), taps = x => Math.hypot(...dsTapGain(r.w, x)), line = gain => f.map(x => [x * giga, labDb(gain(x) ** 2 + 1e-9)]);
        labPlot(svg, { x: { from: 0, to: .8 * giga, name: "Frequency (GHz)" }, y: { from: -30, to: 20, name: "Gain (dB)" }, marks: [{ x: giga / 2, k: "ink" }], lines: [{ at: line(sees), k: "b", wide: true }, ...r.o.taps > 1 ? [{ at: line(taps), k: "a", wide: true }, { at: line(x => sees(x) * taps(x)), k: "ok" }] : []] });
      } }, dsFigFfe, dsFigReach([["ref", "no FFE"], ["a", "your FFE"]], () => [["ref", { taps: 1 }], ["a"]])],
  },
  {
    name: "What no FFE can undo", start: { ...DS_START, km: 20, taps: 31 }, knobs: ["taps", "quiet"],
    text: "Now 20 km, still short for a long fiber plant. Give the FFE every advantage: all the taps you have, and a receiver without any noise at all.",
    math: ({ now: r }) => String.raw`<p>Let $E_0$ be the average field and $e$ the data on it. The fiber $h$ acts on the field, and the photodiode squares the result:</p>
      $$\begin{aligned}I&=|E_0+h*e|^2\\&=E_0^2+\underbrace{2E_0\,\text{Re}(h*e)}_{\text{filtered data}}+\underbrace{|h*e|^2}_{\text{products}}\end{aligned}$$
      <p>The first part has ${Math.floor(Math.abs(r.spread) / 4 + .5)} nulls below half the symbol rate. The second part multiplies symbols with each other, and no sum of delayed currents takes a product apart.</p>
      <p>Left at the decisions, relative to the signal:</p>
      $$\begin{aligned}\text{noise}&:\;${(100 * Math.sqrt(r.noise)).toFixed(0)}\%\\\text{interference}&:\;${(100 * Math.sqrt(r.isi)).toFixed(0)}\%\end{aligned}$$`,
    derive: String.raw`<h4>The current's spectrum</h4>
      <p>$I=EE^*$ pairs all frequencies of the field that differ by $f$. Without fiber:</p>
      $$\hat I(f)=\int\hat E(\nu+f)\,\hat E^*(\nu)\,d\nu$$
      <p>The fiber multiplies each pair by</p>
      $$H(\nu+f)H^*(\nu)=e^{j\pi S[(\nu+f)^2-\nu^2]}$$
      <p>The square expands to $f^2+2f\nu$:</p>
      $$\begin{aligned}\hat I(f)=\;&e^{j\pi Sf^2}\int\hat E(\nu+f)\\&\cdot\hat E^*(\nu)\,e^{j2\pi Sf\nu}\,d\nu\end{aligned}$$
      <h4>Why no filter undoes this</h4>
      <p>The last factor depends on $\nu$. It stays inside the integral and weights each pair differently. An FFE only multiplies the finished sum:</p>
      $$W(f)\,\hat I(f)$$
      <p>No $W(f)$ reaches inside. That is why the error stays without noise.</p>
      <h4>The part that acts like a filter</h4>
      <p>The laser's line sits at $\nu=0$. The pairs that contain it, $\nu=0$ and $\nu=-f$, have the factors</p>
      $$e^{j\pi Sf^2}\quad\text{and}\quad e^{-j\pi Sf^2}$$
      <p>For $\alpha=0$ they weigh the same and add up to $2\cos\pi Sf^2$, the fade with its nulls. All other pairs are the products.</p>`,
    ask: "Use all 129 taps and switch the noise off. Why does the link still fail?",
    answers: [
      ["The FFE needs more taps", ({ now: r }) => r.o.taps < 129 ? "Try the largest number." : `129 taps reach ${dsRxAt(r, { quiet: true }).snr.toFixed(0)} dB without noise, and the link needs 17.5 dB. The curve has flattened: twice as many would gain about 0.1 dB.`],
      ["It amplifies the noise in the nulls", ({ now: r }) => r.o.quiet ? "The noise is off, and the errors are still there." : "That is part of it. Switch the noise off and see what remains."],
      ["The photodiode discarded the phase", ({ now: r }) => `Yes. The fiber turned phases, and only turning them back undoes that. The photodiode kept nothing but the power, so there is no phase left to turn. ${r.o.quiet && r.o.taps === 129 ? `Even without noise, the error rate is ${labErr(r.ber)}.` : "Now use all taps and switch the noise off, to be sure."}`, true],
    ],
    goal: s => [s.answered && s.now.o.quiet && s.now.o.taps === 129, ""],
    figs: [{ name: "Signal-to-noise ratio by number of taps", legend: [["a", "with noise"], ["b", "without noise"], ["ok", "needed"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const of = quiet => DS_KNOBS.taps.values.map(taps => [taps, dsRxAt(r, { taps, quiet }).snr]);
        labPlot(svg, { x: { from: 0, to: 132, name: "Taps" }, y: { from: -12, to: 24, name: "SNR (dB)" }, marks: [{ y: 17.5, k: "ok" }], lines: [{ at: of(false), k: "a", wide: true }, { at: of(true), k: "b", wide: true }], dots: [{ x: r.o.taps, y: r.snr, k: "ink", r: 6 }] });
      } }, dsFigFfe, { ...dsFigFade, wide: true }],
  },
  {
    name: "Keep the phase", start: { ...DS_START, km: 20, taps: 31 }, knobs: ["field", "complex"],
    text: `Same transmitter, same 20 km, same 31 taps. A coherent receiver mixes the light with a laser of its own before the photodiodes. That gives two currents, the two parts of the field, so the phase survives.
      The FFE works on this field, with taps half a UI apart as is usual in coherent receivers. The receiver takes the power afterwards.`,
    math: () => String.raw`<p>The two currents form one complex number:</p>
      $$r=I+jQ\;\propto\;E\,E_\text{LO}^{*}$$
      <p>so $r=h*E$ is an ordinary filtered signal without nulls, because $|H|=1$. The FFE needs</p>
      $$W(\omega)=H^{-1}(\omega)=e^{+j\beta_2L\,\omega^2/2}$$
      <p>This turns $+f$ and $-f$ in the same direction. Real taps always turn them in opposite directions. It takes complex ones, which combine both currents:</p>
      $$\begin{aligned}y_I&=w_r*I-w_i*Q\\y_Q&=w_i*I+w_r*Q\end{aligned}$$
      <p>The order matters. Before: square, then filter. Now: filter, then square.</p>`,
    derive: String.raw`<h4>The inverse</h4>
      <p>The field passes an ordinary filter, so the FFE has to undo $H$ alone:</p>
      $$W(f)=\frac{1}{H(f)}=e^{-j\pi Sf^2}$$
      <p>$|W|=1$, so it does not amplify noise at any frequency.</p>
      <h4>Why the taps are complex</h4>
      <p>Taps $w_m$ at delays $mT/2$ have the response</p>
      $$W(f)=\sum_mw_m\,e^{-j\pi fm}$$
      <p>If all $w_m$ are real, then</p>
      $$W(-f)=W^*(f)$$
      <p>so the phases at $+f$ and $-f$ are opposite. The inverse needs them equal:</p>
      $$W(-f)=e^{-j\pi Sf^2}=W(f)$$
      <p>Both hold only where $W$ is real, which means no turn at all, or half a turn.</p>
      <h4>Two currents, four filters</h4>
      <p>Multiply out $w=w_r+jw_i$ and $r=I+jQ$:</p>
      $$\begin{aligned}w*r=\;&(w_r*I-w_i*Q)\\&+j\,(w_i*I+w_r*Q)\end{aligned}$$`,
    ask: "Bring the link back.",
    goal({ now: r, tried }) {
      const ok = r.o.field && r.o.complex && dsPass(r);
      return [ok, ok ? `${labErr(r.ber)}, and ${labErr(dsAtKm(r, 0).ber)} without any fiber. The dispersion is undone. That took both: a receiver that keeps the phase, and taps that can turn it.` : tried.size > 1 ? r.o.field ? "The phase is there, but real taps filter I and Q separately. The fiber has mixed the two." : r.o.complex ? "A photodiode's current is a real number. There is no phase for complex taps to turn." : "" : ""];
    },
    figs: [dsFigEye("Eye of the received power, after the FFE"), dsFigTurn, dsFigTaps],
  },
  {
    name: "How long is the filter?", start: { ...DS_START, km: 80, taps: 31, field: true, complex: true }, knobs: ["km", "taps"],
    text: "Longer fiber needs a longer FFE. The taps have to reach across everything that dispersion spread, or they leave the edges of the spectrum behind.",
    math: ({ now: r }) => String.raw`<p>The slice of the signal at $f$ is shifted in time by</p>
      $$|\tau(f)|=|S|\,\frac{f}{R_s}\ \text{symbols}$$
      <p>The signal fills a band of about $1.1R_s$, so the taps must cover $1.1\,S$ symbols. With two taps per symbol:</p>
      $$M\approx2.2\,|S|=2.2\cdot${Math.abs(r.spread).toFixed(1)}\approx${dsNeed(r)}$$
      <p>With the spread written out,</p>
      $$M\approx\frac{2.2\,D\lambda^2}{c}\,L\,R_s^2$$
      <p>Twice the length needs twice the taps. Twice the symbol rate needs four times as many.</p>`,
    derive: String.raw`<h4>The delay of each slice</h4>
      <p>The FFE has the phase $-\pi Sf^2$. Its delay, in symbols, is</p>
      $$\tau(f)=-\frac1{2\pi}\frac{d(-\pi Sf^2)}{df}=Sf$$
      <p>The fiber's delay is $-Sf$, so the two cancel.</p>
      <h4>From delay to taps</h4>
      <p>The signal's edges are at $f=\pm B/2$. The delays between them span</p>
      $$|S|\tfrac B2-\big(-|S|\tfrac B2\big)=|S|\,B$$
      <p>Nearly all of the signal lies within $B\approx1.1$. Taps half a symbol apart cover this with</p>
      $$M\approx\frac{1.1\,|S|}{1/2}=2.2\,|S|$$
      <p>This is an estimate. The filter does not end sharply, and the outer edges of the band carry little power.</p>`,
    ask: "Carry the signal over 80 km with the fewest taps that lose less than 0.5 dB to the fiber.",
    goal({ now: r, tried }) {
      const loss = taps => dsRxAt(r, { spread: 0, taps: 31 }).snr - dsRxAt(r, { taps }).snr, v = DS_KNOBS.taps.values, less = v[v.indexOf(r.o.taps) - 1], mine = loss(r.o.taps), ok = r.o.km === 80 && mine < .5 && loss(less) >= .5;
      return [ok, ok ? `${r.o.taps} taps for a spread of ${r.spread.toFixed(0)} symbols. The light that arrives has no open eye at all, and the FFE restores it with almost no loss.` : tried.size > 1 ? r.o.km !== 80 ? "The plant is 80 km long." : mine < .5 ? "That works. Fewer would do." : `The fiber still costs ${mine.toFixed(1)} dB.` : ""];
    },
    figs: [dsFigCount, dsFigPower, dsFigTaps],
  },
  {
    name: "Build the long link", start: { ...DS_START, km: 80, taps: 129, field: true, complex: true, qam: 4, rate: 106.25e9, snr: 17 }, knobs: ["qam", "rate", "taps"],
    text: "The customer wants 200 Gb/s over 80 km. A coherent transmitter can use both parts of the field, so it sends QAM points instead of PAM4 levels. More points carry more bits per symbol but stand closer together.",
    math: ({ now: r }) => String.raw`<p>The data rate is bits times symbol rate:</p>
      $$${Math.log2(r.o.qam)}\cdot${(r.o.baud / 1e9).toFixed(1)}\ \text{GBd}=${(dsBits(r.o) / 1e9).toFixed(0)}\ \text{Gb/s}$$
      <p>The taps grow with the square of the symbol rate:</p>
      $$M\approx2.2\,\frac{DL\lambda^2}{c}R_s^2=${dsNeed(r)}$$
      <p>The error rate for $m$ points depends on</p>
      $$\text{SNR}\cdot\frac{3}{m-1}=${dsTexNum(r.snr + labDb(3 / (r.o.qam - 1)), 1)}\ \text{dB}$$
      <p>Slow symbols need short filters, and few points tolerate noise. You cannot have both at this data rate.</p>`,
    derive: String.raw`<h4>Error rate of m points</h4>
      <p>Each axis has $\sqrt m$ levels at $\pm d,\pm3d,\dots$ Their mean power, for both axes, is</p>
      $$2\cdot\frac{m-1}{3}\,d^2$$
      <p>The noise has $\sigma^2$ per axis, or $2\sigma^2$ in all:</p>
      $$\text{SNR}=\frac{(m-1)\,d^2}{3\,\sigma^2}\;\Rightarrow\;\frac{d}{\sigma}=\sqrt{\frac{3\,\text{SNR}}{m-1}}$$
      <p>A level has $2(1-1/\sqrt m)$ neighbors on average. There are two axes and $\log_2m$ bits:</p>
      $$\text{BER}\approx\frac{4\,(1-1/\sqrt m)}{\log_2m}\,Q\Big(\sqrt{\tfrac{3\,\text{SNR}}{m-1}}\Big)$$
      <h4>Taps at a fixed data rate</h4>
      <p>A data rate $R_b$ needs $R_s=R_b/\log_2m$, so</p>
      $$M\approx2.2\,\frac{DL\lambda^2}{c}\Big(\frac{R_b}{\log_2m}\Big)^2$$
      <p>From 4 to 16 points, the taps drop to a quarter. The price is in $m-1$: five times the SNR, or 7 dB.</p>`,
    ask: "Meet all three.",
    spec: ({ now: r }) => dsSpec(r),
    goal({ now: r }) {
      const s = dsSpec(r), miss = s.findIndex(x => !x[0]);
      return miss < 0 ? [true, `Done: ${r.o.qam} points at ${dsGbd(r.o.baud)}. The editor has this link as a circuit, with 80 km of fiber and a complex FFE in the coherent receiver. Set its taps to 0 to see what the fiber does.`]
        : [false, ["Use more bits per symbol, or more symbols.", dsNeed(r) > 1.3 * r.o.taps ? `This spread needs about ${dsNeed(r)} taps.` : "These points stand too close together for this noise.", dsNeed(r) > 70 ? "Shorter filters need slower symbols." : "This spread needs fewer taps."][miss]];
    },
    figs: [dsFigCloud, { name: "Taps needed at 80 km", legend: [["a", "2.2 S"], ["ref", "200 Gb/s with 64, 16 and 4 points"], ["ink", "now"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 20, to: 112, name: "Symbol rate (GBd)" }, y: { from: 0, to: 300, name: "Taps" }, marks: [{ y: 65, k: "ok", text: "limit" }, ...[2, 4, 6].map(b => ({ x: 200 / b }))], lines: [{ at: labRange(20, 112, 60).map(x => [x, 2.2 * dsSpread({ ...r.o, baud: x * 1e9 })]), k: "a", wide: true }], dots: [{ x: r.o.baud / 1e9, y: r.o.taps, k: "ink", r: 6 }] });
      } }, dsFigTaps],
  },
];
const dsSpec = r => [
  [dsBits(r.o) >= 200e9, "200 Gb/s or more", `${(dsBits(r.o) / 1e9).toFixed(0)} Gb/s`],
  [dsPass(r), "Error rate of 2×10⁻² or less", labErr(r.ber)],
  [r.o.taps <= 65, "65 taps or fewer", `${r.o.taps}`],
];

function dsStats({ now: r }) {
  return [
    ["Bit error rate", labErr(r.ber), `limit ${r.o.qam ? "2×10⁻²" : "2.4×10⁻⁴"}`],
    ["Signal-to-noise", dsDb(r.snr), "interference counts as noise"],
    ["Spread", labSign(r.spread, Math.abs(r.spread) < 10 ? 2 : 1), "symbols, across the signal's band"],
    ["First null", r.o.km && !r.o.field ? dsHz(dsNullHz(r)) : "none", r.o.field ? "the phase is kept" : `half the symbol rate is ${dsHz(r.o.baud / 2)}`],
  ];
}

const dsDesign = ({ o }) => ({ qam: o.qam, baud: o.baud, km: o.km, taps: o.taps });

function initDispLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "disp-lab", title: "Dispersion in long fiber", chapters: DS_CHAPTERS, knobs: DS_KNOBS, stats: dsStats, run: dsPlay,
      about: `Standard single-mode fiber with zero dispersion at ${DS_ZERO} nm and a slope of ${DS_SLOPE} ps/nm²/km. PAM4 with ${DS_ER} dB of extinction ratio from a Mach-Zehnder modulator around quadrature. The chirp α is its value there, and
        varies somewhat over the swing. Each setting simulates the same ${DS_N.toLocaleString("en-US")} random symbols and adds Gaussian noise to each of them by formula. The noise is set so that both receivers have about the same
        signal-to-noise ratio without fiber: fiber loss and amplifier noise are not counted. Eyes are drawn without noise. The FFE's taps are the least-squares optimum for this record: one UI apart behind the photodiode, half a UI apart in the coherent receiver. Half-UI taps behind the photodiode would reach 4 km instead of 3.5 km, and still fail at 5 km and beyond. Left out are the change of dispersion across the
        signal's band, fiber nonlinearity, polarization, and the lasers' phase noise, which has its own lab. Sequence detection, nonlinear equalizers and single-sideband signals can recover part of what dispersion does behind a photodiode. A plain FFE cannot.`,
      edit: ({ now }) => openInEditor(dsDesign(now)),
    });
    stage.open();
  };
}
