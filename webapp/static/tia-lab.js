// "A quiet receiver front end": a full-screen lab on the noise and the bandwidth of an
// inverter transimpedance amplifier in SKY130, and on what an equalizer after it changes.
//
// Every design is judged by its receiver sensitivity: the least optical modulation amplitude for a bit error rate of 1e-12.
// tests/test_tia_lab.py holds the amplifier to the circuit solver.
// Needs lab-stage.js, lab-kit.js, eq-lab.js (eqTail), fet-lab.js and amp-lab.js (amUnit, amTexU).

const TI = { baud: 25e9, cpd: 80e-15, cl: 30e-15, slicer: 1e-3, ber: 1e-12, fec: 2.4e-4, resp: .9, n: 2048, bins: 256, before: 3, after: 28, stage: 4e-9, poles: [12.5e9, 25e9] };
const TI_UI = 1 / TI.baud, TI_DF = TI.baud * LAB_OSR / TI.n, TI_NYQ = TI.baud / 2;
const TI_HZ = Float64Array.from({ length: TI.bins }, (_, i) => i * TI_DF);

// One micron of NFET with two of PFET, gates and drains tied together: the bias that the feedback resistor finds.
const tiDevice = labMemo(() => {
  const v = labRoot(x => fetAt("n", x, x).id - 2 * fetAt("p", FET_VDD - x, FET_VDD - x).id, .4, 1.4), n = fetAt("n", v, v), p = fetAt("p", FET_VDD - v, FET_VDD - v);
  const m = { v, id: n.id };
  for (const k of ["gm", "gds", "gmb", "cgg", "cgd", "cdg", "cdd"]) m[k] = n[k] + 2 * p[k];
  return { ...m, a0: m.gm / m.gds, ft: m.gm / 2 / Math.PI / m.cgg };
});

// From diode current to output voltage, bin by bin, with the noise at the output [V^2/Hz] in parts.
//   r        a plain resistor instead of the amplifier
//   w, rf    NFET width [um], feedback resistor       lin   inductor between diode and amplifier [H]
//   boost    peaking of a second stage [dB], 0 for none
//   gd       extra delay [s] around half the Nyquist frequency, as from a package resonance, without a change in magnitude
function tiFront({ r = 0, w, rf, lin = 0, boost = 0, gd = 0 }) {
  const N = TI.bins, re = new Float64Array(N), im = new Float64Array(N), noise = { rf: new Float64Array(N), fet: new Float64Array(N), stage: new Float64Array(N) }, m = r ? null : tiDevice({});
  const k = 10 ** (boost / 20), [p1, p2] = TI.poles, hiss = m ? FET_KT4 * w * (m.gm + m.gds + m.gmb) : 0;
  let turn = 0;
  for (let i = 0; i < N; i++) {
    const s = 2 * Math.PI * TI_HZ[i];
    let zr, zi, nr, nf = 0;
    if (r) {
      const x = s * r * (TI.cpd + TI.cl), q = r / (1 + x * x);
      zr = q; zi = -q * x; nr = FET_KT4 / r * (zr * zr + zi * zi);
    } else {
      // The diode behind its inductor: transfer t = 1 / (1 + jwC (R + jwL)), admittance jwC t.
      const c = s * TI.cpd, a = 1 - c * s * lin, b = c * (lin ? .5 : 0), q = 1 / (a * a + b * b), tr = a * q, ti = -b * q, g = 1 / rf;
      const ar = g - c * ti, ai = c * tr + s * m.cgg * w, br = -g, bi = -s * m.cgd * w, cr = m.gm * w - g, ci = -s * m.cdg * w, dr = m.gds * w + g, di = s * (m.cdd * w + TI.cl);
      const er = ar * dr - ai * di - br * cr + bi * ci, ei = ar * di + ai * dr - br * ci - bi * cr, e = 1 / (er * er + ei * ei);
      const xr = -(cr * er + ci * ei) * e, xi = -(ci * er - cr * ei) * e;        // current at the gate to the output
      const yr = (ar * er + ai * ei) * e, yi = (ai * er - ar * ei) * e;          // current at the output to the output
      zr = xr * tr - xi * ti; zi = xr * ti + xi * tr;
      nr = FET_KT4 * g * ((xr - yr) ** 2 + (xi - yi) ** 2);
      nf = hiss * (yr * yr + yi * yi);
    }
    let gain = 1;
    if (boost) {
      const f = TI_HZ[i], z = f * k / p1, u = f / p1, v = f / p2, dr = 1 - u * v, di = u + v, q = 1 / (dr * dr + di * di), hr = (dr + z * di) * q, hi = (z * dr - di) * q, x = zr;
      zr = x * hr - zi * hi; zi = x * hi + zi * hr;
      gain = hr * hr + hi * hi;
      noise.stage[i] = TI.stage ** 2 * gain;
    }
    noise.rf[i] = nr * gain; noise.fet[i] = nf * gain;
    if (gd) {
      if (i) turn -= 2 * Math.PI * gd * Math.exp(-((((TI_HZ[i] - TI_DF / 2) / TI_NYQ - .5) / .2) ** 2)) * TI_DF;
      const c = Math.cos(turn), d = Math.sin(turn), x = zr;
      zr = x * c - zi * d; zi = x * d + zi * c;
    }
    re[i] = zr; im[i] = zi;
  }
  const psd = noise.rf.map((x, i) => x + noise.fet[i] + noise.stage[i]);
  return { re, im, noise, psd };
}
// One bit, on 32 samples per UI, for 1 A of diode current. Edges take 30% of a UI.
function tiPulse({ re, im }) {
  const n = TI.n, a = new Float64Array(n), b = new Float64Array(n), flip = re[0] < 0 ? -1 : 1;
  for (let i = 0; i < TI.bins; i++) {
    const x = Math.PI * TI_HZ[i] * TI_UI, k = flip * LAB_OSR * (i ? Math.sin(x) / x * Math.sin(.3 * x) / (.3 * x) : 1), c = Math.cos(-4 * x), d = Math.sin(-4 * x);
    const u = (re[i] * c - im[i] * d) * k, v = (re[i] * d + im[i] * c) * k;
    a[i] += u; b[i] += v;
    if (i) { a[n - i] += u; b[n - i] -= v; }
  }
  labFft(a, b, true);
  return a;
}

const TI_EQ = {
  none: { name: "None" }, ctle: { name: "CTLE", boosts: [3, 6, 9, 12] }, dfe1: { name: "DFE, 1 tap", dfe: 1 }, dfe2: { name: "DFE, 2 taps", dfe: 2 },
  ffe3: { name: "FFE, 3 taps", ffe: 3 }, ffe5: { name: "FFE, 5 taps", ffe: 5 }, both: { name: "FFE 3 + DFE 1", ffe: 3, dfe: 1 }, all: { name: "FFE 5 + DFE 2", ffe: 5, dfe: 2 },
};
// The error rate of a two-level signal with main cursor h: the largest cursors exactly, the rest as noise.
function tiBer(h, rest, sigma) {
  let s2 = sigma * sigma;
  const big = [];
  for (const x of rest) { const a = Math.abs(x); if (a > .02 * h) big.push(a); else s2 += a * a; }
  big.sort((a, b) => b - a);
  while (big.length > 7) s2 += big.pop() ** 2;
  const s = Math.sqrt(s2), n = big.length;
  let p = 0;
  for (let m = 0; m < 1 << n; m++) { let v = h; for (let j = 0; j < n; j++) v += m >> j & 1 ? big[j] : -big[j]; p += eqTail(v / s); }
  return p / (1 << n);
}
// The least diode current, peak to peak, that reaches the error rate, with the best sampling phase and taps.
function tiLeast(front, { ffe = 0, dfe = 0 }, ber) {
  const { before: B, after: A } = TI, pulse = tiPulse(front), n = Math.max(1, ffe), pre = ffe ? 1 : 0, acf = new Float64Array(n), span = B + A + 1;
  for (let l = 0; l < n; l++) { for (let i = 0; i < TI.bins; i++) acf[l] += front.psd[i] * Math.cos(2 * Math.PI * TI_HZ[i] * l * TI_UI) * (i ? 1 : .5); acf[l] *= TI_DF; }
  const analog = acf[0];
  acf[0] += TI.slicer ** 2;
  const top = pulse.indexOf(Math.max(...pulse)), K = new Float64Array(span), S = new Float64Array(n * n), b = new Float64Array(n), M = new Float64Array(n * n), w = new Float64Array(n);
  let best = null;
  for (let ph = -14; ph <= 14; ph += 2) {
    for (let k = 0; k < span; k++) K[k] = pulse[(top + ph + (k - B) * LAB_OSR + 4 * TI.n) % TI.n] / 2;
    if (K[B] <= 0) continue;
    const at = k => k < 0 || k >= span ? 0 : K[k];
    S.fill(0);
    for (let i = 0; i < n; i++) {
      b[i] = at(pre - i + B);
      for (let j = 0; j <= i; j++) { let s = 0; for (let k = -B; k <= A + n; k++) if (!(k > pre && k <= pre + dfe)) s += at(k - i + B) * at(k - j + B); S[i * n + j] = S[j * n + i] = s; }
    }
    const solve = amps => {
      if (!ffe) w[0] = 1;
      else {
        for (let i = 0; i < n; i++) { w[i] = b[i] * amps; for (let j = 0; j < n; j++) M[i * n + j] = S[i * n + j] * amps * amps + acf[Math.abs(i - j)]; }
        for (let i = 0; i < n; i++) for (let r = i + 1; r < n; r++) { const q = M[r * n + i] / M[i * n + i]; for (let c = i; c < n; c++) M[r * n + c] -= q * M[i * n + c]; w[r] -= q * w[i]; }
        for (let i = n - 1; i >= 0; i--) { for (let c = i + 1; c < n; c++) w[i] -= M[i * n + c] * w[c]; w[i] /= M[i * n + i]; }
      }
      let s2 = 0, h = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) s2 += w[i] * w[j] * acf[Math.abs(i - j)];
      const rest = [], fed = [];
      for (let k = -B; k <= A; k++) { let s = 0; for (let i = 0; i < n; i++) s += w[i] * at(k - i + B); if (k === pre) h = s; else if (k > pre && k <= pre + dfe) fed.push(s); else rest.push(s); }
      return { h, rest, fed, sigma: Math.sqrt(s2), ber: h > 0 ? tiBer(h * amps, rest.map(x => x * amps), Math.sqrt(s2)) : 1 };
    };
    let lo = Math.log(3e-6), hi = Math.log(3e-3);
    if (solve(best ? best.amps : 3e-3).ber > ber) continue;      // no better than the best so far
    if (best) hi = Math.log(best.amps);
    for (let t = 0; t < 13; t++) { const mid = (lo + hi) / 2; if (solve(Math.exp(mid)).ber > ber) lo = mid; else hi = mid; }
    const r = solve(Math.exp(hi)), size = Math.abs(w[pre]);
    best = { amps: Math.exp(hi), at: top + ph, pre, taps: [...w].map(x => x / size), h: r.h / size, sigma: r.sigma / size, rest: r.rest.map(x => x / size), fed: r.fed.map(x => x / size), cursors: [...K] };
  }
  return { pulse, best, analog };
}

const tiMag = (f, i) => Math.hypot(f.re[i], f.im[i]);
const tiRun = labMemo(o => {
  const eq = TI_EQ[o.eq], tries = (eq.boosts || [0]).map(boost => { const front = tiFront({ ...o, boost }); return { boost, front, ...tiLeast(front, eq, o.fec ? TI.fec : TI.ber) }; });
  const pick = tries.reduce((a, b) => !a.best || b.best && b.best.amps < a.best.amps ? b : a), front = eq.boosts ? tiFront(o) : pick.front;
  // The front end by itself, before any equalizer.
  const z0 = tiMag(front, 0), db = Array.from(TI_HZ, (_, i) => 20 * Math.log10(tiMag(front, i) / z0)), low = db.findIndex(x => x < -3);
  const bw = low > 0 ? TI_HZ[low - 1] + TI_DF * (db[low - 1] + 3) / (db[low - 1] - db[low]) : TI_HZ.at(-1), delay = new Float64Array(TI.bins);
  for (let i = 1; i < TI.bins; i++) {
    const a = front.re[i] * front.re[i - 1] + front.im[i] * front.im[i - 1], b = front.im[i] * front.re[i - 1] - front.re[i] * front.im[i - 1];
    delay[i] = -Math.atan2(b, a) / 2 / Math.PI / TI_DF;
  }
  delay[0] = delay[1];
  const band = delay.slice(0, Math.round(TI_NYQ / TI_DF) + 1), sum = a => a.reduce((s, x) => s + x, 0) * TI_DF, own = front.noise, rfPart = sum(own.rf), fetPart = sum(own.fet), m = o.r ? null : tiDevice({});
  const r = { o, eq, front, z0, db, bw, peak: Math.max(...db), delay, gdv: Math.max(...band) - Math.min(...band), rfPart, fetPart, vn: Math.sqrt(rfPart + fetPart), boost: pick.boost, out: pick.front, pulse: pick.pulse, best: pick.best, watts: m ? m.id * o.w * FET_VDD : 0 };
  r.hiss = r.vn / z0;                       // input-referred noise, rms
  r.amps = r.best ? r.best.amps : Infinity;
  r.dbm = 10 * Math.log10(r.amps / TI.resp * 1e3);
  return r;
});

// The stage's settings: `dsp` stands for the largest equalizer.
const tiSet = ({ dsp, ...o }) => tiRun(dsp ? { ...o, eq: "all" } : o);

// 256 bits through the chosen receiver at 100 uA, its noise included, in units of the main cursor.
const TI_SHOW = 100e-6;
const tiEye = r => r.eyeSeen ||= (() => {
  const count = 256, n = count * LAB_OSR, v = new Float64Array(n), rand = labRandom(7), bits = Array.from({ length: count }, () => rand() < .5 ? -1 : 1), reach = 40 * LAB_OSR;
  const { taps, pre, h, at, fed } = r.best || { taps: [1], pre: 0, h: Math.max(...r.pulse) / 2, at: r.pulse.indexOf(Math.max(...r.pulse)), fed: [] };
  for (let k = 0; k < count; k++) for (let i = 0; i < reach; i++) v[(k * LAB_OSR + i) % n] += bits[k] * r.pulse[i] / 2 * TI_SHOW;
  const a = new Float64Array(n), b = new Float64Array(n), g = labNormals(n, 5), df = LAB_OSR * TI.baud / n;
  for (let i = 1; i < n / 2; i++) {
    const [j, f] = fetSpot(TI_HZ, i * df), x = i * df > TI_HZ.at(-1) ? 0 : Math.sqrt((r.out.psd[j] * (1 - f) + r.out.psd[j + 1] * f) * df) * n / 2;
    a[i] = a[n - i] = x * g[2 * i]; b[i] = x * g[2 * i + 1]; b[n - i] = -b[i];
  }
  labFft(a, b, true);
  const y = new Float64Array(n), phase = at + pre * LAB_OSR, size = h * TI_SHOW;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let t = 0; t < taps.length; t++) s += taps[t] * (v[(i - t * LAB_OSR + n) % n] + a[(i - t * LAB_OSR + n) % n]);
    const bit = Math.floor((i - phase) / LAB_OSR + .5);
    for (let t = 0; t < fed.length; t++) s -= fed[t] * TI_SHOW * bits[(bit - t - 1 + 2 * count) % count];
    y[i] = s / size;
  }
  return { y, phase: phase % LAB_OSR };
})();

// ---------------- the lab ----------------
const TI_KNOBS = {
  r: { label: "Resistor", values: [25, 50, 75, 100, 150, 200, 300, 500, 800], show: v => amOhm(v) },
  w: { label: "NFET width", values: [5, 7.5, 10, 15, 20, 30, 40, 60, 80, 120], show: v => `${v} µm` },
  rf: { label: "Feedback resistor", values: [100, 150, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 5000], show: v => amOhm(v) },
  lin: { label: "Inductor before the amplifier", values: [0, 100, 200, 300, 400, 500, 600].map(x => x * 1e-12), show: v => v ? `${Math.round(v * 1e12)} pH` : "none" },
  gd: { label: "Extra delay from the package", values: labRange(0, 60, 13).map(x => x * 1e-12), show: v => `${Math.round(v * 1e12)} ps` },
  dsp: { label: "DSP: a 5-tap FFE and a 2-tap DFE", values: [false, true] },
  fec: { label: "Error correction (FEC)", values: [false, true] },
  eq: { label: "Equalizer", values: Object.keys(TI_EQ), show: v => TI_EQ[v].name },
};
const TI_START = { r: 0, w: 40, rf: 500, lin: 0, gd: 0, eq: "none", fec: false, dsp: false };
const TI_LAST = { gd: 20e-12, dbm: -14.8, watts: 1.5e-3, taps: 4 };
const tiNum = (x, d = 1) => labSign(x, d), tiGhz = x => `${(x / 1e9).toFixed(1)} GHz`, tiPs = x => `${(x * 1e12).toFixed(0)} ps`;
const tiSens = r => r.best ? `${tiNum(r.dbm)} dBm` : "no sensitivity";
const tiCount = r => (r.eq.ffe || 0) + (r.eq.dfe || 0);
const tiOver = (o, name) => TI_KNOBS[name].values.map(v => tiRun({ ...o, [name]: v }));
const tiLess = list => list.reduce((a, b) => b.amps < a.amps ? b : a);
const tiAll = labMemo(o => TI_KNOBS.w.values.flatMap(w => TI_KNOBS.rf.values.map(rf => tiRun({ ...o, w, rf }))));
const tiBare = () => tiLess(tiAll({ r: 0, lin: 0, gd: 0, eq: "none", fec: false }));      // the best with neither equalizer nor FEC
const tiMapOf = r => tiAll({ r: 0, lin: r.o.lin, gd: r.o.gd, eq: r.o.eq, fec: r.o.fec });

const TI_BY_F = { from: 2e8, to: 6e10, log: true, ticks: [[1e9, "1 GHz"], [5e9, "5"], [1e10, "10"], [2e10, "20"], [5e10, "50"]], name: "Frequency" };
const TI_SENS = { from: -16.5, to: -2, name: "Sensitivity (dBm)" };
// Receiver sensitivity against one knob, at the other settings of now.
const tiFigSens = (name, x, unit, more = {}) => ({ name: "Receiver sensitivity", legend: [["a", "every value"], ["ink", "now"]], ...more,
  draw(svg, s) {
    const r = s.now, all = tiOver(r.o, name), at = v => name === "eq" ? TI_KNOBS.eq.values.indexOf(v) : v * unit;
    labPlot(svg, { x, y: TI_SENS, lines: [{ at: s.tried.size > 3 || s.met ? all.map(q => [at(q.o[name]), q.best ? q.dbm : NaN]) : [], k: "a", wide: true }],
      dots: [...[...s.tried].filter(q => q.best).map(q => ({ x: at(q.o[name]), y: q.dbm, k: "a", r: 3 })), ...r.best ? [{ x: at(r.o[name]), y: r.dbm, k: "ink", r: 6 }] : []],
      notes: r.best ? [] : [{ x: x.log ? Math.sqrt(x.from * x.to) : (x.from + x.to) / 2, y: -9, text: "the eye is closed", k: "bad" }] });
  } });
const tiFigSensR = tiFigSens("r", { from: 20, to: 1000, log: true, ticks: [25, 50, 100, 200, 500, 800], name: "Resistor (Ω)" }, 1), TI_RF = { from: 80, to: 6000, log: true, ticks: [100, 300, 1000, 3000], name: "Feedback resistor (Ω)" };
const TI_W = { from: 4, to: 150, log: true, ticks: [5, 10, 20, 40, 80, 120], name: "NFET width (µm)" };
const tiFigSensRf = tiFigSens("rf", TI_RF, 1), tiFigSensW = tiFigSens("w", TI_W, 1), tiFigSensL = tiFigSens("lin", { from: 0, to: 600, name: "Inductor (pH)" }, 1e12), tiFigSensGd = tiFigSens("gd", { from: 0, to: 60, name: "Extra delay (ps)" }, 1e12);
// Everything between the light and the decided bits, as the settings have it now.
const tiFigBench = { name: "The testbench", wide: true,
  draw(svg, { now: r }) {
    const { line, res, cap, coil, gnd, rail, dot, text } = fetArt, o = r.o, y = 76, d = [];
    const shape = (path, k = "ink") => d.push(`<path class="fa-p lk-${k}" d="${path}"/>`);
    const box = (x, w, top, a, b, k) => { shape(`M${x} ${top}h${w}v34h${-w}z`, k); d.push(text(x + w / 2, top + (b ? 14 : 21), a, k, "middle")); if (b) d.push(text(x + w / 2, top + 27, b, k, "middle")); };
    const under = (x, s) => d.push(text(x, 178, s, "ref", "middle"));
    // photodiode, its cathode at the supply
    for (const s of [0, 11]) shape(`M14 ${30 + s}q4 -6 8 0t8 0t8 0h6m-5 -4l5 4l-5 4`, "b");
    d.push(text(8, 68, "25 Gb/s light", "b"), rail(74, 16), line([74, 16], [74, 31]), line([74, 49], [74, y]));
    shape("M64 49h20L74 32zM64 31h20", "b");
    d.push(line([74, y], [112, y]), dot(112, y), cap(112, y), gnd(112, y + 34), text(126, y + 21, "80 fF"));
    under(92, "photodiode");
    // the front end
    if (o.lin) d.push(line([112, y], [128, y]), coil(128, y), line([178, y], [206, y]), text(153, y - 14, `${Math.round(o.lin * 1e12)} pH`, "a", "middle")); else d.push(line([112, y], [206, y]));
    if (o.r) d.push(line([206, y], [300, y]), dot(224, y), res(224, y), gnd(224, y + 40), text(238, y + 24, amOhm(o.r), "a"));
    else {
      d.push(dot(200, y), line([200, y], [200, 26], [215, 26]), res(215, 26, false), line([255, 26], [272, 26], [272, y]), dot(272, y), line([250, y], [300, y]), text(235, 14, amOhm(o.rf), "a", "middle"));
      shape(`M206 ${y - 21}v42L242 ${y}zM242 ${y}a4 4 0 1 0 8 0a4 4 0 1 0 -8 0`, "a");
      d.push(text(226, y + 36, `${o.w} µm`, "a", "middle"));
    }
    under(236, o.r ? "a resistor" : "transimpedance amplifier");
    d.push(dot(300, y), cap(300, y), gnd(300, y + 34), text(314, y + 21, "30 fF"));
    // what lies between the front end and the decision
    let x = 300;
    const next = (w, a, b, k) => { d.push(line([x, y], [x + 24, y])); box(x + 24, w, y - 17, a, b, k); x += 24 + w; };
    if (o.gd) next(62, "package", `+${tiPs(o.gd)}`, "d");
    if (r.eq.boosts) next(52, "CTLE", r.best ? `${r.boost} dB` : "", "a");
    if (r.eq.ffe) next(52, "FFE", `${r.eq.ffe} taps`, "a");
    const sum = Math.max(x + 34, 520), end = sum + 36;
    d.push(line([x, y], [r.eq.dfe ? sum - 8 : end, y]));
    if (r.eq.dfe) {
      shape(`M${sum - 8} ${y}a8 8 0 1 0 16 0a8 8 0 1 0 -16 0M${sum - 4} ${y}h8M${sum} ${y - 4}v8`, "a");
      d.push(line([sum + 8, y], [end, y]), dot(end + 50, y), line([end + 50, y], [end + 50, y + 55], [end + 34, y + 55]), line([end - 26, y + 55], [sum, y + 55], [sum, y + 8]));
      box(end - 26, 60, y + 38, "DFE", r.eq.dfe > 1 ? `${r.eq.dfe} taps` : "1 tap", "a");
    }
    // the comparator that decides
    shape(`M${end} ${y - 22}v44L${end + 38} ${y}z`);
    if (o.fec) { box(end + 62, 42, y - 17, "FEC", "", "a"); d.push(line([end + 104, y], [end + 114, y])); }
    d.push(line([end + 38, y], [end + (o.fec ? 62 : 66), y]), text(end + (o.fec ? 118 : 70), y + 4, "bits", "ink"), line([end + 14, y - 40], [end + 14, y - 14]), text(end + 14, y - 46, "clock, 25 GHz", "ref", "middle"), text(end + 44, y - 12, "1 mV rms noise"));
    if (x > 300) under((324 + x) / 2, r.eq === TI_EQ.none || !r.eq.boosts && !r.eq.ffe ? "group delay" : o.gd ? "delay and equalizer" : "equalizer");
    under(end + 20, "decision");
    fetDraw(svg, d, "0 0 704 184");
  } };
const tiFigMag = { name: "From diode current to voltage", legend: [["a", "now"], ["ref", "200 Ω resistor"], ["ok", "Nyquist"]],
  draw(svg, { now: r }) {
    const line = q => q.db.map((v, i) => [TI_HZ[i], v + 20 * Math.log10(q.z0)]).slice(1);
    labPlot(svg, { x: TI_BY_F, y: { from: 20, to: 75, name: "dBΩ" }, marks: [{ x: TI_NYQ, k: "ok" }], lines: [{ at: line(tiRun({ ...TI_START, r: 200 })), k: "ref", dash: true }, { at: line(r), k: "a", wide: true }], dots: [{ x: r.bw, y: 20 * Math.log10(r.z0) - 3, k: "ink", r: 5, text: tiGhz(r.bw) }] });
  } };
const tiFigDelay = { name: "Group delay", legend: [["b", "now"], ["ref", "without package"], ["ok", "Nyquist"]],
  draw(svg, { now: r }) {
    const line = q => { const low = q.delay[Math.round(TI_NYQ / TI_DF)]; return Array.from(q.delay, (d, i) => [TI_HZ[i] / 1e9, (d - low) * 1e12]).slice(0, 65); };
    labPlot(svg, { x: { from: 0, to: 20, name: "Frequency (GHz)" }, y: { from: -20, to: 80, name: "Against 12.5 GHz (ps)" }, marks: [{ x: 12.5, k: "ok" }], lines: [{ at: line(tiRun({ ...r.o, gd: 0 })), k: "ref", dash: true }, { at: line(r), k: "b", wide: true }] });
  } };
const tiFigEye = { name: "Eye at 100 µA, after the equalizer", canvas: true,
  draw(canvas, { now: r }) { const e = tiEye(r); labDrawEye(canvas, e.y, e.phase, [-2.4, 2.4], LAB_INKS.a, [], .11); } };
const tiFigHiss = { name: "Noise as a current at the input", legend: [["b", "resistor"], ["bad", "transistors"]],
  draw(svg, { now: r }) {
    const line = p => Array.from(TI_HZ, (f, i) => [f, Math.sqrt(p[i]) / tiMag(r.front, i) * 1e12]).slice(1);
    labPlot(svg, { x: TI_BY_F, y: { from: 1, to: 300, log: true, ticks: [1, 3, 10, 30, 100, 300], name: "pA/√Hz" }, marks: [{ x: r.bw, text: "bandwidth" }], lines: [{ at: line(r.front.noise.rf), k: "b", wide: true }, { at: line(r.front.noise.fet), k: "bad", wide: true }] });
  } };
const tiFigTrade = { name: "Noise against bandwidth", legend: [["a", "every resistor"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, all = tiOver({ ...r.o, eq: "none" }, "rf");
    labPlot(svg, { x: { from: 1, to: 25, log: true, ticks: [1, 2, 5, 10, 20], name: "Bandwidth (GHz)" }, y: { from: .15, to: 12, log: true, ticks: [.2, .5, 1, 2, 5, 10], name: "Input noise (µA rms)" }, marks: [{ y: 1, k: "ok", text: "1 µA" }], lines: [{ at: all.map(q => [q.bw / 1e9, q.hiss * 1e6]), k: "a" }], dots: [...all.map(q => ({ x: q.bw / 1e9, y: q.hiss * 1e6, k: "a", r: 3 })), { x: r.bw / 1e9, y: r.hiss * 1e6, k: "ink", r: 6 }] });
  } };
const tiFigWidth = { name: "Capacitance and power", legend: [["bad", "gate"], ["ref", "photodiode"], ["d", "power"]],
  draw(svg, { now: r }) {
    const m = tiDevice({}), w = TI_KNOBS.w.values;
    labPlot(svg, { x: TI_W, y: { from: 0, to: 420, name: "fF, and tens of µW" }, marks: [{ y: TI.cpd * 1e15, k: "ref" }], lines: [{ at: w.map(x => [x, m.cgg * x * 1e15]), k: "bad", wide: true }, { at: w.map(x => [x, m.id * x * FET_VDD * 1e5]), k: "d" }], dots: [{ x: r.o.w, y: m.cgg * r.o.w * 1e15, k: "ink", r: 6 }] });
  } };
const tiEdge = (v, i, side) => side < 0 ? (i ? Math.sqrt(v[i] * v[i - 1]) : v[0] / 1.18) : i < v.length - 1 ? Math.sqrt(v[i] * v[i + 1]) : v[i] * 1.18;
const tiFigMap = { name: "Receiver sensitivity over the design space", wide: true, legend: [["a", "stronger color, better"], ["ok", "the best"], ["ref", "best without equalizer"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, all = tiMapOf(r), W = TI_KNOBS.w.values, R = TI_KNOBS.rf.values, show = s.met || s.tried.size > 5, best = tiLess(all), bare = r.o.eq === "none" && !r.o.fec ? null : tiBare();
    const cells = (show ? all : all.filter(q => s.tried.has(q))).filter(q => q.best);
    labPlot(svg, { x: TI_RF, y: TI_W, bands: cells.map(q => { const i = W.indexOf(q.o.w), j = R.indexOf(q.o.rf); return { x: [tiEdge(R, j, -1), tiEdge(R, j, 1)], y: [tiEdge(W, i, -1), tiEdge(W, i, 1)], k: "a", o: Math.max(.04, Math.min(.95, ((r.o.fec ? -8.5 : -5) - q.dbm) / 10)) }; }),
      dots: [...bare ? [{ x: bare.o.rf, y: bare.o.w, k: "ref", r: 5 }] : [], ...show ? [{ x: best.o.rf, y: best.o.w, k: "ok", r: 9 }] : [], { x: r.o.rf, y: r.o.w, k: "ink", r: 5 }], notes: show ? [] : [{ x: 700, y: 130, text: "each design you try fills its cell" }] });
  } };
const tiFigCloud = { name: "The same designs by noise and bandwidth", wide: true, legend: [["a", "all designs"], ["ok", "within 0.3 dB of the best"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, all = tiMapOf(r), show = s.met || s.tried.size > 5, best = tiLess(all), dot = q => ({ x: q.bw / 1e9, y: q.hiss * 1e6, k: show && q.dbm < best.dbm + .3 ? "ok" : "a", r: show && q.dbm < best.dbm + .3 ? 5 : 2.5 });
    labPlot(svg, { x: { from: 1, to: 30, log: true, ticks: [1, 2, 5, 10, 20], name: "Bandwidth (GHz)" }, y: { from: .15, to: 12, log: true, ticks: [.2, .5, 1, 2, 5, 10], name: "Input noise (µA rms)" }, marks: [{ x: 12.5, k: "ref", text: "Nyquist" }], dots: [...(show ? all : all.filter(q => s.tried.has(q))).map(dot), { x: r.bw / 1e9, y: r.hiss * 1e6, k: "ink", r: 6 }] });
  } };
const tiFigPulse = { name: "One bit at the decision", legend: [["ref", "before"], ["a", "after the equalizer"], ["ok", "main cursor"]],
  draw(svg, { now: r }) {
    const b = r.best;
    if (!b) return labPlot(svg, { x: { from: -3, to: 8, name: "Bits" }, y: { from: -.5, to: 1.2, name: "Of the main cursor" }, notes: [{ x: 2.5, y: .4, text: "the eye is closed", k: "bad" }] });
    const n = TI.before, big = Math.max(...b.cursors), after = [];
    b.rest.forEach((x, i) => { const k = i - n; after.push([k < b.pre ? k - b.pre : k - b.pre + b.fed.length + 1, x / b.h]); });
    labPlot(svg, { x: { from: -3, to: 8, name: "Bits" }, y: { from: -.5, to: 1.2, name: "Of the main cursor" }, marks: [{ y: 0 }], lines: [{ at: b.cursors.map((x, i) => [i - n, x / big]), k: "ref", dash: true }], stems: [{ at: after.filter(p => p[0] <= 8), k: "a" }, { at: [[0, 1]], k: "ok" }], dots: b.fed.map((x, i) => ({ x: i + 1, y: 0, k: "ink", r: 4 })) });
  } };
const tiFigBars = { name: "Receiver sensitivity by equalizer", wide: true, legend: [["a", "tried"], ["ink", "now"]],
  draw(svg, s) {
    const keys = TI_KNOBS.eq.values, seen = new Map([...s.tried].map(q => [q.o.eq, q])), top = -5;
    labPlot(svg, { x: { from: -.6, to: keys.length - .4, ticks: keys.map((k, i) => [i, TI_EQ[k].name.replace(", ", " ").replace(" taps", "").replace(" tap", "")]), name: "" }, y: { from: -16.5, to: top, name: "Sensitivity (dBm)" },
      bands: keys.flatMap((k, i) => seen.get(k)?.best ? [{ x: [i - .3, i + .3], y: [-16.5, seen.get(k).dbm], k: k === s.now.o.eq ? "ink" : "a", o: .4 }] : []),
      notes: keys.flatMap((k, i) => !seen.has(k) ? [] : [{ x: i, y: seen.get(k).best ? seen.get(k).dbm + .3 : -10, text: seen.get(k).best ? tiNum(seen.get(k).dbm) : "closed", k: seen.get(k).best ? "a" : "bad" }]) });
  } };

const tiShut = "The eye is closed. No optical power helps, because the interference grows with it.";
const tiCost = r => r.best ? r.dbm - tiRun({ ...r.o, gd: 0 }).dbm : 99;
const TI_CHAPTERS = [
  {
    name: "Only a resistor", start: { ...TI_START, r: 800 }, knobs: ["r"],
    text: `The drawing is the whole testbench. Light at 25 Gb/s makes a current in the photodiode, something turns that current into a voltage, and a clocked comparator decides each bit. For now that something is a resistor.
      The score is the receiver sensitivity: the smallest optical swing that gives one error in 10¹² bits. Lower is better.`,
    math: ({ now: r }) => String.raw`<p>The signal grows with $R$, the thermal noise only with $\sqrt R$:</p>
      $$V=IR,\qquad \overline{v_n^2}=\frac{kT}{C}$$
      <p>So make $R$ large. But the diode has to charge its own capacitance through it:</p>
      $$f_{3dB}=\frac{1}{2\pi RC}=${amTexU(r.bw, "Hz")}$$
      <p>A bit lasts 40 ps, and the time constant now is ${(r.o.r ? r.o.r * 110e-15 * 1e12 : 0).toFixed(0)} ps. If the voltage has not settled when the next bit comes, the bits mix.</p>
      <p>Assumed until a chapter says otherwise: two-level signals, no equalizer or other DSP, no error correction, and a clock without jitter.</p>`,
    ask: "Find the resistor with the best receiver sensitivity.",
    goal(s) { const r = s.now, best = tiLess(tiOver(r.o, "r")), ok = r.amps <= 1.03 * best.amps; return [ok, ok ? `${tiSens(r)} with ${amOhm(r.o.r)}. Below it the signal drowns in the comparator's noise, above it the bits smear. The same tug of war runs through this whole lab.` : !r.best ? tiShut : s.tried.size > 1 ? `${tiSens(r)}, with ${tiGhz(r.bw)} of bandwidth.` : ""]; },
    figs: [tiFigBench, tiFigSensR, tiFigEye, { ...tiFigMag, wide: true }],
  },
  {
    name: "Add an amplifier", start: { ...TI_START, rf: 200 }, knobs: ["rf"],
    text: "Put an inverter behind the diode and the resistor around it. The inverter holds its own input still, so the diode's capacitance hardly charges. The resistor can grow without the same loss of speed.",
    math: ({ now: r }) => String.raw`<p>With a gain $A$ the diode sees</p>
      $$R_{in}=\frac{R_F}{1+A},\qquad A=${tiDevice({}).a0.toFixed(1)}$$
      <p>$${amTexU(r.o.rf / (1 + tiDevice({}).a0), "Ω").replace("Ω", String.raw`\Omega`)}$ now. That alone would be very fast. But the inverter has its own pole $f_A$ at the output, and the two together give</p>
      $$f_{3dB}\approx\sqrt{\frac{A\,f_A}{2\pi R_FC_T}}$$
      <p>Turn it around and you get the <b>transimpedance limit</b>:</p>
      $$R_F\le\frac{A\,f_A}{2\pi C_T\,f_{3dB}^2}$$
      <p>Twice the bandwidth costs four times the resistance. $A f_A$ belongs to the technology: no sizing trick escapes it.</p>`,
    ask: "The best plain resistor had 200 Ω and 7.2 GHz. Get at least 450 Ω of transimpedance, and no less bandwidth.",
    goal(s) { const r = s.now, ok = r.z0 >= 450 && r.bw >= 7.2e9; return [ok, ok ? `${amOhm(r.z0)} with ${tiGhz(r.bw)}. That is ${tiNum(tiRun({ ...TI_START, r: 200 }).dbm - r.dbm)} dB better sensitivity than the best resistor alone.` : r.z0 < 450 ? `${amOhm(r.z0)}. A little less than the resistor itself, because the gain is finite.` : `${amOhm(r.z0)}, but only ${tiGhz(r.bw)}.`]; },
    figs: [tiFigBench, tiFigMag, tiFigEye, tiFigSensRf, tiFigTrade],
  },
  {
    name: "Where the noise comes from", start: { ...TI_START, rf: 200 }, knobs: ["rf"],
    text: "Two things hiss here: the feedback resistor and the transistors. To compare them with the signal, express both as a current at the input. One of them is flat. The other rises with frequency.",
    math: ({ now: r }) => String.raw`$$\overline{i_n^2}(f)=\underbrace{\frac{4kT}{R_F}}_{\text{resistor}}+\underbrace{\frac{4kT\gamma}{g_m}\left(\frac1{R_F^2}+(2\pi fC_T)^2\right)}_{\text{transistors}}$$
      <p>The transistors make a noise <i>voltage</i>. To produce it at the gate, a current must drive the capacitance there, and that takes more the higher the frequency.</p>
      <p>So the noise in the band grows as $C_T^2f_{3dB}^3$, much faster than the bandwidth.</p>
      <p>Now the resistor makes ${(100 * r.rfPart / (r.rfPart + r.fetPart)).toFixed(0)}% of the noise power, and the total is ${(r.hiss * 1e6).toFixed(2)} µA.</p>`,
    ask: "Which part rises with frequency? Then bring the input noise below 1 µA.",
    answers: [["The resistor", () => "Its 4kT/R is the same at every frequency. Look at the flat line."], ["The transistors", () => "Yes. The diode's capacitance turns their voltage noise into a current that grows with frequency.", true]],
    goal(s) { const r = s.now, ok = s.answered && r.hiss <= 1e-6; return [ok, ok ? `${(r.hiss * 1e6).toFixed(2)} µA, but ${tiGhz(r.bw)} is left. A larger resistor lowers its own noise, and it also cuts off the band where the transistors are loud.` : s.answered ? `${(r.hiss * 1e6).toFixed(2)} µA with ${tiGhz(r.bw)}.` : ""]; },
    figs: [{ ...tiFigHiss, wide: true }, tiFigTrade, tiFigSensRf],
  },
  {
    name: "How wide a transistor", start: { ...TI_START, w: 120 }, knobs: ["w"],
    text: "A wider inverter has more gm and so less noise voltage. It also hangs its own gate on the input. At some width, more transistor stops helping.",
    math: ({ now: r }) => String.raw`<p>With $g_m=2\pi f_T C_g$, the rising part of the noise goes as</p>
      $$\frac{(C_{PD}+C_g)^2}{g_m}\propto\frac{(C_{PD}+C_g)^2}{C_g}$$
      <p>which is least when the gate matches the diode:</p>
      $$C_g=C_{PD}$$
      <p>Now $C_g=${(tiDevice({}).cgg * r.o.w * 1e15).toFixed(0)}$ fF against 80 fF. In this circuit the width also sets how fast the output moves, so a little more than the match is best.</p>`,
    ask: "Get within 0.2 dB of the best width, on no more than 1.5 mW.",
    goal(s) { const r = s.now, best = tiLess(tiOver(r.o, "w")), ok = r.best && r.dbm <= best.dbm + .2 && r.watts <= 1.5e-3; return [!!ok, ok ? `${tiSens(r)} on ${(r.watts * 1e3).toFixed(2)} mW. The valley is flat. The last ${Math.max(.01, r.dbm - best.dbm).toFixed(2)} dB would cost a third more power.` : !r.best ? tiShut : `${tiSens(r)} on ${(r.watts * 1e3).toFixed(2)} mW.`]; },
    figs: [tiFigSensW, tiFigWidth, tiFigMag, tiFigHiss],
  },
  {
    name: "Best, if", start: { ...TI_START, w: 120, rf: 200 }, knobs: ["w", "rf", "dsp", "fec"],
    text: "Now both at once. Every cell of the map is a finished receiver. One of them is the best, but only under the assumptions listed next to it. Two of those are yours to change: whether DSP follows, and whether errors are corrected.",
    math: ({ now: r }) => String.raw`<p><b>What this map assumes</b></p>
      <ul><li>Two-level signals at 25 Gb/s, random bits.</li>
      <li>${r.o.eq === "none" ? "<b>No DSP.</b> Nothing removes interference between bits." : "<b>DSP</b> with ideal taps, no quantization and no wrong decisions fed back. Its power is not counted."}</li>
      <li>${r.o.fec ? "<b>FEC</b> that repairs a raw error rate of 2.4×10⁻⁴, as RS(544,514) does. Its 3% of extra bits and its delay are not counted." : "<b>No FEC.</b> The raw error rate must be 10⁻¹²."}</li>
      <li>A clock without jitter, at the best instant.</li>
      <li>An 80 fF photodiode, and a comparator with 30 fF and 1 mV of noise.</li>
      <li>No package, no coil, no laser noise. Thermal noise only, typical process.</li></ul>
      <p>Then two things set the sensitivity, the noise $\sigma$ and the interference $h_k$:</p>
      $$I_{pp}\approx\frac{2Q\,\sigma}{h_0-\sum|h_k|},\quad Q=${r.o.fec ? "3.5" : "7.0"}$$
      <p>FEC lowers $Q$. DSP removes most of the $h_k$, for a change in $\sigma$.</p>
      <p>The rule of thumb of 0.6 to 0.7 times the bit rate has assumptions too: no DSP, and hardly any interference allowed. You are at ${(r.bw / TI.baud).toFixed(2)}.</p>`,
    ask: "Get within 0.2 dB of the best with no DSP and no FEC. Then switch the DSP on and find the best again.",
    goal(s) {
      const r = s.now, near = q => q.dbm <= tiLess(tiMapOf(q)).dbm + .2, plain = q => q.o.eq === "none" && !q.o.fec, first = [...s.tried].find(q => plain(q) && near(q)), ok = !!first && r.o.eq !== "none" && near(r);
      return [ok, ok ? `The best moved from ${tiGhz(first.bw)} to ${tiGhz(r.bw)}, from ${(first.bw / TI.baud).toFixed(2)} to ${(r.bw / TI.baud).toFixed(2)} of the bit rate, and the sensitivity from ${tiSens(first)} to ${tiSens(r)}. There is no best front end, only a best one for what follows it. The next chapters go back to no DSP and no FEC, then add equalizers one at a time.`
        : !r.best ? tiShut : plain(r) && near(r) ? `${tiSens(r)} at ${tiGhz(r.bw)}, the best under these assumptions. Now switch the DSP on. Is it still the best?`
          : first && plain(r) ? "Found once already. Now switch the DSP on." : s.tried.size > 1 ? `${tiSens(r)} at ${tiGhz(r.bw)}.${first && r.o.eq !== "none" ? ` The best with DSP is ${(r.dbm - tiLess(tiMapOf(r)).dbm).toFixed(1)} dB better.` : !first && !plain(r) ? " Start with DSP and FEC off." : ""}` : ""];
    },
    figs: [tiFigBench, { ...tiFigMap, legend: [["a", "stronger color, better"], ["ok", "the best"], ["ref", "best with no DSP, no FEC"], ["ink", "now"]] }, tiFigCloud],
  },
  {
    name: "Every frequency on time", start: { ...TI_START, rf: 400, gd: 60e-12 }, knobs: ["gd"],
    text: "Gain is half of the story. A package resonance now delays the middle of the band and leaves every magnitude as it was. Bandwidth and noise do not change at all. Watch the eye.",
    math: ({ now: r }) => String.raw`<p>A pulse keeps its shape if all of its frequencies arrive together. What counts is the slope of the phase:</p>
      $$\tau_g=-\frac{1}{2\pi}\frac{d\phi}{df}$$
      <p>A constant $\tau_g$ only shifts the pulse. Its <b>variation</b> over the band, here from 0 to 12.5 GHz, smears it. Now that is</p>
      $$\Delta\tau_g=${(r.gdv * 1e12).toFixed(0)}\ \text{ps}=${(r.gdv / TI_UI).toFixed(2)}\ \text{UI}$$
      <p>A Bode plot of the magnitude hides this completely.</p>`,
    ask: "Allow as much extra delay as you can for less than 0.5 dB of sensitivity.",
    goal(s) { const r = s.now, c = tiCost(r), next = tiCost(tiRun({ ...r.o, gd: r.o.gd + 5e-12 })), ok = c < .5 && next >= .5; return [ok, ok ? `${tiPs(r.o.gd)} costs ${c.toFixed(2)} dB. That is ${(r.o.gd / TI_UI).toFixed(2)} of a bit. The cost grows faster than the delay, so small ripples are harmless and large ones are not.` : !r.best ? tiShut : c < .5 ? `${c.toFixed(2)} dB. There is room for more.` : `${c.toFixed(1)} dB of sensitivity lost, with the same bandwidth and the same noise.`]; },
    figs: [tiFigBench, tiFigDelay, tiFigEye, tiFigMag, tiFigSensGd],
  },
  {
    name: "A coil for free", start: { ...TI_START }, knobs: ["lin"],
    text: "Put a small inductor between the diode and the amplifier. It keeps the two capacitances apart, so that the first fast edge does not have to charge both.",
    math: ({ now: r }) => String.raw`<p>The coil and the two capacitances in series resonate at</p>
      $$f_0=\frac{1}{2\pi\sqrt{L\,\dfrac{C_{PD}C_g}{C_{PD}+C_g}}}${r.o.lin ? `=${amTexU(1 / 2 / Math.PI / Math.sqrt(r.o.lin / (1 / TI.cpd + 1 / (tiDevice({}).cgg * r.o.w))), "Hz")}` : ""}$$
      <p>Below that, it lifts the gain just where it would drop. An ideal coil makes no noise.</p>
      <p>The price is ringing: peaking now is ${Math.max(0, r.peak).toFixed(1)} dB, and the delay varies by ${(r.gdv * 1e12).toFixed(0)} ps up to Nyquist. If $f_0$ is well above Nyquist, that barely changes.</p>`,
    ask: "Save at least 0.9 dB against no coil.",
    goal(s) { const r = s.now, gain = tiRun({ ...r.o, lin: 0 }).dbm - r.dbm, ok = gain >= .9; return [ok, ok ? `${gain.toFixed(1)} dB better sensitivity, for no power at all. The bandwidth hardly moved. What improved is the edge of each bit.` : r.o.lin ? `${tiNum(gain, 1)} dB. ${r.o.lin > 4e-10 ? "The ringing now lands on the next bits." : ""}` : ""]; },
    figs: [tiFigBench, tiFigSensL, tiFigEye, tiFigMag, tiFigDelay],
  },
  {
    name: "Give up bandwidth", start: { ...TI_START, w: 40, rf: 500, eq: "ffe5" }, knobs: ["w", "rf"],
    text: `The map showed that DSP moves the best design. Here is why, with the simplest kind: a feed-forward filter (FFE) with five taps, one bit apart, and no FEC. Interference that is known can be subtracted.
      Noise cannot. So should the amplifier still be fast?`,
    math: ({ now: r }) => String.raw`<p>The FFE adds weighted copies of the signal, one bit apart:</p>
      $$y=\sum_k w_kx(t-kT)$$
      ${r.best ? `<p>Its taps now: $${r.best.taps.map(x => x.toFixed(2)).join(",\\ ")}$.</p>` : ""}
      <p>It undoes the slow tail, and it also adds up the noise:</p>
      $$\sigma^2\to\sigma^2\sum_{j,k}w_jw_k\rho_{jk}${r.best ? `,\\ \\text{here}\\times${(r.best.sigma / Math.hypot(r.vn, TI.slicer)).toFixed(2)}` : ""}$$
      <p>But a larger $R_F$ lifts the signal in proportion, and the transistor noise that rises with $f$ is cut off before it reaches the filter.</p>`,
    ask: "Move to a design within 0.2 dB of the new best.",
    goal(s) { const r = s.now, bare = tiBare(), ok = r.dbm <= tiLess(tiMapOf(r)).dbm + .2; return [ok, ok ? `${tiSens(r)}, ${tiNum(bare.dbm - r.dbm)} dB better than anything without an equalizer. The bandwidth is ${tiGhz(r.bw)}, or ${(r.bw / TI.baud).toFixed(2)} of the bit rate. Design for noise, and let the equalizer restore the speed.` : !r.best ? tiShut : `${tiSens(r)} with ${tiGhz(r.bw)}.${s.tried.size > 2 ? " Is all of that bandwidth needed?" : ""}`]; },
    figs: [tiFigBench, tiFigMap, tiFigPulse, tiFigEye],
  },
  {
    name: "What each equalizer costs", start: { ...TI_START, w: 30, rf: 2000 }, knobs: ["eq"],
    text: "The amplifier is slow and quiet now, 4 GHz for 25 Gb/s. Without help its eye is shut. Three kinds of equalizer can open it, and each one treats the noise differently.",
    math: ({ now: r }) => String.raw`<p><b>CTLE</b>: an amplifier stage that lifts high frequencies. It lifts the noise there too, and adds $4\ \text{nV}/\sqrt{\text{Hz}}$ of its own.</p>
      <p><b>FFE</b>: subtracts delayed copies, noise included.</p>
      <p><b>DFE</b>: subtracts bits it has already decided. Decisions carry no noise:</p>
      $$y_n=x_n-\sum_kd_k\,\hat b_{n-k}$$
      <p>But it can only remove what comes <i>after</i> a bit, and one wrong decision can spoil the next.</p>
      <p>${r.best ? `Now the noise at the decision is ${(r.best.sigma * 1e3).toFixed(2)} mV and the main cursor ${(r.best.h).toFixed(0)} Ω.` : "Now the eye is closed."}</p>`,
    ask: "Try a CTLE, an FFE and a DFE. Then get a sensitivity below −14.4 dBm with at most 4 taps.",
    goal(s) {
      const r = s.now, seen = new Set([...s.tried].map(q => q.o.eq)), all = seen.has("ctle") && (seen.has("ffe3") || seen.has("ffe5")) && (seen.has("dfe1") || seen.has("dfe2")), ok = all && r.dbm <= -14.4 && tiCount(r) <= 4;
      return [ok, ok ? `${r.eq.name}: ${tiSens(r)}. Low-frequency tails suit a DFE, since it removes them without touching the noise. The FFE is there for what a DFE cannot reach: interference that arrives before the bit.` : r.dbm <= -14.4 && tiCount(r) <= 4 ? "Good. Now compare it with the kinds you have not tried." : !r.best ? tiShut : `${r.eq.name}: ${tiSens(r)}${r.boost ? `, with ${r.boost} dB of peaking` : ""}${tiCount(r) > 4 ? ", but too many taps" : ""}.`];
    },
    figs: [tiFigBench, tiFigBars, tiFigPulse, tiFigEye],
  },
  {
    name: "Delay, equalized", start: { ...TI_START, w: 40, rf: 500, gd: 40e-12 }, knobs: ["eq", "rf"],
    text: "Bring the package back, with 40 ps of extra delay in the middle of the band. Without an equalizer that was ruinous. Does group delay still matter when one follows?",
    math: ({ now: r }) => String.raw`<p>Delay variation is linear distortion, like missing bandwidth. A filter can undo it in principle:</p>
      $$H_{eq}(f)\approx\frac{1}{H(f)}$$
      <p>and it need not lift the noise, because the magnitude is already right. What it needs is <b>reach</b>: enough taps to span the time over which the energy is spread, on both sides of the bit.</p>
      <p>The delay is ${(TI_UI ? r.o.gd / TI_UI : 0).toFixed(1)} UI. Its cost with this receiver:</p>
      $$${r.best ? tiCost(r).toFixed(2) + String.raw`\ \text{dB}` : String.raw`\text{the eye is closed}`}$$`,
    ask: "Bring the cost of the delay to 0.6 dB or less, and the sensitivity below −14 dBm.",
    goal(s) { const r = s.now, c = tiCost(r), ok = c <= .6 && r.dbm <= -14; return [ok, ok ? `${c.toFixed(2)} dB, against ${tiCost(tiRun({ ...TI_START, gd: 40e-12 })).toFixed(1)} dB for the bare receiver. With an equalizer, group delay is a matter of tap count. Without one, or with a DFE alone, it decides the design.` : !r.best ? tiShut : `The delay costs ${c.toFixed(2)} dB, and the sensitivity is ${tiSens(r)}.`]; },
    figs: [tiFigBench, tiFigDelay, tiFigPulse, tiFigEye, { ...tiFigSensRf, name: "Receiver sensitivity" }],
  },
  {
    name: "Your receiver", start: { ...TI_START, w: 80, rf: 400, gd: TI_LAST.gd }, knobs: ["w", "rf", "lin", "eq"],
    text: "The package stays, with 20 ps of delay variation. Everything else is yours. Decide first how much bandwidth to give up, then what will bring it back.",
    math: ({ now: r }) => String.raw`<p>Your receiver in numbers:</p>
      $$\begin{array}{l|r}\text{transimpedance}&${amTexU(r.z0, "Ω").replace("Ω", String.raw`\Omega`)}\\\text{bandwidth / bit rate}&${(r.bw / TI.baud).toFixed(2)}\\\text{input noise}&${(r.hiss * 1e6).toFixed(2)}\ \mu\text{A}\\\text{delay variation}&${(r.gdv * 1e12).toFixed(0)}\ \text{ps}\\\text{taps}&${tiCount(r)}\end{array}$$
      <p>The order that works: choose the equalizer you can afford, then the largest $R_F$ it can handle, then the width, then the coil.</p>`,
    ask: "Meet all three targets.",
    spec: ({ now: r }) => [
      [r.dbm <= TI_LAST.dbm, `Sensitivity of ${labSign(TI_LAST.dbm, 1)} dBm or less`, r.best ? `${labSign(Math.ceil(r.dbm * 10 - 1e-6) / 10, 1)} dBm` : "closed"],
      [r.watts <= TI_LAST.watts, `${TI_LAST.watts * 1e3} mW or less in the amplifier`, `${(Math.ceil(r.watts * 1e5) / 100).toFixed(2)} mW`],
      [tiCount(r) <= TI_LAST.taps, `At most ${TI_LAST.taps} taps`, String(tiCount(r))],
    ],
    goal(s) { const r = s.now, ok = r.dbm <= TI_LAST.dbm && r.watts <= TI_LAST.watts && tiCount(r) <= TI_LAST.taps; return [ok, ok ? `Done: ${tiSens(r)}, ${tiNum(tiRun({ ...TI_START, r: 200 }).dbm - r.dbm)} dB better than a resistor alone. The editor opens the amplifier, whose gain should fall 3 dB at ${tiGhz(tiRun({ ...r.o, gd: 0 }).bw)}.` : !r.best ? tiShut : r.watts > TI_LAST.watts ? "Too much power. A narrower inverter costs little sensitivity." : tiCount(r) > TI_LAST.taps ? "Too many taps." : `${tiSens(r)}. ${r.eq.dfe ? r.bw > 6e9 ? "The equalizer could handle less bandwidth." : "Close. What else is free?" : "Which equalizer leaves the noise alone?"}`]; },
    figs: [tiFigBench, tiFigEye, tiFigPulse, tiFigTrade, tiFigSensRf],
  },
];

function tiStats({ now: r }) {
  return [["Receiver sensitivity", r.best ? `${tiNum(r.dbm)} dBm` : "–", r.best ? `${(r.amps * 1e6).toFixed(0)} µA of diode swing` : "the eye is closed"], ["Bandwidth", tiGhz(r.bw), `${(r.bw / TI.baud).toFixed(2)} of the bit rate`],
    ["Input noise", `${(r.hiss * 1e6).toFixed(2)} µA`, "before the comparator's 1 mV"], ["Delay variation", tiPs(r.gdv), "from 0 to 12.5 GHz"]];
}

// The amplifier alone as a schematic. 100 kOhm makes a current source for the test signal.
const tiDesign = r => ({ w: r.o.w, rf: r.o.rf, lin: r.o.lin, bias: tiDevice({}).v });
function tiBuild(sch, d, analysis) {
  const t = fetSheet(), input = d.lin ? "LIN,p1" : "MN1,g";
  t.add("VDD", "vdc", 620, 90, { V: FET_VDD }).gnd("VDD,p2", 620, 180).add("MP1", "sky130_pfet", 400, 120, fetNfet(2 * d.w), { rot: 180, flip: true }).add("MN1", "sky130_nfet", 400, 300, fetNfet(d.w));
  t.wire("VDD,p1", "MP1,s").wire("MP1,b", "MP1,s").wire("MP1,g", "MN1,g").wire("MP1,d", "MN1,d").gnd("MN1,s", 420, 400).wire("MN1,b", "MN1,s").add("RF", "resistor", 380, 220, { R: d.rf }).wire("MN1,g", "RF,p1").wire("RF,p2", "MN1,d");
  t.add("VIN", "vdc", 30, 330, { V: +d.bias.toFixed(5) }).gnd("VIN,p2", 30, 420).add("RIN", "resistor", 90, 290, { R: 1e5 }).wire("VIN,p1", "RIN,p1").add("CPD", "capacitor", 180, 360, { C: TI.cpd }, { rot: 90 }).wire("RIN,p2", "CPD,p1").gnd("CPD,p2", 190, 440);
  if (d.lin) t.add("LIN", "inductor", 260, 290, { L: d.lin }).wire("LIN,p2", "MN1,g");
  t.wire("RIN,p2", input).add("CL", "capacitor", 540, 300, { C: TI.cl }, { rot: 90 }).wire("MN1,d", "CL,p1").gnd("CL,p2", 550, 380);
  t.probe("in_v", "VIN,p1").probe("out_v", "MN1,d").into(sch, analysis, { mode: "ac", f_start: 1e7, f_stop: 1e11, points: 101 });
}

function initTiaLab(openInEditor) {
  let stage = null;
  return async () => {
    await fetLoad();
    stage ||= labBoard({
      id: "tia-lab", title: "A quiet receiver front end", chapters: TI_CHAPTERS, knobs: TI_KNOBS, stats: tiStats, run: tiSet,
      about: `An inverter with a feedback resistor in SKY130, its PFET twice as wide as the NFET, from tables of the PDK's BSIM4 model, typical corner at 27 °C. 25 Gb/s two-level signals, 80 fF of photodiode, 30 fF of load, 0.9 A/W. Receiver
        sensitivity is the optical modulation amplitude for an error rate of 10⁻¹². The error rate counts the seven largest interfering bits exactly and the rest as noise, at the best sampling phase. FFE taps minimise the mean square error. The comparator adds 1 mV, and the CTLE
        stage has unity gain at DC. DFE decisions are taken as correct. Not included: flicker noise, power of the equalizers, jitter, mismatch, and coil losses beyond 0.5 Ω. The package's delay is an all-pass response around 6 GHz. The
        editor opens the amplifier without the package and the equalizer. A 100 kΩ resistor feeds it, so its curve reads 100 dB below the transimpedance in dBΩ.`,
      edit: ({ now }) => openInEditor(tiDesign(now)),
    });
    stage.open();
  };
}
