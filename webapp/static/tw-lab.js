// "Co-designing a traveling-wave modulator": a full-screen lab on a 106 GBd PAM4
// silicon Mach-Zehnder modulator.
//
// Everything follows from the telegrapher's equations of the loaded electrode and
// one integral along it, both in closed form. tests/test_tw_lab.py holds the
// response and the eye to the circuit solver's pn_phase_shifter_tw, and TDECQ to stateye.
// Needs lab-stage.js, lab-kit.js, eq-lab.js (eqSolve, eqTail, eqDot) and mrm-lab.js (mrFilter, mrTail, MR_BITS).

const TW_C = 299792458, TW_UI = 1 / 106.25e9, TW_NYQ = .5 / TW_UI;
// Junction and guide, with the parameter names of pn_phase_shifter_tw.
const TW_PN = { vpil_vcm: 1.5, vref: 2, vbi: .85, cj0_ff_um: .3, rf_loss_dB_cm: 2, n_group: 4, dloss_dB_cm: 1 };
// Assumptions of this lab.
const TW_MORE = {
  fixed_db: 3,                           // its couplers and splitters
  resist: 20, loss_db: 6, absorb: 2,     // doping of strength d: resist / d [Ohm mm] in series, and loss_db + absorb d of optical loss [dB/cm]
  tr: 4e-12,                             // driver edges
};
const TW_SER = 4.56e-4, TW_QT = 3.4142;  // target of 802.3dj, and the definition's argument of the normal tail
const twDepth = v => (Math.sqrt(1 + v / TW_PN.vbi) - 1) / (Math.sqrt(1 + TW_PN.vref / TW_PN.vbi) - 1);   // depletion, 1 at vref
const twSeries = o => TW_MORE.resist / o.dope * 1e-3;                 // resistance in series with a metre of junction [Ohm m]
const twDoped = o => TW_MORE.loss_db + TW_MORE.absorb * o.dope;
const twOptLoss = o => twDoped(o) - TW_PN.dloss_dB_cm * twDepth(o.bias);

// What one design has at frequency f. Lengths in metres, everything per unit length.
function twLine(o, f) {
  const w = 2 * Math.PI * Math.max(f, 1e6), C = labCx, np = o.lossless ? 0 : TW_PN.rf_loss_dB_cm * 100 / 8.685889638;
  const l = o.z0 * o.nrf / TW_C, c = o.nrf / o.z0 / TW_C, r = 2 * o.z0 * np;
  const cj = TW_PN.cj0_ff_um * 1e-9 / Math.sqrt(1 + o.bias / TW_PN.vbi), rs = o.lossless ? 0 : twSeries(o);
  const drop = C.div([1, 0], [1, w * cj * rs]);          // junction voltage over line voltage
  const y = C.add([0, w * c], C.mul([0, w * cj], drop)), z = [r, w * l];
  return { w, gamma: C.sqrt(C.mul(z, y)), zc: C.sqrt(C.div(z, y)), drop, cj };
}
// Mean junction voltage that the light meets on its way, per volt of the driver's
// open-circuit EMF, without the light's own delay; and the voltage profile behind it when `at` lists positions 0..1.
function twResponse(o, f, at) {
  const C = labCx, { w, gamma: g, zc, drop } = twLine(o, f), L = o.len * 1e-3, src = [o.rsrc, 0], end = [o.rterm, 0];
  const back = C.div(C.sub(end, zc), C.add(end, zc)), trip = C.mul(back, C.exp([-2 * g[0] * L, -2 * g[1] * L]));
  const zin = C.mul(zc, C.div(C.add([1, 0], trip), C.sub([1, 0], trip)));
  const start = C.div(C.div(zin, C.add(zin, src)), C.add([1, 0], trip));   // forward wave at the input
  const beta = w * TW_PN.n_group / TW_C, mean = x => { const u = [x[0] * L, x[1] * L]; return C.abs(u) < 1e-6 ? [1, 0] : C.div(C.sub(C.exp(u), [1, 0]), u); };
  const forward = mean([-g[0], beta - g[1]]), backward = C.mul(trip, mean([g[0], beta + g[1]]));
  const h = C.mul(C.mul(start, drop), C.add(forward, backward));
  const out = { h };
  if (at) out.seen = at.map(u => { const z = u * L; return C.mul(C.mul(start, drop),
    C.add(C.exp([-g[0] * z, (beta - g[1]) * z]), C.mul(trip, C.exp([g[0] * z, (beta + g[1]) * z])))); });
  return out;
}
// Junction voltage over line voltage [dB] at `ghz`.
const twJunction = (o, ghz) => 20 * Math.log10(labCx.abs(twLine(o, ghz * 1e9).drop));
// The same junction as one lump at the end of a short wire.
function twLumped(o, f) {
  const { w, cj } = twLine(o, f), L = o.len * 1e-3;
  return { h: labCx.div([1, 0], [1, w * cj * L * (o.rsrc + twSeries(o) / L)]), zc: [NaN, 0] };
}

// Volts for pi at this bias, from the slope of the depletion law.
function twVpi(o) {
  const g = Math.sqrt(1 + TW_PN.vref / TW_PN.vbi) - 1;
  const slope = TW_PN.vref / 2 / TW_PN.vpil_vcm / g / 2 / TW_PN.vbi / Math.sqrt(1 + o.bias / TW_PN.vbi);   // half waves per volt and cm
  return 1 / (2 * slope * o.len * .1);
}

const TW_FREQ = labRange(0, 110e9, 221);
// Electrical length and small-signal figures of merit.
function twElectric(o) {
  const of = o.lumped ? twLumped : twResponse, dc = labCx.abs(of(o, 0).h), n = twLine(o, TW_NYQ);
  const eo = TW_FREQ.map(f => 20 * Math.log10(labCx.abs(of(o, f).h) / dc));
  let bw = 110;
  for (let i = 1; i < eo.length; i++) if (eo[i] < -3) { bw = (TW_FREQ[i - 1] + (TW_FREQ[1]) * (eo[i - 1] + 3) / (eo[i - 1] - eo[i])) / 1e9; break; }
  const nyq = 20 * Math.log10(labCx.abs(of(o, TW_NYQ).h) / dc), low = twLine(o, 1e9);
  return { dc, eo, bw, nyq, z: low.zc[0], index: n.gamma[1] * TW_C / n.w, loss: n.gamma[0] * 8.685889638 / 100,     // dB/cm at Nyquist
    lossAt: f => twLine(o, f).gamma[0] * 8.685889638 * o.len * 1e-3 };
}

const twAhead = taps => Math.floor((taps - 1) / 4);     // taps before the main one
const TW_N = MR_BITS.length;
// Drive of one arm: raised-cosine edges between PAM4 `levels`, one pattern long.
function twPattern(bits, levels = [-1, -1 / 3, 1 / 3, 1]) {
  const S = LAB_OSR, n = bits.length, v = new Float64Array(n * S), half = TW_MORE.tr / TW_UI / 2;
  for (let k = 0; k < n; k++) for (let i = 0; i < S; i++) {
    const [a, b, c] = [-1, 0, 1].map(d => levels[bits[(k + d + n) % n]]), u = i / S;
    const edge = x => .5 - .5 * Math.cos(Math.PI * Math.min(1, Math.max(0, x / 2 / half + .5)));
    v[k * S + i] = u < .5 ? a + (b - a) * edge(u) : b + (c - b) * edge(u - 1);
  }
  return v;
}
// Light out of the interferometer [W] when the drive turns the arms by `x` [rad]. It is locked
// `lock` degrees below quadrature, towards the null.
const twOut = (o, x) => twTop(o) / 2 * (1 + Math.sin(x - o.lock * Math.PI / 180));
// The four levels once settled: phase of the outer ones [rad], drive levels, and light [W].
// With `even`, the driver places the inner two so that the light comes out evenly spaced.
function twLevels(o) {
  const swing = twTurn(o) * labCx.abs((o.lumped ? twLumped : twResponse)(o, 0).h), [low, high] = [-1, 1].map(v => twOut(o, v * swing));
  const inner = o.even ? [1, 2].map(k => (Math.asin(2 * (low + (high - low) * k / 3) / twTop(o) - 1) + o.lock * Math.PI / 180) / swing) : [-1 / 3, 1 / 3];
  const drive = [-1, ...inner, 1];
  return { swing, drive, light: drive.map(v => twOut(o, v * swing)) };
}
// Light out of the modulator for a pattern [W]: the EO response, then the sine of the interferometer.
// `span` is the length of one period of the drive [s].
function twLight(o, drive = twPattern(MR_BITS, twLevels(o).drive), span = TW_N * TW_UI) {
  const n = drive.length, re = Float64Array.from(drive), im = new Float64Array(n), of = o.lumped ? twLumped : twResponse;
  labFft(re, im);
  for (let k = 0; k <= n / 2; k++) {
    const f = k / span, [a, b] = f < 700e9 ? of(o, f).h : [0, 0];
    for (const [i, s] of k && k < n / 2 ? [[k, 1], [n - k, -1]] : [[k, 1]]) { const x = re[i]; re[i] = x * a - im[i] * b * s; im[i] = x * b * s + im[i] * a; }
  }
  labFft(re, im, true);
  const turn = twTurn(o);
  return re.map(v => twOut(o, turn * v));
}
const twTop = o => o.laser * 1e-3 * 10 ** (-(TW_MORE.fixed_db + twOptLoss(o) * o.len * .1) / 10);
// Phase between the arms per unit of h * drive: each arm swings `volts` peak to peak into a matched load.
const twTurn = o => Math.PI * 2 * o.volts / twVpi(o);

// TDECQ with a feed-forward reference equalizer of `taps` taps, `ahead` of them early.
// The taps minimize the mean squared error with the noise they have to pass, as P802.3dj
// specifies, with the main one at 0.9 or more. It also allows one decision-feedback tap, left out here.
function twScore(y, oma, taps, ahead) {
  const N = TW_N, S = LAB_OSR, n = y.length, avg = labMean(y), floor = .9;
  const read = t => { const v = new Float64Array(N), j = Math.floor(t), f = t - j;
    for (let k = 0, i = ((j % n) + n) % n; k < N; k++, i = (i + S) % n) v[k] = y[i] * (1 - f) + y[i + 1 === n ? 0 : i + 1] * f - avg; return v; };
  const want = Float64Array.from(MR_BITS, b => b / 3 - .5), M = Math.max(taps, 1);
  const fit = (at, noise) => {
    const c = read(at), lag = Array.from({ length: M }, (_, m) => { let s = 0; for (let k = 0; k < N; k++) s += c[k] * c[(k + m) % N]; return s / N; });
    const to = Array.from({ length: M }, (_, i) => { let s = 0; for (let k = 0; k < N; k++) s += c[(k - i + ahead + N) % N] * want[k]; return s / N; });
    const A = () => Array.from({ length: M }, (_, i) => Array.from({ length: M }, (_, j) => lag[Math.abs(i - j)] + (i === j ? noise * noise : 0)));
    let w = eqSolve(A(), to.slice());
    const sum = w.reduce((a, b) => a + b, 0);
    if (M > 1 && w[ahead] < floor * sum) {
      const d = Array.from({ length: M }, (_, i) => (i === ahead) - floor), v = eqSolve(A(), d.slice()), l = eqDot(w, d) / eqDot(v, d);
      w = w.map((x, i) => x - l * v[i]);
    }
    return { at, w, gain: eqDot(w, to) };
  };
  const errors = (sides, sd) => {        // the worse of two instants, 0.1 UI apart, with the best thresholds
    let bad = 0;
    for (const v of sides) {
      let sum = 0;
      for (const e of [-1, 0, 1]) {
        let least = Infinity;
        for (const trim of [-.02, -.01, 0, .01, .02]) {
          const cut = (e / 3 + trim) * oma; let s = 0;
          for (let k = 0; k < N; k++) if (MR_BITS[k] === e + 1) s += mrTail((cut - v[k]) / sd); else if (MR_BITS[k] === e + 2) s += mrTail((v[k] - cut) / sd);
          least = Math.min(least, s);
        }
        sum += least;
      }
      bad = Math.max(bad, sum / N);
    }
    return bad;
  };
  const room = f => {
    const sum = f.w.reduce((a, b) => a + b, 0), w = f.w.map(x => x / sum), ceq = Math.hypot(...w);
    const sides = [-.05, .05].map(d => { const v = new Float64Array(N); w.forEach((x, i) => { const c = read(f.at + d * S - (i - ahead) * S); for (let k = 0; k < N; k++) v[k] += x * c[k]; }); return v; });
    let a = oma * .002, b = oma / 6 / TW_QT * 1.3;
    if (errors(sides, a) > TW_SER) return { room: 0, ceq, w };
    for (let i = 0; i < 16; i++) { const m = (a + b) / 2; if (errors(sides, m) > TW_SER) b = m; else a = m; }
    return { room: a / ceq, ceq, w };
  };
  let noise = oma * .035, best = null, start = null;
  for (let at = 0; at < 3 * S; at += 2) { const f = fit(at, noise); if (!start || f.gain > start.gain) start = f; }
  for (let turn = 0; turn < 2; turn++) for (const d of [-4, -2, 0, 2, 4]) {
    const f = fit(start.at + d, noise), r = room(f);
    if (!best || r.room > best.room) best = { ...r, at: f.at };
    if (d === 4 && best.room) { noise = best.room; start = { at: best.at }; }
  }
  const out = new Float64Array(n);
  best.w.forEach((x, i) => { const by = (i - ahead) * S; for (let k = 0; k < n; k++) out[k] += x * (y[(k - by + n) % n] - avg); });
  return { ...best, out: out.map(v => v + avg), avg, tdecq: best.room ? 10 * Math.log10(oma / 6 / TW_QT / best.room) : Infinity };
}

const twRun = labMemo(o => {
  const e = twElectric(o), levels = twLevels(o), [p0, p1, p2, p3] = levels.light, oma = p3 - p0;
  const r = { o, ...e, levels, vpi: twVpi(o), oma, omaDbm: labDb(oma * 1e3), er: labDb(p3 / p0), avgDbm: labDb(labMean(levels.light) * 1e3), rlm: 3 * Math.min(p1 - p0, p2 - p1, p3 - p2) / oma,
    // each arm's driver sees its source resistor in series with the line
    mw: 2 * 5 / 9 * o.volts ** 2 / (o.rsrc + o.rterm) * 1e3 };
  labLazy(r, "eye", () => {              // slower, so only for the chapters that show it
    const light = twLight(o), y = mrFilter(light), s = twScore(y, oma, o.taps, twAhead(o.taps));
    return { light, y, ...s, net: r.omaDbm - s.tdecq };
  });
  return r;
});

// ---------------- the lab ----------------
const TW_KNOBS = {
  len: { label: "Phase shifter length", values: [.25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4], show: v => `${v} mm` },
  z0: { label: "Bare line impedance", values: [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90], show: v => `${v} Ω` },
  nrf: { label: "Bare line RF index", values: [1.6, 1.8, 2, 2.2, 2.4, 2.6, 2.8, 3, 3.2], show: v => v.toFixed(1) },
  dope: { label: "Doping strength", values: labRange(1, 10, 10).map(Math.round), show: v => `${v}` },
  rterm: { label: "Termination", values: [20, 25, 30, 35, 40, 45, 50, 60, 70], show: v => `${v} Ω` },
  bias: { label: "Reverse bias", values: [1, 1.5, 2, 2.5, 3, 4], show: v => `${v} V` },
  taps: { label: "Reference FFE", values: [1, 5, 9, 15], show: v => v > 1 ? `${v} taps` : "none" },
  lock: { label: "Lock point below quadrature", values: labRange(0, 50, 11).map(Math.round), show: v => `${v}°` },
  even: { label: "Space the drive levels for even light", values: [false, true] },
  laser: { label: "Laser power", values: [12.5, 16, 20, 25, 32, 40], show: v => `${v} mW` },
  look: { label: "Look at", values: [5, 10, 20, 30, 40, 53, 70, 90], show: v => `${v} GHz` },
};
const TW_START = { len: 2, z0: 60, nrf: 2.4, dope: 4, rsrc: 50, rterm: 50, bias: 2, volts: 1.5, taps: 15, lumped: false, lossless: false, look: 40, laser: 16, lock: 0, even: false };
const TW_SPEC = { net: 1.6, tdecq: 1.8, er: 5.5 };
const TW_LIMIT = { er: 3.5, avg: 4 };      // 802.3dj proposal for 500 m at 200 Gb/s per lane: least extinction ratio [dB], most average power [dBm]
const twAllowed = er => TW_LIMIT.avg + labDb(2 * (10 ** (er / 10) - 1) / (10 ** (er / 10) + 1));      // OMA at that average power [dBm]
const twPasses = r => r.eye.net >= TW_SPEC.net && r.eye.tdecq <= TW_SPEC.tdecq && r.er >= TW_SPEC.er;
const twGhz = x => x >= 110 ? "over 110 GHz" : `${labFloor(x, 1)} GHz`;
const twBest = (values, name, score) => TW_KNOBS[name].values.map(v => twRun({ ...values, [name]: v })).reduce((a, b) => score(b) > score(a) ? b : a);
const twLoad = r => Math.abs(r.z - 50) / (r.z + 50);

// figures
const TW_BY_F = { from: 0, to: 110, name: "Frequency (GHz)" };
const twCurve = db => ({ at: TW_FREQ.map((f, i) => [f / 1e9, db[i]]) });
const twFigEo = (extra = () => [], legend = []) => ({
  name: "Electro-optic response", legend: [["a", "now"], ...legend],
  draw(svg, s) {
    labPlot(svg, { x: TW_BY_F, y: { from: -12, to: 3, name: "Response (dB)" },
      marks: [{ y: -3, text: "−3 dB" }, { x: TW_NYQ / 1e9, text: "Nyquist" }],
      lines: [...extra(s), { ...twCurve(s.now.eo), k: "a", wide: true }],
      dots: s.now.bw < 110 ? [{ x: s.now.bw, y: -3, k: "ink", r: 5 }] : [] });
  },
});
const twFigEye = equalized => ({
  name: equalized ? "After the reference FFE" : "Eye at the receiver", canvas: true,
  draw(canvas, { now: { eye, oma } }) {
    const avg = labMean(eye.y), at = eye.at;
    labDrawEye(canvas, equalized ? eye.out : eye.y, ((at % LAB_OSR) + LAB_OSR) % LAB_OSR, [avg - oma * .85, avg + oma * .85], "225,140,28", [], .16);
  },
});
// Figures of merit against one knob: the designs tried, then the whole curves once the goal is met.
const TW_MERITS = [["b", "OMA (dBm)", r => r.omaDbm], ["c", "TDECQ (dB)", r => r.eye.tdecq], ["ok", "OMA − TDECQ (dBm)", r => r.eye.net]];
const twFigSweep = (knob, xname, from, to, wide) => ({
  name: `By ${TW_KNOBS[knob].label.toLowerCase()}`, legend: TW_MERITS.map(([k, t]) => [k, t]), wide,
  draw(svg, s) {
    const values = TW_KNOBS[knob].values.filter(v => knob !== "len" || v >= .5), lo = values[0], hi = values.at(-1), pad = (hi - lo) * .05;
    labPlot(svg, { x: { from: lo - pad, to: hi + pad, name: xname }, y: { from, to, name: "dB, dBm" },
      lines: s.met ? TW_MERITS.map(([k, , get]) => ({ at: values.map(v => [v, get(twRun({ ...s.now.o, [knob]: v }))]), k, thin: true })) : [],
      dots: TW_MERITS.flatMap(([k, , get]) => [...s.tried].filter(r => Number.isFinite(get(r))).map(r => ({ x: r.o[knob], y: get(r), k, r: r === s.now ? 6 : 4 }))) });
  },
});

// The interferometer's curve with the four levels on it, in mW against the phase between the arms.
const twFigCurve = (more = () => []) => ({
  name: "Levels on the interferometer's curve", legend: [["a", "light out"], ["ink", "the four levels"], ["ref", "lock point"]],
  draw(svg, s) {
    const { o, levels } = s.now, at = v => v * levels.swing * 180 / Math.PI - o.lock, x = labRange(-90, 90, 91), top = twTop(o) * 1e3;
    labPlot(svg, { x: { from: -92, to: 92, ticks: [[-90, "null"], [-45, "−45°"], [0, "quadrature"], [45, "45°"], [90, "peak"]], name: "Phase between the arms" }, y: { from: 0, to: top * 1.05, name: "Power (mW)" },
      bands: [{ x: [at(-1), at(1)], k: "a" }], marks: [{ x: -o.lock, k: "ref" }, ...more(s)], lines: [{ at: x.map(d => [d, top / 2 * (1 + Math.sin(d * Math.PI / 180))]), k: "a", wide: true }],
      dots: levels.drive.map((v, i) => ({ x: at(v), y: levels.light[i] * 1e3, k: "ink", r: 5 })) });
  },
});
const twByLock = (s, set = {}) => TW_KNOBS.lock.values.map(lock => twRun({ ...s.now.o, lock, ...set }));
const TW_LOCK_AXIS = { from: -2, to: 52, name: "Lock point below quadrature (degrees)" };

const TW_CHAPTERS = [
  {
    name: "One lump", start: { ...TW_START, lumped: true }, knobs: ["len"],
    text: `Light runs through a reverse-biased PN junction, and the voltage on it shifts the light's phase. Wired up as one lump, the junction is a capacitor that
      the driver has to charge through its 50 Ω.`,
    math({ now: { o, bw, vpi } }) {
      const C = twLine(o, 0).cj * o.len * 1e-3 * 1e15;
      return String.raw`<p>The phase shift grows with length $L$, so the voltage for a phase of $\pi$ falls:</p>
        $$V_\pi=\frac{V_\pi L}{L}=${vpi.toFixed(1)}\ \text{V}$$
        <p>But the capacitance grows too, and with it the time constant with the source and the junction's series resistance $r_s$:</p>
        $$C_j=C_j'L=${C.toFixed(0)}\ \text{fF}$$
        $$f_{3\text{dB}}=\frac{1}{2\pi\,(R_s+r_s/L)\,C_j'L}=${bw.toFixed(1)}\ \text{GHz}$$
        <p>Divide the two and $L$ cancels. With $R_s\gg r_s/L$:</p>
        $$\frac{f_{3\text{dB}}}{V_\pi}\approx\frac{1}{2\pi R_s C_j'\,(V_\pi L)}=\text{const.}$$`;
    },
    ask: "The symbol rate is 106.25 GBd. Find a length with 30 GHz of bandwidth, then look at V-pi.",
    goal({ now: r }) {
      if (r.bw < 30) return [false, r.o.len < 2 ? `${twGhz(r.bw)}. Shorter.` : ""];
      return [true, `${twGhz(r.bw)}, with a V-pi of ${r.vpi.toFixed(0)} V. The extinction ratio is ${r.er.toFixed(1)} dB.
        The curve is the trade that length can make, and it never passes near both a low V-pi and a high bandwidth.`];
    },
    figs: [twFigEo(), {
      name: "Bandwidth against V-pi", legend: [["a", "every length"], ["ink", "now"]],
      draw(svg, { now: r, tried }) {
        const all = TW_KNOBS.len.values.map(len => twRun({ ...r.o, len }));
        labPlot(svg, { x: { from: 0, to: 80, name: "V-pi (V)" }, y: { from: 0, to: 60, name: "Bandwidth (GHz)" },
          marks: [{ y: 30, k: "ok", text: "30 GHz" }], lines: [{ at: all.map(x => [x.vpi, x.bw]), k: "a", thin: true }],
          dots: [...tried].map(x => ({ x: x.vpi, y: x.bw, k: x === r ? "ink" : "a", r: x === r ? 6 : 4, text: x === r ? `${x.o.len} mm` : "" })) });
      },
    }],
  },
  {
    name: "Load a line", start: { ...TW_START, z0: 50 }, knobs: ["z0"],
    text: `So make the capacitance part of a transmission line. The wave charges each slice of junction as it passes, and the driver only sees the line's
      impedance. But the junction changes the line it loads.`,
    math({ now: { o, z, index } }) {
      const l = o.z0 * o.nrf / TW_C, c = o.nrf / o.z0 / TW_C, { cj } = twLine(o, 0);
      return String.raw`<p>A bare line of impedance $Z_0$ and index $n_0$ has, per metre,</p>
        $$\begin{aligned}L'&=\frac{Z_0n_0}{c}=${(l * 1e9).toFixed(0)}\ \text{nH}\\[8pt]C'&=\frac{n_0}{Z_0c}=${(c * 1e12).toFixed(0)}\ \text{pF}\end{aligned}$$
        <p>The junction adds $C_j'=${(cj * 1e12).toFixed(0)}$ pF in parallel. That lowers the impedance and slows the wave:</p>
        $$Z=\sqrt{\frac{L'}{C'+C_j'}}=${z.toFixed(1)}\ \Omega$$
        $$n_\mu=c\sqrt{L'(C'+C_j')}=${index.toFixed(2)}$$
        <p>A mismatch with the 50 Ω source and termination reflects</p>
        $$\Gamma=\frac{50-Z}{50+Z}=${((50 - z) / (50 + z)).toFixed(3)}$$
        $$20\log_{10}\lvert\Gamma\rvert=${(20 * Math.log10(twLoad({ z }))).toFixed(0)}\ \text{dB}$$`;
    },
    ask: "Choose the bare line so that the loaded one matches 50 Ω, with reflections below −30 dB.",
    goal({ now: r }) {
      if (20 * Math.log10(twLoad(r)) > -30) return [false, `The loaded line is ${r.z.toFixed(1)} Ω. ${r.z < 50 ? "The bare line has to start higher." : "Too high."}`];
      return [true, `A ${r.o.z0} Ω bare line becomes ${r.z.toFixed(1)} Ω once loaded. The same 2 mm of junction went from ${twGhz(twRun({ ...r.o, lumped: true }).bw)} as a lump to ${twGhz(r.bw)}. Something other than RC limits it now.`];
    },
    figs: [twFigEo(s => [{ ...twCurve(twRun({ ...s.now.o, lumped: true }).eo), k: "ref", dash: true }], [["ref", "the same junction as one lump"]]), {
      name: "Impedance of the line", legend: [["b", "loaded"], ["ref", "bare"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: TW_BY_F, y: { from: 20, to: 100, name: "Impedance (Ω)" }, marks: [{ y: 50, k: "ok", text: "driver and termination" }],
          lines: [{ at: [[0, r.o.z0], [110, r.o.z0]], k: "ref", dash: true }, { at: TW_FREQ.filter(f => f >= 1e9).map(f => [f / 1e9, labCx.abs(twLine(r.o, f).zc)]), k: "b", wide: true }] });
      },
    }],
  },
  {
    name: "Race the light", start: { ...TW_START, len: 4, z0: 75, nrf: 1.8, lossless: true }, knobs: ["nrf", "look"],
    text: `The voltage is now a wave, and it has to keep pace with the light it modulates. For this chapter the line has no loss, so only the race is left. The first plot
      rides along with one point of the light and shows the voltage it meets.`,
    math({ now: { o, index } }) {
      const dn = Math.abs(index - TW_PN.n_group), f = .443 * TW_C / Math.max(dn, 1e-4) / (o.len * 1e-3) / 1e9, slip = 360 * o.look * 1e9 * dn * o.len * 1e-3 / TW_C;
      return String.raw`<p>Light with group index $n_g=4$ meets the voltage wave at a phase that slips along the way:</p>
        $$\begin{aligned}\theta(z)&=\frac{2\pi f}{c}\,(n_g-n_\mu)\,z\\[4pt]\lvert\theta(L)\rvert&=${slip.toFixed(0)}^\circ\ \text{at ${o.look} GHz}\end{aligned}$$
        <p>The phase shifts add up over the length:</p>
        $$\begin{aligned}\lvert H(f)\rvert&=\left|\frac1L\int_0^L e^{\,j\theta(z)}dz\right|\\[4pt]&=\left|\operatorname{sinc}\frac{f\,\Delta n\,L}{c}\right|\end{aligned}$$
        <p>with $\operatorname{sinc}x=\sin(\pi x)/\pi x$, which falls by 3 dB at</p>
        $$f_{3\text{dB}}=\frac{0.443\,c}{\Delta n\,L}=${f < 1000 ? f.toFixed(0) + "\\ \\text{GHz}" : "\\text{over 1 THz}"}$$
        $$\Delta n=\lvert n_g-n_\mu\rvert=${dn.toFixed(2)}$$`;
    },
    ask: "Keep the light and the wave together past 100 GHz.",
    goal({ now: r }) {
      if (r.bw < 100) return [false, r.o.nrf === 1.8 ? "" : `${twGhz(r.bw)}. The wave is still ${r.index < TW_PN.n_group ? "faster" : "slower"} than the light.`];
      return [true, `The loaded wave now has an index of ${r.index.toFixed(2)}, against 4 for the light. Bare lines on silicon are too fast, and the junction's own
        capacitance is what slows this one down enough.`];
    },
    figs: [{
      name: "Voltage that the light meets", legend: [["a", "by one point of the light"], ["ref", "if they kept pace"]],
      draw(svg, { now: { o, dc } }) {
        const at = labRange(0, 1, 121), seen = twResponse(o, o.look * 1e9, at).seen, turn = seen[0].map(v => v / labCx.abs(seen[0])), v = seen.map(x => (x[0] * turn[0] + x[1] * turn[1]) / dc);
        labPlot(svg, { x: { from: 0, to: o.len, name: "Position along the modulator (mm)" }, y: { from: -1.2, to: 1.2, name: "Voltage (of its DC value)" },
          bands: at.slice(1).map((u, i) => ({ x: [at[i] * o.len, u * o.len], y: [0, v[i]], k: v[i] > 0 ? "ok" : "bad" })),
          lines: [{ at: [[0, 1], [o.len, 1]], k: "ref", dash: true }, { at: at.map((u, i) => [u * o.len, v[i]]), k: "a", wide: true }] });
      },
    }, twFigEo(({ now: { o, index } }) => [{ k: "b", dash: true, at: TW_FREQ.map(f => {
      const x = Math.PI * f * Math.abs(index - 4) * o.len * 1e-3 / TW_C;
      return [f / 1e9, 20 * Math.log10(Math.max(1e-3, x ? Math.abs(Math.sin(x) / x) : 1))];
    }) }], [["b", "sinc formula"]])],
  },
  {
    name: "Loss is left", start: { ...TW_START, z0: 75, nrf: 2.6, dope: 2 }, knobs: ["len", "dope"],
    text: `Matched in impedance and speed, with the loss switched back on. The voltage dies away as it travels, because charging each slice of junction through its series resistance
      costs power. Heavier doping lowers that resistance.`,
    math({ now: r }) {
      const { o } = r, w = 2 * Math.PI * TW_NYQ, { cj, zc } = twLine(o, TW_NYQ), rough = .5 * (w * cj) ** 2 * twSeries(o) * zc[0] * 8.685889638 / 100;
      return String.raw`<p>While $\omega r_sC_j'\ll1$, the junction attenuates by</p>
        $$\alpha_j\approx\tfrac12\,\omega^2C_j'^2\,r_s\,Z=${rough.toFixed(0)}\ \text{dB/cm at Nyquist}$$
        <p>(${r.loss.toFixed(0)} dB/cm exactly, with the conductor). It grows as $f^2$. The light averages what is left:</p>
        $$\lvert H\rvert=\frac1L\int_0^Le^{-\alpha z}dz=\frac{1-e^{-\alpha L}}{\alpha L}$$
        <p>Set that to $1/\sqrt2$ and solve for $\alpha L$, in nepers. Notice that $\alpha$ and $L$ only appear together. With $\alpha\propto f^2$ the bandwidth then goes as</p>
        $$f_{3\text{dB}}\propto\frac{1}{C_j'\sqrt{r_s\,L}},\quad r_s\propto\frac1{\text{doping}}$$
        <p>until the electrode is so short that the junction's own RC takes over. That has no length in it. At ${r.bw.toFixed(0)} GHz:</p>
        $$\left|\frac{V_j}{V}\right|=\frac1{\sqrt{1+(\omega r_sC_j')^2}}=${twJunction(o, r.bw).toFixed(1)}\ \text{dB}$$`;
    },
    ask: "Get past 50 GHz. How much of the drive has the electrode lost by its far end, at the −3 dB frequency?",
    answers: [
      ["3 dB", ({ now: r }) => `Too little. The light averages over the whole length, and most of it sees more voltage than the end does. Read the loss plot at ${twGhz(r.bw)}.`],
      ["6.4 dB", ({ now: r }) => `Yes, where loss alone sets the bandwidth: αL = 0.738 neper solves the equation. That is how a modulator's bandwidth is read from an electrical measurement. ${r.bw < 110
        ? `This one has lost ${r.lossAt(r.bw * 1e9).toFixed(1)} dB there, mostly because the junction's own RC already took ${labSign(-twJunction(r.o, r.bw), 1)} dB of the 3. A longer one comes closer to 6.4.` : "This one is faster than the plot is wide."}`, true],
      ["It depends on the length", () => "The frequency does. The loss there hardly moves from 1.5 mm up. Only on a short electrode does the junction's own RC get there first."],
    ],
    goal: s => [s.answered && s.now.bw >= 50, s.answered && s.now.bw < 50 ? `6.4 dB, yes. Now reach 50 GHz. It is at ${twGhz(s.now.bw)}.` : ""],
    figs: [twFigEo(), {
      name: "Loss of the electrode, end to end", legend: [["c", "now"], ["ink", "at the −3 dB frequency"]],
      draw(svg, { now: r, answered }) {
        labPlot(svg, { x: TW_BY_F, y: { from: 0, to: 20, name: "Loss (dB)" }, marks: [...answered ? [{ y: 6.41, k: "ok", text: "6.4 dB, loss alone" }] : [], ...r.bw < 110 ? [{ x: r.bw, k: "ink" }] : []],
          lines: [{ at: TW_FREQ.map(f => [f / 1e9, r.lossAt(f)]), k: "c", wide: true }], dots: r.bw < 110 ? [{ x: r.bw, y: r.lossAt(r.bw * 1e9), k: "ink", r: 5 }] : [] });
      },
    }, {
      name: "Voltage along the electrode", wide: true, legend: [["a", "10 GHz"], ["b", "−3 dB frequency"], ["c", "Nyquist"]],
      draw(svg, { now: r }) {
        const at = labRange(0, 1, 61);
        labPlot(svg, { x: { from: 0, to: r.o.len, name: "Position along the modulator (mm)" }, y: { from: 0, to: 1.1, name: "Amplitude (of DC)" },
          lines: [[10e9, "a"], [r.bw * 1e9, "b"], [TW_NYQ, "c"]].map(([f, k]) => ({ k, wide: k === "b", at: twResponse(r.o, f, at).seen.map((v, i) => [at[i] * r.o.len, labCx.abs(v) / r.dc]) })) });
      },
    }],
  },
  {
    name: "Mismatch on purpose", start: { ...TW_START, z0: 75, nrf: 2.6 }, knobs: ["rterm"],
    text: `A termination below the line's impedance sends part of the wave back upside down. At low frequency that echo cancels drive all along the line. At high frequency
      it is weak, and runs against the light.`,
    math({ now: r }) {
      const g = (r.o.rterm - r.z) / (r.o.rterm + r.z), dc = r.o.rterm / (r.o.rterm + 50), plain = twRun({ ...r.o, rterm: 50 });
      return String.raw`<p>The far end reflects</p>
        $$\Gamma_L=\frac{R_T-Z}{R_T+Z}=${g.toFixed(2)}$$
        <p>so the voltage is a forward and a backward wave:</p>
        $$V(z)=V^+\!\left[e^{-\gamma z}+\Gamma_Le^{-\gamma(2L-z)}\right]$$
        <p>The light keeps pace with the first and meets the second head-on, where it averages out as $f$ rises. At DC the line is just a wire, and the drive divides:</p>
        $$\frac{V_{DC}}{V_s}=\frac{R_T}{R_T+R_s}=${dc.toFixed(2)}\quad(0.50\text{ matched})$$
        <p>Against a 50 Ω termination:</p>
        $$\begin{aligned}\Delta\text{OMA}&=${labSign(r.omaDbm - plain.omaDbm, 2)}\ \text{dB}\\\Delta f_{3\text{dB}}&=${labSign(r.bw - plain.bw, 1)}\ \text{GHz}\end{aligned}$$`;
    },
    ask: "Gain 10 GHz of bandwidth for less than 1 dB of OMA.",
    goal({ now: r }) {
      const plain = twRun({ ...r.o, rterm: 50 }), gain = r.bw - plain.bw, cost = plain.omaDbm - r.omaDbm;
      if (gain >= 10 && cost < 1) return [true, `${gain.toFixed(0)} GHz more for ${cost.toFixed(2)} dB. The second plot shows how: the high frequencies barely moved, and the low ones were turned down to meet them. It is a passive equalizer.`];
      return [false, r.o.rterm === 50 ? "" : gain < 10 ? `${labSign(gain, 1)} GHz so far.` : `The bandwidth is there, but it costs ${cost.toFixed(2)} dB.`];
    },
    figs: [twFigEo(s => [{ ...twCurve(twRun({ ...s.now.o, rterm: 50 }).eo), k: "ref", dash: true }], [["ref", "50 Ω"]]), {
      name: "Without normalizing to DC", legend: [["b", "now"], ["ref", "50 Ω"]],
      draw(svg, { now: r }) {
        const of = o => { const x = twRun(o), up = 20 * Math.log10(x.dc); return twCurve(x.eo.map(v => v + up)); };
        labPlot(svg, { x: TW_BY_F, y: { from: -18, to: -3, name: "Junction voltage / drive (dB)" }, marks: [{ x: TW_NYQ / 1e9, text: "Nyquist" }],
          lines: [{ ...of({ ...r.o, rterm: 50 }), k: "ref", dash: true }, { ...of(r.o), k: "b", wide: true }] });
      },
    }],
  },
  {
    name: "Swing against speed", start: { ...TW_START, len: .75, z0: 75, nrf: 2.6 }, knobs: ["len"],
    text: `Now send PAM4 at 106.25 GBd. The light passes a standard measurement receiver, then a 15-tap reference equalizer (FFE). A longer modulator swings further and
      settles slower.`,
    math({ now: r }) {
      return String.raw`<p>At quadrature, a phase difference $\Delta\phi$ between the arms gives</p>
        $$P=\frac{P_\text{top}}2\,(1+\sin\Delta\phi),\quad\Delta\phi_\text{max}=\frac{\pi V_{pp}}{V_\pi}$$
        $$\text{OMA}=P_\text{top}\sin\Delta\phi_\text{max}=${labSign(r.omaDbm, 2)}\ \text{dBm}$$
        <p>$P_\text{top}$ drops by ${twOptLoss(r.o).toFixed(0)} dB per centimetre. TDECQ asks how much noise $\sigma_G$ the eye tolerates at a symbol error rate of $4.56\times10^{-4}$, against an ideal eye of the same OMA:</p>
        $$\text{TDECQ}=10\log_{10}\frac{\text{OMA}/6}{3.414\,\sigma_G}=${r.eye.tdecq.toFixed(2)}\ \text{dB}$$
        <p>What a receiver can use is the difference:</p>
        $$\text{OMA}-\text{TDECQ}=${labSign(r.eye.net, 2)}\ \text{dBm}$$`;
    },
    ask: "Find the length with the best OMA − TDECQ.",
    goal(s) {
      const best = twBest(s.now.o, "len", r => r.eye.net), r = s.now;
      if (r.eye.net >= best.eye.net - .02) return [true, `${labSign(r.eye.net, 2)} dBm at ${r.o.len} mm. Shorter gives up swing. Longer gives up more in TDECQ and optical loss than it gains. The top is flat, so the shorter end of it is the better design: it needs less area and less equalizer.`];
      return [false, s.tried.size < 2 ? "" : `${labSign(r.eye.net, 2)} dBm here.`];
    },
    figs: [twFigEye(), twFigEye(true), twFigSweep("len", "Length (mm)", -2.5, 4, true)],
  },
  {
    name: "Who pays the FFE?", start: { ...TW_START, len: 3, z0: 75, nrf: 2.6, taps: 1 }, knobs: ["taps", "len"],
    text: "At 3 mm the eye is closed without an equalizer. An FFE opens it, and TDECQ charges for that. The question is what for.",
    math({ now: { eye } }) {
      const c = 10 * Math.log10(eye.ceq);
      return String.raw`<p>The FFE sums delayed copies with weights $w_i$ that add up to 1. They minimize the squared error, and so lift the frequencies the modulator lost:</p>
        $$W(f)=\sum_iw_ie^{-j2\pi f iT}\approx\frac1{H(f)}$$
        <p>White noise passes with an rms gain of</p>
        $$C_{eq}=\sqrt{\textstyle\sum_iw_i^2}=${eye.ceq.toFixed(2)}$$
        <p>so the noise allowed before it is $\sigma_G=\sigma_\text{eye}/C_{eq}$, and TDECQ splits in two:</p>
        ${Number.isFinite(eye.tdecq) ? String.raw`$$\begin{aligned}10\log_{10}C_{eq}&=${c.toFixed(2)}\ \text{dB}\\\text{residual ISI}&=${(eye.tdecq - c).toFixed(2)}\ \text{dB}\\\text{TDECQ}&=${eye.tdecq.toFixed(2)}\ \text{dB}\end{aligned}$$`
          : "<p>Here the eye is closed before any noise is added, so TDECQ does not exist.</p>"}`;
    },
    ask: "Open the eye. With 15 taps, what makes up most of the TDECQ at 3 mm?",
    answers: [
      ["Residual intersymbol interference", ({ now: r }) => r.o.taps === 15 ? "The FFE has removed nearly all of it. See the split above." : "Go to 15 taps and look at the split above."],
      ["Noise enhancement", ({ now: r }) => `Yes${r.o.taps === 15 ? `, ${(10 * Math.log10(r.eye.ceq)).toFixed(1)} of ${r.eye.tdecq.toFixed(1)} dB` : ""}. More taps cannot lower it, because lifting the lost frequencies is what causes it. A faster modulator can.`, true],
      ["The low extinction ratio", ({ now: r }) => `The extinction ratio is ${r.er.toFixed(1)} dB here, but TDECQ is relative to the OMA, so it does not enter.`],
    ],
    goal: s => [s.answered && s.now.o.taps === 15, s.answered && s.now.o.taps < 15 ? "Yes, noise enhancement. Set 15 taps to confirm it." : ""],
    figs: [twFigEye(), twFigEye(true), {
      name: "Response", legend: [["a", "modulator"], ["d", "FFE"], ["ink", "both"]],
      draw(svg, { now: r }) {
        const { w } = r.eye, ffe = f => 20 * Math.log10(Math.hypot(...[Math.cos, Math.sin].map(t => w.reduce((s, x, i) => s + x * t(2 * Math.PI * f * i * TW_UI), 0))));
        const at = TW_FREQ.map((f, i) => [f / 1e9, r.eo[i], ffe(f)]).filter(x => x[0] <= TW_NYQ / 1e9);
        labPlot(svg, { x: { from: 0, to: 54, name: "Frequency (GHz)" }, y: { from: -9, to: 9, name: "Gain (dB)" },
          lines: [{ at: at.map(x => [x[0], x[1]]), k: "a" }, { at: at.map(x => [x[0], x[2]]), k: "d" }, { at: at.map(x => [x[0], x[1] + x[2]]), k: "ink", dash: true }] });
      },
    }, {
      name: "FFE taps", legend: [["d", "weight"]],
      draw(svg, { now: r }) {
        const ahead = twAhead(r.o.taps);
        labPlot(svg, { x: { from: -4, to: 12, name: "Delay (symbols)" }, y: { from: -.6, to: 1.8, name: "Weight" }, marks: [{ y: 0 }],
          stems: [{ at: r.eye.w.map((x, i) => [i - ahead, x]), k: "d" }] });
      },
    }],
  },
  {
    name: "Bias and doping", start: { ...TW_START, z0: 75, nrf: 2.6, bias: 3, dope: 7 }, knobs: ["bias", "dope"],
    text: `Two choices are left inside the junction. More reverse bias widens it. Heavier doping beside the waveguide lowers its series resistance, and absorbs light.`,
    math({ now: r }) {
      const { o } = r, { cj } = twLine(o, 0);
      return String.raw`<p>The depletion width goes as $\sqrt{1+V/V_{bi}}$, so</p>
        $$C_j'=\frac{C_{j0}'}{\sqrt{1+V/V_{bi}}}=${(cj * 1e9).toFixed(3)}\ \text{fF/µm}$$
        <p>The index follows the same square root, so its slope falls by the same factor:</p>
        $$V_\pi\propto\sqrt{1+V/V_{bi}}\;\Rightarrow\;${r.vpi.toFixed(1)}\ \text{V}$$
        <p>Bandwidth goes as $1/C_j'$. Bias therefore trades swing for speed one for one, like the lump did. Doping of strength $d$, in arbitrary units, trades RF loss for optical loss:</p>
        $$\alpha_\text{opt}\approx${TW_MORE.loss_db}+${TW_MORE.absorb}\,d-\dots=${twOptLoss(o).toFixed(1)}\ \text{dB/cm}$$
        $$\alpha_\text{RF}\propto r_s\propto\frac1d\;\Rightarrow\;${r.loss.toFixed(0)}\ \text{dB/cm at Nyquist}$$`;
    },
    ask: "Raise OMA − TDECQ to 1.8 dBm.",
    goal({ now: r }) {
      const start = twRun(TW_CHAPTERS[7].start);
      if (r.eye.net >= 1.8) return [true, `${labSign(r.eye.net, 2)} dBm, up from ${labSign(start.eye.net, 2)}. The bandwidth went the other way, from ${twGhz(start.bw)} to ${twGhz(r.bw)}. With a 15-tap FFE behind it, the slower and brighter modulator wins: an equalizer can restore bandwidth, but not light.`];
      return [false, r === start ? "" : `${labSign(r.eye.net, 2)} dBm.`];
    },
    figs: [twFigEo(), twFigEye(true), twFigSweep("dope", "Doping strength", -2, 5), twFigSweep("bias", "Reverse bias (V)", -2, 5)],
  },
  {
    name: "Off quadrature", start: { ...TW_START, len: 1, z0: 75, nrf: 2.6 }, knobs: ["lock"],
    text: `The interferometer has a bias of its own: a heater sets the phase between its arms. So far that was quadrature, where the curve is steepest. This short, fast modulator fails there. The
      802.3dj proposal for these links asks for an extinction ratio of at least 3.5 dB.`,
    math({ now: { o, levels } }) {
      const d = levels.swing * 180 / Math.PI;
      return String.raw`<p>Lock $\varphi$ below quadrature, and swing by $\pm\Delta$ around it, here ${d.toFixed(1)}°:</p>
        $$P=\frac{P_\text{top}}2\left[1+\sin(\Delta\phi-\varphi)\right]$$
        $$\text{OMA}=P_\text{top}\sin\Delta\,\cos\varphi$$
        $$\text{ER}=\frac{1+\sin(\Delta-\varphi)}{1-\sin(\Delta+\varphi)}$$
        <p>The cosine is flat at the top, so OMA barely notices the first degrees. ER does at once. For a small swing, with $\varphi$ in radians,</p>
        $$\begin{aligned}\text{OMA}&\approx\text{OMA}_0\left(1-\tfrac12\varphi^2\right)\\\text{ER}_\text{dB}&\approx8.7\,\Delta\,(1+\varphi+\dots)\end{aligned}$$
        <p>A controller finds the point with a small dither $\varepsilon\sin\omega t$ on the heater:</p>
        $$\frac{P_{2\omega}}{P_\omega}=\frac\varepsilon4\tan\varphi${o.lock ? String.raw`=${(Math.tan(o.lock * Math.PI / 180) / 4).toFixed(2)}\,\varepsilon` : "=0"}$$
        <p>At quadrature it looks for a zero. Below, it holds a ratio.</p>`;
    },
    ask: "Meet 3.5 dB, and give up as little OMA as you can.",
    goal({ now: r, tried }) {
      const at = lock => twRun({ ...r.o, lock }), cost = twRun({ ...r.o, lock: 0 }).omaDbm - r.omaDbm, need = TW_KNOBS.lock.values.find(v => at(v).er >= TW_LIMIT.er);
      if (r.o.lock === need) return [true, `${r.er.toFixed(1)} dB for ${cost.toFixed(2)} dB of OMA. The first 10° cost ${(at(0).omaDbm - at(10).omaDbm).toFixed(2)} dB, and the last 10° cost ${(at(need - 10).omaDbm - r.omaDbm).toFixed(2)}. Average power fell by ${(at(0).avgDbm - r.avgDbm).toFixed(1)} dB, because
        the light that left was mostly light that carried nothing.`];
      return [false, tried.size < 2 ? "" : r.er < TW_LIMIT.er ? `${labFloor(r.er, 1)} dB. Further down.` : `It passes, but ${cost.toFixed(2)} dB of OMA is more than it takes.`];
    },
    figs: [twFigCurve(), {
      name: "Eye, from zero light up", canvas: true,
      draw(canvas, { now: r }) { labDrawEye(canvas, r.eye.y, ((r.eye.at % LAB_OSR) + LAB_OSR) % LAB_OSR, [0, twRun({ ...r.o, lock: 0 }).levels.light[3] * 1.15], "225,140,28", [], .16); },
    }, {
      name: "What the lock point trades", wide: true, legend: [["c", "extinction ratio (dB)"], ["b", "OMA lost (dB)"], ["ok", "3.5 dB required"]],
      draw(svg, s) {
        const base = twRun({ ...s.now.o, lock: 0 }).omaDbm, both = [["c", r => r.er], ["b", r => base - r.omaDbm]], all = s.met || s.tried.size > 4 ? twByLock(s) : [];
        labPlot(svg, { x: TW_LOCK_AXIS, y: { from: 0, to: 6.5, name: "dB" }, marks: [{ y: TW_LIMIT.er, k: "ok" }], lines: both.map(([k, of]) => ({ at: all.map(r => [r.o.lock, of(r)]), k })),
          dots: both.flatMap(([k, of]) => [...s.tried].map(r => ({ x: r.o.lock, y: of(r), k, r: r === s.now ? 6 : 4 }))) });
      },
    }],
  },
  {
    name: "Laser or launch power?", start: { ...TW_START, len: 1, z0: 75, nrf: 2.6 }, knobs: ["lock", "laser"], beside: true,
    text: `How far to go depends on what runs out first. The same proposal caps the average power that may enter the fiber, at 4 dBm. At quadrature this transmitter is already above it.`,
    math({ now: r }) {
      const e = 10 ** (r.er / 10);
      return String.raw`<p>Average power and OMA are the mean and the difference of the outer levels, so ER ties them together:</p>
        $$\text{OMA}=2\,\overline P\;\frac{\text{ER}-1}{\text{ER}+1}$$
        <p>With $\text{ER}=${e.toFixed(2)}$, a modulated share of</p>
        $$\frac{\text{ER}-1}{\text{ER}+1}=${((e - 1) / (e + 1)).toFixed(2)}$$
        <p>If the laser is the limit, $P_\text{top}$ is fixed:</p>
        $$\text{OMA}\propto\cos\varphi$$
        <p>and every degree costs. If $\overline P$ is the limit, the laser can make up for the light that is lost:</p>
        $$\text{OMA}\propto\frac{\cos\varphi}{1-\cos\Delta\,\sin\varphi}$$
        <p>and every degree pays, until the lowest level reaches the null.</p>
        $$\begin{aligned}\overline P&=${labSign(r.avgDbm, 2)}\ \text{dBm}\\\text{OMA}&=${labSign(r.omaDbm, 2)}\ \text{dBm}\\\text{allowed at 4 dBm}&=${labSign(twAllowed(r.er), 2)}\ \text{dBm}\end{aligned}$$`;
    },
    ask: "Reach 3 dBm of OMA without passing 4 dBm of average power.",
    goal({ now: r, tried }) {
      const over = r.avgDbm > TW_LIMIT.avg, first = twRun({ ...r.o, lock: 0 });
      if (!over && r.omaDbm >= 3) return [true, `${r.omaDbm.toFixed(1)} dBm of OMA in ${r.avgDbm.toFixed(1)} dBm of light. At quadrature 4 dBm holds only ${twAllowed(first.er).toFixed(1)}. The price is a laser ${labDb(r.o.laser / TW_START.laser).toFixed(1)} dB stronger. So stay close to quadrature when the laser is the limit, and go lower when the launch power is.`];
      return [false, tried.size < 2 ? "" : over ? `${r.avgDbm.toFixed(1)} dBm is too much light. Lock lower, or turn the laser down.` : twAllowed(r.er) < 3 ? `Even at 4 dBm this extinction ratio allows only ${twAllowed(r.er).toFixed(1)} dBm.` : `Room for ${(TW_LIMIT.avg - r.avgDbm).toFixed(1)} dB more light.`];
    },
    figs: [twFigCurve(({ now: r }) => [{ y: labMean(r.levels.light) * 1e3, k: "b", text: "average" }, { y: 10 ** (TW_LIMIT.avg / 10), k: "bad", text: "most allowed" }]), {
      name: "OMA by extinction ratio", legend: [["a", "this laser, all lock points"], ["bad", "4 dBm of average power"], ["ok", "target"], ["ink", "now"]],
      draw(svg, s) {
        const all = twByLock(s), er = labRange(1.5, 6.5, 51), cap = er.map(x => [x, twAllowed(x)]);
        labPlot(svg, { x: { from: 1.5, to: 6.5, name: "Extinction ratio (dB)" }, y: { from: -1, to: 6, name: "OMA (dBm)" }, marks: [{ y: 3, k: "ok" }],
          lines: [{ at: cap, k: "bad", dash: true }, { at: all.map(r => [r.er, r.omaDbm]), k: "a", wide: true }], notes: [{ x: 2.3, y: 5.4, text: "too much light", k: "bad" }],
          dots: [...s.tried].map(r => ({ x: r.er, y: r.omaDbm, k: r === s.now ? "ink" : "a", r: r === s.now ? 6 : 4 })) });
      },
    }],
  },
  {
    name: "Bend the levels back", start: { ...TW_START, z0: 75, nrf: 2.6, lock: 30 }, knobs: ["lock", "even"],
    text: "The curve flattens towards the null, and off quadrature the lower levels crowd together. The smallest of the three eyes decides the error rate.",
    math({ now: { o, levels, rlm, oma } }) {
      const step = [1, 2, 3].map(k => (levels.light[k] - levels.light[k - 1]) / oma * 3);
      return String.raw`<p>Even steps of voltage give steps of light that follow the slope, $\cos(\Delta\phi-\varphi)$. Relative to even ones, from the bottom:</p>
        $$${step.map(x => x.toFixed(2)).join(String.raw`,\quad `)}$$
        <p>The smallest is the level mismatch ratio:</p>
        $$R_{LM}=\frac{3\,\min_k(P_k-P_{k-1})}{P_3-P_0}=${rlm.toFixed(2)}$$
        <p>The driver can undo it. For even levels $P_k$, run the curve backwards:</p>
        $$\frac{V_k}{V_\text{max}}=\frac1\Delta\left[\varphi+\arcsin\!\left(\frac{2P_k}{P_\text{top}}-1\right)\right]$$
        <p>The four drive levels now:</p>
        $$${levels.drive.map(v => labSign(v, 2).replace("−", "-")).join(String.raw`,\;`)}$$
        <p>The equalizer cannot do this. It is linear, and stretches all three eyes alike.</p>`;
    },
    ask: "Bring TDECQ below 1.75 dB and keep an extinction ratio of 7.5 dB.",
    goal({ now: r, tried }) {
      const other = twRun({ ...r.o, even: !r.o.even });
      if (r.eye.tdecq < 1.75 && r.er >= 7.5) return [true, `${r.eye.tdecq.toFixed(2)} dB, against ${other.eye.tdecq.toFixed(2)} with even drive levels. Quadrature would give ${twRun({ ...r.o, lock: 0 }).eye.tdecq.toFixed(2)}. The rest stays, because the edges between the levels still run over the bend.`];
      return [false, tried.size < 2 ? "" : r.er < 7.5 ? `TDECQ is ${r.eye.tdecq.toFixed(2)} dB, but the extinction ratio is down to ${labFloor(r.er, 1)} dB.` : `${r.eye.tdecq.toFixed(2)} dB.`];
    },
    figs: [twFigCurve(), twFigEye(true), {
      name: "TDECQ by lock point", wide: true, legend: [["b", "even drive levels"], ["ok", "even light levels"], ["ink", "now"]],
      draw(svg, s) {
        const show = s.met || s.tried.size > 4, of = even => show ? twByLock(s, { even }).map(r => [r.o.lock, r.eye.tdecq]) : [];
        labPlot(svg, { x: TW_LOCK_AXIS, y: { from: 1.4, to: 3.6, name: "TDECQ (dB)" }, marks: [{ y: 1.75 }], lines: [{ at: of(false), k: "b" }, { at: of(true), k: "ok" }],
          dots: [...s.tried].map(r => ({ x: r.o.lock, y: r.eye.tdecq, k: r === s.now ? "ink" : r.o.even ? "ok" : "b", r: r === s.now ? 6 : 4 })) });
      },
    }],
  },
  {
    name: "Your modulator", start: { ...TW_START, len: 3, z0: 50, nrf: 2, bias: 3, dope: 5, even: true }, knobs: ["len", "z0", "nrf", "dope", "rterm", "bias", "lock"],
    text: `Everything at once, with the drive fixed at ${TW_START.volts} V per arm and its levels spaced for even light.`,
    math({ now: r }) {
      return String.raw`<p>The whole design in two lines. Along the electrode,</p>
        $$\gamma=\sqrt{(R'+j\omega L')\!\left(j\omega C'+\frac{j\omega C_j'}{1+j\omega r_sC_j'}\right)}$$
        <p>and for the light,</p>
        $$H\propto\frac{1}{L}\int_0^L\!\left[e^{-\gamma z}+\Gamma_Le^{-\gamma(2L-z)}\right]e^{\,j\omega n_gz/c}\,dz$$
        $$\begin{aligned}Z&=${r.z.toFixed(0)}\ \Omega&n_\mu&=${r.index.toFixed(2)}\\\alpha L&=${(r.loss * r.o.len * .1).toFixed(1)}\ \text{dB}&V_\pi&=${r.vpi.toFixed(1)}\ \text{V}\end{aligned}$$`;
    },
    ask: "Meet all three targets.",
    spec: ({ now: r }) => [
      [r.eye.net >= TW_SPEC.net, `OMA − TDECQ of ${TW_SPEC.net} dBm or more`, labSign(r.eye.net, 2)],
      [r.eye.tdecq <= TW_SPEC.tdecq, `TDECQ of ${TW_SPEC.tdecq} dB or less`, Number.isFinite(r.eye.tdecq) ? r.eye.tdecq.toFixed(2) : "none"],
      [r.er >= TW_SPEC.er, `Extinction ratio of ${TW_SPEC.er} dB or more`, r.er.toFixed(2)],
    ],
    goal({ now: r }) {
      if (twPasses(r)) return [true, `Done, with ${r.o.len} mm at ${r.o.bias} V. The two drivers together deliver ${r.mw.toFixed(0)} mW, or ${(r.mw / 212.5).toFixed(2)} pJ per bit. Open it in the editor to solve both arms as circuits.`];
      const miss = x => Math.max(0, TW_SPEC.net - x.eye.net) + Math.max(0, x.eye.tdecq - TW_SPEC.tdecq) + Math.max(0, TW_SPEC.er - x.er);
      const near = TW_CHAPTERS.at(-1).knobs.flatMap(k => [-1, 1].map(d => [k, d, TW_KNOBS[k].values[TW_KNOBS[k].values.indexOf(r.o[k]) + d]]))
        .filter(x => x[2] !== undefined).map(([k, d, v]) => [k, d, miss(twRun({ ...r.o, [k]: v }))]);
      const [k, d, left] = near.reduce((a, b) => b[2] < a[2] ? b : a), name = TW_KNOBS[k].label;
      return [false, left < miss(r) ? `The step that helps most from here: a ${d > 0 ? "higher" : "lower"} value for “${name}”.` : "No single step helps from here. Change two at once: a lower bias brings swing, and a lower termination brings the speed back."];
    },
    figs: [twFigEye(), twFigEye(true), twFigEo(), {
      name: "Everything tried", legend: [["ref", "tried"], ["ink", "now"], ["ok", "target"]],
      draw(svg, { now: r, tried }) {
        labPlot(svg, { x: { from: .5, to: 4, name: "TDECQ (dB)" }, y: { from: -2, to: 5, name: "OMA (dBm)" },
          lines: [{ at: [[.5, .5 + TW_SPEC.net], [TW_SPEC.tdecq, TW_SPEC.tdecq + TW_SPEC.net], [TW_SPEC.tdecq, 5]], k: "ok", dash: true }],
          dots: [...tried].filter(x => Number.isFinite(x.eye.tdecq)).map(x => ({ x: Math.min(3.95, x.eye.tdecq), y: x.omaDbm, k: x === r ? "ink" : twPasses(x) ? "ok" : "ref", r: x === r ? 6 : 4 })) });
      },
    }],
  },
];

function twStats(s) {
  const r = s.now, net = ["OMA − TDECQ", Number.isFinite(r.eye.net) ? `${labSign(r.eye.net, 2)} dBm` : "none", Number.isFinite(r.eye.net) ? `${labSign(r.omaDbm, 1)} dBm less ${r.eye.tdecq.toFixed(1)} dB` : "the eye is closed"];
  if (s.chapter > 7 && s.chapter < TW_CHAPTERS.length - 1) return [
    ["Extinction ratio", `${r.er.toFixed(1)} dB`, `${TW_LIMIT.er} dB or more`],
    ["OMA", `${labSign(r.omaDbm, 1)} dBm`, "outer levels, once settled"],
    ["Average power", `${labSign(r.avgDbm, 1)} dBm`, `${TW_LIMIT.avg} dBm or less`], net,
  ];
  return [
    ["Bandwidth", twGhz(r.bw), `at −3 dB; ${labSign(r.nyq, 1)} dB at Nyquist`],
    ["V-pi", `${r.vpi.toFixed(1)} V`, `extinction ratio ${r.er.toFixed(1)} dB`],
    r.o.lumped ? ["Line", "none", "one lump behind 50 Ω"] : ["Loaded line", `${r.z.toFixed(0)} Ω`, `index ${r.index.toFixed(2)}, the light's is 4`],
    s.chapter < 5 ? ["OMA", `${labSign(r.omaDbm, 1)} dBm`, "outer levels, once settled"]
      : net,
  ];
}

// Example 59 with this electrode and junction.
const twDesign = ({ o }) => ({ length_m: o.len * 1e-3, z0_ohm: o.z0, n_rf: o.nrf, rs_ohm_mm: twSeries(o) * 1e3, loss_dB_cm: twDoped(o),
  bias: o.bias, volts: o.volts, rsrc: o.rsrc, rterm: o.rterm,
  laser: o.laser * 1e-3, lock: o.lock, shifts: twLevels(o).drive.slice(1, 3).map((v, k) => v / 2 + .5 - (k + 1) / 3) });

function initTwLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "tw-lab", title: "Co-designing a traveling-wave modulator", chapters: TW_CHAPTERS, knobs: TW_KNOBS, stats: twStats, run: twRun,
      about: `This is example 59, a push-pull silicon Mach-Zehnder modulator at 106.25 GBd PAM4, solved in your browser from the line's equations. Each arm swings ${TW_START.volts} V
        peak to peak into a matched load. The junction follows the photonflux traveling-wave phase shifter: ${TW_PN.vpil_vcm} V·cm at ${TW_PN.vref} V, and ${TW_PN.cj0_ff_um} fF/µm at 0 V.
        It is treated as linear around its bias, which suits push-pull. Doping strength is in arbitrary units: at strength d the junction has ${TW_MORE.resist}/d Ω·mm in series and ${TW_MORE.loss_db} + ${TW_MORE.absorb}d dB/cm of optical loss at 0 V. That scale is an assumption, as are the ${TW_START.laser} mW of laser light
        and the ${TW_MORE.fixed_db} dB of fixed loss. Its arms are balanced, so the null is perfectly dark. Driver pads, bond wires and chirp are left out. The limits on
        extinction ratio and average power are those proposed for 500 m links at 200 Gb/s per lane in 802.3dj. TDECQ uses the 15-tap FFE of the 200 Gb/s per lane standards with the main tap
        at 0.9 or more, without their one decision-feedback tap.`,
      edit: ({ now }) => openInEditor(twDesign(now)),
    });
    stage.open();
  };
}
