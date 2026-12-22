// "Designing a clock recovery loop": a full-screen lab on the timing of a 53.125 GBd
// PAM4 receiver.
//
// The loop runs symbol by symbol on the link's own pulse response, with the
// Mueller-Muller detector and the gains of photonflux's pf_rx receiver model. The linear
// theory is drawn over it. tests/test_cdr_lab.py holds both to pf_rx.
// Needs lab-stage.js, lab-kit.js, eq-lab.js (eqTail) and ft-lab.js (the channel).

const CD_UI = FT_UI, CD_ES = FT_ES;
const CD = {
  noise: .045,                           // rms at the slicer, of the best main cursor
  block: 32,                             // symbols the digital loop handles at once
  pre: 2, post: 14,                      // cursors kept on each side
};
const cdPulse = labMemo(({ trace }) => {
  const p = ftPulse({ trace, pad: 0, gap: 0 }), top = p.indexOf(Math.max(...p));
  return { p, top, peak: p[top] };
});
// The pulse at `t` symbols after its peak, by straight lines between samples.
function cdAt({ p, top, peak }, t) {
  const x = top + t * FT_OS, i = Math.floor(x), f = x - i;
  return ((p[i] || 0) * (1 - f) + (p[i + 1] || 0) * f) / peak;
}
const CD_TAUS = labRange(-.6, .6, 121);
// Everything that depends on where in the symbol the receiver samples. `fed` removes the first
// postcursor with an adaptive DFE tap; `see` is what the detector is shown.
const cdTiming = labMemo(({ trace, dfe, before }) => {
  const pulse = cdPulse({ trace }), h = (t, k) => cdAt(pulse, t + k);
  const rows = CD_TAUS.map(t => {
    const c = labRange(-CD.pre, CD.post, CD.pre + CD.post + 1).map(k => h(t, Math.round(k))), h0 = c[CD.pre], rest = c.filter((_, i) => i !== CD.pre && !(dfe && i === CD.pre + 1));
    return { t, h0, early: c[CD.pre - 1], late: c[CD.pre + 1], pd: CD_ES * ((dfe && !before ? 0 : c[CD.pre + 1]) - c[CD.pre - 1]), ber: labPam4Ber(h0, rest, CD.noise) };
  });
  const best = rows.reduce((a, r) => r.ber < a.ber ? r : a);
  let lock = null;
  for (let i = 1; i < rows.length; i++) if (rows[i - 1].pd > 0 && rows[i].pd <= 0) lock = rows[i - 1].t + .01 * rows[i - 1].pd / (rows[i - 1].pd - rows[i].pd);
  const look = (key, t) => { const x = Math.min(119.999, Math.max(0, (t + .6) / .01)), i = Math.floor(x); return rows[i][key] * (1 - x + i) + rows[i + 1][key] * (x - i); };
  const gain = lock === null ? 0 : (look("pd", lock - .02) - look("pd", lock + .02)) / .04;    // detector output per UI
  return { rows, best, lock, gain, look };
});

// The loop, symbol by symbol. Returns the sampling instant once per block, in symbols
// after the peak of the pulse, and the mean error rate over the second half.
//   kp, ki    phase and frequency step per unit of detector output, as in pf_rx
//   late      symbols between a sample and its effect on the clock
//   ppm       how much the local clock is slow
//   sj, sjf   sinusoidal jitter on the data: amplitude [UI peak] and frequency [Hz]
//   bang      keep only the sign of the detector
const CD_NEAR = 9, CD_SEED = 1 << 18;
const cdSent = (() => { const rand = labRandom(11); return Float32Array.from({ length: CD_SEED }, () => (2 * Math.floor(rand() * 4) - 3) / 3); })();
const cdHiss = Float32Array.from(labNormals(CD_SEED, 12));
const cdLoop = labMemo(({ trace, dfe, before, kp, ki, late, ppm, sj, sjf, start, n, bang }) => {
  const T = cdTiming({ trace, dfe, before }), pulse = cdPulse({ trace }), M = 401, table = new Float32Array(M * CD_NEAR);
  for (let i = 0; i < M; i++) for (let j = 0; j < CD_NEAR; j++) table[i * CD_NEAR + j] = cdAt(pulse, -1 + i / 200 + j - CD.pre);
  const blocks = Math.floor(n / CD.block), out = new Float64Array(blocks), wait = Math.round(late / CD.block), queue = new Float64Array(wait + 1), w = 2 * Math.PI * sjf * CD_UI, mask = CD_SEED - 1;
  let tau = start, integ = 0, zPrev = 0, errors = 0, seen = 0;
  for (let b = 0; b < blocks; b++) {
    let sum = 0;
    const at0 = b * CD.block, move = sj ? sj * (Math.sin(w * (at0 + CD.block)) - Math.sin(w * at0)) / CD.block : 0, step = queue[b % (wait + 1)] / CD.block + ppm * 1e-6 - move;
    for (let s = 0; s < CD.block; s++) {
      const k = at0 + s, x = Math.min(M - 1.001, Math.max(0, (tau + 1) * 200)), i = Math.floor(x), f = x - i, row = i * CD_NEAR;
      let z = CD.noise * cdHiss[k * 7 & mask];
      for (let j = 0; j < CD_NEAR; j++) if (!(dfe && !before && j === CD.pre + 1)) z += (table[row + j] * (1 - f) + table[row + CD_NEAR + j] * f) * cdSent[(k - j + CD.pre) & mask];
      const e = z * cdSent[(k - 1) & mask] - zPrev * cdSent[k & mask];
      sum += bang ? Math.sign(e) : e;
      zPrev = z;
      tau += step;
    }
    if (bang) sum = Math.sign(sum) * CD.block;
    // the integrator adds its running value once per symbol
    queue[b % (wait + 1)] = kp * sum + integ * CD.block + ki * sum * (CD.block + 1) / 2;
    integ += ki * sum;
    out[b] = tau;
    if (b >= blocks / 2) { errors += T.look("ber", Math.max(-.6, Math.min(.6, tau))); seen++; }
  }
  const tail = out.subarray(blocks >> 1), mean = labMean(tail);
  return { tau: out, mean, rms: labRms(tail.map(x => x - mean)), ber: errors / seen, freq: integ * 1e6, last: out[blocks - 1] };
});
// Small-signal loop at frequency f: gain around it, clock over data jitter, and what is left between them.
function cdLinear(o, f) {
  const K = cdTiming(o).gain, cx = labCx, w = 2 * Math.PI * f * CD_UI, back = cx.sub([1, 0], cx.exp([0, -w]));
  const path = cx.add([o.kp, 0], cx.div([o.ki, 0], back)), L = cx.mul(cx.mul(cx.div(path, back), [K, 0]), cx.exp([0, -w * (o.late + CD.block / 2)]));
  const one = cx.add([1, 0], L);
  return { L, H: cx.abs(cx.div(L, one)), E: 1 / cx.abs(one) };
}
const CD_FREQ = labLogRange(2e4, 1e8, 240);
const cdFigures = labMemo(o => {
  const at = CD_FREQ.map(f => cdLinear(o, f)), mag = at.map(x => labCx.abs(x.L));
  let i = mag.findIndex(m => m < 1), margin = null, cross = null;
  if (i > 0) {
    cross = Math.exp(Math.log(CD_FREQ[i - 1]) + (Math.log(CD_FREQ[i]) - Math.log(CD_FREQ[i - 1])) * Math.log(mag[i - 1]) / Math.log(mag[i - 1] / mag[i]));
    const { L } = cdLinear(o, cross);
    margin = 180 + Math.atan2(L[1], L[0]) * 180 / Math.PI;
    if (margin > 180) margin -= 360;
  }
  const peak = Math.max(...at.map(x => x.H)), last = at.findLastIndex(x => x.H > Math.SQRT1_2);
  return { at, mag, cross, margin, peak: 20 * Math.log10(peak), bw: CD_FREQ[Math.max(0, last)], stable: margin !== null && margin > 0 };
});

// Jitter that a 53 GBd PAM4 input has to survive: the sinusoidal mask of the 802.3 electrical interfaces.
const CD_MASK = [[4e4, 5], [1.333e6, .15], [4e6, .05], [1.2e7, .05], [4e7, .05]], CD_LIMIT = 1e-5;
const cdMask = f => Math.max(.05, 2e5 / f);
// How far the sampling instant may stray from `at` before the error rate passes the limit.
const cdRoom = labMemo(({ trace, dfe, before }) => {
  const { rows, lock } = cdTiming({ trace, dfe, before }), good = rows.filter(r => r.ber <= CD_LIMIT);
  return good.length && lock !== null ? { lo: good[0].t, hi: good.at(-1).t, room: Math.max(0, Math.min(lock - good[0].t, good.at(-1).t - lock)) } : { lo: 0, hi: 0, room: 0 };
});
const cdWave = labMemo(({ trace, dfe }) => {   // one pattern for the eye, 32 samples per symbol; the DFE's tap acts for one symbol
  const pulse = cdPulse({ trace }), N = 256, S = LAB_OSR, v = new Float64Array(N * S), at = cdTiming({ trace, dfe, before: true }).best.t, h1 = cdAt(pulse, at + 1);
  const p = labRange(-3, 13, 16 * S + 1).map(t => cdAt(pulse, t));
  for (let k = 0; k < N; k++) {
    for (let i = 0; i < p.length; i++) v[(k * S + i + N * S) % (N * S)] += p[i] * cdSent[k + 50];
    if (dfe) for (let i = 0; i < S; i++) v[(k * S + 4 * S - S / 2 + Math.round(at * S) + i) % (N * S)] -= h1 * cdSent[k + 50];
  }
  return v;
});

const cdRun = labMemo(o => {
  const T = cdTiming(o), room = cdRoom(o), r = { o, T, room, K: T.gain };
  if (o.hold) return { ...r, tau: o.start, ber: T.look("ber", o.start), pd: T.look("pd", o.start) };
  const lin = cdFigures(o), long = o.sj && o.sjf ? 1.6 / o.sjf / CD_UI : 0;
  const sim = cdLoop({ ...o, n: Math.max(1 << 18, Math.ceil(long / 4096) * 4096), ppm: o.ppm });
  // the jitter at each frequency that uses up the room, against the mask
  const least = room.room && lin.stable ? Math.min(...lin.at.map((x, i) => room.room / x.E / cdMask(CD_FREQ[i]))) : 0;
  return { ...r, sim, lin, tau: sim.mean, ber: sim.ber, pd: T.look("pd", Math.max(-.6, Math.min(.6, sim.mean))), slip: Math.abs(sim.last) > .7, tolerance: least,
    settle: cdSettle(sim.tau, T.lock) };
});
// Symbols until the clock stays within .03 UI of its lock point.
function cdSettle(tau, lock) {
  if (lock === null) return Infinity;
  for (let i = tau.length - 1; i >= 0; i--) if (Math.abs(tau[i] - lock) > .03) return i === tau.length - 1 ? Infinity : (i + 1) * CD.block;
  return 0;
}

// ---------------- the lab ----------------
const cdGain = v => v ? labErr(v) : "0";
const CD_KNOBS = {
  start: { label: "Sampling instant", values: labRange(-.4, .4, 41).map(x => +x.toFixed(2)), show: v => `${labSign(v, 2)} UI` },
  dfe: { label: "One-tap DFE", values: [false, true] },
  before: { label: "Detector looks ahead of the DFE", values: [false, true] },
  kp: { label: "Proportional gain Kp", values: [1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2], show: cdGain },
  ki: { label: "Integral gain Ki", values: [0, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6], show: cdGain },
  late: { label: "Loop latency", values: [0, 256, 512, 1024, 2048, 4096], show: v => `${v.toLocaleString("en-US")} symbols` },
  sjf: { label: "Jitter frequency", values: CD_MASK.map(m => m[0]), show: v => v < 1e6 ? `${v / 1e3} kHz` : `${+(v / 1e6).toFixed(2)} MHz` },
};
const CD_START = { trace: 40, dfe: false, before: false, start: .1, hold: false, kp: 1e-3, ki: 0, late: 0, ppm: 0, sj: 0, sjf: 1.333e6, bang: false };
const CD_LOCKED = { ...CD_START, dfe: true, before: true };
const CD_SPEC = { tolerance: 1.5, margin: 50, peak: .7 };
const cdPasses = r => r.tolerance >= CD_SPEC.tolerance && r.lin.margin >= CD_SPEC.margin && r.lin.peak <= CD_SPEC.peak && r.settle < 131072;
const cdUi = x => `${labSign(x, 3)} UI`, cdMhz = f => `${(f / 1e6).toFixed(f < 1e6 ? 2 : 1)} MHz`;

const CD_BY_TAU = { from: -.5, to: .5, name: "Sampling instant after the peak of the pulse (UI)" };
const CD_BY_F = { from: 2e4, to: 1e8, log: true, ticks: [[1e5, "100 kHz"], [1e6, "1 MHz"], [1e7, "10 MHz"]], name: "Frequency" };
const cdFigEye = { name: "Eye at the slicer", canvas: true, draw(canvas, { now: r }) {
  labDrawEye(canvas, cdWave({ trace: r.o.trace, dfe: r.o.dfe }), Math.round((r.slip ? 0 : r.tau) * LAB_OSR), [-1.5, 1.5], LAB_INKS.a, [], .16);
  const c = canvas.getContext("2d"), W = canvas.clientWidth, H = canvas.clientHeight;
  c.strokeStyle = `rgba(${LAB_INKS.b},.9)`; c.lineWidth = 1.5; c.beginPath(); c.moveTo(W / 2, 0); c.lineTo(W / 2, H); c.stroke();
}, legend: [["b", "sampled here"]] };
const cdFigTub = (all = () => true) => ({ name: "Error rate by sampling instant", legend: [["a", "error rate"], ["ink", "now"], ["ok", "10⁻⁵"]],
  draw(svg, s) {
    const r = s.now, show = all(s);
    labPlot(svg, { x: CD_BY_TAU, y: { from: 1e-10, to: 1, log: true, ticks: FT_BY_BER.ticks, name: "Bit error rate" },
      marks: [{ y: CD_LIMIT, k: "ok" }, ...r.T.lock !== null && s.chapter > 1 ? [{ x: r.T.lock, k: "c", text: "lock point" }] : []], bands: show && s.chapter > 5 ? [{ x: [r.room.lo, r.room.hi], k: "ok" }] : [],
      lines: [{ at: show ? r.T.rows.map(x => [x.t, x.ber]) : [], k: "a", wide: true }],
      dots: [...show ? [] : [...s.tried].map(x => ({ x: x.tau, y: x.ber, k: "a", r: 3 })), { x: Math.max(-.5, Math.min(.5, r.tau)), y: Math.max(1.5e-10, r.ber), k: "ink", r: 6 }] });
  } });
const cdFigPulse = { name: "Response to one symbol", legend: [["a", "pulse"], ["ink", "sampled"], ["b", "one symbol early"], ["c", "one symbol late"]],
  draw(svg, { now: r }) {
    const pulse = cdPulse({ trace: r.o.trace }), t = r.tau, at = k => ({ x: t + k, y: cdAt(pulse, t + k) });
    labPlot(svg, { x: { from: -2.5, to: 4, name: "Time (symbols)" }, y: { from: -.3, to: 1.1, name: "Amplitude" }, marks: [{ y: 0 }],
      lines: [{ at: labRange(-2.5, 4, 260).map(x => [x, cdAt(pulse, x)]), k: "a", wide: true }],
      stems: [{ at: [[t - 1, at(-1).y]], k: "b" }, { at: [[t, at(0).y]], k: "ink" }, { at: [[t + 1, at(1).y]], k: "c" }],
      dots: [{ ...at(-1), k: "b" }, { ...at(0), k: "ink" }, { ...at(1), k: "c" }],
      notes: [{ x: t - 1.15, y: at(-1).y + .06, text: `h₋₁ = ${labSign(at(-1).y, 2)}`, k: "b", anchor: "end" }, { x: t + 1.15, y: at(1).y + .06, text: `h₁ = ${labSign(at(1).y, 2)}`, k: "c", anchor: "start" }] });
  } };
const cdFigDetector = { name: "Detector output", legend: [["a", "average"], ["ink", "now"]],
  draw(svg, s) {
    const r = s.now, show = s.chapter > 1 || s.met || s.tried.size > 4, dots = s.chapter > 1 ? [] : [...s.tried].map(x => ({ x: x.tau, y: x.pd, k: "a", r: 3 }));
    labPlot(svg, { x: CD_BY_TAU, y: { from: -.35, to: .35, name: "E[e]" }, marks: [{ y: 0 }], lines: [{ at: show ? r.T.rows.map(x => [x.t, x.pd]) : [], k: "a", wide: true }],
      notes: [{ x: -.48, y: .3, text: "too early: move later", anchor: "start" }, { x: .48, y: -.33, text: "too late: move earlier", anchor: "end" }], dots: [...dots, { x: Math.max(-.5, Math.min(.5, r.tau)), y: r.pd, k: "ink", r: 6 }] });
  } };
const cdFigTime = (span = [-.4, .4], more = () => ({})) => ({ name: "Sampling instant over time", legend: [["a", "the clock, simulated"], ["c", "lock point"]],
  draw(svg, s) {
    const r = s.now, { tau } = r.sim, n = tau.length * CD.block, hop = Math.max(1, Math.floor(tau.length / 1400)), at = [], { lines = [], marks = [] } = more(s);
    for (let i = 0; i < tau.length; i += hop) at.push([i * CD.block / 1e3, tau[i]]);
    labPlot(svg, { x: { from: 0, to: n / 1e3, name: "Time (thousands of symbols)" }, y: { from: span[0], to: span[1], name: "Instant (UI)" },
      bands: s.chapter > 5 ? [{ y: [r.room.lo, r.room.hi], k: "ok" }] : [], marks: [...r.T.lock !== null ? [{ y: r.T.lock, k: "c" }] : [], ...marks], lines: [{ at, k: "a" }, ...lines] });
  } });
const cdFigJitter = { name: "How the clock follows jitter", legend: [["a", "clock / data"], ["b", "left over"]],
  draw(svg, { now: r }) {
    const db = x => 20 * Math.log10(x);
    labPlot(svg, { x: CD_BY_F, y: { from: -30, to: 10, name: "Gain (dB)" }, marks: [{ y: 0 }, ...r.lin.cross ? [{ x: r.lin.cross, text: cdMhz(r.lin.cross) }] : []],
      lines: [{ at: r.lin.at.map((x, i) => [CD_FREQ[i], db(x.H)]), k: "a", wide: true }, { at: r.lin.at.map((x, i) => [CD_FREQ[i], db(x.E)]), k: "b", wide: true }] });
  } };
const cdFigOpen = { name: "Phase around the loop", legend: [["d", "phase"], ["ref", "without latency"]],
  draw(svg, { now: r }) {
    const wrap = o => { let last = null; return CD_FREQ.map(f => { const { L } = cdLinear(o, f); let a = Math.atan2(L[1], L[0]) * 180 / Math.PI; if (last === null && a > 0) a -= 360; while (last !== null && a > last + 180) a -= 360; last = a; return [f, a]; }); };
    labPlot(svg, { x: CD_BY_F, y: { from: -270, to: -45, ticks: [-270, -225, -180, -135, -90], name: "Phase (degrees)" }, marks: [{ y: -180, k: "bad", text: "unstable below" }, ...r.lin.cross ? [{ x: r.lin.cross, text: "gain is 1" }] : []],
      lines: [{ at: wrap({ ...r.o, late: 0 }), k: "ref", dash: true }, { at: wrap(r.o), k: "d", wide: true }], dots: r.lin.cross ? [{ x: r.lin.cross, y: -180 + r.lin.margin, k: "ink", r: 6, text: `margin ${r.lin.margin.toFixed(0)}°` }] : [] });
  } };
const cdFigMask = { name: "Jitter tolerance", legend: [["a", "tolerated, from the linear loop"], ["bad", "required"], ["ink", "tested now"]],
  draw(svg, { now: r }) {
    labPlot(svg, { x: CD_BY_F, y: { from: .02, to: 50, log: true, ticks: [.05, .1, 1, 10], name: "Sinusoidal jitter (UI peak)" },
      lines: [{ at: CD_FREQ.filter(f => f >= 4e4 && f <= 4e7).map(f => [f, cdMask(f)]), k: "bad", wide: true }, { at: r.lin.stable ? r.lin.at.map((x, i) => [CD_FREQ[i], r.room.room / x.E]) : [], k: "a", wide: true }],
      dots: [...CD_MASK.map(([f, a]) => ({ x: f, y: a, k: "bad" })), ...r.o.sj ? [{ x: r.o.sjf, y: r.o.sj, k: "ink", r: 6 }] : []] });
  } };

const CD_CHAPTERS = [
  {
    name: "One instant", start: { ...CD_START, hold: true, start: .2 }, knobs: ["start"],
    text: "The receiver looks at the waveform once per symbol. The data arrives without a clock, so the receiver has to work out when to look.",
    math({ now: r }) {
      const p = cdPulse({ trace: r.o.trace }), h = k => labSign(cdAt(p, r.tau + k), 2);
      return String.raw`<p>Sampling at $\tau$ picks these cursors off the pulse $p(t)$:</p>
        $$h_k(\tau)=p(\tau+kT)$$
        $$\begin{aligned}h_{-1}&=${h(-1)}\\h_0&=${h(0)}\\h_1&=${h(1)}\end{aligned}$$
        <p>The slicer sees symbol $a_k$ and its neighbours:</p>
        $$z_k=h_0a_k+\sum_{j\ne0}h_ja_{k-j}+n_k$$
        <p>With $\sigma=${CD.noise}$ of noise, and every combination of neighbours counted,</p>
        $$\text{BER}(\tau)=${labTex(r.ber)}$$`;
    },
    ask: "Find the instant with the lowest error rate.",
    goal: ({ now: r, tried }) => [r.ber < 2 * r.T.best.ber, r.ber < 2 * r.T.best.ber ? `${labErr(r.ber)}. A tenth of a symbol later, or ${(CD_UI * 1e11).toFixed(1)} ps, it is ${labErr(r.T.look("ber", r.tau + .1))}. The clock has to hold still to a few hundredths of a symbol.`
      : tried.size > 1 ? `${labErr(r.ber)} here.` : ""],
    figs: [cdFigEye, cdFigPulse, { ...cdFigTub(s => s.met || s.tried.size > 6), wide: true }],
  },
  {
    name: "Early or late?", start: { ...CD_START, hold: true, start: .2 }, knobs: ["start"],
    text: "An error rate is no steering signal: it takes ages to measure and does not say which way to turn. The Mueller-Müller detector needs only two neighbouring samples and their decisions.",
    math: ({ now: r }) => String.raw`<p>From two samples in a row,</p>
      $$e_k=z_k\,a_{k-1}-z_{k-1}\,a_k$$
      <p>Average over random symbols. Products of different symbols vanish, and only two terms survive:</p>
      $$\mathbb E[e]=E_s\left(h_1-h_{-1}\right)=${labSign(r.pd, 3)}$$
      <p>with $E_s=\mathbb E[a^2]=5/9$. Sampling early makes $h_1$ large, sampling late makes $h_{-1}$ large. The detector rests where they are equal:</p>
      $$p(\tau+T)=p(\tau-T)$$
      <p>Around that point its slope is the detector gain:</p>
      $$K=-\frac{d\,\mathbb E[e]}{d\tau}=${r.K.toFixed(2)}\ \text{per UI}$$`,
    ask: "Find the instant where the detector is satisfied.",
    goal: ({ now: r, tried }) => [Math.abs(r.pd) < .012, Math.abs(r.pd) < .012 ? `It rests at ${cdUi(r.T.lock)}, where the error rate is ${labErr(r.T.look("ber", r.T.lock))}. The best is ${labErr(r.T.best.ber)}, at ${cdUi(r.T.best.t)}. The detector balances two cursors. It never sees errors.` : tried.size > 1 ? (r.pd > 0 ? "It asks for a later sample." : "It asks for an earlier sample.") : ""],
    figs: [cdFigPulse, cdFigDetector, { ...cdFigTub(), wide: true }],
  },
  {
    name: "The DFE hides it", start: { ...CD_START, start: 0 }, knobs: ["dfe", "before"],
    text: `Close the loop, and the clock settles by itself. A decision-feedback equalizer (DFE) would widen the eye by removing the first postcursor. Watch what that does to the
      detector.`,
    math: ({ now: r }) => String.raw`<p>The adaptive DFE tap subtracts $h_1$ from every sample, wherever the clock is. The detector then sees</p>
      $$\mathbb E[e]=E_s\left(${r.o.dfe && !r.o.before ? String.raw`\cancel{h_1}` : "h_1"}-h_{-1}\right)$$
      $$K=${r.K.toFixed(2)}\ \text{per UI}$$
      <p>${r.o.dfe && !r.o.before ? "What remains never changes sign, because the pulse has a precursor at every instant. There is nothing to balance." : "Both cursors are in view, so there is a point where they balance."}</p>
      <p>Tap the detector's samples before the DFE and $h_1$ is back, while the slicer still gets the cleaned signal.</p>`,
    ask: "Turn on the DFE. Then find a way to keep both the wider eye and the lock.",
    goal: ({ now: r }) => [r.o.dfe && r.o.before, r.o.dfe && r.o.before ? `Locked at ${cdUi(r.tau)} with ${labErr(r.ber)}, against ${labErr(cdRun({ ...r.o, dfe: false, before: false }).ber)} without the DFE. The instant is the same, and the DFE made it a better one.`
      : r.o.dfe ? "The clock walks away and never comes back." : r.o.before ? "There is no DFE to look ahead of yet." : ""],
    figs: [cdFigTub(), cdFigDetector, { ...cdFigTime([-1, .4]), wide: true }],
  },
  {
    name: "A slower crystal", start: { ...CD_LOCKED, ppm: 100, kp: 1e-3 }, knobs: ["kp"],
    text: "The two ends run from separate crystals, 100 parts per million apart. The receiver's clock slides later by a whole symbol every 10,000, and the loop has to keep pulling it back.",
    math: ({ now: r }) => String.raw`<p>Each symbol moves the clock by</p>
      $$\tau_{k+1}=\tau_k+K_p\,e_k+\delta,\quad\delta=10^{-4}$$
      <p>Close to the lock point $e\approx-K(\tau-\tau_0)$. The error decays by $1-K_pK$ per symbol, over</p>
      $$\frac1{K_pK}=${Math.round(1 / r.o.kp / r.K).toLocaleString("en-US").replace(/,/g, "{,}")}\ \text{symbols}$$
      $$f_c=\frac{K_pK}{2\pi T}=${cdMhz(r.lin.cross || 0).replace(" MHz", "\\ \\text{MHz}")}$$
      <p>At rest the pull has to equal the slide, and that takes an error:</p>
      $$\tau-\tau_0=\frac{\delta}{K_pK}=${(1e-4 / r.o.kp / r.K).toFixed(3)}\ \text{UI}$$
      <p>Simulated: ${r.slip ? "no lock" : `$${(r.tau - r.T.lock).toFixed(3)}$ UI`}.</p>`,
    ask: "Get the static error below 0.02 UI.",
    goal({ now: r, tried }) {
      const off = r.tau - r.T.lock;
      return [!r.slip && Math.abs(off) < .02, !r.slip && Math.abs(off) < .02 ? `${off.toFixed(3)} UI, but it took a ${cdMhz(r.lin.cross)} loop. That is far more bandwidth than following the data needs, and the next chapters show why nobody can build it. There is a better way to remove a constant error.`
        : tried.size > 1 ? r.slip ? "The pull is too weak. The clock slips past one symbol after another." : `${off.toFixed(3)} UI.` : ""];
    },
    figs: [{ ...cdFigTime([-.3, .6]), wide: true }, cdFigDetector, cdFigTub()],
  },
  {
    name: "Remember the drift", start: { ...CD_LOCKED, ppm: 100, kp: 1e-3, ki: 0 }, knobs: ["ki", "kp"],
    text: "A second path adds up all past errors. Once it has learned the frequency difference, it supplies the pull on its own and the error can return to zero.",
    math({ now: r }) {
      const zeta = r.o.ki ? r.o.kp / 2 * Math.sqrt(r.K / r.o.ki) : null;
      return String.raw`<p>With an integrator beside the proportional path,</p>
        $$\begin{aligned}f_{k+1}&=f_k+K_i\,e_k\\[2pt]\tau_{k+1}&=\tau_k+K_p\,e_k+f_k+\delta\end{aligned}$$
        <p>Rest now requires $e=0$ and $f=-\delta$. Learned so far:</p>
        $$f=${labSign(r.sim.freq, 0)}\ \text{ppm}$$
        <p>Two integrators in a row can ring. The damping is</p>
        $$\zeta=\frac{K_p}2\sqrt{\frac K{K_i}}${zeta ? "=" + zeta.toFixed(1) : ""}$$
        <p>and even a damped loop amplifies jitter a little just below its bandwidth:</p>
        $$\max_f\lvert H\rvert=${r.lin.peak.toFixed(2)}\ \text{dB}$$
        <p>Repeaters in a chain multiply that peak, so specifications limit it.</p>`;
    },
    ask: "Remove the static error within 100,000 symbols, with less than 0.5 dB of peaking.",
    goal({ now: r }) {
      const ok = r.settle < 1e5 && r.lin.peak < .5 && r.o.ki > 0;
      return [ok, ok ? `Settled after ${r.settle.toLocaleString("en-US")} symbols, with ${r.lin.peak.toFixed(2)} dB of peaking at ${cdMhz(r.lin.cross)}. The integrator now carries the 100 ppm.` : !r.o.ki ? "" : r.lin.peak >= .5 ? `It settles, but peaks by ${r.lin.peak.toFixed(2)} dB. Less integral gain, or more proportional gain.` : "Too slow. It is still learning the frequency."];
    },
    figs: [{ ...cdFigTime([-.3, .3]), wide: true }, cdFigJitter, cdFigTub()],
  },
  {
    name: "Old news", start: { ...CD_LOCKED, kp: 2e-3, ki: 1e-8, late: 0 }, knobs: ["late", "kp", "ki"],
    text: "A digital receiver works on blocks of symbols, through a pipeline of equalizer stages. By the time the clock hears about an error, a thousand symbols have gone by.",
    math: ({ now: r }) => String.raw`<p>A delay of $D$ symbols leaves the gain alone and turns the phase:</p>
      $$L(f)=\frac{K}{j2\pi fT}\left(K_p+\frac{K_i}{j2\pi fT}\right)e^{-j2\pi fDT}$$
      <p>What matters is the phase where $\lvert L\rvert=1$. The delay takes</p>
      $$360^\circ f_cDT=${((r.lin.cross || 0) * (r.o.late + 16) * CD_UI * 360).toFixed(0)}^\circ$$
      <p>of the 90° that the loop starts with:</p>
      $$\text{margin}=${r.lin.margin === null ? "0" : labSign(r.lin.margin, 0)}^\circ$$
      <p>So latency caps the bandwidth. To keep half of the 90°,</p>
      $$f_c<\frac1{8DT}${r.o.late ? `=${(1 / 8 / r.o.late / CD_UI / 1e6).toFixed(1)}\\ \\text{MHz}` : ""}$$`,
    ask: "Give the loop 2,048 symbols of latency, then make it stable again with 45° of margin.",
    goal({ now: r }) {
      const ok = r.o.late >= 2048 && r.lin.margin >= 45;
      return [ok, ok ? `${r.lin.margin.toFixed(0)}° at ${cdMhz(r.lin.cross)}. The latency is worth ${(r.o.late * CD_UI * 1e9).toFixed(0)} ns, and it alone decided the bandwidth.` : r.o.late < 2048 ? (r.o.late ? "More latency." : "") : r.lin.stable ? `Stable, with ${r.lin.margin.toFixed(0)}° of margin.` : "The correction arrives half a swing late, and pushes the wrong way."];
    },
    figs: [cdFigOpen, cdFigJitter, { ...cdFigTime([-.6, .6]), wide: true }],
  },
  {
    name: "Shake it", start: { ...CD_LOCKED, kp: 1e-4, ki: 0, late: 1024, sj: 5, sjf: 4e4 }, knobs: ["sjf", "kp", "ki"],
    text: "Receivers are tested with sinusoidal jitter: slow and huge, then fast and small. The loop follows the slow part. The eye has to absorb the rest.",
    math({ now: r }) {
      const e = cdLinear(r.o, r.o.sjf).E;
      return String.raw`<p>Jitter of amplitude $A$ at $f$ leaves this much between data and clock:</p>
        $$\Delta\tau=\frac{A}{\lvert1+L(f)\rvert}=${(cdMask(r.o.sjf) * e).toFixed(3)}\ \text{UI}$$
        <p>The eye allows ${r.room.room.toFixed(3)} UI from the lock point until the error rate passes $10^{-5}$, so the loop tolerates</p>
        $$A_{\max}(f)=${r.room.room.toFixed(3)}\ \lvert1+L(f)\rvert$$
        <p>Along its slope the mask is $A\,f=0.2$ MHz. With $\lvert1+L\rvert\approx f_c/f$,</p>
        $$\Delta\tau\approx\frac{0.2\ \text{MHz}}{f_c}$$
        <p>at every frequency below $f_c$. That one line is why these receivers have loops of about 4 MHz.</p>`;
    },
    ask: "Tolerate 1.5 times the mask at every frequency.",
    goal: ({ now: r }) => [r.tolerance >= 1.5, r.tolerance >= 1.5 ? `${r.tolerance.toFixed(1)} times the mask with a ${cdMhz(r.lin.cross)} loop. ${r.o.ki ? "The integrator helps most at low frequencies, where it steepens the curve." : "An integrator would lift the low-frequency end further."}` : !r.lin.stable ? "The loop is unstable." : `${labFloor(r.tolerance, 2)} times the mask at the tightest point.`],
    figs: [cdFigMask, cdFigTub(), { ...cdFigTime([-.6, .6]), wide: true }],
  },
  {
    name: "Only the sign", start: { ...CD_LOCKED, kp: 3e-4, ki: 0, late: 1024, bang: true, sj: .15, sjf: 1.333e6 }, knobs: ["kp"],
    text: `Many loops keep only the detector's sign. That is one bit of hardware instead of a multiplier, and the loop is no longer linear: it always steps by Kp, however small the
      error.`,
    math({ now: r }) {
      const need = .15 * 2 * Math.PI * 1.333e6 * CD_UI, hunt = r.o.kp * (r.o.late + 16);
      return String.raw`<p>The clock cannot move faster than one step per symbol:</p>
        $$\left|\frac{d\tau}{dk}\right|\le K_p=${labTex(r.o.kp, 0)}$$
        <p>The mask demands up to</p>
        $$2\pi fT\,A=${labTex(need)}\ \text{UI per symbol}$$
        <p>the same along its whole slope. Below that, the clock is left behind.</p>
        <p>At rest it overshoots until news of the crossing arrives, $D$ symbols later. It hunts with an amplitude of about</p>
        $$K_pD=${hunt.toFixed(3)}\ \text{UI}$$
        <p>Speed and quiet are now the same knob.</p>`;
    },
    ask: "Follow the jitter, and keep hunting without jitter below 0.03 UI rms.",
    goal({ now: r, tried }) {
      const still = cdRun({ ...r.o, sj: 0 }), need = .15 * 2 * Math.PI * 1.333e6 * CD_UI, ok = r.o.kp >= need && still.sim.rms < .03 && r.ber < CD_LIMIT;
      return [ok, ok ? `Hunting is ${still.sim.rms.toFixed(3)} UI rms, and the clock keeps up. The window between the two limits is narrow: latency closes it from above, the mask from below.` : tried.size < 2 ? `Hunting is ${still.sim.rms.toFixed(3)} UI rms.` : r.o.kp < need ? "The jitter is faster than one step per symbol." : `Hunting is still ${still.sim.rms.toFixed(3)} UI rms.`];
    },
    figs: [{ ...cdFigTime([-.5, .3], ({ now: r }) => ({ marks: [{ y: r.room.hi, k: "ok", text: "10⁻⁵" }] })), name: "With jitter from the mask" }, { ...cdFigTime([-.5, .3]), name: "Without jitter", draw(svg, s) { cdFigTime([-.5, .3]).draw(svg, { ...s, now: cdRun({ ...s.now.o, sj: 0 }) }); } },
      { name: "Two limits", wide: true, legend: [["a", "hunting, simulated"], ["ref", "KpD / √3"], ["bad", "too slow for the mask"], ["ink", "now"]],
        draw(svg, s) {
          const r = s.now, v = CD_KNOBS.kp.values.filter(x => x <= 1e-3), need = .15 * 2 * Math.PI * 1.333e6 * CD_UI, of = kp => cdRun({ ...r.o, kp, sj: 0 }).sim.rms;
          labPlot(svg, { x: { from: 8e-6, to: 1.2e-3, log: true, ticks: [1e-5, 1e-4, 1e-3].map(x => [x, "10" + labSup(Math.round(Math.log10(x)))]), name: "Step size Kp (UI)" }, y: { from: 1e-3, to: 1, log: true, ticks: [.001, .01, .1, 1], name: "Clock jitter (UI rms)" },
            bands: [{ x: [8e-6, need], k: "bad" }], marks: [{ y: .03, k: "ok", text: "0.03 UI" }], lines: [{ at: v.map(k => [k, k * (r.o.late + 16) / Math.sqrt(3)]), k: "ref", dash: true }, { at: s.tried.size > 2 || s.met ? v.map(k => [k, of(k)]) : [], k: "a" }],
            dots: [...[...s.tried].map(x => ({ x: x.o.kp, y: of(x.o.kp), k: "a", r: 3 })), { x: r.o.kp, y: of(r.o.kp), k: "ink", r: 6 }] });
        } }],
  },
  {
    name: "Your clock", start: { ...CD_START, start: .1, ppm: 100, kp: 5e-3, ki: 1e-6, late: 1024, sj: 5, sjf: 4e4, dfe: false, before: false }, knobs: ["kp", "ki", "dfe", "before", "sjf"],
    text: "Everything at once: 100 ppm, 1,024 symbols of latency, and the jitter mask. The linear detector is back.",
    math: ({ now: r }) => String.raw`<p>The whole loop:</p>
      $$L=\frac{KK_p}{j\omega T}\left(1+\frac{K_i/K_p}{j\omega T}\right)e^{-j\omega DT}$$
      $$\begin{aligned}K&=${r.K.toFixed(2)}\ \text{per UI}\\f_c&=${cdMhz(r.lin.cross || 0).replace(" MHz", "\\ \\text{MHz}")}\\\text{room}&=${r.room.room.toFixed(3)}\ \text{UI}\end{aligned}$$
      <p>The mask wants</p>
      $$f_c>\frac{1.5\times0.2\ \text{MHz}}{\text{room}}${r.room.room ? `=${(.3 / r.room.room).toFixed(1)}\\ \\text{MHz}` : ""}$$
      <p>and latency wants</p>
      $$f_c<\frac1{8DT}=${(1 / 8 / 1024 / CD_UI / 1e6).toFixed(1)}\ \text{MHz}$$`,
    ask: "Meet all four targets.",
    spec: ({ now: r }) => [
      [r.tolerance >= CD_SPEC.tolerance, `Tolerance of ${CD_SPEC.tolerance}× the mask`, `${labFloor(r.tolerance, 2)}×`],
      [r.lin.margin >= CD_SPEC.margin, `Phase margin of ${CD_SPEC.margin}°`, r.lin.margin === null ? "none" : `${labSign(r.lin.margin, 0)}°`],
      [r.lin.peak <= CD_SPEC.peak, `Peaking of ${CD_SPEC.peak} dB or less`, Number.isFinite(r.lin.peak) ? `${r.lin.peak.toFixed(2)} dB` : "none"],
      [cdRun({ ...r.o, sj: 0 }).settle < 131072, "Locks within 131,000 symbols", (x => Number.isFinite(x) ? x.toLocaleString("en-US") : "never")(cdRun({ ...r.o, sj: 0 }).settle)],
    ],
    goal({ now: r }) {
      const still = cdRun({ ...r.o, sj: 0 });
      if (cdPasses({ ...r, settle: still.settle })) return [true, `Done: a ${cdMhz(r.lin.cross)} loop with ${r.lin.margin.toFixed(0)}° of margin. In the editor the same gains go to the receiver model, which updates every symbol without latency.`];
      return [false, !r.o.dfe || !r.o.before ? "The eye is too narrow, or the detector is blind. Look at the first two switches again." : r.lin.margin < CD_SPEC.margin ? "Latency is eating the margin. Lower the bandwidth." : r.lin.peak > CD_SPEC.peak ? "Too much integral gain for this bandwidth." : r.tolerance < CD_SPEC.tolerance ? "The loop is too slow for the mask." : "It takes too long to learn the 100 ppm."];
    },
    figs: [cdFigMask, cdFigOpen, { ...cdFigTime([-.6, .6]), wide: true }],
  },
];

function cdStats({ now: r }) {
  return [
    ["Bit error rate", r.slip ? "no lock" : labErr(r.ber), r.o.hold ? "at this instant" : "averaged over the clock's motion"],
    ["Sampling at", r.slip ? "slipping" : cdUi(r.tau), r.T.lock === null ? "the detector has no lock point" : `lock point ${cdUi(r.T.lock)}`],
    ["Loop", r.o.hold ? "open" : r.lin.cross ? cdMhz(r.lin.cross) : "no gain", r.o.hold ? "you are the loop" : r.o.bang ? "if it were linear" : r.lin.margin === null ? "" : `phase margin ${labSign(r.lin.margin, 0)}°`],
    ["Clock motion", r.o.hold || r.slip ? "–" : `${r.sim.rms.toFixed(3)} UI`, "rms, simulated"],
  ];
}

const cdDesign = ({ o }) => ({ kp: o.kp, ki: o.ki, dfe: o.dfe, before: o.before, ui: CD_UI, loss: -20 * Math.log10(ftFade(o.trace, FT_NYQ)), peak: FT.peak, pole: FT.pole, ppm: o.ppm });

function initCdrLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "cdr-lab", title: "Designing a clock recovery loop", chapters: CD_CHAPTERS, knobs: CD_KNOBS, stats: cdStats, run: cdRun,
      about: `A 53.125 GBd PAM4 receiver behind ${CD_START.trace} mm of board trace, a fixed ${FT.peak} dB CTLE and a ${(FT.filter / 1e9).toFixed(0)} GHz filter. The loop is simulated symbol by symbol in your browser on that link's pulse, with at
        least 262,144 random symbols and ${CD.noise} rms of noise relative to the main cursor. Detector and gains follow the photonflux receiver model. The loop updates every ${CD.block} symbols. Decisions are taken as right,
        the DFE tap follows the clock without delay, and clock jitter of the oscillator itself is left out. The tolerance curve comes from the linear loop and the eye's room at an error rate of 10⁻⁵.
        The mask is the sinusoidal one of the 802.3 electrical interfaces at this rate.`,
      edit: ({ now }) => openInEditor(cdDesign(now)),
    });
    stage.open();
  };
}
