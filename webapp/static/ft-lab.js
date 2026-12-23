// "Cancelling reflections with floating taps": a full-screen lab on a 53.125 GBd
// PAM4 electrical link whose pads reflect.
//
// The channel is a cascade of lossy lines and pad capacitors, solved as ABCD
// matrices. Its pulse response goes to a minimum-mean-square FFE whose taps may sit at
// any delays, and to an exact PAM4 error rate. tests/test_ft_lab.py holds the pulse to
// photonflux.rfnet and to the circuit solver.
// Needs lab-stage.js, lab-kit.js and eq-lab.js (eqSolve, eqDot, eqTail).

const FT_C = 299792458, FT_BAUD = 53.125e9, FT_UI = 1 / FT_BAUD, FT_NYQ = FT_BAUD / 2;
const FT = {
  er: 3.5, tand: .004, skin: 9,          // board: permittivity, loss tangent, conductor loss [dB/m at 1 GHz, as sqrt(f)]
  z: 50,                                 // line, source and termination [Ohm]
  volts: .4,                             // outer PAM4 level into a matched load [V]
  peak: 6, pole: FT_NYQ,                 // fixed CTLE: peaking [dB], first pole; the second is twice as high
  filter: .55 * FT_BAUD,                 // -3 dB
  noise: 3.5e-3,                         // rms at the sampler [V]
  pre: 3,                                // taps ahead of the main one
};
const FT_ES = 5 / 9;                     // mean square of PAM4 symbols at +-1 and +-1/3
const FT_OS = 16, FT_N = 4096;           // samples per UI, and in the record (256 UI)
const ftLag = mm => 2 * mm * 1e-3 * Math.sqrt(FT.er) / FT_C / FT_UI;   // round trip [UI]

// Where the echo lands on the symbol grid: its phase at the Nyquist frequency in half turns.
// The line, its skin effect and the two reflections all delay it.
const ftLand = ({ gap, pad }) => (2 * ftGamma(FT_NYQ)[1] * gap * 1e-3 - 2 * (ftTurn(pad))) / Math.PI;
const ftTurn = fF => { const [a, b] = ftGammaPad(fF, FT_NYQ); return Math.atan2(b, a) ; };

// Propagation constant of the line [1/m]; f in Hz.
function ftGamma(f) {
  const skin = FT.skin * Math.sqrt(f / 1e9) / 8.685889638;
  return [skin + Math.PI * f * Math.sqrt(FT.er) * FT.tand / FT_C, 2 * Math.PI * f * Math.sqrt(FT.er) / FT_C + skin];
}
// Amplitude left after `mm` of line.
const ftFade = (mm, f) => Math.exp(-ftGamma(f)[0] * mm * 1e-3);
// One pad between two matched lines reflects this much of the voltage.
const ftGammaPad = (fF, f) => { const x = Math.PI * f * fF * 1e-15 * FT.z; return labCx.div([0, -x], [1, x]); };

// Load voltage over source EMF. parts: ["line", mm] or ["pad", fF].
function ftChannel(parts, f) {
  let m = [[1, 0], [0, 0], [0, 0], [1, 0]];
  const { mul, add } = labCx, Z = FT.z;
  for (const [kind, size] of parts) {
    let n;
    if (kind === "pad") n = [[1, 0], [0, 0], [0, 2 * Math.PI * f * size * 1e-15], [1, 0]];
    else {
      const g = ftGamma(f).map(x => x * size * 1e-3), up = labCx.exp(g), down = labCx.exp([-g[0], -g[1]]);
      const ch = add(up, down).map(x => x / 2), sh = labCx.sub(up, down).map(x => x / 2);
      n = [ch, sh.map(x => x * Z), sh.map(x => x / Z), ch];
    }
    m = [add(mul(m[0], n[0]), mul(m[1], n[2])), add(mul(m[0], n[1]), mul(m[1], n[3])), add(mul(m[2], n[0]), mul(m[3], n[2])), add(mul(m[2], n[1]), mul(m[3], n[3]))];
  }
  const den = [0, 1].map(i => m[0][i] * Z + m[1][i] + m[2][i] * Z * Z + m[3][i] * Z);
  return labCx.div([Z, 0], den);
}
// The CTLE of photonflux, unity where it peaks.
function ftCtle(f) {
  const a = 10 ** (-FT.peak / 20), one = x => [1, f / x];
  return labCx.div(one(FT.pole * a).map(x => x * a), labCx.mul(one(FT.pole), one(2 * FT.pole)));
}
// Receiver ahead of the sampler: the CTLE and a fourth-order Butterworth filter against aliasing.
function ftFront(f) {
  const x = f / FT.filter;
  return [.7654, 1.8478].reduce((h, a) => labCx.div(h, [1 - x * x, a * x]), ftCtle(f));
}
const ftParts = o => [["line", o.trace], ["pad", o.pad], ["line", o.gap], ["pad", o.pad], ...o.gap2 ? [["line", o.gap2], ["pad", o.pad]] : []];
const ftFlight = o => (o.trace + o.gap + (o.gap2 || 0)) * 1e-3 * Math.sqrt(FT.er) / FT_C;

// Response to one symbol of +1 at the CTLE output [V], FT_OS samples per UI, without the flight time but 4 UI early.
const ftPulse = labMemo(({ trace, pad, gap, gap2 }) => {
  const o = { trace, pad, gap, gap2 }, re = new Float64Array(FT_N), im = new Float64Array(FT_N), span = FT_N / FT_OS * FT_UI, late = ftFlight(o) - 4 * FT_UI;
  for (let k = 0; k <= FT_N / 2; k++) {
    const f = k / span, x = Math.PI * f * FT_UI, hold = (k ? Math.sin(x) / x : 1) * Math.exp(-((f / FT_BAUD) ** 2) * .7), turn = 2 * Math.PI * f * (late - FT_UI / 2);
    const h = labCx.mul(labCx.mul(ftChannel(ftParts(o), Math.max(f, 1)), ftFront(f)), [hold * Math.cos(turn), hold * Math.sin(turn)]);
    re[k] = h[0]; im[k] = h[1];
    if (k && k < FT_N / 2) { re[FT_N - k] = h[0]; im[FT_N - k] = -h[1]; }
  }
  labFft(re, im, true);
  return re.map(v => v * 2 * FT.volts * FT_OS);
});
// Autocorrelation of the noise behind the CTLE at whole UI, 1 at lag 0.
const ftColour = (() => {
  const df = 2e8, r = new Float64Array(80);
  for (let f = 0; f < 400e9; f += df) { const p = labCx.abs(ftFront(f)) ** 2; for (let m = 0; m < r.length; m++) r[m] += p * Math.cos(2 * Math.PI * f * m * FT_UI); }
  return r.map(x => x / r[0]);
})();

// One sample per UI of the pulse, `at` samples into the record. The main cursor is h[at0].
function ftCursors(p, at) {
  const h = []; let i = at % FT_OS;
  for (; i < p.length * .5; i += FT_OS) h.push(p[i]);
  return { h, at0: Math.floor(at / FT_OS) };
}
// Minimum-mean-square FFE with taps at the given delays (0 is the main one). Returns the
// weights, the residual pulse by delay, and the error rate.
function ftSolve({ h, at0 }, delays) {
  const H = k => h[k] || 0, s2 = FT.noise ** 2, n = delays.length, L = h.length;
  const A = delays.map((a, i) => delays.map((b, j) => {
    let s = 0;
    for (let k = 0; k < L + 70; k++) s += H(k - a) * H(k - b);
    return FT_ES * s + s2 * ftColour[Math.abs(a - b)];
  }));
  const w = eqSolve(A, delays.map(d => FT_ES * H(at0 - d)));
  const q = [];
  for (let k = 0; k < L; k++) q.push(delays.reduce((s, d, i) => s + w[i] * H(k - d), 0));
  let v = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) v += w[i] * w[j] * s2 * ftColour[Math.abs(delays[i] - delays[j])];
  const main = q[at0], unit = q.map(x => x / main), rest = unit.map((x, k) => k === at0 ? 0 : x), sigma = Math.sqrt(v) / main;
  const isi = FT_ES * rest.reduce((s, x) => s + x * x, 0);
  return { delays, w: w.map(x => x / main), unit, rest, at0, sigma, isi,
    snr: labDb(FT_ES / (isi + sigma * sigma)), get ber() { return this.cached ??= labPam4Ber(1, rest.filter(x => Math.abs(x) > 1e-4), sigma); } };
}
const ftFixed = post => labRange(-FT.pre, post, FT.pre + post + 1).map(Math.round);
const ftGroup = (at, size) => Array.from({ length: size }, (_, i) => at - (size >> 1) + i);
const ftDelays = o => [...new Set([...ftFixed(o.post), ...[o.g1, o.g2, o.g3].slice(0, o.groups).flatMap(g => ftGroup(g, o.size))])].sort((a, b) => a - b);
// The sampling instant that suits the fixed taps best.
const ftPhase = labMemo(({ trace, pad, gap, gap2 }) => {
  const p = ftPulse({ trace, pad, gap, gap2 });
  let top = 0, best = null;
  p.forEach((v, i) => { if (v > p[top]) top = i; });
  for (let d = -6; d <= 6; d += 2) { const c = ftCursors(p, top + d), r = ftSolve(c, ftFixed(12)); if (!best || r.snr > best.snr) best = { snr: r.snr, c, at: top + d }; }
  return best;
});

// What a receiver learns on its own: the errors behind the equalizer, correlated with the
// decisions made `lag` symbols earlier, over `block` symbols (assumed right).
const FT_SEND = 1 << 15, FT_LAGS = labRange(4, 60, 57).map(Math.round);
const ftSent = (() => { const rand = labRandom(5); return Float64Array.from({ length: FT_SEND + 600 }, () => (2 * Math.floor(rand() * 4) - 3) / 3); })();
const ftHiss = labNormals(FT_SEND, 9);
function ftListen(f, block) {
  const seen = f.rest.map((x, k) => [k - f.at0, x]).filter(x => Math.abs(x[1]) > 5e-4), e = new Float64Array(block);
  for (let k = 0; k < block; k++) { let s = f.sigma * ftHiss[k]; for (const [d, x] of seen) s += x * ftSent[k + 250 - d]; e[k] = s; }
  const at = FT_LAGS.map(d => { let s = 0; for (let k = 0; k < block; k++) s += e[k] * ftSent[k + 250 - d]; return s / block / FT_ES; });
  return { at, floor: labRms(e) / Math.sqrt(block * FT_ES) };
}
// Put each group where three neighbouring correlations hold the most energy, then measure again.
function ftPlace(c, o) {
  const picks = [], looks = [];
  let f = ftSolve(c, ftFixed(o.post));
  for (let turn = 0; turn < o.groups; turn++) {
    const look = ftListen(f, o.block);
    let best = -1, at = 0;
    for (let i = 1; i < FT_LAGS.length - 1; i++) {
      const e = look.at[i - 1] ** 2 + look.at[i] ** 2 + look.at[i + 1] ** 2;
      if (FT_LAGS[i] > o.post + 1 && e > best) { best = e; at = FT_LAGS[i]; }
    }
    picks.push(at);
    looks.push(look);
    f = ftSolve(c, [...new Set([...f.delays, ...ftGroup(at, o.size)])].sort((a, b) => a - b));
  }
  return { picks, looks };
}

const ftRun = labMemo(o => {
  const { c, at } = ftPhase(o), auto = o.auto ? ftPlace(c, o) : null, q = auto ? { ...o, g1: auto.picks[0], g2: auto.picks[1], g3: auto.picks[2] } : o;
  const fixed = ftSolve(c, ftFixed(o.post)), eq = o.groups ? ftSolve(c, ftDelays(q)) : fixed;
  const fade = ftFade(o.gap, FT_NYQ) ** 2, gamma = labCx.abs(ftGammaPad(o.pad, FT_NYQ));
  const near = (r, m, d = 5) => labRms(labRange(-d, d, 2 * d + 1).map(k => r.rest[r.at0 + m + k] || 0)) * Math.sqrt(2 * d + 1);
  return { o, q, c, at, auto, fixed, eq, p: ftPulse(o), main: c.h[c.at0], lag: ftLag(o.gap), land: ftLand(o), gamma, fade, echo: gamma * gamma * fade, near, taps: eq.delays.length };
});

// ---------------- the lab ----------------
const FT_GOAL = 1e-5, FT_BUDGET = 21;
const ftSpots = labRange(9, 45, 37).map(Math.round);
const FT_KNOBS = {
  gap: { label: "Distance between the pads", values: [10, 15, 20, 25, 28.8, 29, 29.2, 29.4, 29.6, 29.8, 30, 30.2, 30.4, 35, 40], show: v => `${v} mm` },
  pad: { label: "Pad capacitance", values: [0, 50, 100, 150, 170, 200, 250, 300], show: v => `${v} fF` },
  post: { label: "Fixed taps after the main one", values: [4, 6, 8, 12, 16, 20, 22, 24, 28, 32, 40], show: v => `${v}` },
  size: { label: "Taps in a group", values: [1, 3, 5, 7], show: v => `${v}` },
  groups: { label: "Floating groups", values: [0, 1, 2, 3], show: v => v ? `${v}` : "none" },
  g1: { label: "Center of group 1", values: ftSpots, show: v => `tap ${v}` },
  g2: { label: "Center of group 2", values: ftSpots, show: v => `tap ${v}` },
  g3: { label: "Center of group 3", values: ftSpots, show: v => `tap ${v}` },
  block: { label: "Symbols per measurement", values: [32, 64, 128, 256, 512, 1024, 4096, 16384], show: v => v.toLocaleString("en-US") },
};
const FT_START = { trace: 150, pad: 200, gap: 29.4, gap2: 0, post: 8, size: 3, groups: 0, g1: 12, g2: 12, g3: 12, block: 32, auto: false };
const FT_THREE = { ...FT_START, trace: 100, pad: 170, gap2: 17 };
const ftPasses = r => r.eq.ber <= FT_GOAL && r.taps <= FT_BUDGET;
const ftPct = x => (100 * x).toFixed(1) + "%", ftTexPct = x => ftPct(x).replace("%", "\\%");
const FT_FIRST = 21, FT_SECOND = 41;     // where the two bounces of the 29.4 mm gap land [symbols]
const ftBoth = r => [FT_FIRST, FT_SECOND].every(m => r.near(r.eq, m) < .02);
const ftNoise = r => 20 * Math.log10(r.eq.sigma / r.fixed.sigma);                          // added by the groups [dB]
const ftQuiet = r => labDb(FT_ES / (r.eq.isi + r.fixed.sigma ** 2));                       // SNR if they added none [dB]

const FT_BY_LAG = { from: -5, to: 60, name: "Delay after the main cursor (symbols)" };
const FT_BY_BER = { from: 1e-10, to: 1, log: true, ticks: labTens(-10, -8, -6, -4, -2, 0), name: "Bit error rate" };
const ftCurve = r => { const out = []; for (let i = r.at - 5 * FT_OS; i <= r.at + 62 * FT_OS && i < r.p.length; i += 2) out.push([(i - r.at) / FT_OS, r.p[i] / r.main]); return out; };
const ftDots = r => labRange(-4, 60, 65).map(Math.round).map(k => [k, (r.c.h[r.c.at0 + k] || 0) / r.main]);

const ftFigEcho = (more = () => ({})) => ({ name: "The tail, enlarged", legend: [["a", "waveform"], ["ink", "sampled"]],
  draw(svg, s) {
    const r = s.now, { lines = [], marks = [] } = more(s);
    labPlot(svg, { x: FT_BY_LAG, y: { from: -.12, to: .12, name: "Relative to the main cursor" }, marks: [{ y: 0 }, ...marks],
      lines: [{ at: ftCurve(r), k: "a", wide: true }, ...lines], stems: [{ at: ftDots(r).filter(d => d[0] > 1), k: "ink" }] });
  } });
const ftFigTaps = { name: "Equalizer taps", legend: [["d", "fixed"], ["c", "floating"]],
  draw(svg, { now: r }) {
    const own = r.fixed.delays, w0 = r.eq.w[r.eq.delays.indexOf(0)], w = r.eq.delays.map((d, i) => [d, r.eq.w[i] / w0]), top = Math.max(.3, ...w.filter(x => x[0]).map(x => Math.abs(x[1]))) * 1.15;
    labPlot(svg, { x: FT_BY_LAG, y: { from: -top, to: top, name: "Weight / main tap" }, marks: [{ y: 0 }],
      stems: [{ at: w.filter(x => own.includes(x[0])), k: "d" }, { at: w.filter(x => !own.includes(x[0])), k: "c" }], notes: [{ x: 1.2, y: top * .88, text: "main tap = 1", anchor: "start" }] });
  } };
const ftFigRest = (span = .12) => ({ name: "What the slicer still sees", legend: [["ref", "fixed taps only"], ["b", "now"]],
  draw(svg, { now: r }) {
    const of = (f, by) => FT_LAGS.concat([-3, -2, -1, 1, 2, 3]).map(k => [k + by, f.rest[f.at0 + k] || 0]);
    labPlot(svg, { x: FT_BY_LAG, y: { from: -span, to: span, name: "Residual interference" }, marks: [{ y: 0 }], bands: r.o.groups ? [r.q.g1, r.q.g2, r.q.g3].slice(0, r.o.groups).map(g => ({ x: [g - r.o.size / 2, g + r.o.size / 2], k: "c" })) : [],
      stems: [{ at: of(r.fixed, -.18), k: "ref" }, { at: of(r.eq, .18), k: "b" }] });
  } });
const ftFigSweep = (knob, name, xName) => ({ name, legend: [["a", "bit error rate"], ["ink", "now"], ["ok", "target"]], 
  draw(svg, s) {
    const r = s.now, v = FT_KNOBS[knob].values, at = v.map(x => [x, ftRun({ ...r.o, [knob]: x }).eq.ber]);
    labPlot(svg, { x: { from: v[0] - 1, to: v.at(-1) + 1, name: xName }, y: FT_BY_BER, marks: [{ y: FT_GOAL, k: "ok", text: "target" }],
      lines: [{ at: s.answered || s.tried.size > 3 || s.met ? at : [], k: "a" }], dots: [...[...s.tried].map(t => ({ x: t.o[knob], y: ftRun({ ...r.o, [knob]: t.o[knob] }).eq.ber, k: "a", r: 3 })), { x: r.o[knob], y: r.eq.ber, k: "ink", r: 6 }] });
  } });

const FT_CHAPTERS = [
  {
    name: "Find the echo", start: { ...FT_START, gap: 10 }, knobs: ["gap"],
    text: `A PAM4 symbol runs down a lossy board trace and meets two capacitive pads. Part of it bounces off the second pad, then off the first, and follows the main pulse to the
      receiver.`,
    math: ({ now: r }) => String.raw`<p>On a board with permittivity $\varepsilon_r=${FT.er}$ a wave needs $\sqrt{\varepsilon_r}/c$ seconds per metre. The echo crosses the gap $d$ twice more than the pulse does:</p>
      $$\tau=\frac{2d\sqrt{\varepsilon_r}}{c}=${(r.lag * FT_UI * 1e12).toFixed(0)}\ \text{ps}$$
      <p>One symbol at ${FT_BAUD / 1e9} GBd lasts $T=${(FT_UI * 1e12).toFixed(1)}$ ps, so it arrives this many symbols late:</p>
      $$\frac{\tau}{T}=${r.lag.toFixed(1)}$$
      <p>A centimetre of gap is worth ${ftLag(10).toFixed(1)} symbols.</p>`,
    ask: "Move the pads apart until the round trip takes 26 to 27 symbols, and watch the tail.",
    goal: ({ now: r, tried }) => [r.lag >= 26 && r.lag <= 27, r.lag >= 26 && r.lag <= 27 ? `The echo now lands ${r.lag.toFixed(1)} symbols late, among symbols the pulse has nothing to do with. It is smaller too, because it has crossed more lossy trace.`
      : tried.size > 1 ? `${r.lag.toFixed(1)} symbols.` : ""],
    figs: [{ name: "Where the wave is", legend: [["a", "pulse"], ["b", "echo"], ["ref", "pads"]],
      draw(svg, { now: { o, lag } }) {
        const t = mm => ftLag(mm) / 2, end = o.trace + o.gap, tail = 25;
        labPlot(svg, { x: { from: 0, to: 110, name: "Time since launch (symbols)" }, y: { from: 0, to: 220, name: "Position (mm)" },
          marks: [{ y: o.trace, text: "pad 1" }, { y: end, text: "pad 2" }],
          lines: [{ at: [[0, 0], [t(end + tail), end + tail]], k: "a", wide: true }, { at: [[t(end), end], [t(end) + lag / 2, o.trace], [t(end) + lag, end], [t(end) + lag + t(tail), end + tail]], k: "b", wide: true }] });
      } }, ftFigEcho(({ now: r }) => ({ marks: [{ x: r.lag, k: "b", text: "2d√ε / c" }] }))],
  },
  {
    name: "What a pad does", start: { ...FT_START, pad: 50 }, knobs: ["pad"],
    text: "A pad is a small capacitor across the line. Slow signals ignore it. Fast ones see a short, and turn back.",
    math: ({ now: r }) => String.raw`<p>With the capacitor's admittance across a matched line of impedance $Z_0$,</p>
      $$\Gamma=\frac{-j\omega CZ_0/2}{1+j\omega CZ_0/2}$$
      $$\lvert\Gamma(f_N)\rvert=${r.gamma.toFixed(2)}\ \text{at }f_N=${(FT_NYQ / 1e9).toFixed(1)}\ \text{GHz}$$
      <p>The echo reflects twice and crosses the gap twice:</p>
      $$g=\Gamma^2e^{-2\alpha d}\;\Rightarrow\;\lvert g(f_N)\rvert=${r.echo.toFixed(2)}$$
      <p>While $\omega CZ_0\ll2$, each reflection multiplies by $j\omega$, which in time is a derivative:</p>
      $$\text{echo}(t)\approx\left(\frac{CZ_0}2\right)^{\!2}\frac{d^2}{dt^2}\,p(t-\tau)$$`,
    ask: "Raise the pads to 200 fF. What shape is the echo of a single hump?",
    answers: [
      ["A smaller copy of it", () => "The tail plot shows more than one sign."],
      ["An upside-down copy of it", () => "Two reflections, two minus signs. And the tail plot shows both signs."],
      ["Up, down, up", ({ now: r }) => r.o.pad >= 200 ? "Yes: the second derivative of a hump. The dashed line is the formula, and it runs a little early because it ignores the pads' own delay. One echo therefore occupies about three samples, which is why floating taps come in groups." : "Now raise the pads to see it.", true],
    ],
    goal: s => [s.answered && s.now.o.pad >= 200, ""],
    figs: [{ name: "Reflection", legend: [["a", "one pad, |Γ|"], ["b", "echo, |g|"]],
      draw(svg, { now: { o } }) {
        const f = labRange(.1, 40, 80);
        labPlot(svg, { x: { from: 0, to: 40, name: "Frequency (GHz)" }, y: { from: 0, to: 1, name: "Fraction of the voltage" }, marks: [{ x: FT_NYQ / 1e9, text: "Nyquist" }],
          lines: [{ at: f.map(x => [x, labCx.abs(ftGammaPad(o.pad, x * 1e9))]), k: "a", wide: true }, { at: f.map(x => [x, labCx.abs(ftGammaPad(o.pad, x * 1e9)) ** 2 * ftFade(o.gap, x * 1e9) ** 2]), k: "b", wide: true }] });
      } }, { name: "The channel", legend: [["a", "with pads"], ["ref", "without"]],
      draw(svg, { now: { o } }) {
        const f = labRange(.1, 40, 400), db = x => 20 * Math.log10(2 * labCx.abs(x));
        labPlot(svg, { x: { from: 0, to: 40, name: "Frequency (GHz)" }, y: { from: -30, to: 0, name: "Gain (dB)" }, marks: [{ x: FT_NYQ / 1e9, text: "Nyquist" }],
          lines: [{ at: f.map(x => [x, db(ftChannel([["line", o.trace + o.gap]], x * 1e9))]), k: "ref", dash: true }, { at: f.map(x => [x, db(ftChannel(ftParts(o), x * 1e9))]), k: "a" }] });
      } }, { ...ftFigEcho(({ now: r }) => {
        const n = FT_OS, k = (r.o.pad * 1e-15 * FT.z / 2 / FT_UI) ** 2 * ftFade(r.o.gap, FT_NYQ) ** 2, base = ftPulse({ ...r.o, pad: 0 }), top = base.indexOf(Math.max(...base)), out = [];
        for (let i = -4 * n; i < 6 * n; i++) { const p = d => base[top + i + d] || 0; out.push([r.lag + i / n, k * (p(8) - 2 * p(0) + p(-8)) * 4 / base[top]]); }
        return { lines: [{ at: out, k: "b", dash: true }] };
      }), wide: true, legend: [["a", "waveform"], ["ink", "sampled"], ["b", "second derivative"]] }],
  },
  {
    name: "Out of reach", start: { ...FT_START }, knobs: ["post"],
    text: `The receiver has a feed-forward equalizer (FFE): a weighted sum of samples one symbol apart. Three taps look ahead of the main one, and the rest look back. It can
      only subtract what its taps can reach.`,
    math: ({ now: r }) => String.raw`<p>With taps $w_i$ at delays $d_i$, the pulse after the FFE is</p>
      $$q_k=\sum_iw_i\,h_{k-d_i}$$
      <p>The best weights minimize noise plus interference. With $R_{ij}$ the noise correlation between taps,</p>
      $$\mathbf w=\left(E_s\mathbf H\mathbf H^{\!\top}+\mathbf R\right)^{-1}E_s\mathbf h$$
      <p>What is left limits the slicer:</p>
      $$\text{SNR}=\frac{E_s\,q_0^2}{E_s\sum_{k\ne0}q_k^2+\sigma^2}=${r.eq.snr.toFixed(1)}\ \text{dB}$$
      $$\text{BER}=${labTex(r.eq.ber)}$$
      <p>counting every combination of the remaining interference.</p>`,
    ask: "Add fixed taps until the error rate is below 10⁻⁵.",
    goal({ now: r, tried }) {
      const w0 = r.eq.w[r.eq.delays.indexOf(0)], idle = r.eq.w.filter((w, i) => r.eq.delays[i] > 8 && Math.abs(w / w0) < .03).length;
      if (r.eq.ber <= FT_GOAL) return [true, `${labErr(r.eq.ber)}, with ${r.taps} taps. Nothing improved until the FFE reached the echo. ${idle} of the taps on the way there weigh under 3% of the main one, and each is a multiplier running at ${FT_BAUD / 1e9} GBd.`];
      return [false, tried.size > 1 ? `${labErr(r.eq.ber)}. ${r.o.post < 20 ? "The echo is still out of reach." : "Almost there."}` : ""];
    },
    figs: [ftFigTaps, ftFigRest(), { ...ftFigSweep("post", "Error rate by reach", "Fixed taps after the main one"), wide: true }],
  },
  {
    name: "Float a group", start: { ...FT_START, groups: 1 }, knobs: ["g1"],
    text: "Eight fixed taps handle the start of the tail. Now add three more that can be placed at any delay, and leave the taps in between unbuilt.",
    math: ({ now: r }) => String.raw`<p>The taps no longer form one run. Their delays are a set:</p>
      $$\{-3\dots8\}\cup\{N-1,\,N,\,N+1\},\quad N=${r.o.g1}$$
      <p>The equations are the same, with rows only for the taps that exist.</p>
      <p>Where should $N$ be? Later than the round trip of ${r.lag.toFixed(1)} symbols, because the pads and the line's skin effect delay the echo too. At Nyquist its phase is</p>
      $$N\approx\frac{2\beta d-2\angle\Gamma}{\pi}=${r.land.toFixed(1)}$$
      <p>Multipliers: ${r.taps}, against ${ftFixed(22).length} to reach that far with fixed taps.</p>`,
    ask: "Slide the group until the error rate is below 10⁻⁵.",
    goal: ({ now: r, tried }) => [r.eq.ber <= FT_GOAL, r.eq.ber <= FT_GOAL ? `${labErr(r.eq.ber)} with ${r.taps} taps. One symbol to either side it would be ${labErr(ftRun({ ...r.o, g1: r.o.g1 - 1 }).eq.ber)} or ${labErr(ftRun({ ...r.o, g1: r.o.g1 + 1 }).eq.ber)}.`
      : tried.size > 1 ? `${labErr(r.eq.ber)} at tap ${r.o.g1}.` : ""],
    figs: [ftFigTaps, ftFigRest(), { ...ftFigSweep("g1", "Error rate by position", "Center of the group (symbols)"), wide: true }],
  },
  {
    name: "Echo of the echo", start: { ...FT_START, pad: 250, groups: 1, size: 7, g1: 41 }, knobs: ["g1"],
    text: "The echo bounces again between the pads, so a weaker one follows at twice the delay. You have one group. It now sits on that second bounce, at tap 41.",
    math: ({ now: r }) => String.raw`<p>With $D$ for one symbol of delay and $g$ for a round trip, all bounces together make</p>
      $$H=1+gD^N+g^2D^{2N}+\dots=\frac1{1-gD^N}$$
      <p>A group on the second bounce takes away $g^2D^{2N}$:</p>
      $$\left(1-g^2D^{2N}\right)H=1+gD^N$$
      <p>A group on the first echo takes away $gD^N$:</p>
      $$\left(1-gD^N\right)H=1$$
      <p>Interference around each, as a fraction of the main cursor:</p>
      $$\begin{array}{lrr}&\text{fixed}&\text{now}\\\text{first echo}&${ftTexPct(r.near(r.fixed, FT_FIRST))}&${ftTexPct(r.near(r.eq, FT_FIRST))}\\\text{second bounce}&${ftTexPct(r.near(r.fixed, FT_SECOND))}&${ftTexPct(r.near(r.eq, FT_SECOND))}\end{array}$$`,
    ask: "How many groups does it take to bring both below 2%? Slide this one to find out.",
    answers: [
      ["Two, one on each", ({ now: r }) => ftBoth(r) ? "Look at the residual. There is only one group, and both are gone." : "Try the first echo with the one you have."],
      ["One, on the first echo", ({ now: r }) => ftBoth(r) ? `Yes: ${ftPct(r.near(r.eq, FT_FIRST))} and ${ftPct(r.near(r.eq, FT_SECOND))} are left. The group subtracts a delayed copy of the whole signal, and that copy brings its own echo along. It lands on the second bounce and cancels it, and so on for every later one.` : "Now slide it there.", true],
      ["One per bounce, without end", () => "The bounces never end, but they are all copies of the one before. Watch what happens to the second when the first is cancelled."],
    ],
    goal: s => [s.answered && ftBoth(s.now), ""],
    figs: [ftFigTaps, ftFigRest(.12), { name: "What is left, by position of the group", wide: true, legend: [["a", "first echo"], ["d", "second bounce"], ["ok", "2%"]],
      draw(svg, s) {
        const both = [[FT_FIRST, "a"], [FT_SECOND, "d"]], left = (r, m) => 100 * r.near(r.eq, m), all = s.met || s.tried.size > 5 ? ftSpots.map(g1 => ftRun({ ...s.now.o, g1 })) : [];
        labPlot(svg, { x: { from: 8, to: 46, name: "Center of the group (symbols)" }, y: { from: 0, to: 18, name: "Interference (% of main)" }, marks: [{ y: 2, k: "ok" }],
          lines: both.map(([m, k]) => ({ at: all.map(r => [r.o.g1, left(r, m)]), k })),
          dots: both.flatMap(([m, k]) => [...s.tried].map(r => ({ x: r.o.g1, y: left(r, m), k, r: r === s.now ? 6 : 3 }))) });
      } }],
  },
  {
    name: "Between two symbols", start: { ...FT_START, pad: 250, gap: 30.2, groups: 1, size: 7, g1: 21 }, knobs: ["gap"],
    text: "That worked because the spacing was chosen well. An echo rarely arrives a whole number of symbols late, and the receiver samples only once per symbol.",
    math: ({ now: r }) => String.raw`<p>Sampling folds frequencies above Nyquist onto those below. Near $f_N$, where the echo is strongest, $+f_N$ and $-f_N$ land on each other with opposite phases:</p>
      $$g_{\text{seen}}\propto\cos\left(\pi N_\text{echo}\right)\ \text{at }f_N$$
      $$N_\text{echo}=\frac{2\beta(f_N)\,d-2\angle\Gamma(f_N)}{\pi}=${r.land.toFixed(2)}$$
      <p>At a whole number the sampled echo is a clean $gD^N$, and one group inverts it. In between, $H$ is no longer $1/(1-gD^N)$ and the second bounce stays.</p>
      <p>Second bounce left: $${ftPct(r.near(r.eq, 2 * Math.round(r.land) - 1)).replace("%", "\\%")}$.</p>`,
    ask: "Fine-tune the gap until the group removes the second bounce: less than 2% left.",
    goal({ now: r, tried }) {
      const N = Math.round(r.land), left = r.near(r.eq, 2 * N - 1), first = r.near(r.eq, N), ok = left < .02 && first < .05;
      return [ok, ok ? `${ftPct(left)} left, at ${r.o.gap} mm, where the echo lands at ${r.land.toFixed(2)} symbols. Half a millimetre is a third of a symbol. A board will not hold that, so real receivers budget wider groups, or another one at 2N.` : first >= .05 ? `The first echo now lands ${r.land.toFixed(1)} symbols late, out of the group's reach, and ${ftPct(first)} of it is left. Stay near 29 mm.` : tried.size > 1 ? `${ftPct(left)} left, with the echo at ${r.land.toFixed(2)} symbols.` : ""];
    },
    figs: [ftFigEcho(), ftFigRest(.1), { name: "Second bounce left over", wide: true, legend: [["ref", "fixed taps only"], ["b", "with the group"], ["ink", "now"]],
      draw(svg, s) {
        const gaps = labRange(28.8, 30.4, 17), of = g => ftRun({ ...s.now.o, gap: +g.toFixed(1) }), left = (r, f) => 100 * r.near(f, 2 * Math.round(r.land) - 1), r = s.now, all = s.met || s.tried.size > 3;
        labPlot(svg, { x: { from: 28.7, to: 30.5, name: "Gap (mm)" }, y: { from: 0, to: 10, name: "Interference (% of main)" }, marks: [{ y: 2, k: "ok", text: "2%" }],
          lines: [{ at: gaps.map(g => [g, left(of(g), of(g).fixed)]), k: "ref", dash: true }, { at: all ? gaps.map(g => [g, left(of(g), of(g).eq)]) : [], k: "b" }],
          dots: [...[...s.tried].map(t => ({ x: t.o.gap, y: left(t, t.eq), k: "b", r: 3 })), { x: r.o.gap, y: left(r, r.eq), k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "The price in noise", start: { ...FT_START, groups: 1, size: 5, g1: 21, pad: 100 }, knobs: ["pad", "size"],
    text: "Every sample carries noise of its own. When the group subtracts an old sample to remove an echo, it adds that sample's noise.",
    math({ now: r }) {
      const w0 = r.eq.w[r.eq.delays.indexOf(0)], g2 = r.eq.w.slice(-r.o.size).reduce((s, w) => s + (w / w0) ** 2, 0);
      return String.raw`<p>Noise behind the FFE, with noise correlation $\rho$ between samples:</p>
        $$\sigma_\text{out}^2=\sigma^2\sum_{i,j}w_iw_j\,\rho_{ij}$$
        <p>A group far from the main tap only adds its own share. For nearly white noise,</p>
        $$\frac{\sigma_\text{out}^2}{\sigma_\text{fixed}^2}\approx1+\sum_{\text{group}}w_i^2=${(1 + g2).toFixed(3)}$$
        <p>An echo of 10% costs 1% more noise power. The square works in your favour. The echo itself counts in full:</p>
        $$\text{SNR}=\frac{\overline{a^2}}{\overline{a^2}\sum h_k^2+\sigma_\text{out}^2}$$
        $$\begin{aligned}\text{fixed taps}&:\;${r.fixed.snr.toFixed(1)}\ \text{dB}\\\text{with the group}&:\;${r.eq.snr.toFixed(1)}\ \text{dB}\\\text{if it were noiseless}&:\;${ftQuiet(r).toFixed(1)}\ \text{dB}\end{aligned}$$`;
    },
    ask: "At 200 fF, how much more noise does the group let through?",
    answers: [
      ["Under half a dB", ({ now: r }) => `${ftNoise(r).toFixed(2)} dB, and it buys ${(r.eq.snr - r.fixed.snr).toFixed(1)} dB of SNR.${r.o.pad === 200 ? ` A group without any noise would gain only ${(ftQuiet(r) - r.eq.snr).toFixed(1)} dB more.` : " Now set 200 fF."}`, true],
      ["About 3 dB", () => "That would take a group as strong as the main tap. Look at the tap weights."],
      ["None", () => "Every sample carries noise, and the group adds more of them, scaled down."],
    ],
    goal: s => [s.answered && s.now.o.pad === 200, ""],
    figs: [ftFigTaps, ftFigRest(), { name: "SNR at the slicer", wide: true, legend: [["ref", "fixed taps only"], ["c", "with the group"], ["b", "if the group added no noise"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const v = FT_KNOBS.pad.values.map(pad => ftRun({ ...r.o, pad })), of = get => v.map(q => [q.o.pad, get(q)]);
        labPlot(svg, { x: { from: 0, to: 300, name: "Pad capacitance (fF)" }, y: { from: 10, to: 26, name: "SNR (dB)" },
          lines: [{ at: of(q => q.fixed.snr), k: "ref", dash: true }, { at: of(ftQuiet), k: "b" }, { at: of(q => q.eq.snr), k: "c", wide: true }], dots: [{ x: r.o.pad, y: r.eq.snr, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Let the receiver look", start: { ...FT_THREE, groups: 3, auto: true }, knobs: ["block"],
    text: `Nobody tells the receiver where the pads are. This link has a third pad 17 mm further on, so there are several echoes. The receiver measures, places a group on the strongest,
      and measures again, three times.`,
    math({ now: r }) {
      const l = r.auto.looks[2];
      return String.raw`<p>The slicer's error $e_k$ is noise plus the leftovers of earlier symbols $a_{k-n}$. The symbols are independent, so correlating picks out one leftover at a time:</p>
        $$q_n=\frac{\mathbb E[e_k\,a_{k-n}]}{E_s}$$
        <p>The average over $M$ symbols is itself uncertain by</p>
        $$\sigma_q=\frac{\sigma_e}{\sqrt{E_sM}}=${ftPct(l.floor).replace("%", "\\%")}\quad(M=${r.o.block})$$
        <p>An echo smaller than that cannot be found.</p>
        <p>Groups placed at taps <b>${r.auto.picks.join(", ")}</b>. The pads are ${r.o.gap} and ${r.o.gap2} mm apart, which puts echoes at</p>
        $$${r.land.toFixed(0)},\quad${ftLand({ gap: r.o.gap2, pad: r.o.pad }).toFixed(0)},\quad\text{and }${(r.land + ftLand({ gap: r.o.gap2, pad: r.o.pad })).toFixed(0)}$$`;
    },
    ask: "Measure long enough for all three groups to find an echo, and get below 10⁻⁵.",
    goal: ({ now: r, tried }) => [r.eq.ber <= FT_GOAL, r.eq.ber <= FT_GOAL ? `${labErr(r.eq.ber)}, with groups at ${r.auto.picks.join(", ")}. The strongest echoes showed up at once. The last one bounces between the outer pads, and took a longer average to rise above the noise.`
      : tried.size > 1 ? `${labErr(r.eq.ber)}, with groups at ${r.auto.picks.join(", ")}. The last pick is a guess.` : ""],
    figs: [["first", 0], ["second", 1], ["third", 2]].map(([word, i]) => ({ name: `Before the ${word} group`, wide: i === 2, legend: [["ref", "true"], ["b", "measured"], ["bad", "uncertainty, 2σ"]],
      draw(svg, { now: r }) {
        const l = r.auto.looks[i], f = i ? ftSolve(r.c, [...new Set([...ftFixed(r.o.post), ...r.auto.picks.slice(0, i).flatMap(g => ftGroup(g, r.o.size))])].sort((a, b) => a - b)) : r.fixed;
        labPlot(svg, { x: { from: 4, to: 50, name: "Delay (symbols)" }, y: { from: -.12, to: .12, name: "Correlation" }, bands: [{ y: [-2 * l.floor, 2 * l.floor], k: "bad" }],
          marks: [{ y: 0 }, { x: r.auto.picks[i], k: "c", text: `placed at ${r.auto.picks[i]}` }], stems: [{ at: FT_LAGS.map(d => [d - .18, f.rest[f.at0 + d]]), k: "ref" }, { at: FT_LAGS.map((d, j) => [d + .18, l.at[j]]), k: "b" }] });
      } })),
  },
  {
    name: "Your receiver", start: { ...FT_THREE, groups: 1, size: 5, g1: 16, g2: 30, g3: 40, auto: false }, knobs: ["post", "groups", "size", "g1", "g2", "g3"],
    text: `The same three pads, and ${FT_BUDGET} multipliers to spend. Fixed taps, group size and group count all draw on them.`,
    math: ({ now: r }) => String.raw`<p>The budget:</p>
      $$\underbrace{3+1+${r.o.post}}_{\text{fixed}}+\underbrace{${r.o.groups}\times${r.o.size}}_{\text{floating}}\;\to\;${r.taps}\ \text{taps}$$
      <p>With a gap of $d_1=${r.o.gap}$ mm and one of $d_2=${r.o.gap2}$ mm, echoes land near</p>
      $$N_1=${r.land.toFixed(1)},\quad N_2=${ftLand({ gap: r.o.gap2, pad: r.o.pad }).toFixed(1)},\quad N_1+N_2$$
      <p>and what is left at the slicer is</p>
      $$\begin{aligned}\text{interference}&=${ftPct(Math.sqrt(r.eq.isi / FT_ES)).replace("%", "\\%")}\\\text{noise}&=${ftPct(r.eq.sigma).replace("%", "\\%")}\end{aligned}$$
      <p>of the main cursor.</p>`,
    ask: "Get the error rate below 10⁻⁵ within the budget.",
    spec: ({ now: r }) => [[r.eq.ber <= FT_GOAL, "Bit error rate of 10⁻⁵ or less", labErr(r.eq.ber)], [r.taps <= FT_BUDGET, `${FT_BUDGET} taps or fewer`, `${r.taps}`]],
    goal({ now: r }) {
      if (ftPasses(r)) return [true, `${labErr(r.eq.ber)} with ${r.taps} taps. A plain FFE would need ${ftFixed(FT_KNOBS.post.values.find(p => ftRun({ ...r.o, post: p, groups: 0 }).eq.ber <= FT_GOAL) || 40).length}. The editor has no floating taps, so it opens this channel with a plain FFE that reaches the last echo.`];
      const f = r.eq, worst = FT_LAGS.filter(d => d > r.o.post && !f.delays.includes(d)).reduce((a, d) => Math.abs(f.rest[f.at0 + d]) > Math.abs(f.rest[f.at0 + a]) ? d : a, 60);
      return [false, r.taps > FT_BUDGET ? `${r.taps - FT_BUDGET} taps over budget.${r.eq.ber <= FT_GOAL ? " Smaller groups may be enough." : ""}` : `The largest leftover is ${ftPct(Math.abs(f.rest[f.at0 + worst]))}, at ${worst} symbols.`];
    },
    figs: [ftFigTaps, { ...ftFigRest(), name: "What the slicer still sees" }, { name: "Everything tried", wide: true, legend: [["ref", "tried"], ["ink", "now"], ["ok", "target"]],
      draw(svg, { now: r, tried }) {
        labPlot(svg, { x: { from: 5, to: 50, name: "Taps" }, y: FT_BY_BER, bands: [{ x: [5, FT_BUDGET + .5], y: [1e-10, FT_GOAL], k: "ok" }], dots: [...tried].map(x => ({ x: x.taps, y: x.eq.ber, k: x === r ? "ink" : ftPasses(x) ? "ok" : "ref", r: x === r ? 6 : 4 })) });
      } }],
  },
];

function ftStats({ now: r }) {
  return [
    ["Bit error rate", labErr(r.eq.ber), `SNR ${r.eq.snr.toFixed(1)} dB`],
    ["Echo", `${r.lag.toFixed(1)} symbols`, `${ftPct(r.echo)} at Nyquist, before the FFE`],
    ["Taps", `${r.taps}`, r.o.groups ? `${r.fixed.delays.length} fixed, ${r.taps - r.fixed.delays.length} floating` : "all fixed"],
    ["Interference", ftPct(Math.sqrt(r.eq.isi / FT_ES)), `noise ${ftPct(r.eq.sigma)}, both of the main cursor`],
  ];
}

// The channel as a Touchstone file, without its flight time and with the receiver's filter in S21.
// The editor's CTLE does the rest.
function ftTouchstone(o) {
  const rows = ["! photonflux lab: pads on a lossy line, receiver filter included", "# GHZ S RI R 50"], late = ftFlight(o) - 2 * FT_UI;
  for (let k = 1; k <= 1600; k++) {
    const f = k * 1e8, turn = 2 * Math.PI * f * late, h = labCx.mul(labCx.mul(ftChannel(ftParts(o), f), labCx.div(ftFront(f), ftCtle(f))), [2 * Math.cos(turn), 2 * Math.sin(turn)]);
    rows.push([(f / 1e9).toFixed(1), 0, 0, ...h.map(x => x.toExponential(6)), ...h.map(x => x.toExponential(6)), 0, 0].join(" "));
  }
  return rows.join("\n");
}
const ftDesign = ({ o, q }) => ({ gap: o.gap, volts: FT.volts, noise_rms: FT.noise, peaking: FT.peak, pole: FT.pole, ui: FT_UI,
  taps: 1 + Math.max(...ftDelays(q)) + FT.pre });

function initFtLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "ft-lab", title: "Cancelling reflections with floating taps", chapters: FT_CHAPTERS, knobs: FT_KNOBS, stats: ftStats, run: ftRun,
      about: `A ${FT_BAUD / 1e9} GBd PAM4 link, solved in your browser as a cascade of transmission lines and capacitors. The board has a permittivity of ${FT.er}, a loss tangent of ${FT.tand} and ${FT.skin} dB/m of
        conductor loss at 1 GHz. Source and termination are ${FT.z} Ω, so only the pads reflect. The receiver has a fixed ${FT.peak} dB CTLE, a fourth-order filter at ${(FT.filter / 1e9).toFixed(0)} GHz and
        ${FT.noise * 1e3} mV rms of noise at the sampler, coloured by both. Outer levels are ±${FT.volts * 1e3} mV before the loss. Taps have unlimited resolution, and there is no DFE. Error rates
        count every combination of interference. Crosstalk, jitter and package models are left out. Real standards differ in group size and reach.`,
      async edit({ now }) {
        const file = await postJSON("/api/upload", { name: "floating-taps.s2p", content: ftTouchstone(now.o) });
        if (!file.ok) return setHint("Lab: " + file.error, true);
        openInEditor({ ...ftDesign(now), file: file.id });
      },
    });
    stage.open();
  };
}
