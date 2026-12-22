// "Reading an eye through its own echoes": a full-screen lab on multipath interference
// (MPI) in a 53 GBd PAM4 optical link with reflecting connectors.
//
// Light that reflects twice arrives late and beats with the signal. For slow phases the
// interference of every pair of connectors has a known distribution, so error rates come
// from its characteristic function, without assuming it is Gaussian.
// tests/mpi-lab.test.cjs counts errors against it, and tests/test_mpi_lab.py checks the
// fringes with the circuit solver. Needs lab-stage.js, lab-kit.js and eq-lab.js (eqTail).

const MP_C = 299792458, MP_N = 1.468, MP_BAUD = 53.125e9, MP_LAMBDA = 1310e-9;
const MP_FEC = 2.4e-4, MP_ARG = labRoot(x => MP_FEC - .75 * eqTail(x), 2, 5);   // half an eye over the noise at the limit
const mpDelay = metres => 2 * metres * MP_N / MP_C;
const mpRho = (a, b) => 10 ** ((a + b) / 20);            // field of a double reflection from two reflectances [dB]
// PAM4 powers with an outer swing of 1.
const mpLevels = er => { const x = 10 ** (er / 10), low = 1 / (x - 1); return [0, 1, 2, 3].map(i => low + i / 3); };
// Field of the ghost of every pair of connectors.
const mpPairs = refl => refl.flatMap((a, i) => refl.slice(i + 1).map((b, j) => ({ i, j: i + 1 + j, rho: mpRho(a, b) })));

// Chance that noise plus interference on `level` moves the sample by more than `x` one way.
// The phase of every pair is uniform, its delayed symbol random. With `track`, slow offsets
// that do not depend on the delayed symbol are gone except for that share of their amplitude;
// null leaves them alone.
// J0 as an average over a quarter turn. Eight points are exact to rounding below 8, 24 below 40.
const [mpFew, mpMany] = [8, 24].map(n => Float64Array.from({ length: n }, (_, m) => Math.cos(Math.PI * (m + .5) / 2 / n)));
function mpJ0(z) {
  const at = z < 8 ? mpFew : mpMany;
  let s = 0;
  for (let k = 0; k < at.length; k++) s += Math.cos(z * at[k]);
  return s / at.length;
}
function mpSpread(rhos, levels, level, track, sigma) {
  const roots = levels.map(Math.sqrt), mean = track === null ? 0 : labMean(roots), own = Math.sqrt(levels[level]), counts = new Map();
  for (const r of rhos) { const key = +r.toPrecision(6); counts.set(key, (counts.get(key) || 0) + 1); }
  const n = 260, dw = 8.5 / sigma / n, phi = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const w = (k + .5) * dw;
    let p = Math.exp(-w * w * sigma * sigma / 2);
    for (const [rho, count] of counts) p *= (roots.reduce((s, q) => s + mpJ0(2 * rho * own * Math.abs(q - mean) * w), 0) / 4 * (track ? mpJ0(2 * rho * own * mean * track * w) : 1)) ** count;
    phi[k] = p;
  }
  return x => { let s = 0; for (let k = 0; k < n; k++) { const w = (k + .5) * dw; s += phi[k] * Math.sin(w * x) / w; } return Math.max(0, .5 - s * dw / Math.PI); };
}
// Error rate of each eye's two sides at noise `sigma` (outer swing 1), with midway thresholds.
function mpBer(rhos, er, track, sigma) {
  const levels = mpLevels(er), tails = levels.map((_, i) => mpSpread(rhos, levels, i, track, sigma)(1 / 6));
  return { eyes: [0, 1, 2].map(e => (tails[e] + tails[e + 1]) / 8), ber: (tails[0] + 2 * tails[1] + 2 * tails[2] + tails[3]) / 8, tails };
}
// Extra outer swing [dB] that brings the link back to the limit. Infinite where the interference alone exceeds it.
function mpPenalty(rhos, er, track) {
  const at = db => mpBer(rhos, er, track, 10 ** (-db / 10) / 6 / MP_ARG).ber;
  if (at(9) > MP_FEC) return Infinity;
  return labRoot(db => MP_FEC - at(db), 0, 9, 22);
}

// ---------------- interference in time ----------------
// One-sided spectrum of the interference of one pair at quadrature, relative to the signal
// power [1/Hz]. Integrates to 2 rho^2 (1 - exp(-4 pi width delay)).
const mpSpectrum = (rho, width, delay, f) => 4 * rho * rho / Math.PI * width / (f * f + width * width)
  * (1 + Math.exp(-4 * Math.PI * width * delay) - 2 * Math.exp(-2 * Math.PI * width * delay) * Math.cos(2 * Math.PI * f * delay));
// The same from a laser whose phase walks at random: a stretch of it, and its averaged spectrum.
const MP_RATE = 5e8, mpSteps = labNormals(1 << 19, 21);
const mpWalk = labMemo(({ rho, width, metres }) => {
  const n = mpSteps.length, lag = Math.max(1, Math.round(mpDelay(metres) * MP_RATE)), step = Math.sqrt(2 * Math.PI * width / MP_RATE), phase = new Float64Array(n + 1);
  for (let k = 0; k < n; k++) phase[k + 1] = phase[k] + step * mpSteps[k];
  const beat = new Float64Array(n - lag);
  for (let k = 0; k < beat.length; k++) beat[k] = 2 * rho * Math.sin(phase[k + lag] - phase[k]);
  const M = 4096, power = new Float64Array(M / 2), parts = Math.floor(beat.length / M);
  for (let p = 0; p < parts; p++) {
    const re = new Float64Array(M), im = new Float64Array(M);
    for (let k = 0; k < M; k++) re[k] = beat[p * M + k] * Math.sqrt(8 / 3) * .5 * (1 - Math.cos(2 * Math.PI * k / M));
    labFft(re, im);
    for (let k = 0; k < M / 2; k++) power[k] += 2 * (re[k] ** 2 + im[k] ** 2) / (M * MP_RATE * parts);
  }
  return { beat, power, lag, bins: Array.from(power, (_, k) => k * MP_RATE / M) };
});
// Share of the slow interference that a tracker of bandwidth `follow` leaves behind.
const mpLeft = (width, follow) => 1 - 2 / Math.PI * Math.atan(follow / width);

const mpLimitSigma = 1 / 6 / MP_ARG;
const mpRun = labMemo(o => {
  const refl = o.mixed ? MP_PLANT.map((r, i) => i === o.clean - 1 ? -45 : r) : Array(o.n).fill(o.refl), pairs = mpPairs(refl), rhos = pairs.map(p => p.rho);
  const levels = mpLevels(o.er), track = o.follow ? Math.sqrt(mpLeft(o.width, o.follow)) : null, worst = rhos.reduce((s, r) => s + 2 * r, 0) * levels[3];
  const r = { o, refl, pairs, rhos, levels, track, worst, rms: Math.sqrt(rhos.reduce((s, x) => s + 2 * x * x, 0) * levels[3] * labMean(levels)), rho: rhos[0], delay: mpDelay(o.metres), clean: mpBer([], o.er, null, mpLimitSigma) };
  const lazy = (name, make) => { let v; Object.defineProperty(r, name, { get: () => v ??= make() }); };
  lazy("at", () => mpBer(rhos, o.er, track, mpLimitSigma * 10 ** (-MP_SPARE / 10)));
  lazy("penalty", () => mpPenalty(rhos, o.er, track));
  lazy("untracked", () => mpPenalty(rhos, o.er, null));
  return r;
});

// Two periods of an eye for each of several phases of the ghosts.
const mpWave = labMemo(({ refl, n, er }) => {
  const N = 96, S = LAB_OSR, L = mpLevels(er), rand = labRandom(8), sent = Array.from({ length: N }, () => Math.floor(rand() * 4)), out = [], rhos = mpPairs(Array(n).fill(refl)).map(p => p.rho);
  const shape = (seq, k, u) => { const a = L[seq[(k + N) % N]], b = L[seq[(k + 1) % N]], e = Math.min(1, Math.max(0, (u - .7) / .6)), c = Math.min(1, Math.max(0, (u + .3) / .6)), before = L[seq[(k - 1 + N) % N]];
    return u < .3 ? before + (a - before) * (.5 - .5 * Math.cos(Math.PI * c)) : a + (b - a) * (.5 - .5 * Math.cos(Math.PI * e)); };
  const ghosts = rhos.map(() => { const s = Math.floor(rand() * N); return sent.map((_, k) => sent[(k + s) % N]); });
  for (let turn = 0; turn < 12; turn++) {
    const phase = rhos.map(() => Math.cos(2 * Math.PI * rand()));
    for (let k = 0; k < N; k++) for (let i = 0; i < S; i++) { const p = shape(sent, k, i / S); out.push(p + rhos.reduce((s, r, j) => s + 2 * r * Math.sqrt(p * shape(ghosts[j], k, i / S)) * phase[j], 0)); }
  }
  return Float64Array.from(out);
});
// Density of the interference on one level, by inverting the characteristic function.
function mpDensity(rhos, levels, level, xs) {
  const roots = levels.map(Math.sqrt), own = roots[level], soft = .0015, n = 800, dw = 6 / soft / n, counts = new Map();
  for (const r of rhos) counts.set(+r.toPrecision(6), (counts.get(+r.toPrecision(6)) || 0) + 1);
  const phi = Array.from({ length: n }, (_, k) => { const w = (k + .5) * dw; let p = Math.exp(-w * w * soft * soft / 2); for (const [r, c] of counts) p *= (roots.reduce((s, q) => s + mpJ0(2 * r * own * q * w), 0) / 4) ** c; return p; });
  return xs.map(x => { let s = 0; for (let k = 0; k < n; k++) s += phi[k] * Math.cos((k + .5) * dw * x); return Math.max(0, s * dw / Math.PI); });
}

// ---------------- the lab ----------------
const MP_SPARE = 1;                      // light the link has beyond its limit when an error rate is shown [dB]
const MP_PLANT = [-40, -26, -40, -20, -40, -26];
const mpDb = v => `${labSign(v, 0)} dB`, mpHz = f => f >= 1e6 ? `${+(f / 1e6).toPrecision(3)} MHz` : `${+(f / 1e3).toPrecision(3)} kHz`;
const MP_KNOBS = {
  refl: { label: "Reflectance of a connector", values: labRange(-45, -18, 28).map(Math.round), show: mpDb },
  metres: { label: "Distance between them", values: [1, 2, 5, 10, 20, 50, 100, 200], show: v => `${v} m` },
  drift: { label: "Laser frequency has drifted by", values: labRange(0, 20, 41).map(x => +x.toFixed(1)), show: v => `${v.toFixed(1)} MHz` },
  er: { label: "Extinction ratio", values: [3, 3.5, 4, 5, 6, 7, 8, 10], show: v => `${v} dB` },
  width: { label: "Laser linewidth", values: [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7], show: mpHz },
  follow: { label: "Slicer follows up to", values: [0, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7], show: v => v ? mpHz(v) : "fixed" },
  n: { label: "Connectors", values: [2, 3, 4, 5, 6, 7, 8], show: v => `${v}` },
  clean: { label: "Clean connector", values: [0, 1, 2, 3, 4, 5, 6], show: v => v ? `${v}` : "none" },
};
const MP_START = { refl: -26, metres: 10, drift: 0, er: 4, width: 1e6, follow: 0, n: 2, mixed: false, clean: 0 };
const MP_SPEC = { penalty: .25, refl: -24, er: 5 };
const mpPasses = r => r.penalty <= MP_SPEC.penalty && r.o.refl >= MP_SPEC.refl && r.o.er <= MP_SPEC.er;
const mpShow = p => Number.isFinite(p) ? `${p.toFixed(2)} dB` : "no limit";
const mpPct = (x, d = 1) => `${(100 * x).toFixed(d)}%`, mpTexPct = (x, d = 1) => mpPct(x, d).replace("%", "\\%");

const mpFigEye = { name: "Eye, for twelve phases of the ghosts", canvas: true, draw(canvas, { now: { o } }) {
  const L = mpLevels(o.er);
  labDrawEye(canvas, mpWave({ refl: o.refl, n: o.n, er: o.er }), 16, [L[0] - .15, L[3] + .15], "255,178,36", [], .1);
} };
const mpFigWaterfall = (more = []) => ({ name: "Error rate against received swing", legend: [["ref", "no reflections"], ["a", "now"], ["ok", "limit of the error correction"], ...more],
  draw(svg, { now: r }) {
    const db = labRange(-2, 6, 17), of = (rhos, track) => db.map(x => [x, mpBer(rhos, r.o.er, track, mpLimitSigma * 10 ** (-x / 10)).ber]);
    labPlot(svg, { x: { from: -2, to: 6, name: "Outer swing above the clean limit (dB)" }, y: { from: 1e-9, to: .1, log: true, ticks: [1e-8, 1e-6, 1e-4, 1e-2].map(x => [x, "10" + labSup(Math.round(Math.log10(x)))]), name: "Bit error rate" }, marks: [{ y: MP_FEC, k: "ok" }],
      lines: [{ at: of([], null), k: "ref", dash: true }, ...more.length ? [{ at: of(r.rhos, null), k: "b" }] : [], { at: of(r.rhos, r.track), k: "a", wide: true }], dots: r.penalty < 6 ? [{ x: r.penalty, y: MP_FEC, k: "ink", r: 6, text: mpShow(r.penalty) }] : [] });
  } });
const mpFigEyes = { name: "Error rate of each eye", legend: [["ref", "no reflections"], ["b", "now"]],
  draw(svg, { now: r }) {
    const clean = mpBer([], r.o.er, null, mpLimitSigma * 10 ** (-MP_SPARE / 10)), at = (v, by) => v.eyes.map((e, i) => [i + by, Math.max(1.2e-9, e)]);
    labPlot(svg, { x: { from: -.5, to: 2.5, ticks: [[0, "lower eye"], [1, "middle eye"], [2, "upper eye"]], name: `${MP_SPARE} dB of light to spare` }, y: { from: 1e-9, to: .1, log: true, ticks: [1e-8, 1e-6, 1e-4, 1e-2].map(x => [x, "10" + labSup(Math.round(Math.log10(x)))]), name: "Bit error rate" },
      stems: [{ at: at(clean, -.08), k: "ref", base: 1e-9 }, { at: at(r.at, .08), k: "b", base: 1e-9 }] });
  } };

const MP_CHAPTERS = [
  {
    name: "Two bounces", start: { ...MP_START, refl: -40, metres: 2 }, knobs: ["refl", "metres"],
    text: "A fiber link has two connectors, and each sends back a little light. Light that turns back twice arrives at the receiver after all, late and very weak.",
    math: ({ now: r }) => String.raw`<p>A reflectance of $R$ in decibels, twice:</p>
      $$\frac{P_\text{ghost}}{P}=R_1R_2=${labSign(2 * r.o.refl, 0)}\ \text{dB}$$
      $$=${labTex(r.rho ** 2)}$$
      <p>It has travelled the span $\ell$ twice more than the signal:</p>
      $$\tau=\frac{2\,\ell\,n}{c}=${(r.delay * 1e9).toFixed(1)}\ \text{ns}$$
      <p>At ${MP_BAUD / 1e9} GBd that is ${Math.round(r.delay * MP_BAUD).toLocaleString("en-US")} symbols. Its data has nothing to do with the symbol it lands on.</p>`,
    ask: "Set both connectors to −26 dB, a common limit. By how much can a ghost at −52 dB move the received power?",
    answers: [
      ["By 0.0006%", ({ now: r }) => r.o.refl === -26 ? "That is its own power. But it arrives on top of the signal, on the same photodiode." : "That would be its own power. It is not alone on the photodiode."],
      ["By up to 0.5%", ({ now: r }) => r.o.refl === -26 ? "Yes, 800 times its own power. Light adds as fields and the photodiode squares the sum. The next chapter takes that apart." : "Yes. Now set −26 dB.", true],
      ["Not at all", () => "It is light at the same wavelength, on the same photodiode."],
    ],
    goal: s => [s.answered && s.now.o.refl === -26, ""],
    figs: [{ name: "Where the light is", legend: [["a", "signal"], ["b", "ghost"], ["ref", "connectors"]],
      draw(svg, { now: { o, delay } }) {
        const L = o.metres, t = delay * 1e9 / 2;
        labPlot(svg, { x: { from: 0, to: 4.4 * t, name: "Time (ns)" }, y: { from: 0, to: 1.8 * L, name: "Position (m)" }, marks: [{ y: .4 * L, text: "connector 1" }, { y: 1.4 * L, text: "connector 2" }],
          lines: [{ at: [[0, 0], [1.8 * t, 1.8 * L]], k: "a", wide: true }, { at: [[1.4 * t, 1.4 * L], [2.4 * t, .4 * L], [3.8 * t, 1.8 * L]], k: "b", wide: true }] });
      } }, { name: "What reaches the receiver", legend: [["a", "power of the signal"], ["b", "power of the ghost"], ["c", "most it can move the power"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: -.3, to: 2.3, ticks: [[0, "signal"], [1, "ghost alone"], [2, "their interference"]], name: "" }, y: { from: -100, to: 0, name: "Power relative to the signal (dB)" },
          stems: [{ at: [[0, 0]], k: "a", base: -100 }, { at: [[1, labDb(r.rho ** 2)]], k: "b", base: -100 }, { at: [[2, labDb(2 * r.rho)]], k: "c", base: -100 }],
          dots: [{ x: 1, y: labDb(r.rho ** 2), k: "b", text: `${labDb(r.rho ** 2).toFixed(0)} dB` }, { x: 2, y: labDb(2 * r.rho), k: "c", text: `${labDb(2 * r.rho).toFixed(0)} dB` }] });
      } }],
  },
  {
    name: "Fields add", start: { ...MP_START, refl: -26, metres: 10 }, knobs: ["drift", "metres"],
    text: "The two fields meet with some phase between them. When they agree the power goes up, and when they oppose it goes down. The laser's frequency sets that phase.",
    math({ now: r }) {
      const turn = 2 * Math.PI * r.o.drift * 1e6 * r.delay;
      return String.raw`<p>With $\rho=\sqrt{R_1R_2}$, the ghost's field:</p>
        $$P=\left|E+\rho E\,e^{j\theta}\right|^2$$
        $$\frac{P}{\lvert E\rvert^2}=1+\underbrace{2\rho\cos\theta}_{\text{interference}}+\underbrace{\rho^2}_{\text{ghost}}$$
        $$2\rho=${mpTexPct(2 * r.rho, 2)},\quad\rho^2=${mpTexPct(r.rho ** 2, 4)}$$
        <p>The phase is the delay times the optical frequency:</p>
        $$\theta=2\pi\nu\tau$$
        <p>so a drift of $\Delta\nu$ turns it by $2\pi\,\Delta\nu\,\tau=${(turn * 180 / Math.PI).toFixed(0)}^\circ$. A full turn takes</p>
        $$\frac1\tau=\frac{c}{2\ell n}=${(1e-6 / r.delay).toFixed(1)}\ \text{MHz}$$`;
    },
    ask: "Start from the most power. Let the laser drift until the ghost takes away as much as it can.",
    goal({ now: r, tried }) {
      const c = Math.cos(2 * Math.PI * r.o.drift * 1e6 * r.delay), ok = c < -.98;
      return [ok, ok ? `${r.o.drift} MHz did it, out of ${(MP_C / MP_LAMBDA / 1e12).toFixed(0)} million MHz. A laser that moves by 10 GHz per degree does that in ${(r.o.drift / 10).toFixed(2)} thousandths of a degree. Nobody controls this phase, so the interference has to be treated as random.` : tried.size > 1 ? `${labSign(2 * r.rho * c * 100, 2)}% now.` : ""];
    },
    figs: [{ name: "Received power on one level", legend: [["a", "fields added"], ["ref", "if only powers added"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const f = labRange(0, 20, 400), y = 250 * r.rho, of = x => 100 * (2 * r.rho * Math.cos(2 * Math.PI * x * 1e6 * r.delay) + r.rho ** 2);
        labPlot(svg, { x: { from: 0, to: 20, name: "Laser drift (MHz)" }, y: { from: -y, to: y, name: "Change (%)" }, marks: [{ y: 0 }], lines: [{ at: f.map(x => [x, 100 * r.rho ** 2]), k: "ref", dash: true }, { at: f.map(x => [x, of(x)]), k: "a", wide: true }], dots: [{ x: r.o.drift, y: of(r.o.drift), k: "ink", r: 6 }] });
      } }, { name: "The two fields, with the ghost drawn 100 times larger", legend: [["a", "signal"], ["b", "ghost"], ["ink", "sum"]],
      draw(svg, { now: r }) {
        const t = 2 * Math.PI * r.o.drift * 1e6 * r.delay, g = 100 * r.rho, x = 1 + g * Math.cos(t), y = g * Math.sin(t);
        labPlot(svg, { x: { from: -.1, to: 1.6, name: "In phase with the signal" }, y: { from: -.4, to: .4, name: "In quadrature" }, marks: [{ y: 0 }],
          lines: [{ at: labRange(0, 2 * Math.PI, 90).map(a => [1 + g * Math.cos(a), g * Math.sin(a)]), k: "b", thin: true }, { at: [[0, .006], [1, .006]], k: "a", wide: true }, { at: [[1, 0], [x, y]], k: "b", wide: true }, { at: [[0, 0], [x, y]], k: "ink" }], dots: [{ x, y, k: "ink", r: 5 }] });
      } }],
  },
  {
    name: "Which eye suffers", start: { ...MP_START, refl: -22, n: 4, er: 3 }, knobs: ["er"],
    text: "PAM4 has four levels, and the ghost carries one of four levels of its own. The interference scales with both fields, so the brightest level gets the most. Four connectors here.",
    math: ({ now: r }) => String.raw`<p>On level $P_i$, with a ghost of level $P_d$:</p>
      $$\Delta P=2\rho\sqrt{P_iP_d}\,\cos\theta$$
      <p>What matters is its size against the outer swing. With an extinction ratio $r=P_3/P_0$,</p>
      $$\frac{P_3}{\text{OMA}}=\frac{r}{r-1}=${r.levels[3].toFixed(2)}$$
      $$\frac{P_0}{\text{OMA}}=\frac{1}{r-1}=${r.levels[0].toFixed(2)}$$
      <p>A low extinction ratio lifts all four levels, and all of that light interferes without carrying data.</p>
      <p>Rms interference against the swing:</p>
      $$\begin{aligned}\text{top level}&:\;${mpTexPct(Math.sqrt(r.levels[3] * labMean(r.levels) * r.rhos.reduce((s, x) => s + 2 * x * x, 0)))}\\\text{bottom level}&:\;${mpTexPct(Math.sqrt(r.levels[0] * labMean(r.levels) * r.rhos.reduce((s, x) => s + 2 * x * x, 0)))}\end{aligned}$$`,
    ask: "Bring the error rate of the upper eye below 2×10⁻⁵ without touching the connectors.",
    goal: ({ now: r, tried }) => [r.at.eyes[2] < 2e-5, r.at.eyes[2] < 2e-5 ? `${labErr(r.at.eyes[2])} at ${r.o.er} dB. The same connectors hurt less when less light sits still. The upper eye still makes ${(r.at.eyes[2] / r.at.eyes[0]).toFixed(1)} times the errors of the lower one.` : tried.size > 1 ? `${labErr(r.at.eyes[2])}.` : ""],
    figs: [mpFigEye, mpFigEyes, { name: "Interference by level", wide: true, legend: [["b", "rms"], ["bad", "all pairs at their worst"], ["ok", "half an eye"]],
      draw(svg, { now: r }) {
        const s = r.rhos.reduce((a, x) => a + 2 * x * x, 0), w = r.rhos.reduce((a, x) => a + 2 * x, 0);
        labPlot(svg, { x: { from: 0, to: 2.2, name: "Power of the level (in units of the outer swing)" }, y: { from: 0, to: .35, name: "Of the outer swing" }, marks: [{ y: 1 / 6, k: "ok", text: "half an eye" }],
          stems: [{ at: r.levels.map(p => [p - .008, Math.sqrt(p * labMean(r.levels) * s)]), k: "b" }, { at: r.levels.map(p => [p + .008, Math.sqrt(p * r.levels[3]) * w]), k: "bad" }], notes: r.levels.map((p, i) => ({ x: p, y: .335, text: `level ${i}` })) });
      } }],
  },
  {
    name: "Slow or fast", start: { ...MP_START, refl: -26, metres: 2, width: 1e5 }, knobs: ["width", "metres"],
    text: "The laser's phase also walks at random, at a pace set by its linewidth. If the ghost is short of delay, both fields walk together and the interference hardly moves. If it is long, they are strangers.",
    math: ({ now: r }) => String.raw`<p>Over the delay $\tau$ the phase difference spreads by</p>
      $$\sigma_\theta^2=2\pi\,\Delta\nu\,\tau=${(2 * Math.PI * r.o.width * r.delay).toFixed(3)}$$
      <p>which passes 1 at the coherence length</p>
      $$\ell_c=\frac{c}{4\pi n\Delta\nu}=${(MP_C / 4 / Math.PI / MP_N / r.o.width).toFixed(0)}\ \text{m}$$
      <p>The interference, at the phase where it is most sensitive, has the spectrum</p>
      $$S(f)=\frac{4\rho^2}{\pi}\,\frac{\Delta\nu}{f^2+\Delta\nu^2}\,B(f)$$
      $$B=1+e^{-4\pi\Delta\nu\tau}-2e^{-2\pi\Delta\nu\tau}\cos2\pi f\tau$$
      <p>and in total</p>
      $$\int S\,df=2\rho^2\left(1-e^{-4\pi\Delta\nu\tau}\right)=${labTex(2 * r.rho ** 2 * (1 - Math.exp(-4 * Math.PI * r.o.width * r.delay)))}$$`,
    ask: "Turn the interference into full-strength noise: more than 90% of what two strangers would make.",
    goal({ now: r, tried }) {
      const share = 1 - Math.exp(-4 * Math.PI * r.o.width * r.delay);
      return [share > .9, share > .9 ? `${mpPct(share, 0)}. All of it sits below a few times the linewidth, ${mpHz(r.o.width)}. A symbol lasts 19 ps, so even this fast noise is frozen for ${Math.round(MP_BAUD / r.o.width / 2 / Math.PI).toLocaleString("en-US")} symbols at a time.` : tried.size > 1 ? `${mpPct(share, 0)}. ` + (share < .5 ? "The two fields still walk together." : "") : ""];
    },
    figs: [{ name: "Interference over time", wide: true, legend: [["a", "simulated laser"], ["ref", "limits, ±2ρ"]],
      draw(svg, { now: r }) {
        const w = mpWalk({ rho: r.rho, width: r.o.width, metres: r.o.metres }), n = 10000, y = 250 * r.rho;
        labPlot(svg, { x: { from: 0, to: n / MP_RATE * 1e6, name: "Time (µs)" }, y: { from: -y, to: y, name: "Change (%)" }, marks: [{ y: 200 * r.rho }, { y: -200 * r.rho }], lines: [{ at: Array.from({ length: n / 5 }, (_, i) => [i * 5 / MP_RATE * 1e6, 100 * w.beat[i * 5]]), k: "a" }] });
      } }, { name: "Its spectrum", wide: true, legend: [["a", "simulated"], ["b", "formula"]],
      draw(svg, { now: r }) {
        const w = mpWalk({ rho: r.rho, width: r.o.width, metres: r.o.metres }), f = labLogRange(1.5e5, 1e8, 300), db = x => labDb(Math.max(1e-30, x));
        labPlot(svg, { x: { from: 1.5e5, to: 1e8, log: true, ticks: [[1e6, "1 MHz"], [1e7, "10 MHz"]], name: "Frequency" }, y: { from: -170, to: -105, name: "Noise (dB/Hz, of the signal)" }, marks: [{ x: r.o.width, text: "linewidth" }],
          lines: [{ at: w.bins.slice(1, 830).map((x, i) => [x, db(w.power[i + 1])]), k: "a" }, { at: f.map(x => [x, db(mpSpectrum(r.rho, r.o.width, r.delay, x))]), k: "b", dash: true }] });
      } }],
  },
  {
    name: "Follow it", start: { ...MP_START, refl: -22, n: 6, er: 4, metres: 200, width: 1e6 }, knobs: ["follow", "width"],
    text: "Interference that lasts for thousands of symbols moves whole levels. A receiver can keep measuring where its four levels are and move the slicer along. Six connectors now.",
    math({ now: r }) {
      const roots = r.levels.map(Math.sqrt), m = labMean(roots), v = labMean(r.levels) - m * m;
      return String.raw`<p>Split the ghost's field into its mean and its data:</p>
        $$\Delta P=2\rho\sqrt{P_i}\,\Big(\underbrace{\overline{\sqrt{P_d}}}_{\text{slow}}+\underbrace{\sqrt{P_d}-\overline{\sqrt{P_d}}}_{\text{new every symbol}}\Big)\cos\theta$$
        <p>The slow part is ${mpPct(m * m / labMean(r.levels), 0)} of the interference power, and the tracker can remove it. The rest follows the ghost's data:</p>
        $$1-\frac{\overline{\sqrt{P_d}}^{\,2}}{\overline{P_d}}=${mpTexPct(v / labMean(r.levels), 0)}$$
        <p>A tracker of bandwidth $B$ also misses the slow part's fast edge:</p>
        $$1-\frac2\pi\arctan\frac{B}{\Delta\nu}=${r.o.follow ? mpTexPct(mpLeft(r.o.width, r.o.follow), 0) : "100\\%"}$$
        $$\text{penalty}=${Number.isFinite(r.penalty) ? r.penalty.toFixed(2) + "\\ \\text{dB}" : "\\infty"}$$`;
    },
    ask: "Bring the penalty below 0.3 dB with a slicer that follows no faster than 1 MHz.",
    goal({ now: r, tried }) {
      const fast = r.o.follow > 1e6, ok = r.penalty < .3 && !fast;
      return [ok, ok ? `${mpShow(r.penalty)} instead of ${mpShow(r.untracked)}. A narrower laser made the interference slower, not smaller, and slow is what a tracker can handle.` : fast ? `${mpShow(r.penalty)}, but this slicer is too fast. It averages over fewer symbols and follows the noise too.` : tried.size > 1 ? `${mpShow(r.penalty)}. The tracker misses ${mpPct(r.o.follow ? mpLeft(r.o.width, r.o.follow) : 1, 0)} of the slow part.` : ""];
    },
    figs: [mpFigWaterfall([["b", "with a fixed slicer"]]), { name: "What the tracker sees", legend: [["b", "interference"], ["ok", "removed"]],
      draw(svg, { now: r }) {
        const f = labLogRange(1e4, 1e8, 200), s = x => r.o.width / (x * x + r.o.width ** 2) * r.o.width;
        labPlot(svg, { x: { from: 1e4, to: 1e8, log: true, ticks: [[1e5, "100 kHz"], [1e6, "1 MHz"], [1e7, "10 MHz"]], name: "Frequency" }, y: { from: -40, to: 5, name: "Slow part, relative (dB)" }, bands: r.o.follow ? [{ x: [1e4, r.o.follow], k: "ok" }] : [], lines: [{ at: f.map(x => [x, labDb(s(x))]), k: "b", wide: true }] });
      } }],
  },
  {
    name: "Count the pairs", start: { ...MP_START, refl: -26, n: 2 }, knobs: ["n"],
    text: "Real links have patch panels. Every connector forms a cavity with every other one, not just with its neighbor.",
    math: ({ now: r }) => String.raw`<p>With $N$ connectors,</p>
      $$\text{pairs}=\frac{N(N-1)}2=${r.pairs.length}$$
      <p>If every phase were at its worst, the fields would add:</p>
      $$2\rho\,\frac{N(N-1)}2\,\frac{P_3}{\text{OMA}}=${mpTexPct(r.worst)}$$
      <p>With independent phases, the variances add instead:</p>
      $$\sigma^2=2\rho^2\,\frac{N(N-1)}2\,\frac{P_3\,\overline{P_d}}{\text{OMA}^2},\quad\sigma=${mpTexPct(r.rms)}$$
      <p>One grows with $N^2$, the other with $N$. One pair makes the two-horned density of a sine. Many pairs approach a bell curve, but with edges it cannot cross.</p>`,
    ask: "Add connectors until the worst case is more than eight times the rms.",
    goal: ({ now: r, tried }) => [r.worst / r.rms > 8, r.worst / r.rms > 8 ? `${r.pairs.length} pairs. The worst case is ${mpPct(r.worst)} of the swing, ${(r.worst / r.rms).toFixed(1)} times the rms. All ${r.pairs.length} phases would have to line up for that. Designing for it wastes light, and assuming a bell curve overestimates the tail. The exact distribution is not hard to compute, so this lab uses it.`
      : tried.size > 1 ? `${r.pairs.length} pairs, and the worst case is ${(r.worst / r.rms).toFixed(1)} times the rms.` : ""],
    figs: [{ name: "Interference on the top level", legend: [["a", "exact"], ["ref", "bell curve, same rms"], ["bad", "worst case"]],
      draw(svg, { now: r }) {
        const xs = labRange(-.25, .25, 401), low = 1e-6, d = mpDensity(r.rhos, r.levels, 3, xs), s = Math.hypot(r.rms, .0015);
        labPlot(svg, { x: { from: -.25, to: .25, ticks: [-.2, -.1, 0, .1, .2].map(x => [x, labSign(100 * x, 0) + "%"]), name: "Of the outer swing" }, y: { from: low, to: 300, log: true, ticks: [1e-5, 1e-4, 1e-3, .01, .1, 1, 10, 100].map(v => [v, ""]), name: "How often (each step is 10×)" }, marks: [{ x: r.worst, k: "bad" }, { x: -r.worst, k: "bad" }],
          lines: [{ at: xs.map(x => [x, Math.max(low, Math.exp(-x * x / 2 / s / s) / s / Math.sqrt(2 * Math.PI))]), k: "ref", dash: true }, { at: xs.map((x, i) => [x, Math.max(low, d[i])]), k: "a", wide: true }] });
      } }, { name: "Growth with connectors", legend: [["bad", "worst case"], ["a", "rms"], ["ok", "half an eye"]],
      draw(svg, { now: r }) {
        const v = MP_KNOBS.n.values, of = n => mpRun({ ...r.o, n });
        labPlot(svg, { x: { from: 1.8, to: 8.2, ticks: v, name: "Connectors" }, y: { from: 0, to: .27, name: "Of the outer swing" }, marks: [{ y: 1 / 6, k: "ok", text: "half an eye" }], lines: [{ at: v.map(n => [n, of(n).worst]), k: "bad" }, { at: v.map(n => [n, of(n).rms]), k: "a" }], dots: [{ x: r.o.n, y: r.worst, k: "bad", r: 6 }, { x: r.o.n, y: r.rms, k: "a", r: 6 }] });
      } }],
  },
  {
    name: "What it costs", start: { ...MP_START, refl: -35, n: 6 }, knobs: ["refl"],
    text: "Interference grows with the light, so more light does not outrun it. A link budget reserves a penalty: extra light that restores the error rate, as long as the interference leaves room.",
    math: ({ now: r }) => String.raw`<p>The error rate averages over noise and every phase. With $\Phi_i(\omega)$ the characteristic function on level $i$,</p>
      $$\Phi_i=e^{-\omega^2\sigma^2/2}\prod_{\text{pairs}}\frac14\sum_{d}J_0\!\left(2\rho\sqrt{P_iP_d}\,\omega\right)$$
      $$p_i=\frac12-\frac1\pi\int_0^\infty\!\Phi_i(\omega)\,\frac{\sin(\omega\,\text{OMA}/6)}{\omega}\,d\omega$$
      $$\text{BER}=\tfrac18\left(p_0+2p_1+2p_2+p_3\right)$$
      <p>The penalty is the extra swing that brings it back to $2.4\times10^{-4}$:</p>
      $$\Delta=${Number.isFinite(r.penalty) ? r.penalty.toFixed(2) + "\\ \\text{dB}" : "\\infty"}$$
      <p>If the interference were a bell curve too, it would cost more:</p>
      $$\Delta\approx5\log_{10}\frac1{1-\left(${MP_ARG.toFixed(2)}\,\sigma_\text{MPI}/\tfrac16\right)^2}${(MP_ARG * r.rms * 6) ** 2 < 1 ? `=${(-5 * Math.log10(1 - (MP_ARG * r.rms * 6) ** 2)).toFixed(2)}\\ \\text{dB}` : ""}$$`,
    ask: "Allow the loosest connectors that keep the penalty at 0.5 dB or less.",
    goal({ now: r, tried }) {
      const next = mpRun({ ...r.o, refl: Math.min(-18, r.o.refl + 1) }), ok = r.penalty <= .5 && next.penalty > .5;
      return [ok, ok ? `${r.o.refl} dB, for ${mpShow(r.penalty)}. Two decibels looser and it would be ${mpShow(mpRun({ ...r.o, refl: r.o.refl + 2 }).penalty)}. Each decibel on the connectors counts twice in the ghost, and near the edge the penalty runs away.` : tried.size > 1 ? r.penalty > .5 ? (Number.isFinite(r.penalty) ? `${mpShow(r.penalty)} is too much.` : "No amount of light fixes this link.") : `${mpShow(r.penalty)}. They can be looser.` : ""];
    },
    figs: [mpFigWaterfall(), { name: "Penalty by reflectance", legend: [["a", "tried"], ["ink", "now"], ["ok", "0.5 dB"]],
      draw(svg, s) {
        const v = MP_KNOBS.refl.values.filter(x => x >= -40), cap = p => Math.min(4, p), all = s.met || s.tried.size > 5;
        labPlot(svg, { x: { from: -41, to: -17, name: "Reflectance of every connector (dB)" }, y: { from: 0, to: 4, name: "Penalty (dB)" }, marks: [{ y: .5, k: "ok", text: "0.5 dB" }], lines: all ? [{ at: v.map(x => [x, mpRun({ ...s.now.o, refl: x }).penalty]), k: "a" }] : [],
          dots: [...[...s.tried].map(t => ({ x: t.o.refl, y: cap(t.penalty), k: "a", r: 3 })), { x: s.now.o.refl, y: cap(s.now.penalty), k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "One dirty connector", start: { ...MP_START, mixed: true, n: 6, clean: 0, er: 3.5 }, knobs: ["clean"],
    text: "Connectors are rarely alike. This plant has six, and a technician has time to clean one of them, which takes it to −45 dB.",
    math({ now: r }) {
      const parts = r.pairs.map(p => ({ ...p, share: p.rho ** 2 / r.rhos.reduce((s, x) => s + x * x, 0) })).sort((a, b) => b.share - a.share);
      return String.raw`<p>The variance sums over pairs, and each pair multiplies two reflectances:</p>
        $$\sigma^2\propto\sum_{i\lt j}R_iR_j$$
        <p>The largest shares now:</p>
        $$\begin{aligned}${parts.slice(0, 4).map(p => `\\text{${p.i + 1} and ${p.j + 1}}&:\\;${mpTexPct(p.share, 0)}`).join("\\\\")}\end{aligned}$$
        <p>For connector $k$, everything it takes part in is</p>
        $$R_k\sum_{i\ne k}R_i$$
        <p>so one bad connector turns every other one into a problem.</p>`;
    },
    ask: "Which one should be cleaned to get the penalty under 0.05 dB?",
    goal: ({ now: r }) => [r.penalty < .05, r.penalty < .05 ? `${mpShow(r.penalty)}, down from ${mpShow(mpRun({ ...r.o, clean: 0 }).penalty)}. Connector ${r.o.clean} was in every pair that mattered. Cleaning either of the −26 dB ones would have left ${mpShow(mpRun({ ...r.o, clean: 2 }).penalty)}.` : r.o.clean ? `${mpShow(r.penalty)} left.` : ""],
    figs: [{ name: "Reflectance of each connector", legend: [["b", "now"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: .4, to: 6.6, ticks: [1, 2, 3, 4, 5, 6], name: "Connector" }, y: { from: -50, to: -15, name: "Reflectance (dB)" }, stems: [{ at: r.refl.map((x, i) => [i + 1, x]), k: "b", base: -50 }], dots: r.refl.map((x, i) => ({ x: i + 1, y: x, k: i === r.o.clean - 1 ? "ok" : "b", r: 5 })) });
      } }, { name: "Interference of each pair", legend: [["bad", "area: share of the variance"]],
      draw(svg, { now: r }) {
        const start = mpRun({ ...r.o, clean: 0 }).rhos.reduce((s, x) => s + x * x, 0);
        labPlot(svg, { x: { from: .4, to: 6.6, ticks: [1, 2, 3, 4, 5, 6], name: "Connector" }, y: { from: .4, to: 6.6, ticks: [1, 2, 3, 4, 5, 6], name: "Connector" },
          dots: r.pairs.flatMap(p => [[p.i, p.j], [p.j, p.i]].map(([x, y]) => ({ x: x + 1, y: y + 1, k: "bad", r: Math.max(1, 30 * Math.sqrt(p.rho ** 2 / start)) }))) });
      } }, { ...mpFigWaterfall(), wide: true }],
  },
  {
    name: "Write the limit", start: { ...MP_START, refl: -30, n: 6, er: 3.5, follow: 0, width: 1e6 }, knobs: ["refl", "er", "follow"],
    text: `Now write the specification for a six-connector link with a 1 MHz laser. Loose connectors are cheap in the field. A low extinction ratio is cheap in the modulator. The slicer may
      follow up to 1 MHz.`,
    math: ({ now: r }) => String.raw`<p>Everything in one line. The interference that counts is</p>
      $$\sigma^2=N(N-1)\,R^2\,\frac{P_3\overline{P_d}}{\text{OMA}^2}\,\big(u+(1-u)\,s\big)$$
      <p>with $u=${mpTexPct(1 - labMean(r.levels.map(Math.sqrt)) ** 2 / labMean(r.levels), 0)}$ of it tied to the ghost's data and $s=${r.o.follow ? mpTexPct(mpLeft(r.o.width, r.o.follow), 0) : "100\\%"}$ of the rest too fast to follow.</p>
      <p>It enters the budget as</p>
      $$\Delta=${Number.isFinite(r.penalty) ? r.penalty.toFixed(2) + "\\ \\text{dB}" : "\\infty"}$$`,
    ask: "Meet all four.",
    spec: ({ now: r }) => [
      [r.penalty <= MP_SPEC.penalty, `Penalty of ${MP_SPEC.penalty} dB or less`, mpShow(r.penalty)],
      [r.o.refl >= MP_SPEC.refl, `Connectors as loose as ${labSign(MP_SPEC.refl)} dB`, mpDb(r.o.refl)],
      [r.o.er <= MP_SPEC.er, `Extinction ratio of ${MP_SPEC.er} dB or less`, `${r.o.er} dB`],
      [r.o.follow <= r.o.width, "Slicer no faster than 1 MHz", r.o.follow ? mpHz(r.o.follow) : "fixed"],
    ],
    goal({ now: r }) {
      if (mpPasses(r) && r.o.follow <= r.o.width) return [true, `Done: ${mpShow(r.penalty)}. With a fixed slicer it would be ${mpShow(r.untracked)}. The editor shows one pair of these connectors as a circuit, with the laser swept to draw the fringe behind all of this.`];
      return [false, r.o.refl < MP_SPEC.refl ? "The connectors can be looser." : r.o.er > MP_SPEC.er ? "That extinction ratio costs too much drive." : r.o.follow > r.o.width ? "The slicer is too fast." : r.o.follow < r.o.width ? "The slicer could follow faster." : "A higher extinction ratio leaves less light to interfere."];
    },
    figs: [mpFigEye, mpFigEyes, { ...mpFigWaterfall([["b", "with a fixed slicer"]]), wide: true }],
  },
];

function mpStats({ now: r }) {
  return [
    ["Ghost", `${labDb(r.rhos.reduce((a, b) => Math.max(a, b)) ** 2).toFixed(0)} dB`, "power of the strongest one"],
    ["Interference", mpPct(r.rms), "of the outer swing, rms on the top level"],
    ["Bit error rate", labErr(r.at.ber), `${MP_SPARE} dB of light to spare`],
    ["Penalty", mpShow(r.penalty), Number.isFinite(r.penalty) ? "extra light for 2.4×10⁻⁴" : "more light does not help"],
  ];
}

const mpDesign = ({ o }) => ({ refl: o.refl, metres: o.metres });

function initMpiLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "mpi-lab", title: "Reading an eye through its own echoes", chapters: MP_CHAPTERS, knobs: MP_KNOBS, stats: mpStats, run: mpRun,
      about: `A ${MP_BAUD / 1e9} GBd PAM4 link at ${MP_LAMBDA * 1e9} nm, limited by receiver noise that does not depend on the light. All reflections share the signal's polarization, which is the worst case. Only double reflections count, and fiber
        loss between connectors is left out. The phases of all pairs are independent and uniform, the delayed symbols are random, and error rates average over both. A slow phase can sit at a bad value for a long
        time, and error correction then sees a burst that this average hides. The tracker is ideal within its bandwidth. The error correction limit is 2.4×10⁻⁴.`,
      edit: ({ now }) => openInEditor(mpDesign(now)),
    });
    stage.open();
  };
}
