// "Vernier ring laser": a full-screen lab on the modes and the linewidth of a
// Vernier laser, a gain chip whose back mirror is a pair of slightly different rings.
//
// The mirror is exact for lossy add-drop rings, the modes come from the round-trip phase,
// and power, side modes and linewidth from the rate equations at steady state.
// tests/test_vl_lab.py checks the mirror with the circuit solver, and
// tests/vl-lab.test.cjs the linewidth with a laser simulated in time with noise.
// Needs lab-stage.js and lab-kit.js.

const VL_C = 299792458, VL_LAMBDA = 1310e-9, VL_EV = 1.23984e-6 / VL_LAMBDA;       // photon energy [eV]
const VL_JOULE = VL_EV * 1.602177e-19, VL_NG = 4, VL_LOSS = 100;                   // rings and guide: group index, dB/m
const VL_CHIP = { len: 1e-3, ng: 3.6, front: .1, itr: 15, slope: 6, eta: .8, nsp: 1.8 };   // slope: round-trip gain [Np] per e-fold of current
const VL_GUIDE = 2e-3, VL_JOIN = 2;                                                // phase section [m], chip joint there and back [dB]
const VL_CURVE = .4;                                                               // gain the chip loses away from its peak [dB/THz^2]
const VL_R1 = 100, VL_NM = -(VL_LAMBDA ** 2) / VL_C * 1e18;                        // nm per GHz
const VL_IN = 2 * VL_CHIP.len * VL_CHIP.ng / VL_C, VL_OUT = 2 * VL_GUIDE * VL_NG / VL_C;    // round trips of chip and guide [s]
const VL_HEAT = 3.5;                                                               // GHz of shift per mW, for 20 pm/mW

const vlTrip = radius => 2 * Math.PI * radius * 1e-6 * VL_NG / VL_C;               // once around a ring [s]
const vlFsr = radius => 1e-9 / vlTrip(radius);                                     // [GHz]
const vlVernier = (a, b) => vlFsr(a) * vlFsr(b) / Math.abs(vlFsr(a) - vlFsr(b));
// Drop port of a ring with equal couplers, `off` GHz from a resonance: power, phase lag, delay [s].
function vlRing(radius, kappa, off) {
  const trip = vlTrip(radius), a = 10 ** (-VL_LOSS * 2 * Math.PI * radius * 1e-6 / 20), r = (1 - kappa) * a, x = 2 * Math.PI * off * 1e9 * trip, c = Math.cos(x), d = 1 - 2 * r * c + r * r;
  return { power: kappa * kappa * a / d, lag: x / 2 + Math.atan2(r * Math.sin(x), 1 - r * c), delay: trip * (.5 + (r * c - r * r) / d) };
}
const vlWidth = (radius, kappa) => { const r = (1 - kappa) * 10 ** (-VL_LOSS * 2 * Math.PI * radius * 1e-6 / 20); return 2 / Math.PI * Math.asin((1 - r) / 2 / Math.sqrt(r)) * vlFsr(radius); };

// Everything around the loop at `f` GHz from the center: loss [Np of power], lag [rad], delay [s].
function vlLoop(o, f) {
  const a = vlRing(VL_R1, o.kappa, f + o.h1 + o.both), b = vlRing(o.r2, o.kappa, f + o.h2 + o.both);
  return { rings: a.power * b.power, loss: -Math.log(VL_CHIP.front * a.power * b.power) + (VL_JOIN + VL_CURVE * (f / 1e3) ** 2) * Math.LN10 / 10,
    lag: 2 * Math.PI * f * 1e9 * (VL_IN + VL_OUT) + a.lag + b.lag + o.phi * Math.PI / 180, delay: VL_IN + VL_OUT + a.delay + b.delay };
}
const VL_SPAN = 2600, VL_STEP = .25, VL_HOT = 100;     // searched on both sides, and the most that heat moves a ring [GHz]
// One ring on a grid wide enough for any heat, so that a search only has to add two of them.
const vlLines = labMemo(({ radius, kappa }) => {
  const n = 2 * (VL_SPAN + VL_HOT) / VL_STEP + 1, lag = new Float64Array(n), loss = new Float64Array(n);
  for (let k = 0; k < n; k++) { const at = vlRing(radius, kappa, k * VL_STEP - VL_SPAN - VL_HOT); lag[k] = at.lag; loss[k] = -Math.log(at.power); }
  return { lag, loss };
});
// The loop on that grid, without the phase section. Heat counts in whole steps.
const vlGrid = labMemo(({ r2, kappa, h1, h2, both }) => {
  const n = 2 * VL_SPAN / VL_STEP + 1, lag = new Float64Array(n), loss = new Float64Array(n), a = vlLines({ radius: VL_R1, kappa }), b = vlLines({ radius: r2, kappa });
  const [i, j] = [h1, h2].map(h => Math.round((VL_HOT + h + both) / VL_STEP)), rest = -Math.log(VL_CHIP.front), turn = 2 * Math.PI * 1e9 * (VL_IN + VL_OUT), np = Math.LN10 / 10;
  for (let k = 0; k < n; k++) {
    const f = k * VL_STEP - VL_SPAN;
    lag[k] = turn * f + a.lag[k + i] + b.lag[k + j];
    loss[k] = rest + a.loss[k + i] + b.loss[k + j] + (VL_JOIN + VL_CURVE * (f / 1e3) ** 2) * np;
  }
  return { lag, loss, least: vlLoop({ r2, kappa, h1: 0, h2: 0, both: 0, phi: 0 }, 0).loss };
}, 4);
// Frequencies at which the light returns in step. More gain comes with a lower index, so it
// arrives alpha / 2 of phase per neper earlier. A mode that lases sets the gain to its own
// loss (`gain` undefined); while another one does, that one's loss counts for all.
function vlInStep(o, gain) {
  const { lag, loss, least } = vlGrid(o), modes = [], turn = 2 * Math.PI, more = o.phi * Math.PI / 180, pull = l => o.alpha / 2 * ((gain ?? l) - least);
  const phase = f => { const at = vlLoop(o, f); return at.lag - pull(at.loss); };
  for (let k = 1, was = lag[0] + more - pull(loss[0]); k < lag.length; k++) {
    // On a narrow line the phase can rise and fall within one step, so look closer where the loss is low.
    const parts = Math.min(loss[k - 1], loss[k]) < least + 2 ? 16 : 1, by = VL_STEP / parts;
    for (let i = 1; i <= parts; i++) {
      const from = (k - 1) * VL_STEP - VL_SPAN + (i - 1) * by, now = i < parts ? phase(from + by) : lag[k] + more - pull(loss[k]);
      for (let m = Math.ceil(was / turn); m * turn < now; m++) {         // rising only: where it falls, a mode cannot last
        let f = from;                    // bisect upwards: a mode right on the grid may lie a rounding error outside
        for (let step = by / 2; step > 1e-5; step /= 2) if (phase(f + step) < m * turn) f += step;
        modes.push({ m, f, ...vlLoop(o, f) });
      }
      was = now;
    }
  }
  return modes.sort((a, b) => a.loss - b.loss);
}
// The mode that lases: the lowest loss that no other mode can undercut while it runs.
const vlModes = labMemo(o => {
  const able = vlInStep(o);
  for (const main of able) {
    const others = vlInStep(o, main.loss).filter(x => Math.abs(x.f - main.f) > .01);
    if (others[0].loss > main.loss) return { main, others };
  }
  return { main: able[0], others: vlInStep(o, able[0].loss).filter(x => Math.abs(x.f - able[0].f) > .01) };
});

const vlRun = labMemo(o => {
  const { current, ...cavity } = o, { main, others } = vlModes(cavity), r = { o, cavity, main, others, rival: others[0] };
  const back = Math.exp(-main.loss) / VL_CHIP.front;                     // what the whole outside sends back into the chip
  r.front = (1 - VL_CHIP.front) / (1 - VL_CHIP.front + Math.sqrt(VL_CHIP.front / back) * (1 - back));
  r.threshold = VL_CHIP.itr * Math.exp(main.loss / VL_CHIP.slope);       // [mA]
  r.power = Math.max(0, VL_CHIP.eta * VL_EV * r.front * (current - r.threshold)) / 1e3;      // out of the front [W]
  r.photons = r.power / (VL_JOULE * r.front * main.loss / VL_IN);        // in the chip
  r.kicks = VL_CHIP.nsp * main.loss / VL_IN;                             // spontaneous photons into the mode [1/s]
  r.side = mode => 1 + (mode.loss - main.loss) / VL_IN * r.photons / r.kicks;
  r.smsr = labDb(Math.max(1, r.side(r.rival)));
  // How much slower the phase answers than in the bare chip: stored light, and the slope of the mirror.
  const e = 1e-3, slope = (vlLoop(o, main.f - e).loss - vlLoop(o, main.f + e).loss) / 2 / (4 * Math.PI * e * 1e9);
  r.A = main.delay / VL_IN - 1;
  r.B = o.alpha * slope / VL_IN;
  r.F = 1 + r.A + r.B;
  r.alone = r.photons ? (1 + o.alpha ** 2) * r.kicks / (4 * Math.PI * r.photons) : Infinity;
  r.width = r.alone / r.F ** 2;                                          // [Hz]
  return r;
});

// With `hold`, a controller sets the phase section so that a mode sits where the mirror is strongest.
const vlPlay = labMemo(({ hold, ...o }) => {
  if (!hold) return vlRun(o);
  const { loss, least } = vlGrid(o);
  let k = loss.indexOf(Math.min(...loss)), f = k * VL_STEP - VL_SPAN;
  for (let step = VL_STEP / 2; step > 1e-3; step /= 2) for (const g of [f - step, f + step]) if (vlLoop(o, g).loss < vlLoop(o, f).loss) f = g;
  const at = vlLoop({ ...o, phi: 0 }, f), turns = (at.lag - o.alpha / 2 * (at.loss - least)) / 2 / Math.PI;
  return vlRun({ ...o, phi: 360 * (Math.ceil(turns) - turns) });
});

// ---------------- the lab ----------------
const vlGhz = (f, d = 1) => Math.abs(f) >= 1e3 ? `${labSign(f / 1e3, 2)} THz` : `${labSign(f, d)} GHz`;
const vlHz = f => !Number.isFinite(f) ? "–" : f >= 1e6 ? `${(f / 1e6).toPrecision(3)} MHz` : f >= 1e3 ? `${(f / 1e3).toPrecision(3)} kHz` : `${f.toFixed(0)} Hz`;
const vlTexHz = f => `\\text{${vlHz(f)}}`;
const vlNp = np => np * 10 / Math.LN10;
const VL_KNOBS = {
  kappa: { label: "Coupling of the rings", values: [.01, .02, .03, .05, .07, .1, .15, .2, .3], show: v => `${+(v * 100).toFixed(0)}%` },
  r2: { label: "Radius of ring 2", values: [101, 102, 103, 104, 105, 107, 110, 115, 120], show: v => `${v} µm` },
  h1: { label: "Heat ring 1", values: labRange(0, 60, 61).map(Math.round), show: v => `${(v / VL_HEAT).toFixed(1)} mW` },
  h2: { label: "Heat ring 2", values: labRange(0, 60, 61).map(Math.round), show: v => `${(v / VL_HEAT).toFixed(1)} mW` },
  both: { label: "Move both rings down by", values: labRange(0, 20, 21).map(Math.round), show: v => `${v} GHz` },
  phi: { label: "Phase section", values: labRange(0, 720, 73).map(Math.round), show: v => `${v}°` },
  current: { label: "Current", values: [26, 28, 30, 35, 40, 50, 60, 80, 100, 120, 150], show: v => `${v} mA` },
  alpha: { label: "Index change with gain, α", values: [0, 1, 2, 3, 4, 5, 6], show: v => `${v}` },
};
const VL_START = { r2: 105, kappa: .1, h1: 0, h2: 0, both: 0, phi: 0, current: 100, alpha: 4, hold: true };
const VL_SPEC = { range: 2900, smsr: 50, width: 200, power: .03 };

// What a ring passes from `lo` to `hi` GHz [dB], dense on its lines.
const vlComb = (radius, kappa, lo, hi, heat = 0) => {
  const f = vlFsr(radius), a = Math.floor((lo + heat) / f), b = Math.ceil((hi + heat) / f);
  return labRange(a, b, b - a + 1).flatMap(m => labRange(-1, 1, 81).map(u => m * f + u ** 3 * f / 2)).map(x => [x - heat, labDb(vlRing(radius, kappa, x).power)]);
};
// Loss around the peak, with every place where the light returns in step.
const vlFigLoss = (reach = 16, wide) => ({ name: "Loss of one trip", wide, legend: [["a", "loss"], ["b", "light returns in step"], ["ink", "lases"], ["ok", "gain of the chip"]],
  draw(svg, { now: r }) {
    const mid = -r.o.both, x = labRange(mid - reach, mid + reach, 400), top = 50;
    labPlot(svg, { x: { from: mid - reach, to: mid + reach, name: "Frequency from 1310 nm (GHz)" }, y: { from: 10, to: top, name: "dB" }, marks: [{ y: vlNp(r.main.loss), k: "ok" }],
      lines: [{ at: x.map(f => [f, vlNp(vlLoop(r.cavity, f).loss)]), k: "a", wide: true }], dots: [...r.others.filter(m => Math.abs(m.f - mid) < reach && vlNp(m.loss) < top).map(m => ({ x: m.f, y: vlNp(m.loss), k: "b", r: 5 })), ...Math.abs(r.main.f - mid) < reach ? [{ x: r.main.f, y: vlNp(r.main.loss), k: "ink", r: 7 }] : []] });
  } });
const vlFigSpectrum = { name: "Light out of the laser", legend: [["a", "laser"], ["b", "side modes"]],
  draw(svg, { now: r }) {
    const w = 2600, at = r.others.map(m => [m.f / 1e3, -labDb(Math.max(1, r.side(m)))]).filter(([x, y]) => y > -80);
    labPlot(svg, { x: { from: -w / 1e3, to: w / 1e3, name: "Frequency from 1310 nm (THz)" }, y: { from: -80, to: 5, name: "Power against the laser (dB)" }, stems: [{ at, k: "b", base: -80 }, { at: [[r.main.f / 1e3, 0]], k: "a", base: -80 }], marks: [{ y: -50 }] });
  } };
// Phase walks of given widths, over 20 us.
const vlSteps = labNormals(2000, 31);
const vlWalk = width => { let p = 0; const s = Math.sqrt(2 * Math.PI * width * 1e-8); return Array.from(vlSteps, (x, k) => [k * .01, (p += s * x) / 2 / Math.PI]); };
const vlSweep = (o, name, values) => values.map(v => [v, vlPlay({ ...o, [name]: v })]);
const vlFigCoupling = (name, k, of, y, limit) => ({ name: name + " by coupling", legend: [[k, "all couplings"], ["ok", "limit"], ["ink", "now"]],
  draw(svg, { now: r }) {
    const v = vlSweep({ ...r.o, hold: true }, "kappa", VL_KNOBS.kappa.values);
    labPlot(svg, { x: { from: .009, to: .33, log: true, ticks: [.01, .03, .1, .3].map(c => [c, `${c * 100}%`]), name: "Coupling" }, y, marks: [{ y: limit, k: "ok" }], lines: [{ at: v.map(([c, q]) => [c, of(q)]), k, wide: true }], dots: [{ x: r.o.kappa, y: of(r), k: "ink", r: 6 }] });
  } });

const VL_CHAPTERS = [
  {
    name: "A ring as a ruler", start: { ...VL_START, kappa: .3 }, knobs: ["kappa"],
    text: "A laser needs a mirror that reflects one color and no other. A small ring between two waveguides passes light only when a whole number of waves fits around it. That gives a comb of evenly spaced lines.",
    math({ now: r }) {
      const w = vlWidth(VL_R1, r.o.kappa), t = vlTrip(VL_R1);
      return String.raw`<p>One trip around the ring takes</p>
        $$T=\frac{2\pi R\,n_g}{c}=${(t * 1e12).toFixed(2)}\ \text{ps}$$
        <p>so the lines are this far apart:</p>
        $$\text{FSR}=\frac1T=${vlFsr(VL_R1).toFixed(1)}\ \text{GHz}$$
        <p>With power coupling $\kappa$ and a loss $a$ per trip, the light adds up over many trips:</p>
        $$t=\frac{-\kappa\sqrt a\,e^{-j\theta/2}}{1-(1-\kappa)a\,e^{-j\theta}},\quad\theta=2\pi fT$$
        <p>Weak coupling means many trips and a narrow line:</p>
        $$\Delta f\approx\frac{\text{FSR}}{\pi}\left(\kappa+1-a\right)=${w.toFixed(1)}\ \text{GHz}$$
        <p>On resonance the ring passes ${(100 * vlRing(VL_R1, r.o.kappa, 0).power).toFixed(0)}% of the light. The rest is its insertion loss:</p>
        $$-10\log_{10}\frac{\kappa^2a}{\left[1-(1-\kappa)a\right]^2}=${vlDrop(r).toFixed(2)}\ \text{dB}$$`;
    },
    ask: "Make the lines narrower than 3 GHz, with less than 1.25 dB of insertion loss.",
    goal({ now: r, tried }) {
      const w = vlWidth(VL_R1, r.o.kappa), drop = vlDrop(r), ok = w < 3 && drop < 1.25;
      return [ok, ok ? `${w.toFixed(1)} GHz and ${drop.toFixed(2)} dB. Light goes around ${(vlFsr(VL_R1) / Math.PI / w).toFixed(0)} times or so before it leaves. Every trip narrows the line and costs a little light.` : tried.size > 1 ? `${w.toFixed(1)} GHz and ${drop.toFixed(2)} dB.` : ""];
    },
    figs: [{ name: "What ring 1 passes", legend: [["a", "power"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: -260, to: 260, name: "Frequency from 1310 nm (GHz)" }, y: { from: -50, to: 2, name: "Power (dB)" }, lines: [{ at: vlComb(VL_R1, r.o.kappa, -260, 260), k: "a", wide: true }] });
      } }, { name: "One line, close up", legend: [["a", "power passed"], ["b", "time spent in the ring"]],
      draw(svg, { now: r }) {
        const x = labRange(-12, 12, 300), v = x.map(f => vlRing(VL_R1, r.o.kappa, f)), top = 200;
        labPlot(svg, { x: { from: -12, to: 12, name: "Frequency from the line (GHz)" }, y: { from: 0, to: 1.05, name: "Power, and time (of 200 ps)" }, marks: [{ y: .75, k: "ok" }], lines: [{ at: x.map((f, i) => [f, v[i].power]), k: "a", wide: true }, { at: x.map((f, i) => [f, v[i].delay * 1e12 / top]), k: "b" }] });
      } }],
  },
  {
    name: "Two rulers", start: { ...VL_START, r2: 120 }, knobs: ["r2"],
    text: "One ring has a line every 119 GHz, and a chip has gain over several THz. A second ring with slightly different spacing helps: light must pass both, and their lines coincide only rarely.",
    math({ now: r }) {
      const a = vlFsr(VL_R1), b = vlFsr(r.o.r2);
      return String.raw`<p>The two spacings:</p>
        $$\begin{aligned}\text{FSR}_1&=${a.toFixed(1)}\ \text{GHz}\\\text{FSR}_2&=${b.toFixed(1)}\ \text{GHz}\end{aligned}$$
        <p>Each step away from a coincidence adds $\text{FSR}_1-\text{FSR}_2=${(a - b).toFixed(1)}$ GHz of mismatch. They meet again after</p>
        $$\frac{\text{FSR}_1\,\text{FSR}_2}{\text{FSR}_1-\text{FSR}_2}=${(vlVernier(VL_R1, r.o.r2) / 1e3).toFixed(2)}\ \text{THz}$$
        <p>Similar rings push that far out. But then the first neighbor is only slightly mismatched, and the line is ${vlWidth(VL_R1, r.o.kappa).toFixed(1)} GHz wide:</p>
        $$\text{neighbor}=${vlNeighbor(r.o).toFixed(1)}\ \text{dB}$$`;
    },
    ask: "Move the next coincidence beyond 3 THz, and keep the neighbors at least 3 dB weaker.",
    goal({ now: r, tried }) {
      const v = vlVernier(VL_R1, r.o.r2), n = vlNeighbor(r.o), ok = v > 3e3 && n < -3;
      return [ok, ok ? `${(v / 1e3).toFixed(1)} THz, or ${(-v * VL_NM).toFixed(0)} nm, from rings that differ by ${r.o.r2 - VL_R1}%. This is a vernier, the same trick as on a caliper.` : tried.size > 1 ? v > 3e3 ? `The first neighbor is at ${labSign(n, 1)} dB. Too close.` : `They meet again after ${(v / 1e3).toFixed(2)} THz.` : ""];
    },
    figs: [{ name: "Lines of both rings", legend: [["a", "ring 1"], ["b", "ring 2"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: -620, to: 620, name: "Frequency from 1310 nm (GHz)" }, y: { from: -30, to: 2, name: "Power (dB)" }, lines: [{ at: vlComb(VL_R1, r.o.kappa, -620, 620), k: "a" }, { at: vlComb(r.o.r2, r.o.kappa, -620, 620), k: "b" }] });
      } }, { name: "Peaks that pass both", legend: [["c", "both rings"], ["ok", "3 dB down"], ["ref", "gain of the chip"]],
      draw(svg, { now: r }) {
        const best = vlPeaks(r.o, 4200), top = best.reduce((a, b) => Math.max(a, b[1]), -99);
        labPlot(svg, { x: { from: -4.2, to: 4.2, name: "Frequency from 1310 nm (THz)" }, y: { from: -30, to: 3, name: "Power (dB)" }, marks: [{ y: top - 3, k: "ok" }], stems: [{ at: best.map(([f, p]) => [f / 1e3, p]), k: "c", base: -30 }], lines: [{ at: labRange(-4.2, 4.2, 60).map(f => [f, -VL_CURVE * f * f]), k: "ref", dash: true }] });
      } }],
  },
  {
    name: "Back in step", start: { ...VL_START, hold: false, phi: 170 }, knobs: ["phi"],
    text: "A strong mirror is not enough. Light that has gone around the whole laser must return in step with itself, or it cancels. Only a few frequencies near the peak do. The phase section, a heated piece of waveguide, moves them.",
    math: ({ now: r }) => String.raw`<p>One trip through chip, waveguide and rings:</p>
      $$\begin{aligned}2\pi f\,(\tau_\text{chip}+\tau_\text{guide})&\\+\,\theta_1(f)+\theta_2(f)+\varphi&=2\pi m\end{aligned}$$
      $$\begin{aligned}\tau_\text{chip}&=${(VL_IN * 1e12).toFixed(0)}\ \text{ps}\\\tau_\text{guide}&=${(VL_OUT * 1e12).toFixed(0)}\ \text{ps}\end{aligned}$$
      <p>Every whole $m$ gives one mode. Between the lines they are</p>
      $$\frac{1}{\tau_\text{chip}+\tau_\text{guide}+\dots}\approx12\ \text{GHz}$$
      <p>apart. On a line the rings hold the light longer, the phase turns faster, and the modes crowd together. The chip's gain adds a small phase of its own, which chapter 9 puts to use.</p>
      <p>Now $m$ is met at ${labSign(r.main.f, 2)} GHz, where a trip costs</p>
      $$${vlNp(r.main.loss).toFixed(1)}\ \text{dB}$$`,
    ask: "Place a mode exactly on the peak of the mirror.",
    goal({ now: r, tried }) {
      const ok = Math.abs(r.main.f) < .12;
      return [ok, ok ? `${vlNp(r.main.loss).toFixed(1)} dB per trip, the least this laser can have. Its neighbors lie where the rings pass little.` : tried.size > 1 ? `The laser is ${Math.abs(r.main.f) > 100 ? "on another line of the rings" : `${Math.abs(r.main.f).toFixed(2)} GHz ${r.main.f < 0 ? "below" : "above"} the peak`}.` : ""];
    },
    figs: [vlFigLoss(), { name: "Phase of one trip", legend: [["d", "phase"], ["ref", "whole turns"], ["ink", "lases"]],
      draw(svg, { now: r }) {
        const { least } = vlGrid(r.cavity), turn = f => { const at = vlLoop(r.cavity, f); return (at.lag - r.o.alpha / 2 * (r.main.loss - least)) / 2 / Math.PI; }, x = labRange(-16, 16, 300), lo = Math.floor(turn(-16)), hi = Math.ceil(turn(16));
        labPlot(svg, { x: { from: -16, to: 16, name: "Frequency from 1310 nm (GHz)" }, y: { from: lo, to: hi, ticks: labRange(lo, hi, hi - lo + 1).map(Math.round), name: "Turns" }, marks: labRange(lo, hi, hi - lo + 1).map(y => ({ y })), lines: [{ at: x.map(f => [f, turn(f)]), k: "d", wide: true }], dots: Math.abs(r.main.f) < 16 ? [{ x: r.main.f, y: turn(r.main.f), k: "ink", r: 7 }] : [] });
      } }],
  },
  {
    name: "The winner takes all", start: { ...VL_START, current: 26 }, knobs: ["current"],
    text: "Raise the current and the chip's gain grows, until one mode gets back all it loses. From then on every added photon goes into that mode, and it holds the gain just there. The others starve.",
    math: ({ now: r }) => String.raw`<p>Gain grows with the logarithm of current. It meets the loss at</p>
      $$I_\text{th}=I_\text{tr}\,e^{L/G_0}=${r.threshold.toFixed(1)}\ \text{mA}$$
      <p>and above that the current turns into light:</p>
      $$P=\eta\,\frac{h\nu}{q}\,F_1\,(I-I_\text{th})=${(r.power * 1e3).toFixed(1)}\ \text{mW}$$
      <p>A side mode loses $\Delta L$ more than the gain replaces. Only spontaneous light, $R_\text{sp}$ photons per second, keeps it alive:</p>
      $$N_\text{side}=\frac{R_\text{sp}\,\tau_\text{chip}}{\Delta L}$$
      <p>so the laser stands above it by</p>
      $$\frac{N}{N_\text{side}}=1+\frac{\Delta L\,N}{R_\text{sp}\tau_\text{chip}}$$
      $$\Delta L=${vlNp(r.rival.loss - r.main.loss).toFixed(2)}\ \text{dB}\;\Rightarrow\;${r.smsr.toFixed(1)}\ \text{dB}$$`,
    ask: "Bring the strongest side mode 50 dB below the laser.",
    goal: ({ now: r, tried }) => [r.smsr >= 50, r.smsr >= 50 ? `${r.smsr.toFixed(1)} dB at ${r.o.current} mA. The side modes hold the same power as before. Only the laser grew. The strongest one is ${vlGhz(Math.abs(r.rival.f - r.main.f), 0)} away.` : tried.size > 1 ? `${r.smsr.toFixed(1)} dB.` : ""],
    figs: [vlFigSpectrum, { name: "Light against current", legend: [["a", "laser"], ["b", "strongest side mode, ×10,000"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const i = labRange(0, 160, 81), v = i.map(current => vlRun({ ...r.o, current })), y = r.power * 1e3;
        labPlot(svg, { x: { from: 0, to: 160, name: "Current (mA)" }, y: { from: 0, to: 85, name: "Power (mW)" }, marks: [{ x: r.threshold, text: "threshold" }], lines: [{ at: v.map((q, k) => [i[k], q.power ? 1e7 * q.power / q.side(q.rival) : NaN]), k: "b" }, { at: v.map((q, k) => [i[k], q.power * 1e3]), k: "a", wide: true }], dots: [{ x: r.o.current, y, k: "ink", r: 6 }],
          notes: [{ x: r.o.current - 2.5, y: y + 3, text: `${y.toFixed(1)} mW`, k: "ink", anchor: "end" }] });      // the line rises to the right
      } }],
  },
  {
    name: "Turn the heaters", start: { ...VL_START }, knobs: ["h1", "h2"],
    text: "Heat makes a ring's waves shorter, and all its lines move down in frequency. Heat one ring a little, and a different pair of lines meets. From here a controller keeps the phase section on the peak.",
    math({ now: r }) {
      const a = vlFsr(VL_R1), b = vlFsr(r.o.r2), d = r.o.h2 - r.o.h1;
      return String.raw`<p>Line $k$ of each ring sits at</p>
        $$k\,\text{FSR}_1-\delta_1\quad\text{and}\quad k\,\text{FSR}_2-\delta_2$$
        <p>They meet where</p>
        $$k=-\frac{\delta_2-\delta_1}{\text{FSR}_1-\text{FSR}_2}=-\frac{${d}}{${(a - b).toFixed(2)}}=${labSign(-d / (a - b), 1).replace("−", "-")}$$
        <p>Each whole step moves the laser by $\text{FSR}_1$. The small shift is multiplied by</p>
        $$\frac{\text{FSR}_1}{\text{FSR}_1-\text{FSR}_2}=${(a / (a - b)).toFixed(0)}$$
        <p>Heating both by the same amount moves the pair without changing it. That covers the space between the steps.</p>
        <p>The rings shift by ${VL_HEAT} GHz per milliwatt.</p>`;
    },
    ask: "Tune the laser down by 600 GHz, within 3 GHz.",
    goal({ now: r, tried }) {
      const off = r.main.f + 600, ok = Math.abs(off) <= 3 && r.smsr > 40;
      return [ok, ok ? `${vlGhz(r.main.f)}, or ${(r.main.f * VL_NM).toFixed(1)} nm longer, for ${((r.o.h1 + r.o.h2) / VL_HEAT).toFixed(0)} mW of heat. One ring alone would need ${(600 / VL_HEAT).toFixed(0)} mW.` : tried.size > 1 ? `${vlGhz(r.main.f)} now. ` + (Math.abs(off) < 60 ? "The right pair. Now move both rings together." : "") : ""];
    },
    figs: [{ name: "Laser frequency as ring 2 heats up", legend: [["a", "laser"], ["ok", "target"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const v = vlSweep({ ...r.o, hold: true }, "h2", VL_KNOBS.h2.values);
        labPlot(svg, { x: { from: 0, to: 60, name: "Shift of ring 2 (GHz)" }, y: { from: -1500, to: 1500, name: "Frequency from 1310 nm (GHz)" }, marks: [{ y: -600, k: "ok" }], dots: [...v.map(([x, q]) => ({ x, y: q.main.f, k: "a", r: 3 })), { x: r.o.h2, y: r.main.f, k: "ink", r: 7 }] });
      } }, { name: "Lines of both rings", legend: [["a", "ring 1"], ["b", "ring 2"], ["ink", "laser"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: -900, to: 300, name: "Frequency from 1310 nm (GHz)" }, y: { from: -25, to: 2, name: "Power (dB)" }, marks: [{ x: r.main.f, k: "ink" }], lines: [{ at: vlComb(VL_R1, r.o.kappa, -900, 300, r.o.h1), k: "a" }, { at: vlComb(r.o.r2, r.o.kappa, -900, 300, r.o.h2), k: "b" }] });
      } }],
  },
  {
    name: "Slide, then hop", start: { ...VL_START, hold: false }, knobs: ["both", "phi"],
    text: "Now switch the controller off. Move the rings, and the mode stays behind, because its frequency comes from the whole cavity. Go too far, and the next mode has less loss. The laser hops.",
    math: ({ now: r }) => String.raw`<p>When the rings move by $\delta$, their own phase moves along. Only the chip and the guide are left behind, by</p>
      $$2\pi\,\delta\,(\tau_\text{chip}+\tau_\text{guide})=${(360 * r.o.both * 1e9 * (VL_IN + VL_OUT)).toFixed(0)}^\circ$$
      <p>The phase section must make up for that. Otherwise the mode drifts off the peak, and the next one is only</p>
      $$\frac{1}{\tau_\text{chip}+\tau_\text{guide}}=${(1e-9 / (VL_IN + VL_OUT)).toFixed(1)}\ \text{GHz}$$
      <p>of ring movement away.</p>
      <p>The mode number now: $m_0${r.main.m - vlHome(r) ? (r.main.m > vlHome(r) ? "+" : "") + (r.main.m - vlHome(r)) : ""}$. The runner-up loses</p>
      $$\Delta L=${vlNp(r.rival.loss - r.main.loss).toFixed(2)}\ \text{dB}$$
      <p>more. At a hop that number passes through zero, and two modes share the light.</p>`,
    ask: "Pull the laser down by 15 GHz or more on one and the same mode, side modes 50 dB down.",
    goal({ now: r, tried }) {
      const same = r.main.m === vlHome(r), ok = same && r.main.f <= -15 && Math.abs(r.main.f) < 60 && r.smsr >= 50;
      return [ok, ok ? `${vlGhz(r.main.f)} without a hop. That is ${(r.o.both * 1e9 * (VL_IN + VL_OUT)).toFixed(1)} mode spacings. Three heaters move together to do this: ring, ring and phase.` : tried.size > 1 ? !same ? "It hopped. This is another mode." : `${vlGhz(r.main.f)}, side modes at ${labSign(-r.smsr, 0)} dB.` : ""];
    },
    figs: [vlFigLoss(24, true), { name: "Turning only the phase section", legend: [["a", "laser"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const v = vlSweep(r.o, "phi", labRange(0, 720, 73).map(Math.round)), near = q => q.main.f + r.o.both, on = q => Math.abs(near(q)) < 100;
        labPlot(svg, { x: { from: 0, to: 720, ticks: [0, 180, 360, 540, 720], name: "Phase section (degrees)" }, y: { from: -3, to: 2, name: "From the peak of the rings (GHz)" }, marks: [{ y: 0 }], dots: [...v.filter(([, q]) => on(q)).map(([x, q]) => ({ x, y: near(q), k: "a", r: 3 })), ...on(r) ? [{ x: r.o.phi, y: near(r), k: "ink", r: 7 }] : []] });
      } }, { name: "Strongest side mode", legend: [["b", "below the laser"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const v = vlSweep(r.o, "phi", labRange(0, 720, 73).map(Math.round));
        labPlot(svg, { x: { from: 0, to: 720, ticks: [0, 180, 360, 540, 720], name: "Phase section (degrees)" }, y: { from: -60, to: -20, name: "dB" }, marks: [{ y: -50, k: "ok" }], lines: [{ at: v.map(([x, q]) => [x, -q.smsr]), k: "b", wide: true }], dots: [{ x: r.o.phi, y: -r.smsr, k: "ink", r: 7 }] });
      } }],
  },
  {
    name: "Every photon kicks", start: { ...VL_START, current: 40, alpha: 5 }, knobs: ["current", "alpha"],
    text: "Even a laser on one mode is not one frequency. Now and then the chip adds a photon with a random phase, and the light's phase steps a little. Consider the chip with a plain mirror first, no rings.",
    math: ({ now: r }) => String.raw`<p>$N$ photons make a field of length $\sqrt N$. One more, at a random angle, turns it by about $1/\sqrt{N}$. With $R_\text{sp}$ such kicks per second the phase walks, and the line gets the width</p>
      $$\Delta\nu=\frac{R_\text{sp}}{4\pi N}\left(1+\alpha^2\right)$$
      $$\begin{aligned}R_\text{sp}&=${labTex(r.kicks)}\ \text{s}^{-1}\\N&=${labTex(r.photons)}\end{aligned}$$
      $$\Delta\nu=${vlTexHz(r.alone)}$$
      <p>The first factor is Schawlow and Townes. The second is Henry's. A kick also changes the length of the field. The gain corrects that, and gain changes the index by $\alpha$, so the phase turns once more.</p>
      $$1+\alpha^2=${1 + r.o.alpha ** 2}$$`,
    ask: "Get the bare chip below 200 kHz without going over 50 mA.",
    goal({ now: r, tried }) {
      const ok = r.alone < 2e5 && r.o.current <= 50;
      return [ok, ok ? `${vlHz(r.alone)}. Chips with α of 3 or less exist, but ${vlHz(r.alone)} is still a wide line. More photons would help. The next chapter stores them.` : r.o.current > 50 ? "Too much current." : tried.size > 1 ? `${vlHz(r.alone)}.` : ""];
    },
    figs: [{ name: "Phase over 20 microseconds", legend: [["b", "bare chip"], ["ok", "the same with α = 0"], ["a", "with the rings"]],
      draw(svg, { now: r }) {
        const a = vlWalk(r.alone), y = Math.max(.5, ...a.map(p => Math.abs(p[1]))) * 1.1;
        labPlot(svg, { x: { from: 0, to: 20, name: "Time (µs)" }, y: { from: -y, to: y, name: "Turns" }, lines: [{ at: a, k: "b" }, { at: vlWalk(r.alone / (1 + r.o.alpha ** 2)), k: "ok" }, { at: vlWalk(r.width), k: "a", wide: true }] });
      } }, { name: "Shape of the line", legend: [["b", "bare chip"], ["ok", "the same with α = 0"], ["ref", "200 kHz wide"]],
      draw(svg, { now: r }) {
        const x = labRange(-600, 600, 401), line = w => x.map(f => [f, labDb(1 / (1 + (2e3 * f / w) ** 2))]);
        labPlot(svg, { x: { from: -600, to: 600, name: "Frequency (kHz)" }, y: { from: -40, to: 2, name: "Power density (dB)" }, marks: [{ y: -3 }], lines: [{ at: line(2e5), k: "ref", dash: true }, { at: line(r.alone / (1 + r.o.alpha ** 2)), k: "ok" }, { at: line(r.alone), k: "b", wide: true }] });
      } }],
  },
  {
    name: "Keep the light longer", start: { ...VL_START, kappa: .3 }, knobs: ["kappa"],
    text: "Kicks happen only in the chip. In the rings the light just circulates, quiet and unchanged. The longer it stays there, the less one kick matters to the whole.",
    math: ({ now: r }) => String.raw`<p>Let a trip take $\tau$ in all, with $\tau_\text{chip}$ of it in the chip. A phase kick shifts the frequency by $1/\tau$, not $1/\tau_\text{chip}$. The shift is smaller by</p>
      $$F=\frac{\tau}{\tau_\text{chip}}=\frac{${(r.main.delay * 1e12).toFixed(0)}}{${(VL_IN * 1e12).toFixed(0)}}=${(1 + r.A).toFixed(1)}$$
      <p>and the linewidth goes with its square:</p>
      $$\Delta\nu=\frac{\Delta\nu_\text{chip}}{F^2}=\frac{${vlTexHz(r.alone)}}{${(r.F ** 2).toFixed(0)}}=${vlTexHz(r.width)}$$
      <p>Each ring holds the light for</p>
      $$\tau_\text{ring}\approx\frac{T}{\kappa+1-a}=${(vlRing(VL_R1, r.o.kappa, 0).delay * 1e12).toFixed(0)}\ \text{ps}$$
      <p>but it also takes a share. Loss raises the threshold and costs photons.</p>`,
    ask: "Get below 400 Hz with at least 35 mW.",
    goal({ now: r, tried }) {
      const ok = r.width < 400 && r.power >= .035;
      return [ok, ok ? `${vlHz(r.width)} and ${(r.power * 1e3).toFixed(0)} mW. The bare chip would have ${vlHz(r.alone)}. The rings started as a filter, and they turn out to be the flywheel.` : tried.size > 1 ? `${vlHz(r.width)} and ${(r.power * 1e3).toFixed(0)} mW.` : ""];
    },
    figs: [{ name: "Where the light spends its trip", wide: true, legend: [["b", "chip"], ["d", "guide"], ["a", "rings"]],
      draw(svg, { now: r }) {
        const v = [VL_IN, VL_OUT, vlRing(VL_R1, r.o.kappa, 0).delay, vlRing(r.o.r2, r.o.kappa, 0).delay].map(t => t * 1e12);
        labPlot(svg, { x: { from: -.5, to: 3.5, ticks: [[0, "chip"], [1, "guide"], [2, "ring 1"], [3, "ring 2"]], name: "" }, y: { from: 0, to: Math.max(120, v[3] * 1.15), name: "Time (ps)" }, stems: [{ at: [[0, v[0]]], k: "b" }, { at: [[1, v[1]]], k: "d" }, { at: [[2, v[2]], [3, v[3]]], k: "a" }], dots: v.map((y, x) => ({ x, y, k: x ? x > 1 ? "a" : "d" : "b", text: y.toFixed(0) })) });
      } }, vlFigCoupling("Linewidth", "a", q => q.width, { from: 50, to: 5e3, log: true, ticks: [[100, "100"], [1e3, "1,000"]], name: "Hz" }, 400), vlFigCoupling("Output", "b", q => q.power * 1e3, { from: 0, to: 60, name: "mW" }, 35)],
  },
  {
    name: "Lean on the red side", start: { ...VL_START, hold: false }, knobs: ["phi"],
    text: "So far the laser sat on top of the mirror's peak. Turn the phase section and it slides down one side. On the red side, the low-frequency one, something useful happens.",
    math: ({ now: r }) => String.raw`<p>Say a kick shifts the laser to a higher frequency. On the red side the mirror is stronger there, so less gain is needed. Less gain means a higher index, and that pulls the frequency back.</p>
      <p>The slope of the mirror joins the stored light in $F$:</p>
      $$F=1+\underbrace{\frac{\tau-\tau_\text{chip}}{\tau_\text{chip}}}_{A}+\underbrace{\frac{\alpha}{\tau_\text{chip}}\frac{d\ln|r|}{d\omega}}_{B}$$
      $$=1+${r.A.toFixed(1)}${r.B < 0 ? "-" : "+"}${Math.abs(r.B).toFixed(1)}=${r.F.toFixed(1)}$$
      $$\Delta\nu=\frac{${vlTexHz(r.alone)}}{F^2}=${vlTexHz(r.width)}$$
      <p>On the blue side $B$ is negative and works against $A$. The line gets wider, and near $F=0$ no mode can stay.</p>
      <p>This is called detuned loading. The same $\alpha$ that widened the line now narrows it.</p>`,
    ask: "Get below 430 Hz with side modes at least 48 dB down, without touching the rings.",
    goal({ now: r, tried }) {
      const ok = r.width < 430 && r.smsr >= 48;
      return [ok, ok ? `${vlHz(r.width)}, against ${vlHz(vlPlay(VL_START).width)} on the peak. It lases ${Math.abs(r.main.f).toFixed(1)} GHz below it. The price is ${(vlNp(r.main.loss - vlPlay(VL_START).main.loss)).toFixed(1)} dB more loss, and a hop is closer.` : tried.size > 1 ? `${vlHz(r.width)}, side modes at ${labSign(-r.smsr, 0)} dB.` + (r.B < -1 ? " This is the blue side." : "") : ""];
    },
    figs: [vlFigLoss(8), { name: "Linewidth along the phase section", legend: [["a", "red side"], ["bad", "blue side"], ["ref", "on another line of the rings"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const v = vlSweep(r.o, "phi", labRange(0, 720, 145));
        labPlot(svg, { x: { from: 0, to: 720, ticks: [0, 180, 360, 540, 720], name: "Phase section (degrees)" }, y: { from: 200, to: 1e5, log: true, ticks: [[1e3, "1 kHz"], [1e4, "10 kHz"], [1e5, "100 kHz"]], name: "Linewidth" }, marks: [{ y: 430, k: "ok" }], dots: [...v.map(([x, q]) => ({ x, y: q.width, k: Math.abs(q.main.f) > 60 ? "ref" : q.B < 0 ? "bad" : "a", r: 3 })), { x: r.o.phi, y: r.width, k: "ink", r: 7 }] });
      } }],
  },
  {
    name: "Build the laser", start: { ...VL_START, hold: false, r2: 110, kappa: .2, phi: 0, current: 60 }, knobs: ["r2", "kappa", "phi", "current"],
    text: "Now all of it at once: a laser for a coherent link. It should cover the band without a second coincidence, stay on one mode and be narrow enough to survive a long fiber.",
    math: ({ now: r }) => String.raw`<p>What each choice does:</p>
      $$\begin{aligned}\text{range}&=\frac{\text{FSR}_1\text{FSR}_2}{\text{FSR}_1-\text{FSR}_2}\\\text{SMSR}&\approx\frac{\Delta L\,N}{R_\text{sp}\tau_\text{chip}}\\\Delta\nu&=\frac{R_\text{sp}(1+\alpha^2)}{4\pi N\,F^2}\end{aligned}$$
      <p>Here $N=${labTex(r.photons)}$ photons, and</p>
      $$F=1+${r.A.toFixed(1)}${r.B < 0 ? "-" : "+"}${Math.abs(r.B).toFixed(1)}$$
      <p>$F$ counts twice. Current counts once. The loss of a trip is ${vlNp(r.main.loss).toFixed(1)} dB, and it works against all three.</p>`,
    ask: "Meet all four.",
    spec: ({ now: r }) => vlSpec(r),
    goal({ now: r }) {
      if (!r.power) return [false, `Below threshold. One trip loses so much that the chip needs ${r.threshold.toFixed(0)} mA before it lases.`];
      const miss = vlSpec(r).findIndex(x => !x[0]);
      return miss < 0 ? [true, `Done: ${vlHz(r.width)} and ${(r.power * 1e3).toFixed(0)} mW, tunable over ${(vlVernier(VL_R1, r.o.r2) / 1e3).toFixed(1)} THz. The editor has the two rings as a circuit of couplers and waveguides, with the laser swept across both combs.`]
        : [false, ["The rings are too different. They meet again too soon.", "Another mode is too close in loss.", "Store more light, or lean on the red side.", "More current, or less loss."][miss]];
    },
    figs: [vlFigLoss(12), vlFigSpectrum, { name: "Phase over 20 microseconds", wide: true, legend: [["ref", "bare chip"], ["a", "this laser"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 0, to: 20, name: "Time (µs)" }, y: { from: -.5, to: .5, name: "Turns" }, lines: [{ at: vlWalk(r.alone), k: "ref" }, { at: vlWalk(r.width), k: "a", wide: true }] });
      } }],
  },
];
const vlSpec = r => [
  [vlVernier(VL_R1, r.o.r2) >= VL_SPEC.range, `Next coincidence ${VL_SPEC.range / 1e3} THz away or more`, `${(vlVernier(VL_R1, r.o.r2) / 1e3).toFixed(2)} THz`],
  [r.smsr >= VL_SPEC.smsr, `Side modes ${VL_SPEC.smsr} dB down`, `${labFloor(r.smsr, 1)} dB`],
  [r.width <= VL_SPEC.width, `Linewidth of ${VL_SPEC.width} Hz or less`, vlHz(r.width)],
  [r.power >= VL_SPEC.power, `${VL_SPEC.power * 1e3} mW or more`, `${labFloor(r.power * 1e3, 1)} mW`],
];
// Strongest frequency on each line of ring 1, through both rings [GHz, dB].
const vlPeaks = (o, reach) => {
  const a = vlFsr(VL_R1), n = Math.floor(reach / a);
  return labRange(-n, n, 2 * n + 1).map(k => {
    const b = vlFsr(o.r2), p = k * a, q = Math.round(p / b) * b;
    return labRange(p, q, 21).map(f => [f, labDb(vlRing(VL_R1, o.kappa, f).power * vlRing(o.r2, o.kappa, f).power)]).reduce((x, y) => y[1] > x[1] ? y : x);
  });
};
const vlNeighbor = o => { const p = vlPeaks(o, 1.5 * vlFsr(VL_R1)); return Math.max(p[0][1], p[2][1]) - p[1][1]; };
const vlHome = r => vlPlay({ ...r.o, both: 0, phi: 0 }).main.m;

const vlDrop = r => -labDb(vlRing(VL_R1, r.o.kappa, 0).power);      // insertion loss of ring 1 on resonance [dB]
function vlStats({ now: r, chapter }) {
  return [
    ["Laser", vlGhz(r.main.f), `from 1310 nm, ${vlNp(r.main.loss).toFixed(1)} dB per trip`],
    chapter ? ["Output", `${(r.power * 1e3).toFixed(1)} mW`, `threshold ${r.threshold.toFixed(1)} mA`]
      : ["Insertion loss", `${vlDrop(r).toFixed(2)} dB`, "through ring 1, on resonance"],
    ["Side modes", !r.power ? "–" : r.smsr < 1 ? "two modes" : `${labSign(-r.smsr, 1)} dB`, `next at ${vlGhz(r.rival.f - r.main.f)}`],
    ["Linewidth", vlHz(r.width), `${vlHz(r.alone)} for the chip alone`],
  ];
}

const vlDesign = ({ o }) => ({ r2: o.r2, kappa: o.kappa });

function initVlLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "vl-lab", title: "Vernier ring laser", chapters: VL_CHAPTERS, knobs: VL_KNOBS, stats: vlStats, run: vlPlay,
      about: `A ${VL_CHIP.len * 1e3} mm gain chip with a ${VL_CHIP.front * 100}% front facet, a joint that costs ${VL_JOIN} dB per round trip, a ${VL_GUIDE * 1e3} mm phase section, and two add-drop rings with equal couplers and ${VL_LOSS / 100} dB/cm of loss, crossed once per trip.
        Everything is at steady state. Modes are searched over ±${VL_SPAN / 1e3} THz. The laser is taken to run on the mode with the least loss, though a real one can stay on an old mode for a while. The linewidth counts spontaneous emission only. Real lasers add slow noise
        from current and temperature. Two-photon absorption in the rings, which limits silicon at high power, is left out.`,
      edit: ({ now }) => openInEditor(vlDesign(now)),
    });
    stage.open();
  };
}
