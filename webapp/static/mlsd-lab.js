// "Understanding MLSD": a full-screen lab, the sequel to eq-lab.js on a modern link:
// 100 GBd PAM4 over up to 35 dB (scripts/capture_mlsd_lab.py solves its responses).
//
// The link is linear, so its response to one symbol fixes the sample taken for
// every symbol. Here those samples get noise, a receive FFE that may leave some
// intersymbol interference (ISI) on purpose, and one of three detectors, which really decide a long
// run of random symbols. Errors are counted, not estimated.
// Needs lab-stage.js and eq-lab.js.

const ML_N = 400000;                     // symbols decided for every design
const ML_TAIL = 300;                     // symbols of the response that count as ISI
const ML_NOISE = 6e-9;                   // receiver input noise [V/√Hz]
const ML_FFE = 21, ML_PRE = 4;           // receive FFE taps, and how many look ahead

function mlRandom(seed) {                // mulberry32
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// The same symbols and the same raw noise for every design, so that a change in
// the count comes from the design.
const mlDraws = (() => {
  let made = null;
  return () => {
    if (made) return made;
    const rand = mlRandom(20), sent = new Uint8Array(ML_N), white = new Float32Array(ML_N);
    for (let k = 0; k < ML_N; k++) sent[k] = rand() * 4;
    for (let k = 0; k < ML_N; k += 2) {
      const r = Math.sqrt(-2 * Math.log(1 - rand())), a = 2 * Math.PI * rand();
      white[k] = r * Math.cos(a); white[k + 1] = r * Math.sin(a);
    }
    return made = { sent, white };
  };
})();

// Moving-average taps that give white noise the autocorrelation R (its Cholesky
// factor's last row, once that has settled).
function mlColour(R) {
  const n = 3 * R.length, L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = R[i - j] || 0;
    for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
  }
  return Array.from({ length: R.length }, (_, i) => L[n - 1][n - 1 - i]);
}

// The solver's response to a 10 ps symbol, turned into the response to one symbol
// at another rate. The link is linear and the trace does not change, so the saved
// pulses add up to its step response, and a symbol is one step up and one down.
const mlSteps = new Map();
function mlPulse(d, loss, gbd) {
  if (!mlSteps.has(loss)) {
    const step = d.at(loss).pulses[0].slice();
    for (let i = d.osr; i < step.length; i++) step[i] += step[i - d.osr];
    mlSteps.set(loss, step);
  }
  const step = mlSteps.get(loss), T = 1e-9 / gbd / d.ui * d.osr;
  const at = i => {                      // samples after the symbol starts
    const u = i + d.lead_ui * d.osr, j = Math.floor(u);
    return u <= 0 ? 0 : step[j] + (step[j + 1] - step[j]) * (u - j);
  };
  return t => at(t * T) - at((t - 1) * T);      // t in symbols
}

// The receive FFE that shapes one symbol into 1, g1, g2, ... with the least error.
// `keep` is the first post-cursor to leave, or how many post-cursors to leave
// free, as a DFE or MLSD can take whatever falls there.
function mlShape(d, { loss, gbd, keep, ffe = ML_FFE, pre = ML_PRE }) {
  const R = d.noise(1, 1e-9 / gbd), pulse = mlPulse(d, loss, gbd), power = 5 / 36;
  const free = typeof keep === "number" ? keep : 0, fixed = typeof keep === "number" ? [] : keep;
  const span = 60, phases = 12, n = ffe + free;
  let best = null;
  for (let p = 0; p < phases; p++) {
    // H(m): the sample m symbols after the one that was sent
    const h = Float64Array.from({ length: span + ffe }, (_, i) => pulse(i - ffe + p / phases)), H = m => h[m + ffe] || 0;
    const A = Array.from({ length: n }, () => Array(n).fill(0)), to = Array(n).fill(0);
    for (let i = 0; i < ffe; i++) {
      for (let j = 0; j <= i; j++) {
        let s = 0;
        for (let m = -ffe; m < span; m++) s += H(m) * H(m + i - j);
        A[i][j] = A[j][i] = power * s + R[i - j];
      }
      const hit = l => power * H(l - i + pre);         // tap i sees symbol k - l at this strength
      to[i] = hit(0) + fixed.reduce((s, g, l) => s + g * hit(l + 1), 0);
      for (let l = 0; l < free; l++) A[i][ffe + l] = A[ffe + l][i] = -hit(l + 1);
    }
    for (let l = 0; l < free; l++) A[ffe + l][ffe + l] = power;
    const w = eqSolve(A, to), error = power * (1 + fixed.reduce((s, g) => s + g * g, 0)) - eqDot(w, to);
    if (!best || error < best.error) best = { error, w: w.slice(0, ffe), g: free ? w.slice(ffe) : fixed, phase: p / phases };
  }
  // what one symbol becomes, from `ffe` symbols early. The trace's skin effect leaves a tail of hundreds of symbols.
  const { w, phase } = best, h = Float64Array.from({ length: ML_TAIL + 3 * ffe }, (_, i) => pulse(i - 2 * ffe + phase));
  const f = Array.from({ length: ML_TAIL + ffe }, (_, m) => w.reduce((s, x, i) => s + x * h[m - i + pre + ffe], 0));
  const colour = mlColour(R), v = Array(ffe + colour.length - 1).fill(0);
  w.forEach((x, i) => colour.forEach((c, j) => { v[i + j] += x * c; }));
  return { ...best, f, at0: ffe, v, sigma: Math.hypot(...v) };
}

// One noisy, equalized sample per symbol, scaled so that the symbols are 0 to 3.
function mlSamples({ f, at0, v }) {
  const { sent, white } = mlDraws(), z = new Float32Array(ML_N), main = f[at0];
  const add = (from, taps, late, least) => {     // z[k] += taps[i] * from[k - i + late], around the end
    let kept = 0;
    taps.forEach((x, i) => {
      if (Math.abs(x) < least) return;
      const lag = i - late;
      kept += x;
      for (let k = Math.max(0, lag), end = Math.min(ML_N, ML_N + lag); k < end; k++) z[k] += x * from[k - lag];
      for (let k = 0; k < lag; k++) z[k] += x * from[ML_N + k - lag];
      for (let k = ML_N + lag; k < ML_N; k++) z[k] += x * from[k - lag - ML_N];
    });
    return kept;
  };
  const kept = add(sent, f.map(x => x / main), at0, 5e-4);
  add(white, v.map(x => x * 3 / main), 0, 1e-3 * Math.hypot(...v) * 3 / main);
  return { z, off: (kept - 1) * 1.5 };           // the average residual ISI only shifts the levels
}
const mlSlice = x => x < .5 ? 0 : x < 1.5 ? 1 : x < 2.5 ? 2 : 3;

// Decide each symbol from its own sample, after taking away the tails (`g`) of
// the symbols decided before it. `told` hands it the right ones instead.
function mlFeedback({ z, off }, g, told) {
  const out = new Uint8Array(ML_N), fixed = off - g.reduce((s, x) => s + x * 1.5, 0), n = g.length, past = told || out;
  for (let k = 0; k < ML_N; k++) {
    let x = z[k] - fixed;
    for (let i = 0; i < n; i++) x -= g[i] * (k > i ? past[k - 1 - i] : 1.5);
    out[k] = mlSlice(x);
  }
  return out;
}

// The sequence whose predicted samples lie closest to the ones received (Viterbi).
// A state is the last g.length symbols, the newest in the lowest two bits.
function mlSequence({ z, off }, g) {
  const L = g.length, S = 4 ** L, high = S / 4, came = new Uint8Array(ML_N * S);
  const fixed = off - g.reduce((s, x) => s + x * 1.5, 0);
  let cost = new Float64Array(S), next = new Float64Array(S);
  const echo = Float64Array.from({ length: S }, (_, s) => g.reduce((t, x, i) => t + x * (s >> 2 * i & 3), 0));
  for (let k = 0; k < ML_N; k++) {
    const r = z[k] - fixed;
    let least = Infinity;
    for (let s = 0; s < S; s++) {        // new state s: newest symbol s & 3, older ones from state p
      const b = s & 3, from = s >> 2, miss = r - b;
      let low = Infinity, pick = 0;
      for (let o = 0; o < 4; o++) {      // the symbol that drops out of the memory
        const p = from + o * high, e = miss - echo[p], c = cost[p] + e * e;
        if (c < low) { low = c; pick = o; }
      }
      next[s] = low;
      came[k * S + s] = pick;
      if (low < least) least = low;
    }
    for (let s = 0; s < S; s++) next[s] -= least;
    [cost, next] = [next, cost];
  }
  const out = new Uint8Array(ML_N);
  let s = cost.indexOf(Math.min(...cost));
  for (let k = ML_N - 1; k >= 0; k--) { out[k] = s & 3; s = (s >> 2) + came[k * S + s] * high; }
  return out;
}

const mlGray = [0, 1, 3, 2];
function mlCount(out) {
  const { sent } = mlDraws(), runs = [];
  let bits = 0, wrong = 0, last = -9, run = 0;
  for (let k = 64; k < ML_N - 64; k++) {
    if (out[k] === sent[k]) continue;
    const x = mlGray[out[k]] ^ mlGray[sent[k]];
    bits += (x & 1) + (x >> 1);
    wrong++;
    if (k - last > 1 && run) { runs.push(run); run = 0; }
    run++; last = k;
  }
  if (run) runs.push(run);
  return { ber: bits / 2 / (ML_N - 128), wrong, runs };
}

// ---------------- designs ----------------
const ML_FEC = 2.4e-4;                   // bit error rate that KP4 error correction can clean up
const ML_FAST = 100, ML_FASTER = 110;    // symbol rates of the middle chapters [GBd]
const ML_REACH = { ffe: 82.5, dfe: 92.5, mlsd: 102.5 };     // fastest passing rate on the 35 dB trace (tests/mlsd-lab.test.cjs)
const ML_NAMES = { ffe: "FFE alone", dfe: "FFE + DFE", mlsd: "FFE + MLSD" };
const mlRuns = new Map();
let mlData = null;                       // unpacked responses, loaded once

// Around one mistake: what was sent, and the paths the DFE and the MLSD chose.
// Prefers a short run of DFE errors that the MLSD avoids.
function mlMoment({ z, off }, g, paths) {
  const { sent } = mlDraws(), { ffe, dfe, mlsd } = paths, n = 14, main = ffe || dfe, usual = k => main[k] === sent[k];
  let at = -1, score = 0;
  for (let k = 100; k < ML_N - 100 && score < 4; k++) {
    if (usual(k)) continue;
    let end = k;
    while (!usual(end + 1)) end++;
    const alone = [6, 7, 8, 9].every(i => usual(k + i)), fixed = !mlsd || Array.from({ length: n }, (_, i) => k - 4 + i).every(i => mlsd[i] === sent[i]);
    const s = !alone || !fixed ? .5 : Math.min(4, 1 + end - k);
    if (s > score) { score = s; at = k; }
    k = end;
  }
  const from = Math.max(at, 104) - 4, cut = v => v && [...v.slice(from, from + n)];
  const fixed = off - g.reduce((s, x) => s + x * 1.5, 0);
  const miss = v => { let s = 0; for (let k = from; k < from + n; k++) s += (z[k] - fixed - v[k] - g.reduce((t, x, i) => t + x * v[k - 1 - i], 0)) ** 2; return s; };
  return { sent: cut(sent), ffe: cut(ffe), dfe: cut(dfe), mlsd: cut(mlsd), miss: mlsd && at > 0 && { dfe: miss(dfe), mlsd: miss(mlsd) } };
}

// Decide every symbol of one design and count its errors. `keep` is the share of
// a symbol left on the next one, or null for whatever suits the detector best.
// With no detector named, it is the simplest that passes.
function mlRun(values) {
  const { loss, gbd, keep, memory, detector } = values;
  if (!detector) {
    const all = mlAll(values);
    return all.find(r => r.ber <= ML_FEC) || all[2];
  }
  const key = [loss, gbd, keep, memory, detector].join();
  if (mlRuns.has(key)) return mlRuns.get(key);
  const shape = mlShape(mlData, { loss, gbd, keep: keep !== null ? [keep] : detector === "ffe" ? [] : memory });
  const { f, at0 } = shape, main = f[at0], { sent } = mlDraws(), x = mlSamples(shape);
  const g = detector === "ffe" ? [] : Array.from({ length: keep === null ? memory : 1 }, (_, i) => f[at0 + 1 + i] / main);
  const paths = detector === "ffe" ? { ffe: mlFeedback(x, []) } : { dfe: mlFeedback(x, g) };
  if (detector === "mlsd") paths.mlsd = mlSequence(x, g);
  const out = paths[detector], { ber, wrong, runs } = mlCount(out);
  // samples for the picture: 4,000 of all, and up to 300 that were decided wrongly
  const shift = x.off - g.reduce((s, v) => s + v * 1.5, 0), clear = k => [sent[k - 1], x.z[k] - shift - g.slice(1).reduce((s, v, i) => s + v * sent[k - 2 - i], 0)];
  const some = Array.from({ length: 4000 }, (_, k) => clear(k + 100)), bad = [];
  for (let k = 100; k < ML_N - 100 && bad.length < 300; k++) if (out[k] !== sent[k]) bad.push(clear(k));
  const rest = f.reduce((s, v, i) => s + (i < at0 || i > at0 + g.length ? (v / main) ** 2 : 0), 0);
  const r = { loss, gbd, keep, memory, detector, g, ber, wrong, run: runs.length ? labMean(runs) : 0,
    noise: 3 * shape.sigma / main, isi: Math.sqrt(1.25 * rest), v: shape.v.map(v => 3 * v / main), w: shape.w.map(v => v / main), some, bad, moment: mlMoment(x, g, paths),
    told: detector === "dfe" ? mlCount(mlFeedback(x, g, sent)).ber : null };
  mlRuns.set(key, r);
  return r;
}
const mlAll = values => ["ffe", "dfe", "mlsd"].map(detector => mlRun({ ...values, detector }));
const mlBer = r => r.ber ? eqBer(r.ber) : "under " + eqBer(1 / (2 * ML_N));
const mlWork = r => r.detector === "mlsd" ? 4 ** (r.g.length + 1) : 3;

// ---------------- theory ----------------
// What the formulas in the lesson predict for a design, with levels one apart.
// Residual ISI counts as noise. `sigma` is the rms of both.
function mlTheory(r) {
  const sigma = Math.hypot(r.noise, r.isi), one = .75 * eqTail(.5 / sigma), a = r.g[0] || 0;
  // autocorrelation of the noise at the FFE's output
  const R = m => r.v.reduce((s, x, i) => s + x * (r.v[i + m] || 0), 0) + (m ? 0 : r.isi ** 2);
  // after a decision error, one threshold is `a` closer and the other `a` further
  const wrong = (by, s) => .75 * (eqTail((.5 - by) / s) + eqTail((.5 + by) / s)), again = wrong(a, sigma);
  // the noise sample that starts a burst is past half a level, and the next one leans the other way by `lean` on average
  const rho = R(1) / R(0), lean = -rho * sigma * Math.exp(-1 / 8 / sigma ** 2) / Math.sqrt(2 * Math.PI) / eqTail(.5 / sigma);
  const second = wrong(a + lean, sigma * Math.sqrt(1 - rho * rho)), burst = 1 + second / (1 - again);
  // error events: n symbols in a row wrong by one level, with alternating signs
  const events = Array.from({ length: 12 }, (_, i) => {
    const n = i + 1, e = k => k < 0 || k >= n ? 0 : k % 2 ? -1 : 1;
    const delta = Array.from({ length: n + r.g.length }, (_, k) => e(k) + r.g.reduce((s, x, j) => s + x * e(k - 1 - j), 0));
    const power = delta.reduce((s, x, p) => s + delta.reduce((t, y, q) => t + x * y * R(Math.abs(p - q)), 0), 0), d2 = eqDot(delta, delta);
    return { n, d2, arg: d2 / 2 / Math.sqrt(power) };
  });
  return { sigma, one, again, rho, lean, second, burst, dfe: one * burst, events, mlsd: events.reduce((s, { n, arg }) => s + n * .75 ** n * eqTail(arg), 0) };
}
// The argument of Q that gives the FEC limit for independent errors.
const mlNeed = () => {
  let a = 0, b = 6;
  for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (.75 * eqTail(m) > ML_FEC) a = m; else b = m; }
  return b;
};
const mlTex = b => { const [m, e] = b.toExponential(1).split("e"); return `${m}\\times10^{${+e}}`; };
const mlNum = (x, digits = 2) => x.toFixed(digits);
const mlCounted = r => `<p>Counted: <b>${mlBer(r)}</b>.</p>`;

const ML_START = { loss: 35, gbd: ML_FAST, keep: 0, memory: 1, detector: "dfe" };
const ML_CHAPTERS = [
  {
    name: "Noise enhancement", start: { ...ML_START, gbd: 70, detector: "ffe" }, knobs: ["gbd"],
    text: `A modern long link: PAM4 over a trace that loses 35 dB at 50 GHz, the Nyquist frequency of ${ML_FAST} GBd. That is 200 Gb/s on one lane. A ${ML_FFE}-tap receive FFE removes nearly all of the intersymbol
      interference (ISI), and a slicer decides each symbol from its own sample. Forward error correction (FEC) can clean up a bit error rate of ${eqBer(ML_FEC)}, but no more.`,
    math({ now: r }) {
      const t = mlTheory(r);
      return String.raw`<p>The channel's pulse response $h_m$ spreads each symbol $a_k\in\{0,1,2,3\}$ over its neighbours, and the receiver adds noise $n_k$. The FFE weights the samples:</p>
        $$r_k=\sum_m h_m\,a_{k-m}+n_k$$
        $$z_k=\sum_i w_i\,r_{k-i}\approx a_k+\eta_k$$
        <p>To do that it inverts the channel, $W(f)\approx1/H(f)$. Where the channel attenuates, the noise is amplified:</p>
        $$\sigma_\eta^2=\int S_n(f)\,\lvert W(f)\rvert^2\,df$$
        <p>A decision is wrong when $\eta_k$ carries the sample past a threshold, half a level away. $Q$ is the chance of that for one threshold, with $\sigma$ the rms of noise and residual ISI in level spacings.
          The two inner levels have two thresholds and the outer two have one, so 1.5 on average. A slip to the next level gets one of the symbol's two bits wrong (Gray coding), and $1.5/2=\tfrac34$:</p>
        $$P_b\approx\tfrac34\,Q\!\left(\frac{1}{2\sigma}\right)$$
        $$\sigma=${mlNum(t.sigma, 3)}\;\Rightarrow\;P_b\approx${mlTex(t.one)}$$ ${mlCounted(r)}`;
    },
    ask: `Raise the symbol rate to ${ML_FAST} GBd, where the link fails. What limits it?`,
    answers: [
      ["Residual ISI", ({ now: r }) => `There is some, ${eqShare(r.isi)} of the level spacing rms. Noise is ${eqShare(r.noise)}.`],
      ["More noise at the receiver input", () => "The front end did not change, so the noise variance of each input sample is the same at every rate."],
      ["Noise enhancement in the FFE", ({ now: r }) => `Yes. A higher rate moves the Nyquist frequency to where the trace loses more, so the FFE needs more gain there. The noise after it is now
        ${eqShare(r.noise)} of the level spacing, against ${eqShare(mlRun({ ...r, gbd: 70 }).noise)} at 70 GBd. More taps would not bring it down.`, true],
    ],
    goal: s => [s.answered && s.now.gbd >= ML_FAST, s.answered && s.now.gbd < ML_FAST ? `Yes, noise enhancement. Now raise the rate to ${ML_FAST} GBd to see it at work.` : ""],
  },
  {
    name: "Partial response", start: { ...ML_START }, knobs: ["keep"],
    text: `Inverting the channel completely is what enhances the noise, so invert it only in part. The FFE can leave a chosen first post-cursor α, and a one-tap decision-feedback
      equalizer (DFE) subtracts it with the symbol just decided. The feedback carries no noise.`,
    math({ now: r }) {
      const t = mlTheory(r), a = r.keep, less = a > 0 && a < 1 ? String.raw`, so the FFE needs $20\log_{10}\frac{1}{1-\alpha}=${mlNum(-20 * Math.log10(1 - a), 1)}$ dB less gain` : "";
      return String.raw`<p>The FFE now aims for the partial response $G(D)=1+\alpha D$ instead of 1:</p>
        $$W(f)\approx\frac{1+\alpha e^{-j2\pi fT}}{H(f)}$$
        <p>At the Nyquist frequency $f=1/2T$, where the channel loses most, the numerator is $1-\alpha$${less}.</p>
        <h4>How the FFE's taps are found</h4>
        <p><b>1. What one symbol becomes.</b> Tap $w_i$ adds a copy of the pulse response, $i$ symbols late. Put those copies side by side as the columns of a matrix $\mathbf H$. One symbol then leaves the FFE as $\mathbf H\mathbf w$. It should be $\mathbf g$: 1 in its own place, $\alpha$ one symbol later and zero elsewhere.</p>
        $$\mathbf H\mathbf w\approx\mathbf g=[\dots,0,1,\alpha,0,\dots]^{\mathsf T}$$
        <p><b>2. What goes wrong.</b> Whatever $\mathbf H\mathbf w$ misses is residual ISI, and random symbols of variance $\sigma_a^2$ multiply it. The taps also pass noise. $\mathbf R_n$ holds its correlation from one sample to the next. The mean squared error is the sum:</p>
        $$J=\underbrace{\sigma_a^2\lVert\mathbf H\mathbf w-\mathbf g\rVert^2}_{\text{residual ISI}}+\underbrace{\mathbf w^{\mathsf T}\mathbf R_n\mathbf w}_{\text{noise}}$$
        <p>Larger taps can shrink the first term, but the second one grows. At the best compromise here, the ISI is ${mlNum(r.isi, 3)} rms and the noise ${mlNum(r.noise, 3)}, in level spacings.</p>
        <p><b>3. The lowest point.</b> $J$ is quadratic in the taps, so it is a bowl with one lowest point. There, a small change of any tap makes no difference: the slope is zero.</p>
        $$\frac{\partial J}{\partial\mathbf w}=2\sigma_a^2\mathbf H^{\mathsf T}(\mathbf H\mathbf w-\mathbf g)+2\mathbf R_n\mathbf w=0$$
        <p><b>4. Solve for the taps.</b> Collect the terms with $\mathbf w$ on one side. That leaves ${ML_FFE} linear equations for ${ML_FFE} taps:</p>
        $$\left(\sigma_a^2\mathbf H^{\mathsf T}\mathbf H+\mathbf R_n\right)\mathbf w=\sigma_a^2\mathbf H^{\mathsf T}\mathbf g$$
        <p>Without noise, $\mathbf R_n=0$ and the taps come as close as they can to inverting the channel. The noise term holds back the gain at frequencies where little signal arrives. A real receiver gets to the same taps by adapting them in small steps (LMS).</p>
        <h4>What the DFE does</h4>
        <p>It takes the post-cursor away:</p>
        $$\begin{aligned}y_k&=z_k-\alpha\,\hat a_{k-1}\\&=a_k+\alpha\,(a_{k-1}-\hat a_{k-1})+\eta_k\end{aligned}$$
        <p>While the previous decision is right, only the noise is left:</p>
        $$P_b\approx\tfrac34\,Q\!\left(\frac{1}{2\cdot${mlNum(t.sigma, 3)}}\right)=${mlTex(t.one)}$$ ${mlCounted(r)}
        ${r.ber > 1.3 * t.one ? "<p>The difference is error propagation, the next chapter.</p>" : ""}`;
    },
    ask: "Cut the bit error rate to a quarter.",
    goal({ now: r }) {
      const none = mlRun(ML_START);
      if (r.ber <= none.ber / 4) return [true, `${mlBer(r)}, from ${mlBer(none)}. Noise fell from ${eqShare(none.noise)} to ${eqShare(r.noise)} of the level spacing, because the
        FFE has less high-frequency gain. But the FEC limit is ${eqBer(ML_FEC)}, and this is about as good as a DFE gets here.`];
      return [false, !r.keep ? "" : r.keep < .5 ? `${mlBer(r)}. Noise is down to ${eqShare(r.noise)}.`
        : `${mlBer(r)}. Noise is ${eqShare(r.noise)}, still lower than with no post-cursor, but the errors are rising again.`];
    },
  },
  {
    name: "Error propagation", start: { ...ML_START, keep: .4 }, knobs: ["keep"],
    text: "Something other than noise limits the DFE. The picture on the right follows it around a decision error.",
    math({ now: r }) {
      const t = mlTheory(r);
      return String.raw`<p>Let $e_k=a_k-\hat a_k$. A decision error stays in the feedback:</p>
        $$y_k=a_k+\alpha\,e_{k-1}+\eta_k$$
        <p><b>1. One error makes the next likely.</b> After $e_{k-1}=\pm1$, one threshold margin shrinks from $\tfrac12$ to $\tfrac12-\alpha$ and the other grows. Averaged over the four levels, the next decision is wrong too with probability</p>
        $$\begin{aligned}p&=\tfrac34\left[Q\!\left(\frac{\frac12-\alpha}{\sigma}\right)+Q\!\left(\frac{\frac12+\alpha}{\sigma}\right)\right]\\&=${mlNum(t.again)}\end{aligned}$$
        <p><b>2. The second is likelier still.</b> A burst starts with a large noise sample. The FFE makes neighbouring noise samples alternate in sign: their correlation is $\rho=${mlNum(t.rho)}$. So the next one leans further the wrong way, by $c=${mlNum(t.lean)}$ on average, and with less spread, $\sigma'=\sigma\sqrt{1-\rho^2}$:</p>
        $$\begin{aligned}p_1&\approx\tfrac34\left[Q\!\left(\frac{\frac12-\alpha-c}{\sigma'}\right)+Q\!\left(\frac{\frac12+\alpha+c}{\sigma'}\right)\right]\\&=${mlNum(t.second)}\end{aligned}$$
        <p><b>3. The length of a burst.</b> After the first error there is a second with probability $p_1$, a third with $p_1p$, a fourth with $p_1p^2$ and so on. The mean length is the sum:</p>
        $$\begin{aligned}\bar L&\approx1+p_1(1+p+p^2+\dots)\\&=1+\frac{p_1}{1-p}=${mlNum(t.burst, 1)}\end{aligned}$$
        <p><b>4. The bit error rate.</b> Every error that noise starts becomes $\bar L$ errors:</p>
        $$P_b\approx\bar L\cdot\tfrac34\,Q\!\left(\frac{1}{2\sigma}\right)=${mlTex(t.dfe)}$$
        <p>Counted: <b>${mlBer(r)}</b>, with a mean burst of ${r.run.toFixed(1)}. As $\alpha\to1$, both probabilities go to $\tfrac34$ and $\bar L$ to 4.</p>`;
    },
    ask: "Leave a post-cursor of 100%. Why are there so many errors?",
    answers: [
      ["There is more noise", ({ now: r }) => `There is less. Noise is ${eqShare(r.noise)} of the level spacing here, and ${eqShare(mlRun(ML_START).noise)} with no post-cursor.`],
      ["Decision errors propagate", ({ now: r }) => `Yes. After a wrong decision the DFE subtracts the wrong amount, which shifts the next sample by up to
        ${labPct(r.g[0])} of a level. A burst is ${r.run.toFixed(1)} symbols long on average. With ideal feedback the bit error rate would be ${eqBer(r.told)} instead of ${mlBer(r)}.`, true],
      ["The ISI closes the eyes", () => "It would for a plain slicer, but the DFE subtracts it before deciding."],
    ],
    goal: s => [s.answered && s.now.keep === 1, s.answered && s.now.keep < 1 ? "Yes, decision errors propagate. Raise the post-cursor to 100% to see it at its worst." : ""],
  },
  {
    name: "Sequence detection", start: { ...ML_START, keep: .4 }, knobs: ["detector", "keep"],
    text: `The DFE cancels the post-cursor and discards its energy. But that energy is signal: each symbol appears in two samples. Maximum-likelihood
      sequence detection (MLSD) uses both, by choosing the whole sequence that fits the samples best.`,
    math({ now: r }) {
      const t = mlTheory(r), a = r.g[0], [one, two] = t.events;
      return String.raw`<p>In white Gaussian noise, the most likely sequence is the one at the least squared distance:</p>
        $$\hat{\mathbf a}=\arg\min_{\mathbf a}\sum_k\left(z_k-a_k-\alpha\,a_{k-1}\right)^2$$
        <p>The Viterbi algorithm finds it one symbol at a time. For each last symbol $s$ it keeps the best path and its metric:</p>
        $$\Gamma_k(s)=\min_{s'}\left[\Gamma_{k-1}(s')+(z_k-s-\alpha s')^2\right]$$
        <h4>How often it is wrong</h4>
        <p><b>1. Which sequences get confused.</b> Those with nearly the same samples. If $L$ symbols in a row are wrong by one level, with alternating signs, each error hides part of the one before it. The samples then differ by</p>
        $$\boldsymbol\delta_L=[1,\;\underbrace{-(1-\alpha),\;(1-\alpha),\;\dots}_{L-1},\;\pm\alpha]$$
        <p><b>2. How far apart they are.</b> Add up the squares:</p>
        $$d_L^2=\lVert\boldsymbol\delta_L\rVert^2=1+(L-1)(1-\alpha)^2+\alpha^2$$
        $$d_1^2=${mlNum(one.d2)},\qquad d_2^2=${mlNum(two.d2)}$$
        <p>A DFE decides on one sample, with $d^2=1$, so MLSD gains up to $10\log_{10}(1+\alpha^2)=${mlNum(10 * Math.log10(1 + a * a), 1)}$ dB. As $\alpha\to1$, long events are no further away than short ones, which costs some of that.</p>
        <p><b>3. When noise confuses them.</b> The detector takes the wrong sequence if the noise carries the samples more than halfway to it, a distance $d_L/2$. Only the noise along $\boldsymbol\delta_L$ counts. Its rms is</p>
        $$\sigma_L=\frac{\sqrt{\boldsymbol\delta_L^{\mathsf T}\mathbf R_\eta\boldsymbol\delta_L}}{d_L}$$
        <p>$\mathbf R_\eta$ is the correlation of the noise from sample to sample, which comes from the FFE. If there were none, $\sigma_L$ would be $\sigma$. The chance is then $Q(d_L/2\sigma_L)$, with</p>
        $$\frac{d_1}{2\sigma_1}=${mlNum(one.arg)},\qquad\frac{d_2}{2\sigma_2}=${mlNum(two.arg)}$$
        <p><b>4. Add up all lengths.</b> In 3 cases out of 4 a symbol has a level to move to in a given direction, so $L$ in a row can with probability $(\tfrac34)^L$. The signs can start either way (2), and each of the $L$ symbols gets one of its two bits wrong ($L/2$). Together that is a factor $L$:</p>
        $$P_b\approx\sum_{L\ge1}L\left(\tfrac34\right)^{\!L}Q\!\left(\frac{d_L}{2\sigma_L}\right)$$
        $$\begin{aligned}P_{b,\text{DFE}}&\approx${mlTex(t.dfe)}\\P_{b,\text{MLSD}}&\approx${mlTex(t.mlsd)}\end{aligned}$$
        <p>Counted with the ${r.detector === "mlsd" ? "MLSD" : "DFE"}: <b>${mlBer(r)}</b>.</p>`;
    },
    ask: `Bring the link back below the FEC limit, a bit error rate of ${eqBer(ML_FEC)}.`,
    goal({ now: r }) {
      if (r.detector !== "mlsd") return [false, r.keep === .4 ? "" : "No post-cursor makes the DFE pass."];
      const dfe = mlRun({ ...r, detector: "dfe" });
      if (r.ber <= ML_FEC) return [true, `${mlBer(r)}, against ${mlBer(dfe)} for the DFE, from exactly the same samples. MLSD does not commit to a symbol until later samples have
        confirmed it, so errors rarely propagate. It need not try every sequence: 4 states and 16 branch metrics per symbol are enough.`];
      return [false, `${mlBer(r)}. With a small post-cursor there is little extra energy to collect. Leave more.`];
    },
  },
  {
    name: "Channel memory", start: { ...ML_START, gbd: ML_FASTER, keep: null, detector: "mlsd" }, knobs: ["memory"],
    text: `Now ${ML_FASTER} GBd. From here on the partial response is optimized together with the FFE. With more memory, MLSD can use more post-cursors,
      and the FFE has less to invert. But every symbol of memory multiplies the work by four.`,
    math({ now: r }) {
      const t = mlTheory(r), M = r.g.length;
      return String.raw`<p>With memory $M$ the target is $G(D)=1+g_1D+\dots+g_MD^M$. The FFE and the target are solved together:</p>
        $$\min_{\mathbf w,\,\mathbf g}\;E\!\left[\Big(z_k-a_k-\sum_{i=1}^{M}g_i\,a_{k-i}\Big)^{\!2}\right]$$
        <p>The taps follow as in step 2. For the target, zero slope means that each $g_i$ equals the post-cursor the FFE leaves there, so none of it counts as an error:</p>
        $$${r.g.map((g, i) => `g_${i + 1}=${mlNum(g)}`).join(",\\;")}$$
        $$\sigma=${mlNum(t.sigma, 3)}$$
        <p>A state is the last $M$ symbols, and each state has 4 ways on:</p>
        $$\begin{aligned}\text{states}&=4^M=${4 ** M}\\\text{branch metrics}&=4^{M+1}=${4 ** (M + 1)}\end{aligned}$$
        <p>Every post-cursor adds to the distance:</p>
        $$d^2=\sum_k\Big(e_k+\sum_{i=1}^{M}g_i\,e_{k-i}\Big)^{\!2}$$
        $$d_1^2=${mlNum(t.events[0].d2)},\qquad d_2^2=${mlNum(t.events[1].d2)}$$
        $$P_b\approx${mlTex(t.mlsd)}$$ ${mlCounted(r)}`;
    },
    ask: "Pass again with the least work.",
    goal({ now: r }) {
      const [one, two, three] = [1, 2, 3].map(memory => mlRun({ ...r, memory }));
      if (r.memory === 1) return [false, ""];
      if (r.memory === 3) return [false, `${mlBer(three)}, against ${mlBer(two)} with two symbols. That is four times the work for almost nothing.`];
      return [true, `${mlBer(two)}, against ${mlBer(one)} with one symbol, for ${mlWork(two)} branch metrics per symbol instead of ${mlWork(one)}. The FFE can now leave a second post-cursor of
        ${labPct(two.g[1])} too, so noise drops from ${eqShare(one.noise)} to ${eqShare(two.noise)}. A third would take ${mlWork(three)} and only reach ${mlBer(three)}, because the third post-cursor is small.`];
    },
  },
  {
    name: "When is it worth it?", start: { ...ML_START, loss: 20, keep: null, detector: null }, knobs: ["loss", "gbd"],
    text: `MLSD costs power on every symbol and adds latency, so use it only where something simpler fails. The table counts the errors of all three
      receivers on the same link, and the pictures show the simplest one that passes.`,
    math({ values }) {
      const [ffe, dfe, mlsd] = mlAll(values).map(mlTheory), least = mlsd.events.reduce((a, b) => b.arg < a.arg ? b : a);
      return String.raw`<p>Each receiver turns the same channel into an argument of $Q$. The FEC limit asks for</p>
        $$\tfrac34\,Q(x)\le${mlTex(ML_FEC)}\;\Rightarrow\;x\ge${mlNum(mlNeed())}$$
        $$\begin{aligned}x_\text{FFE}&=\frac{1}{2\sigma_\text{FFE}}=${mlNum(.5 / ffe.sigma)}\\[4pt]x_\text{DFE}&=\frac{1}{2\sigma_\text{DFE}}=${mlNum(.5 / dfe.sigma)}\\[4pt]x_\text{MLSD}&=\min_L\frac{d_L}{2\sigma_L}=${mlNum(least.arg)}\end{aligned}$$
        <p>These hold for one error event. The DFE's bursts multiply its errors by $\bar L=${mlNum(dfe.burst, 1)}$, and MLSD adds up events of several lengths, so both need a little more.</p>`;
    },
    ask: "Find a link for each receiver.",
    spec: s => [["ffe", "The FFE alone is enough"], ["dfe", "It takes the DFE"], ["mlsd", "Only MLSD passes"]].map(([detector, what]) => {
      const r = [...s.tried].find(x => x.detector === detector && x.ber <= ML_FEC);
      return [!!r, what, r ? `${r.loss} dB, ${r.gbd} GBd` : "–"];
    }),
    goal(s) {
      if (this.spec(s).every(x => x[0])) return [true, `On the 35 dB trace the FFE alone reaches ${ML_REACH.ffe} GBd, the DFE ${ML_REACH.dfe} and MLSD ${ML_REACH.mlsd}. That gain comes from
        computation alone, with the same trace, driver and noise. It is why receivers for the longest links use MLSD, and why short ones leave it switched off.`];
      if (s.now.loss <= 25) return [false, `Trivial: ${s.now.loss} dB is easy for any of them. Find harder links.`];
      return [false, s.now.ber > ML_FEC ? "Too hard for all three." : `The simplest that passes here: ${ML_NAMES[s.now.detector]}.`];
    },
  },
];

// Example 13 with this link, whose `parts` make it as fast. It has no MLSD block, so the DFE stands in for it.
const mlDesign = (d, r) => ({ loss: r.loss, gbd: r.gbd, post: 0, peaking: 0, ffe: ML_FFE, dfe: r.detector === "ffe" ? 0 : 1,
  noise_rms: Math.sqrt(d.noise(1)[0]), parts: { PAT1: d.circuit.PAT1, CH1: d.circuit.CH1, EQ1: d.circuit.EQ1 } });

// ---------------- plots ----------------
// Each sample against the symbol before it, with what the detector compares it to.
function mlDrawSamples(canvas, r) {
  const ratio = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  canvas.width = Math.round(W * ratio);
  canvas.height = Math.round(H * ratio);
  const c = canvas.getContext("2d"), g = r.g[0] || 0, lo = -.8, hi = 3.8 + 3 * g;
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  const X = p => 34 + (p + .5) / 4 * (W - 44), Y = v => H - 34 - (v - lo) / (hi - lo) * (H - 44), wide = (W - 44) / 4 * .38;
  const rand = mlRandom(5), dots = (list, style, size) => {
    c.fillStyle = style;
    for (const [p, v] of list) c.fillRect(X(p) + (2 * rand() - 1) * wide - size / 2, Y(v) - size / 2, size, size);
  };
  dots(r.some, "rgba(110,203,245,.5)", 1.6);
  dots(r.bad, "rgba(248,113,113,.9)", 2.2);
  c.strokeStyle = r.detector === "mlsd" ? "#f39ac7" : "#fff";
  c.lineWidth = 1.5;
  for (let p = 0; p < 4; p++) for (const v of r.detector === "mlsd" ? [0, 1, 2, 3] : [.5, 1.5, 2.5]) {
    c.beginPath();
    c.moveTo(X(p) - wide * 1.1, Y(v + g * p)); c.lineTo(X(p) + wide * 1.1, Y(v + g * p));
    c.stroke();
  }
  c.fillStyle = "#8a8aa3";
  c.font = "11px -apple-system, 'Segoe UI', sans-serif";
  c.textAlign = "center";
  for (let p = 0; p < 4; p++) c.fillText(p, X(p), H - 20);
  c.fillText("Previous symbol", W / 2 + 17, H - 5);
  c.save(); c.translate(14, H / 2 - 12); c.rotate(-Math.PI / 2); c.fillText("Sample", 0, 0); c.restore();
}

// The paths through the four levels around one mistake.
function mlDrawPaths(svg, { moment: m }) {
  const X = i => 34 + i * 32, Y = v => 170 - v * 48, line = v => v.map((s, i) => `${i ? "L" : "M"}${X(i)} ${Y(s)}`).join("");
  const other = v => v && v.map((s, i) => s === m.sent[i] ? "" : `<circle class="ml-bad" cx="${X(i)}" cy="${Y(s)}" r="6"/>`).join("");
  svg.innerHTML = [0, 1, 2, 3].map(v => `<text x="14" y="${Y(v) + 4}" text-anchor="middle">${v}</text>` +
      m.sent.map((_, i) => `<circle class="ml-node" cx="${X(i)}" cy="${Y(v)}" r="2.5"/>`).join("")).join("") +
    `<path class="ml-sent" d="${line(m.sent)}"/>` + ["ffe", "dfe", "mlsd"].filter(k => m[k]).map(k => `<path class="ml-${k}" d="${line(m[k])}"/>`).join("") +
    (other(m.mlsd || m.dfe || m.ffe) || "") + `<text x="242" y="192" text-anchor="middle">Symbols, in order</text>` +
    (m.miss ? `<text class="ml-miss" x="242" y="212" text-anchor="middle">Squared distance of the DFE's path: ${m.miss.dfe.toFixed(2)}, of the MLSD's: ${m.miss.mlsd.toFixed(2)}</text>` : "");
}

// Gain of the trace, and of the FFE for the same level spacing at its output.
function mlDrawGains(svg, d, r) {
  const X = f => 44 + f / 60e9 * 436, Y = g => 28 + (40 - g) / 80 * 150, ui = 1e-9 / r.gbd, nyq = r.gbd * 5e8;
  const ffe = w => f => 20 * Math.log10(Math.hypot(...[Math.cos, Math.sin].map(t => w.reduce((s, x, j) => s + x * t(2 * Math.PI * f * j * ui), 0))));
  const plain = mlRun({ ...r, keep: 0, detector: "ffe" }), at0 = ffe(plain.w)(0);
  const line = g => Array.from({ length: 121 }, (_, i) => nyq * i / 120)
    .map((f, i) => (i ? "L" : "M") + X(f).toFixed(1) + " " + Math.max(24, Math.min(180, Y(g(f)))).toFixed(1)).join("");
  svg.innerHTML = `<path class="rl-axis" d="M44 28V178H480M44 ${Y(0)}H480"/>
    ${[40, 20, 0, -20, -40].map(g => `<text x="36" y="${Y(g) + 4}" text-anchor="end">${g < 0 ? "−" + -g : g}</text>`).join("")}
    ${[0, 10, 20, 30, 40, 50, 60].map(f => `<text x="${X(f * 1e9)}" y="195" text-anchor="middle">${f}</text>`).join("")}
    <text x="262" y="212" text-anchor="middle">Frequency (GHz)</text>
    <path class="ml-nyq" d="M${X(nyq)} 28V178"/><text x="${X(nyq)}" y="20" text-anchor="middle">Nyquist</text>
    <path class="ml-trace" d="${line(f => -r.loss * Math.sqrt(f / d.nyq))}"/>
    <path class="ml-plain" d="${line(f => ffe(plain.w)(f) - at0)}"/><path class="ml-now" d="${line(f => ffe(r.w)(f) - at0)}"/>`;
}

// Counted errors of everything tried in this chapter, against its slider.
function mlDrawErrors(svg, runs, now, name, { label, values, show }) {
  const X = v => 74 + (values.indexOf(v) + .5) / values.length * 406, Y = b => 178 - (6 + Math.log10(Math.max(b, 1e-6))) / 5 * 150;
  const marks = values.filter((_, i) => i % Math.ceil(values.length / 7) === 0);
  svg.innerHTML = `<path class="rl-axis" d="M74 28V178H480"/>
    ${[[1e-1, "10⁻¹"], [1e-2, "10⁻²"], [1e-3, "10⁻³"], [1e-4, "10⁻⁴"], [1e-5, "10⁻⁵"], [1e-6, "less"]].map(([b, s]) => `<text x="68" y="${Y(b) + 4}" text-anchor="end">${s}</text>`).join("")}
    ${marks.map(v => `<text x="${X(v)}" y="195" text-anchor="middle">${show(v).replace(" GBd", "")}</text>`).join("")}
    <text x="277" y="212" text-anchor="middle">${label}</text>
    <path class="ml-limit" d="M74 ${Y(ML_FEC)}H480"/>
    ${runs.map(r => `<circle class="ml-${r.detector}${r === now ? " now" : ""}" cx="${X(r[name])}" cy="${Y(r.ber)}" r="${r === now ? 6 : 4}"/>`).join("")}`;
}

function initMlsdLab(openInEditor) {
  let stage = null;
  const knobs = {
    loss: { label: "Trace loss at 50 GHz", show: v => `${v} dB` },
    gbd: { label: "Symbol rate", values: Array.from({ length: 19 }, (_, i) => 70 + 2.5 * i), show: v => `${v} GBd` },
    detector: { label: "Detector", values: ["dfe", "mlsd"], show: v => v ? v.toUpperCase() : "" },
    keep: { label: "First post-cursor α", values: Array.from({ length: 11 }, (_, i) => i / 10), show: v => v ? `${Math.round(100 * v)}%` : "none" },
    memory: { label: "Memory", values: [1, 2, 3], show: v => v === 1 ? "1 symbol" : `${v} symbols` },
  };

  function draw(s, q) {
    const r = s.now, knob = ML_CHAPTERS[s.chapter].knobs.at(-1), stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("Bit error rate", mlBer(r), `counted, ${ML_NAMES[r.detector]}`) +
      stat("Noise after the FFE", eqShare(r.noise), "of the level spacing, rms") +
      stat("Burst length", r.run ? r.run.toFixed(1) : "–", "wrong symbols in a row, on average") +
      stat(r.detector === "mlsd" ? "Branch metrics" : "Comparisons", mlWork(r), "per symbol");
    for (const k of ["ffe", "dfe", "mlsd"]) q(`.ml-paths .k-${k}`).hidden = !r.moment[k];
    q(".ml-lines").textContent = r.detector === "mlsd" ? "expected samples" : "decision thresholds";
    q(".ml-table").hidden = !s.last;
    if (s.last) q(".ml-table table").innerHTML = "<tr><th>Receiver</th><th>Metrics per symbol</th><th>Bit error rate</th></tr>" +
      mlAll({ ...s.values }).map(x => `<tr class="${x.ber <= ML_FEC ? "ok" : ""}"><td>${ML_NAMES[x.detector]}</td><td>${mlWork(x)}</td><td>${mlBer(x)}</td></tr>`).join("");
    mlDrawSamples(q(".ml-samples canvas"), r);
    mlDrawPaths(q(".ml-paths svg"), r);
    mlDrawGains(q(".ml-gains svg"), mlData, r);
    // in the last chapter, all three receivers at every rate tried on this trace
    const tried = [...s.tried], runs = s.last ? tried.filter(x => x.loss === r.loss).flatMap(x => mlAll({ ...s.values, gbd: x.gbd })) : tried;
    const kinds = new Set(runs.map(x => x.detector));
    for (const k of ["ffe", "dfe", "mlsd"]) q(`.ml-errors .k-${k}`).hidden = !kinds.has(k);
    mlDrawErrors(q(".ml-errors svg"), runs, r, knob, knobs[knob]);
  }

  return async () => {
    if (!mlData) {
      const res = await fetch("/mlsd-lab.json");
      if (!res.ok) throw new Error("its saved responses are missing");
      mlData = eqUnpack(await res.json(), ML_NOISE);
    }
    const d = mlData;
    knobs.loss.values = d.losses;
    stage ||= labStage({
      id: "mlsd-lab", title: "Understanding MLSD", chapters: ML_CHAPTERS, knobs, draw, run: mlRun,
      about: `This is example 13's link at ten times its speed, with no transmit FFE and the CTLE at 0 dB. The trace has skin-effect loss, given at 50 GHz, and no reflections. The link is linear, so the photonflux solver's saved response to one symbol gives its
        response at any rate. Every setting decides the same ${ML_N.toLocaleString("en")} random PAM4 symbols with the same Gaussian noise,
        ${(Math.sqrt(d.noise(1)[0]) * 1e3).toFixed(1)} mV rms for a 1 V transmitter, and counts the bit errors. Rates below about ${eqBer(2.5e-5)} rest on fewer than 20 errors, so they are rough.
        The picture of the samples shows 4,000 symbols and up to 300 wrong decisions, so wrong ones look more common than they are.
        That is more than a good front end adds by itself, to stand in for crosstalk and jitter. The FFE's ${ML_FFE} taps minimize the mean squared error, and the timing is ideal. The DFE and MLSD know the post-cursors exactly. MLSD here treats the noise as white.
        The FFE has in fact coloured it, and a noise-predictive detector would gain a little more. MLSD runs the Viterbi algorithm
        with an unlimited traceback, where real ones look back a few tens of symbols. Where a DFE is used, standards also offer precoding, which turns a burst into about two errors.`,
      extra: `<div class="eq-solo ml-table" hidden><table></table></div>`,
      stage: `<dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="ml-samples"><figcaption>Samples, by the previous symbol <i class="k-bad">decided wrongly</i> <i class="k-lines"><span class="ml-lines"></span></i></figcaption><div><canvas></canvas></div></figure>
          <figure class="ml-paths"><figcaption>Around one decision error <i class="k-sent">sent</i> <i class="k-ffe">slicer</i> <i class="k-dfe">DFE</i> <i class="k-mlsd">MLSD</i></figcaption>
            <div><svg viewBox="0 8 470 212" role="img" aria-label="Sent and decided symbols around one decision error"></svg></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="ml-gains"><figcaption>Gain (dB) <i class="g-trace">trace</i> <i class="g-plain">FFE, no post-cursor</i> <i class="g-now">FFE now</i></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Gain of the trace and of the receive FFE against frequency"></svg></figure>
          <figure class="ml-errors"><figcaption>Bit error rate, tried so far <i class="k-ffe">FFE alone</i> <i class="k-dfe">DFE</i> <i class="k-mlsd">MLSD</i> <i class="k-limit">FEC limit</i></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Bit error rate of the settings tried so far"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor(mlDesign(d, now)),
    });
    stage.open();
  };
}
