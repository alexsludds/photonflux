// "Beyond the DFE with MLSD": a full-screen lab, the sequel to
// eq-lab.js on the same link and the same saved solver responses.
//
// The link is linear, so its response to one symbol fixes the sample taken for
// every symbol. Here those samples get noise, a receive FFE that may leave some
// of the smear on purpose, and one of three detectors, which really decide a long
// run of random symbols. Errors are counted, not estimated.
// Needs lab-stage.js and eq-lab.js.

const ML_N = 400000;                     // symbols decided for every design
const ML_FFE = 17, ML_PRE = 3;           // receive FFE taps, and how many look ahead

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

// The solver's response to a 100 ps symbol, turned into the response to one symbol
// at another rate. The link is linear and the trace does not change, so the saved
// pulses add up to its step response, and a symbol is one step up and one down.
const mlSteps = new Map();
function mlPulse(d, loss, gbd) {
  if (!mlSteps.has(loss)) {
    const { pulses: [low, boost] } = d.at(loss), step = Float64Array.from(low, (x, i) => x + boost[i]);
    for (let i = d.osr; i < step.length; i++) step[i] += step[i - d.osr];
    mlSteps.set(loss, step);
  }
  const step = mlSteps.get(loss), T = 10 / gbd * d.osr;
  const at = i => {                      // samples after the symbol starts
    const u = i + d.lead_ui * d.osr, j = Math.floor(u);
    return u <= 0 ? 0 : step[j] + (step[j + 1] - step[j]) * (u - j);
  };
  return t => at(t * T) - at((t - 1) * T);      // t in symbols
}

// The receive FFE that shapes one symbol into 1, g1, g2, ... with the least error.
// `keep` is the smear to leave on the next symbols, or how many of them to leave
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
    if (!best || error < best.error) best = { error, w: w.slice(0, ffe), g: free ? w.slice(ffe) : fixed, H, phase: p / phases };
  }
  const { w, H } = best, f = [];         // what one symbol becomes, from ML_PRE + 1 symbols early
  for (let m = -ffe; m < span - ffe; m++) f.push(w.reduce((s, x, i) => s + x * H(m - i + pre), 0));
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
  return { z, off: (kept - 1) * 1.5 };           // the average leftover smear only shifts the levels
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
const ML_FAST = 14, ML_FASTER = 15.5;    // symbol rates of the middle chapters [GBd]
const ML_REACH = { ffe: 12.5, dfe: 13.5, mlsd: 15 };     // fastest passing rate on the 20 dB trace (tests/mlsd-lab.test.cjs)
const ML_NAMES = { ffe: "FFE alone", dfe: "FFE + DFE", mlsd: "FFE + MLSD" };
const mlRuns = new Map();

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
  const shape = mlShape(eqData, { loss, gbd, keep: keep !== null ? [keep] : detector === "ffe" ? [] : memory });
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
    noise: 3 * shape.sigma / main, smear: Math.sqrt(1.25 * rest), w: shape.w.map(v => v / main), some, bad, moment: mlMoment(x, g, paths),
    told: detector === "dfe" ? mlCount(mlFeedback(x, g, sent)).ber : null };
  mlRuns.set(key, r);
  return r;
}
const mlAll = values => ["ffe", "dfe", "mlsd"].map(detector => mlRun({ ...values, detector }));
const mlBer = r => r.ber ? eqBer(r.ber) : "under " + eqBer(1 / (2 * ML_N));
const mlWork = r => r.detector === "mlsd" ? 4 ** (r.g.length + 1) : 3;

const ML_START = { loss: 20, gbd: ML_FAST, keep: 0, memory: 1, detector: "dfe" };
const ML_CHAPTERS = [
  {
    name: "Go faster", start: { ...ML_START, gbd: 10, detector: "ffe" }, knobs: ["gbd"],
    text: `The hard trace from the equalization lab: 20 dB of loss at 5 GHz. A ${ML_FFE}-tap receive FFE now removes nearly all of the smear,
      and a plain slicer decides. Error correction can clean up a bit error rate of ${eqBer(ML_FEC)}, but no more.`,
    ask: "Raise the symbol rate until the link breaks. What breaks it?",
    answers: [
      ["Smear that the FFE missed", ({ now: r }) => `There is some, ${eqShare(r.smear)} of the level spacing. Noise is ${eqShare(r.noise)}.`],
      ["The receiver picks up more noise", () => "The receiver's front end did not change, so the noise it adds to each sample is the same at every rate."],
      ["The FFE turns up the noise", ({ now: r }) => `Yes. The trace dims the fastest changes, so the FFE turns them back up, and the noise with them. It is now
        ${eqShare(r.noise)} of the level spacing, against ${eqShare(mlRun({ ...r, gbd: 10 }).noise)} at 10 GBd. More taps would not bring it down.`, true],
    ],
    goal: s => [s.answered && s.now.ber > ML_FEC, s.answered && s.now.ber <= ML_FEC ? "Yes, the FFE turns up the noise. Now raise the rate until error correction cannot cope." : ""],
  },
  {
    name: "Leave some smear", start: { ...ML_START }, knobs: ["keep"],
    text: `Removing smear is what costs noise, so remove less. The FFE can leave a chosen share of each symbol on the next one, and a
      one-tap DFE subtracts it once that symbol is decided. That adds no noise.`,
    ask: "Cut the bit error rate to a quarter.",
    goal({ now: r }) {
      const none = mlRun(ML_START);
      if (r.ber <= none.ber / 4) return [true, `${mlBer(r)}, from ${mlBer(none)}. Noise fell from ${eqShare(none.noise)} to ${eqShare(r.noise)} of the level spacing, because the
        FFE lifts high frequencies less. But error correction needs ${eqBer(ML_FEC)}, and this is about as good as a DFE gets here.`];
      return [false, !r.keep ? "" : r.keep < .5 ? `${mlBer(r)}. Noise is down to ${eqShare(r.noise)}.`
        : `${mlBer(r)}. Noise is ${eqShare(r.noise)}, still lower than with no smear, but the errors are rising again.`];
    },
  },
  {
    name: "One slip, many errors", start: { ...ML_START, keep: .4 }, knobs: ["keep"],
    text: "Something other than noise limits the DFE. The picture on the right follows it around a mistake.",
    ask: "Leave all of the smear, 100%. Why are there so many errors?",
    answers: [
      ["There is more noise", ({ now: r }) => `There is less. Noise is ${eqShare(r.noise)} of the level spacing here, and ${eqShare(mlRun(ML_START).noise)} with no smear left.`],
      ["Each mistake causes the next", ({ now: r }) => `Yes. The DFE subtracts what it decided. After a wrong decision it subtracts the wrong amount, which pushes the next sample off by up to
        ${labPct(r.g[0])} of a level. One slip now makes ${r.run.toFixed(1)} wrong symbols in a row on average. If it were told the right symbols, the bit error rate would be ${eqBer(r.told)} instead of ${mlBer(r)}.`, true],
      ["The smear closes the eyes", () => "It would for a plain slicer, but the DFE subtracts it before deciding."],
    ],
    goal: s => [s.answered && s.now.keep === 1, s.answered && s.now.keep < 1 ? "Yes, each mistake causes the next. Turn the smear up to 100% to see it at its worst." : ""],
  },
  {
    name: "Use the smear", start: { ...ML_START, keep: .4 }, knobs: ["detector", "keep"],
    text: `The DFE throws the smear away. But it is signal: each symbol shows up twice, in its own sample and in the next. Maximum-likelihood
      sequence detection (MLSD) uses both. It predicts the samples for whole sequences of symbols and picks the sequence that misses the real ones by least.`,
    ask: `Bring the link back within reach of error correction, a bit error rate of ${eqBer(ML_FEC)}.`,
    goal({ now: r }) {
      if (r.detector !== "mlsd") return [false, r.keep === .4 ? "" : "No amount of smear makes the DFE pass."];
      const dfe = mlRun({ ...r, detector: "dfe" });
      if (r.ber <= ML_FEC) return [true, `${mlBer(r)}, against ${mlBer(dfe)} for the DFE, from exactly the same samples. MLSD does not commit to a symbol until later ones have
        confirmed it, so a slip rarely spreads. It need not try every sequence: for each of the 4 possible last symbols it keeps only the best path so far.`];
      return [false, `${mlBer(r)}. With little smear there is little extra to learn from. Leave more.`];
    },
  },
  {
    name: "How much memory?", start: { ...ML_START, gbd: ML_FASTER, keep: null, detector: "mlsd" }, knobs: ["memory"],
    text: `Now ${ML_FASTER} GBd. The FFE sets the smear itself from here on, for the least error. With more memory, MLSD can follow smear over more symbols,
      and the FFE has less to remove. But every remembered symbol multiplies the work by four.`,
    ask: "Pass again with the least work.",
    goal({ now: r }) {
      const [one, two, three] = [1, 2, 3].map(memory => mlRun({ ...r, memory }));
      if (r.memory === 1) return [false, ""];
      if (r.memory === 3) return [false, `${mlBer(three)}, against ${mlBer(two)} with two symbols. That is four times the work for almost nothing.`];
      return [true, `${mlBer(two)}, against ${mlBer(one)} with one symbol, for ${mlWork(two)} comparisons per symbol instead of ${mlWork(one)}. The FFE can now leave ${labPct(two.g[1])} on the
        second symbol too, so noise drops from ${eqShare(one.noise)} to ${eqShare(two.noise)}. A third symbol would take ${mlWork(three)} and only reach ${mlBer(three)}, because little of the smear lands there.`];
    },
  },
  {
    name: "When is it worth it?", start: { ...ML_START, loss: 12, gbd: 14, keep: null, detector: null }, knobs: ["loss", "gbd"],
    text: `MLSD costs power on every symbol and adds delay, so use it only where something simpler fails. The table counts the errors of all three
      receivers on the same link, and the pictures show the simplest one that passes.`,
    ask: "Find a link for each receiver.",
    spec: s => [["ffe", "The FFE alone is enough"], ["dfe", "It takes the DFE"], ["mlsd", "Only MLSD passes"]].map(([detector, what]) => {
      const r = [...s.tried].find(x => x.detector === detector && x.ber <= ML_FEC);
      return [!!r, what, r ? `${r.loss} dB, ${r.gbd} GBd` : "–"];
    }),
    goal(s) {
      if (this.spec(s).every(x => x[0])) return [true, `On the 20 dB trace the FFE alone reaches ${ML_REACH.ffe} GBd, the DFE ${ML_REACH.dfe} and MLSD ${ML_REACH.mlsd}. That gain comes from
        computation alone, with the same trace, driver and noise. It is why receivers for the longest links use MLSD, and why short ones leave it switched off.`];
      if (s.now.loss <= 12) return [false, `Trivial: ${s.now.loss} dB is easy for any of them. Find harder links.`];
      return [false, s.now.ber > ML_FEC ? "Too hard for all three." : `The simplest that passes here: ${ML_NAMES[s.now.detector]}.`];
    },
  },
];

// Example 13 with this link. It has no MLSD block, so the DFE stands in for it.
const mlDesign = (d, r) => ({ loss: r.loss, gbd: r.gbd, post: 0, peaking: 0, ffe: ML_FFE, dfe: r.detector === "ffe" ? 0 : 1,
  noise_rms: Math.sqrt(d.noise(1)[0]) });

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
  c.fillText("Symbol before", W / 2 + 17, H - 5);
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
    (m.miss ? `<text class="ml-miss" x="242" y="212" text-anchor="middle">Squared miss of the DFE's path: ${m.miss.dfe.toFixed(2)}, of the MLSD's: ${m.miss.mlsd.toFixed(2)}</text>` : "");
}

// Gain of the trace, and of the FFE for the same level spacing at its output.
function mlDrawGains(svg, d, r) {
  const X = f => 44 + f / 10e9 * 436, Y = g => 28 + (24 - g) / 54 * 150, ui = 1e-9 / r.gbd, nyq = r.gbd * 5e8;
  const ffe = w => f => 20 * Math.log10(Math.hypot(...[Math.cos, Math.sin].map(t => w.reduce((s, x, j) => s + x * t(2 * Math.PI * f * j * ui), 0))));
  const plain = mlRun({ ...r, keep: 0, detector: "ffe" }), at0 = ffe(plain.w)(0);
  const line = g => Array.from({ length: 121 }, (_, i) => nyq * i / 120)
    .map((f, i) => (i ? "L" : "M") + X(f).toFixed(1) + " " + Math.max(24, Math.min(180, Y(g(f)))).toFixed(1)).join("");
  svg.innerHTML = `<path class="rl-axis" d="M44 28V178H480M44 ${Y(0)}H480"/>
    ${[20, 10, 0, -10, -20, -30].map(g => `<text x="36" y="${Y(g) + 4}" text-anchor="end">${g < 0 ? "−" + -g : g}</text>`).join("")}
    ${[0, 2.5, 5, 7.5, 10].map(f => `<text x="${X(f * 1e9)}" y="195" text-anchor="middle">${f}</text>`).join("")}
    <text x="262" y="212" text-anchor="middle">Frequency (GHz)</text>
    <path class="ml-nyq" d="M${X(nyq)} 28V178"/><text x="${X(nyq)}" y="20" text-anchor="middle">fastest data</text>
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
    loss: { label: "Trace loss at 5 GHz", show: v => `${v} dB` },
    gbd: { label: "Symbol rate", values: Array.from({ length: 21 }, (_, i) => 10 + i / 2), show: v => `${v} GBd` },
    detector: { label: "Detector", values: ["dfe", "mlsd"], show: v => v ? v.toUpperCase() : "" },
    keep: { label: "Smear left on the next symbol", values: Array.from({ length: 11 }, (_, i) => i / 10), show: v => v ? `${Math.round(100 * v)}%` : "none" },
    memory: { label: "Memory", values: [1, 2, 3], show: v => v === 1 ? "1 symbol" : `${v} symbols` },
  };

  function draw(s, q) {
    const r = s.now, knob = ML_CHAPTERS[s.chapter].knobs.at(-1), stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("Bit error rate", mlBer(r), `counted, ${ML_NAMES[r.detector]}`) +
      stat("Noise", eqShare(r.noise), "of the level spacing, rms") +
      stat("Errors per slip", r.run ? r.run.toFixed(1) : "–", "wrong symbols in a row, on average") +
      stat("Comparisons", mlWork(r), "per symbol");
    for (const k of ["ffe", "dfe", "mlsd"]) q(`.ml-paths .k-${k}`).hidden = !r.moment[k];
    q(".ml-lines").textContent = r.detector === "mlsd" ? "expected samples" : "decision thresholds";
    q(".ml-table").hidden = !s.last;
    if (s.last) q(".ml-table table").innerHTML = "<tr><th>Receiver</th><th>Comparisons</th><th>Bit error rate</th></tr>" +
      mlAll({ ...s.values }).map(x => `<tr class="${x.ber <= ML_FEC ? "ok" : ""}"><td>${ML_NAMES[x.detector]}</td><td>${mlWork(x)}</td><td>${mlBer(x)}</td></tr>`).join("");
    mlDrawSamples(q(".ml-samples canvas"), r);
    mlDrawPaths(q(".ml-paths svg"), r);
    mlDrawGains(q(".ml-gains svg"), eqData, r);
    // in the last chapter, all three receivers at every rate tried on this trace
    const tried = [...s.tried], runs = s.last ? tried.filter(x => x.loss === r.loss).flatMap(x => mlAll({ ...s.values, gbd: x.gbd })) : tried;
    const kinds = new Set(runs.map(x => x.detector));
    for (const k of ["ffe", "dfe", "mlsd"]) q(`.ml-errors .k-${k}`).hidden = !kinds.has(k);
    mlDrawErrors(q(".ml-errors svg"), runs, r, knob, knobs[knob]);
  }

  return async () => {
    const d = await eqLoad();
    knobs.loss.values = d.losses;
    stage ||= labStage({
      id: "mlsd-lab", title: "Beyond the DFE with MLSD", chapters: ML_CHAPTERS, knobs, draw, run: mlRun,
      about: `This is the equalization lab's link, example 13, without its transmit FFE and with the CTLE at 0 dB. The link is linear, so the photonflux solver's saved response to one symbol gives its
        response at any rate. Every setting decides the same ${ML_N.toLocaleString("en")} random PAM4 symbols with the same Gaussian noise,
        ${(Math.sqrt(d.noise(1)[0]) * 1e3).toFixed(1)} mV rms at the CTLE's output, and counts the bit errors. Rates below about ${eqBer(2.5e-5)} rest on fewer than 20 errors, so they are rough.
        The picture of the samples shows 4,000 symbols and up to 300 wrong decisions, so wrong ones look more common than they are.
        The FFE's ${ML_FFE} taps are solved for the least error, and there is no jitter. The DFE and MLSD know the smear exactly. MLSD here treats the noise on each
        sample as independent. The FFE has in fact correlated it, and real receivers can gain a little more by allowing for that. MLSD runs the Viterbi algorithm
        and looks back over the whole record, where real ones look back a few tens of symbols. Where a DFE is used, standards also offer precoding, which turns a run of errors into about two.`,
      extra: `<div class="eq-solo ml-table" hidden><table></table></div>`,
      stage: `<dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="ml-samples"><figcaption>Samples, by the symbol before <i class="k-bad">decided wrongly</i> <i class="k-lines"><span class="ml-lines"></span></i></figcaption><div><canvas></canvas></div></figure>
          <figure class="ml-paths"><figcaption>Around one mistake <i class="k-sent">sent</i> <i class="k-ffe">slicer</i> <i class="k-dfe">DFE</i> <i class="k-mlsd">MLSD</i></figcaption>
            <div><svg viewBox="0 8 470 212" role="img" aria-label="Sent and decided symbols around one mistake"></svg></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="ml-gains"><figcaption>Gain (dB) <i class="g-trace">trace</i> <i class="g-plain">FFE, no smear left</i> <i class="g-now">FFE now</i></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Gain of the trace and of the receive FFE against frequency"></svg></figure>
          <figure class="ml-errors"><figcaption>Bit error rate, tried so far <i class="k-ffe">FFE alone</i> <i class="k-dfe">DFE</i> <i class="k-mlsd">MLSD</i> <i class="k-limit">most that error correction can fix</i></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Bit error rate of the settings tried so far"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor(mlDesign(d, now)),
    });
    stage.open();
  };
}
