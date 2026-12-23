// "Reopening a PAM4 electrical eye with equalization": a full-screen lab.
//
// Example 13's link is linear, so the solver's response to one symbol
// (scripts/capture_eq_lab.py) fixes its response to any data. Transmit FFE,
// CTLE, receive FFE and DFE then act on that sum here, as the sliders move.
// Needs lab-stage.js.

const EQ_NOISE = 50e-9;                  // receiver input noise [V/√Hz], before the CTLE
const EQ_LAGS = 24;                      // UI of noise correlation kept, more than any FFE spans

const eqDot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// Solve A x = b for a small symmetric positive definite system.
function eqSolve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    x[r] = M[r][n];
    for (let k = r + 1; k < n; k++) x[r] -= M[r][k] * x[k];
    x[r] /= M[r][r];
  }
  return x;
}

// Upper tail of the normal distribution (Numerical Recipes erfc, 1e-7 relative).
function eqTail(x) {
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + z / 2);
  const e = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (.37409196 + t * (.09678418 + t * (-.18628806
    + t * (.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-.82215223 + t * .17087277)))))))));
  return x >= 0 ? e / 2 : 1 - e / 2;
}

// Unpack the saved responses, with white noise of `density` [V/√Hz] at the receiver's input, and sum them over one period of the PAM4 pattern.
function eqUnpack(json, density = EQ_NOISE) {
  const { osr, lead_ui, dense_ui } = json, a = Array.from(json.symbols, c => c / 3);   // 0, 1/3, 2/3, 1
  const N = a.length, len = N * osr;
  // [V] per unit symbol, from -lead_ui, one whole period long
  const dense = v => {
    const head = (lead_ui + dense_ui) * osr;
    return Float64Array.from({ length: len }, (_, i) => {
      if (i < head) return v[i];
      const at = (i - head) / osr, j = Math.min(Math.floor(at), v.length - head - 2);
      return v[head + j] + (v[head + j + 1] - v[head + j]) * (at - j);
    });
  };
  // periodic data stream through a pulse, less its mean
  const stream = p => {
    const y = new Float64Array(len);
    for (let k = 0; k < N; k++) {
      const start = (k - lead_ui) * osr;
      for (let i = 0; i < len; i++) y[(start + i + len) % len] += a[k] * p[i];
    }
    const mean = y.reduce((s, x) => s + x, 0) / len;
    return y.map(x => x - mean);
  };
  const cache = new Map(), ctle = json.circuit.EQ1, chan = json.circuit.CH1;
  const at = loss => {
    if (!cache.has(loss)) {
      const pulses = json.pulses[json.losses.indexOf(loss)].map(dense);
      cache.set(loss, { pulses, streams: pulses.map(stream) });
    }
    return cache.get(loss);
  };
  // Autocorrelation at whole UIs of white noise through the CTLE's two parts.
  // |H|² = |low|² (1/k² + (f/fp1)²), so the parts add without a cross term.
  const ui = json.circuit.PAT1.ui, fp1 = ctle.f_p1, fp2 = fp1 * ctle.fp2_mult;
  const lagsAt = step => Array.from({ length: EQ_LAGS }, (_, m) => {
    const c = Math.PI / 2 * fp2 ** 2 / (fp2 ** 2 - fp1 ** 2), e = f => Math.exp(-2 * Math.PI * f * m * step);
    return [c * fp1 ** 2 * (e(fp1) / fp1 - e(fp2) / fp2), c * (fp2 * e(fp2) - fp1 * e(fp1))];
  });
  const lags = lagsAt(ui);
  const nyq = chan.f_nyq;
  const mean = labMean(a);
  return { ...json, a, data: a.map(x => x - mean), N, len, ui, nyq, at,
    noise: (k, step = ui) => (step === ui ? lags : lagsAt(step)).map(([low, boost]) => density ** 2 * (low / k ** 2 + boost)),
    fp1, fp2 };
}

// Transmit FFE taps [main, post] under a peak limit: main + |post| = 1.
const eqTx = post => [1 / (1 + Math.abs(post)), post / (1 + Math.abs(post))];

// One period of the waveform after the transmit FFE and CTLE. The FFE's taps
// are a whole symbol apart, so it adds a shifted copy of the same stream.
function eqWave(d, s) {
  const [low, boost] = d.at(s.loss).streams, k = 10 ** (s.peaking / 20), [main, post] = eqTx(s.post);
  return Float64Array.from({ length: d.len }, (_, i) => {
    const j = (i - d.osr + d.len) % d.len;
    return main * (low[i] / k + boost[i]) + post * (low[j] / k + boost[j]);
  });
}

// Sample the waveform once per symbol, design the receive FFE and DFE there,
// and keep the timing with the least error. `at` is where the FFE's newest
// sample sits after the start of its symbol. The search tries every instant
// that puts 0 to floor(n/2) of the taps ahead of the main one.
//
// Design: least squares on the known data plus the receiver noise, the same
// problem webapp/linkpost.py solves on a noisy record. The DFE is fed the
// correct symbols. The least error is also the highest SNR, so one more tap can
// never lower it.
function eqReceive(d, s, y = eqWave(d, s)) {
  const { N, osr, a, data } = d, nf = s.ffe, nb = s.dfe, n = nf + nb;
  const R = d.noise(10 ** (s.peaking / 20));
  const column = (v, step, from) => {    // v[k * step + from] for every symbol k, around the period
    const c = new Float64Array(N);
    for (let k = 0, i = (from + v.length) % v.length; k < N; k++, i = (i + step) % v.length) c[k] = v[i];
    return c;
  };
  const past = Array.from({ length: nb }, (_, j) => column(data, 1, -1 - j)), samples = new Map();
  const sampled = from => {
    if (!samples.has(from)) samples.set(from, column(y, osr, from));
    return samples.get(from);
  };
  let best = null;
  for (let at = osr / 2; at <= (Math.floor(nf / 2) + 1.5) * osr; at++) {
    // the FFE's nf samples, newest first, then the past symbols
    const col = [...Array.from({ length: nf }, (_, j) => sampled(at - j * osr)), ...past];
    const A = col.map(() => new Array(n));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++)
      A[i][j] = A[j][i] = eqDot(col[i], col[j]) / N + (i < nf ? R[i - j] : 0);
    const to = col.map(c => eqDot(c, data) / N), w = eqSolve(A.map(r => r.slice()), to.slice());
    const gain = eqDot(w, to);           // the error left is the data's power less this
    if (!best || gain > best.gain) best = { at, w, col, gain };
  }

  const { at, w, col } = best, out = new Float64Array(N);
  col.forEach((c, j) => { for (let k = 0; k < N; k++) out[k] += w[j] * c[k]; });
  let noise = 0, errors = 0, isi = 0;
  for (let i = 0; i < nf; i++) for (let j = 0; j < nf; j++) noise += w[i] * w[j] * R[Math.abs(i - j)];
  const sigma = Math.sqrt(noise), sent = Array.from(a, x => Math.round(x * 3));
  const levels = [0, 1, 2, 3].map(l => labMean([...out].filter((_, k) => sent[k] === l)));
  const cuts = [0, 1, 2].map(e => (levels[e] + levels[e + 1]) / 2), step = (levels[3] - levels[0]) / 3;
  const top = Array(4).fill(-Infinity), bottom = Array(4).fill(Infinity);
  sent.forEach((l, k) => {
    if (l < 3) errors += eqTail((cuts[l] - out[k]) / sigma);
    if (l > 0) errors += eqTail((out[k] - cuts[l - 1]) / sigma);
    isi += (out[k] - levels[l]) ** 2 / N;
    top[l] = Math.max(top[l], out[k]);
    bottom[l] = Math.min(bottom[l], out[k]);
  });
  const mean = labMean(out);
  return {
    at, w: w.slice(0, nf), b: w.slice(nf), levels, cuts, top, bottom,
    // the Link report's slicer SNR: spread of the levels over ISI plus noise [dB]
    snr: 10 * Math.log10(labMean(sent.map(l => (levels[l] - mean) ** 2)) / (isi + noise)),
    isi: Math.sqrt(isi) / step, noise: sigma / step,
    ber: Math.min(.5, errors / N / 2),   // Gray coding: a slip to the next level costs one of two bits
    open: Math.min(...[0, 1, 2].map(e => bottom[e + 1] - top[e])) / step,
  };
}

// ---------------- chapters ----------------
const EQ_OFF = { loss: 12, post: 0, peaking: 0, ffe: 1, dfe: 0 };
const EQ_PASS = 18;                      // slicer SNR [dB]; PAM4 with Gaussian errors meets KP4's 2.4e-4 at 17.7
const EQ_GOAL = 20;                      // the last chapter's
const EQ_FEWEST = 6;                     // receiver taps the best design needs there (tests/eq-lab.test.cjs)
const eqTaps = s => (s.ffe > 1 ? s.ffe : 0) + s.dfe;

// Bit error rate, rounded up, so a value just over its target never reads as meeting it.
function eqBer(ber) {
  const power = x => "10" + [...String(x)].map(c => c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("");
  if (!(ber >= 1e-12)) return "under " + power(-12);
  let e = Math.floor(Math.log10(ber)), m = Math.ceil(ber / 10 ** e * 10 - 1e-6) / 10;
  if (m >= 10) { m = 1; e++; }
  return `${m.toFixed(1)}×${power(e)}`;
}
const eqShare = x => (100 * x).toFixed(1) + "%";
const eqDb = r => labFloor(r.snr, 1) + " dB";
const EQ_ASK = `Raise the SNR to ${EQ_PASS} dB, about what standard error correction needs to clean up the rest.`;
// noise as a share of the level spacing, against the same link with no equalizer
const eqNoiseNote = s => `${eqShare(s.now.noise)} of the level spacing, up from ${eqShare(eqRun({ ...EQ_OFF, loss: s.now.loss }).noise)}`;

const EQ_CHAPTERS = [
  {
    name: "The trace", start: { ...EQ_OFF, loss: 4 }, knobs: ["loss"],
    text: `PAM4 sends two bits per symbol as one of four voltages, so there are three eyes to keep open.
      A circuit-board trace passes slow changes and swallows fast ones, and a longer trace swallows more.`,
    ask: "Lengthen the trace until the eyes close. What is closing them?",
    answers: [
      ["Random noise", s => `Noise is only ${eqShare(s.now.noise)} of the level spacing here. The intersymbol interference (ISI) from other
        symbols is ${eqShare(s.now.isi)}. A perfectly quiet receiver would still watch the eyes close.`],
      ["The signal is too weak", () => `An amplifier would make it bigger, but it would enlarge the intersymbol interference by the
        same factor. The eyes would stay just as closed.`],
      ["Symbols run into each other", s => `Yes. Look at the single symbol, bottom left. It is still fading when the
        next ones arrive, so each sample holds a little of its neighbours. This is intersymbol interference (ISI).`, true],
    ],
    goal: s => [s.answered && s.now.open <= 0, s.answered && s.now.open > 0
      ? "Yes, they run into each other. Now lengthen the trace until it closes the eyes." : ""],
  },
  {
    name: "Transmit FFE", start: { ...EQ_OFF }, knobs: ["post"],
    text: `A feed-forward equalizer (FFE) at the transmitter adds a scaled copy of the previous symbol. A negative
      tap subtracts it, so a change is sent at full strength and a repeat is held back. This predistortion
      cancels part of the intersymbol interference (ISI) that the trace adds.`,
    ask: EQ_ASK,
    goal({ now: r }) {
      return r.snr >= EQ_PASS ? [true, `${eqDb(r)}. The cost is on the left: the driver's peak voltage is fixed, so
        holding back repeats squeezes the levels together. Noise is now ${eqNoiseNote({ now: r })}.`]
        : [false, r.post === 0 ? "" : `${eqDb(r)}. The ISI is down to ${eqShare(r.isi)} of the level spacing.`];
    },
  },
  {
    name: "CTLE", start: { ...EQ_OFF }, knobs: ["peaking"],
    text: `A continuous-time linear equalizer (CTLE) is an analog filter at the receiver. It turns down the low
      frequencies the trace let through, so all frequencies arrive closer to equal. Watch the white curve flatten.`,
    ask: EQ_ASK,
    goal({ now: r }) {
      if (r.peaking >= 14) return [r.snr >= EQ_PASS, `Too much. The first neighbours have gone negative, so changes now
        overshoot. The ISI is growing again, and the noise never stopped.`];
      return r.snr >= EQ_PASS ? [true, `${eqDb(r)}. A filter cannot tell signal from noise, so it lifted both.
        Noise is now ${eqNoiseNote({ now: r })}.`]
        : [false, r.peaking === 0 ? "" : `${eqDb(r)}. The ISI is down to ${eqShare(r.isi)} of the level spacing.`];
    },
  },
  {
    name: "Receive FFE", start: { ...EQ_OFF }, knobs: ["ffe"],
    text: `After sampling, the receiver can mix each sample with its neighbours, before and after. It is the
      transmit FFE's idea with one big advantage: the receiver sees the ISI, so it can set its own taps.
      Here they are solved for the least error.`,
    ask: EQ_ASK,
    goal({ now: r }) {
      return r.snr < EQ_PASS ? [false, ""] : [true, r.ffe === 2 ? `Two taps are enough: ${eqDb(r)}. The second
        subtracts a share of the sample before. It is a filter too, so noise is now ${eqNoiseNote({ now: r })}. Try more taps.`
        : `${eqDb(r)} with ${r.ffe} taps. ISI is ${eqShare(r.isi)} and noise ${eqShare(r.noise)}. Each extra tap
          reaches one symbol further, where less ISI is left to remove. Two taps already pass.`];
    },
  },
  {
    name: "DFE", start: { ...EQ_OFF }, knobs: ["dfe"],
    text: `Once a symbol has been decided, its tail is known. A decision-feedback equalizer (DFE) subtracts that
      tail before the next decision. Each tap holds its correction for one symbol, so the response drops in
      sharp steps and lands near zero at each sample.`,
    ask: EQ_ASK,
    goal({ now: r }) {
      const rest = `It can only remove symbols already decided, so anything arriving early stays.`;
      return r.snr >= EQ_PASS ? [true, `${eqDb(r)}, and noise is still ${eqShare(r.noise)}: subtracting a known value
        adds none. ${rest} And one wrong decision feeds back, so errors can come in bursts.`]
        : [false, r.dfe === 0 ? "" : `${eqDb(r)}. The tail beyond ${r.dfe === 1 ? "the first neighbour" : `neighbour ${r.dfe}`} is untouched.`];
    },
  },
  {
    name: "Combine them", start: { loss: 20, post: -.35, peaking: 10, ffe: 1, dfe: 0 }, knobs: ["post", "peaking", "ffe", "dfe"],
    text: `A much harder trace: 20 dB. You start with the transmit FFE and CTLE settings that worked before.
      Every receiver tap costs power on every symbol, so use as few as you can.`,
    ask: `Reach ${EQ_GOAL} dB of SNR with the fewest receiver taps.`,
    spec: ({ now: r }) => [
      [r.snr >= EQ_GOAL, `SNR of ${EQ_GOAL} dB or more`, eqDb(r)],
      [r.snr >= EQ_GOAL && eqTaps(r) <= EQ_FEWEST, "Fewest receiver taps", String(eqTaps(r))],
    ],
    goal({ now: r }) {
      if (r.snr >= EQ_GOAL) return eqTaps(r) <= EQ_FEWEST ? [true, `That is the fewest. The FFE handles the nearest
          symbols. The DFE removes the tail without lifting noise, so the FFE can work less hard. The transmit FFE and CTLE lift the same high
          frequencies as the receive FFE, so stacking them mostly stacks noise.`]
        : [false, `Passes with ${eqTaps(r)} taps. Fewer will do if the FFE and DFE share the work.`];
      if (r.ffe === 1) return [false, `The ISI is still ${eqShare(r.isi)}. It needs help from the receiver's taps.`];
      if (r.peaking || r.post) return [false, `ISI is ${eqShare(r.isi)}, but noise is ${eqShare(r.noise)}.
        The transmit FFE, CTLE and receive FFE all lift the same high frequencies. Which can you do without?`];
      return [false, r.dfe === 0 ? `Noise is ${eqShare(r.noise)}. What removes ISI without lifting noise?`
        : `${eqDb(r)}. ISI is ${eqShare(r.isi)} and noise ${eqShare(r.noise)}.`];
    },
  },
];

let eqData = null;                       // unpacked responses, loaded once
const eqRuns = new Map();                // designs already measured

async function eqLoad() {
  if (eqData) return eqData;
  const res = await fetch("/eq-lab.json");
  if (!res.ok) throw new Error("its saved responses are missing");
  return eqData = eqUnpack(await res.json());
}
function eqRun(values) {
  const { loss, post, peaking, ffe, dfe } = values, key = [loss, post, peaking, ffe, dfe].join();
  if (!eqRuns.has(key)) {
    const r = eqReceive(eqData, values);
    eqRuns.set(key, { loss, post, peaking, ffe, dfe, ...r });
  }
  return eqRuns.get(key);
}

// ---------------- waveforms to draw ----------------

// One period of receiver noise after each part of the CTLE, scaled to its exact rms.
function eqNoiseWaves(d) {
  let seed = 7, x1 = 0, x2 = 0;
  const rand = () => {                   // mulberry32
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  const dt = d.ui / d.osr, a1 = 1 - Math.exp(-2 * Math.PI * d.fp1 * dt), a2 = 1 - Math.exp(-2 * Math.PI * d.fp2 * dt);
  const low = new Float64Array(d.len), boost = new Float64Array(d.len);
  for (let i = -500; i < d.len; i++) {
    const g = Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    x1 += a1 * (g - x1);
    x2 += a2 * (x1 - x2);
    if (i >= 0) { low[i] = x2; boost[i] = d.fp2 / d.fp1 * (x1 - x2); }
  }
  const boosted = d.noise(Infinity)[0], both = d.noise(1)[0];
  const scale = (v, power) => { const f = Math.sqrt(power / (eqDot(v, v) / v.length)); return v.map(x => x * f); };
  return [scale(low, both - boosted), scale(boost, boosted)];
}
const eqNoisy = (d, y, peaking) => {
  const [low, boost] = d.noiseWaves ||= eqNoiseWaves(d), k = 10 ** (peaking / 20);
  return y.map((v, i) => v + low[i] / k + boost[i]);
};

function eqSent(d, r) {                  // the transmitter's output, 25 ps edges as in example 13
  const [main, post] = eqTx(r.post), tr = d.circuit.PAT1.tr / d.ui * d.osr;
  const level = d.data.map((x, k) => main * x + post * d.data[(k - 1 + d.N) % d.N]);
  return Float64Array.from({ length: d.len }, (_, i) => {
    const k = Math.round(i / d.osr), off = (i - k * d.osr) / tr + .5;        // nearest edge
    const a = level[(k - 1 + d.N) % d.N], b = level[k % d.N];
    return off <= 0 ? a : off >= 1 ? b : a + (b - a) * (1 - Math.cos(Math.PI * off)) / 2;
  });
}

function eqDecided(d, r) {               // what the slicer sees, with the DFE stepping every symbol
  const y = eqNoisy(d, eqWave(d, r), r.peaking);
  return Float64Array.from({ length: d.len }, (_, i) => {
    let v = 0;
    r.w.forEach((w, j) => { v += w * y[(i - j * d.osr + d.len) % d.len]; });
    const k = Math.round((i - r.at) / d.osr);
    r.b.forEach((b, j) => { v += b * d.data[(k - 1 - j + 2 * d.N) % d.N]; });
    return v;
  });
}

// The slicer's response to one symbol against time from its sampling instant
// [UI], as a fraction of the main sample.
function eqSymbol(d, r) {
  const [low, boost] = d.at(r.loss).pulses, k = 10 ** (r.peaking / 20), [main, post] = eqTx(r.post);
  const saved = t => {
    const i = (t + d.lead_ui) * d.osr, j = Math.floor(i), f = i - j;
    if (j < 0) return 0;
    return (low[j] / k + boost[j]) * (1 - f) + (low[j + 1] / k + boost[j + 1]) * f;
  };
  const at = r.at / d.osr;
  const raw = t => r.w.reduce((v, w, j) => {
    const u = t + at - j;
    return v + w * (main * saved(u) + post * saved(u - 1));
  }, 0);
  const top = raw(0);
  const shape = t => raw(t) / top, fed = r.b.map(b => b / top);
  // The DFE holds each tap for one symbol, so its correction steps halfway
  // between samples. `left` reads the value just before a step.
  const step = (t, left) => fed[(left ? Math.ceil(t - .5) : Math.floor(t + .5)) - 1] || 0;
  return { shape, fed, after: (t, left) => shape(t) + step(t, left) };
}

const eqDfeAlone = r => r.dfe > 0 && r.ffe === 1 && !r.post && !r.peaking;

function eqDrawSymbol(svg, d, r) {
  const X = t => 44 + (t + 3) / 13 * 436, Y = v => 158 - v * 122, { shape, fed, after } = eqSymbol(d, r);
  const plain = eqSymbol(d, eqRun({ ...EQ_OFF, loss: r.loss })).shape;
  const alone = eqDfeAlone(r);           // then "before the DFE" is the unequalized response
  const line = f => "M" + Array.from({ length: 261 }, (_, i) => -3 + i / 20)
    .flatMap(t => [f(t, true), f(t)].map(v => X(t).toFixed(1) + " " + Math.min(214, Y(v)).toFixed(1))).join("L");
  const dots = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(m => {
    const before = shape(m), rest = after(m), gone = m > 0 && m <= fed.length;
    if (!m) return `<circle class="eq-main" cx="${X(0)}" cy="${Y(before)}" r="5"/>`;
    return `<path class="eq-spill" d="M${X(m)} ${Y(0)}V${Y(rest)}"/>` + (gone
      ? `<circle class="eq-gone" cx="${X(m)}" cy="${Y(before)}" r="4"/>` : "") + `<circle class="eq-left" cx="${X(m)}" cy="${Y(rest)}" r="4"/>`;
  });
  svg.innerHTML = `<path class="rl-axis" d="M44 ${Y(0)}H480M44 ${Y(1)}V${Y(0)}"/>
    ${[0, .5, 1].map(v => `<text x="36" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("")}
    ${[-2, 0, 2, 4, 6, 8].map(m => `<text x="${X(m)}" y="195" text-anchor="middle">${m > 0 ? "+" + m : m}</text>`).join("")}
    <text x="262" y="212" text-anchor="middle">Symbols from the one being decided</text>
    ${alone ? "" : `<path class="eq-plain" d="${line(plain)}"/>`}${r.dfe ? `<path class="eq-before" d="${line(shape)}"/>` : ""}
    <path class="eq-now" d="${line(after)}"/>${dots.join("")}`;
}

// Gain of each filter against frequency, relative to low frequencies.
function eqGains(d, r) {
  const taps = (w, f) => {               // |sum of w_j e^(-j 2 pi f j UI)|
    let re = 0, im = 0;
    w.forEach((x, j) => { re += x * Math.cos(2 * Math.PI * f * j * d.ui); im -= x * Math.sin(2 * Math.PI * f * j * d.ui); });
    return Math.hypot(re, im);
  };
  const k = 10 ** (r.peaking / 20), tx = eqTx(r.post), db = x => 20 * Math.log10(x);
  const front = f => 1 / Math.sqrt((1 + (f / d.fp1) ** 2) * (1 + (f / d.fp2) ** 2));
  const parts = {
    trace: f => -r.loss * Math.sqrt(f / d.nyq),
    tx: r.post && (f => db(taps(tx, f) / taps(tx, 0))),
    ctle: f => db(Math.sqrt(1 + (k * f / d.fp1) ** 2) * front(f)),
    ffe: r.ffe > 1 && (f => db(taps(r.w, f) / taps(r.w, 0))),
  };
  return { ...parts, total: f => Object.values(parts).reduce((s, g) => s + (g ? g(f) : 0), 0) };
}

function eqDrawGains(svg, d, r) {
  const X = f => 44 + f / 7.5e9 * 436, Y = g => 28 + (18 - g) / 42 * 150, gains = eqGains(d, r);
  if (!r.peaking) delete gains.ctle;     // at 0 dB it is only the front end's bandwidth; the total includes it
  const line = g => Array.from({ length: 121 }, (_, i) => i * 6.25e7)
    .map((f, i) => (i ? "L" : "M") + X(f).toFixed(1) + " " + Math.max(20, Math.min(182, Y(g(f)))).toFixed(1)).join("");
  svg.innerHTML = `<path class="rl-axis" d="M44 28V178H480M44 ${Y(0)}H480"/>
    ${[12, 0, -12, -24].map(g => `<text x="36" y="${Y(g) + 4}" text-anchor="end">${g}</text>`).join("")}
    ${[0, 2.5, 5, 7.5].map(f => `<text x="${X(f * 1e9)}" y="195" text-anchor="middle">${f}</text>`).join("")}
    <text x="262" y="212" text-anchor="middle">Frequency (GHz)</text>
    <path class="eq-nyq" d="M${X(d.nyq)} 28V178"/><text x="${X(d.nyq)}" y="20" text-anchor="middle">fastest data</text>
    ${Object.entries(gains).filter(([, g]) => g).map(([name, g]) => `<path class="eq-${name}" d="${line(g)}"/>`).join("")}`;
}

// ---------------- the lab ----------------
function initEqLab(openInEditor) {
  let stage = null;

  // each equalizer alone on the 12 dB trace, for the last chapter: the best
  // transmit FFE and CTLE settings, and the fewest receiver taps that pass
  const solos = knobs => [
    ["Transmit FFE", "Shrinks the levels", knobs.post.values.map(post => ({ post }))],
    ["CTLE", "Lifts noise with the signal", knobs.peaking.values.map(peaking => ({ peaking }))],
    ["Receive FFE", "Lifts noise a little", [{ ffe: 2 }]],
    ["DFE", "Sees only past symbols", [{ dfe: 4 }]],
  ].map(([name, catches, tries]) => [name, catches, tries.map(t => eqRun({ ...EQ_OFF, ...t })).reduce((a, b) => b.snr > a.snr ? b : a)]);

  function draw(s, q) {
    const d = eqData, r = s.now, plain = eqRun({ ...r, peaking: 0, ffe: 1, dfe: 0 });
    const marks = [0, 1, 2].map(e => ({ open: 3 * (r.bottom[e + 1] - r.top[e]), cut: r.cuts[e],
      top: r.bottom[e + 1], bottom: r.top[e], label: "" }));
    const blue = "80,165,215";
    labDrawEye(q(".eq-sent canvas"), eqSent(d, r), d.osr / 2, [-.65, .65], blue, [], .07);
    labDrawEye(q(".eq-heard canvas"), eqNoisy(d, eqWave(d, plain), 0), plain.at % d.osr, [-.65, .65], blue, [], .07);
    labDrawEye(q(".eq-decided canvas"), eqDecided(d, r), r.at % d.osr, [-.78, .78], blue, marks, .07);
    const stat = (name, value, note) => `<div><dt>${name}</dt><dd>${value}</dd><dd class="was">${note}</dd></div>`;
    q(".rl-stats").innerHTML =
      stat("SNR", eqDb(r), "levels against ISI plus noise") +
      stat("ISI", eqShare(r.isi), "of the level spacing, rms") +
      stat("Noise", eqShare(r.noise), "of the level spacing, rms") +
      stat("Bit error rate", eqBer(r.ber), "estimated");
    const list = v => v.map(x => (x < 0 ? "−" : "") + Math.abs(x).toFixed(2)).join("  ");
    const main = r.w.reduce((a, b) => Math.abs(b) > Math.abs(a) ? b : a);
    q(".eq-taps").textContent = [r.ffe > 1 && "FFE taps  " + list(r.w.map(x => x / main)),
      r.dfe && "DFE taps  " + list(eqSymbol(d, r).fed)].filter(Boolean).join("\n");
    q(".eq-solo").hidden = !s.last;
    if (s.last) q(".eq-solo table").innerHTML = "<tr><th>Alone, on 12 dB</th><th>Catch</th><th>Noise</th></tr>" +
      solos(knobs).map(([name, catches, x]) => `<tr><td>${name}</td><td>${catches}</td><td>${eqShare(x.noise)}</td></tr>`).join("");
    for (const [name, on] of [["tx", r.post], ["ctle", r.peaking], ["ffe", r.ffe > 1]]) q(`.g-${name}`).hidden = !on;
    q(".eq-nofilter").hidden = q(".k-before").hidden = !r.dfe;
    q(".k-plain").hidden = eqDfeAlone(r);
    eqDrawSymbol(q(".eq-symbol svg"), d, r);
    eqDrawGains(q(".eq-gains svg"), d, r);
  }

  const count = v => v === 1 ? "1 tap" : `${v} taps`;
  const knobs = {
    loss: { label: "Trace loss at 5 GHz", show: v => `${v} dB` },
    post: { label: "Transmit FFE tap", values: Array.from({ length: 11 }, (_, i) => -i / 20), show: v => v ? "−" + (-v).toFixed(2) : "off" },
    peaking: { label: "CTLE peaking", values: Array.from({ length: 16 }, (_, i) => i), show: v => v ? `${v} dB` : "off" },
    ffe: { label: "Receive FFE", values: [1, 2, 3, 4, 5], show: v => v === 1 ? "off" : count(v) },
    dfe: { label: "DFE", values: [0, 1, 2, 3, 4, 5, 6], show: v => v ? count(v) : "off" },
  };
  return async () => {
    const d = await eqLoad();
    knobs.loss.values = d.losses;
    stage ||= labStage({
      id: "eq-lab", title: "Reopening a PAM4 electrical eye with equalization", chapters: EQ_CHAPTERS, knobs, draw, run: eqRun,
      about: `This is example 13's link: 10 GBd PAM4 at 1 V peak to peak through a trace with skin-effect loss and no reflections.
        The link is linear, so its eyes are built by adding up the photonflux solver's response to a single symbol. Full
        transients agree within 0.1%. SNR compares the spread of the levels with ISI plus noise,
        as the Link report does. The bit error rate is estimated from ${d.N} symbols of ISI plus Gaussian noise. That noise is
        ${(Math.sqrt(d.noise(1)[0]) * 1e3).toFixed(1)} mV rms, set high on purpose to stand in for crosstalk too. There is no jitter.
        All of the noise enters ahead of the CTLE and the sampler is ideal and perfectly timed. Real samplers add noise of their own, which is
        a good reason to keep some CTLE. The DFE is assumed to have made the right past decisions.`,
      extra: `<pre class="eq-taps"></pre><div class="eq-solo" hidden><table></table></div>`,
      stage: `<dl class="rl-stats"></dl>
        <div class="rl-eyes">
          <figure class="eq-sent"><figcaption>Leaving the transmitter</figcaption><div><canvas></canvas></div></figure>
          <figure class="eq-heard"><figcaption>After the trace</figcaption><div><canvas></canvas></div></figure>
          <figure class="eq-decided"><figcaption>At the decision</figcaption><div><canvas></canvas></div></figure>
        </div>
        <div class="rl-plots">
          <figure class="eq-symbol"><figcaption>One symbol <i class="k-main">wanted</i> <i class="k-left">spills over</i> <i class="k-plain">no equalizer</i> <i class="k-before">before the DFE</i></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Response to one symbol, with its spill onto neighbouring symbols"></svg></figure>
          <figure class="eq-gains"><figcaption>Gain (dB) <i class="g-trace">trace</i> <i class="g-tx">transmit FFE</i> <i class="g-ctle">CTLE</i>
            <i class="g-ffe">receive FFE</i> <i class="g-total">all together</i> <span class="eq-nofilter">The DFE has no curve.</span></figcaption>
            <svg viewBox="0 0 490 218" role="img" aria-label="Gain of the trace and each filter against frequency"></svg></figure>
        </div>`,
      edit: ({ now }) => openInEditor({ ...now, noise_rms: Math.sqrt(d.noise(10 ** (now.peaking / 20))[0]) }),
    });
    stage.open();
  };
}
