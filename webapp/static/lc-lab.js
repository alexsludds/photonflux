// "Line codes and scrambling": a full-screen lab on what a serial link does to its bits
// before it sends them, and why.
//
// The coders are complete: 8b/10b with running disparity, 64b/66b blocks and shift-register
// scramblers work bit by bit. The waveform is their output through a copper trace and a
// coupling capacitor. tests/lc-lab.test.cjs decodes every code word and counts runs and
// errors; tests/test_lc_lab.py holds the waveform to the circuit solver.
// Needs lab-stage.js, lab-kit.js and eq-lab.js (eqTail).

const LC_RATE = 10e9, LC_OHMS = 100;     // payload [b/s]; the capacitor sees both terminations
const LC_BITS = 2048;                    // line bits in a waveform, which repeats
const LC_TAPS = { 7: 6, 9: 5, 11: 9, 15: 14, 23: 18, 31: 28, 41: 38, 47: 42, 58: 39 };   // second tap of each shift register; all run through 2^n - 1 states
const LC_YEAR = 365.25 * 86400;

// ---------------- payload ----------------
const LC_TEXT = "The quick brown fox jumps over the lazy dog. ";
// n payload bits, each byte sent from its lowest bit up, as Ethernet does.
const lcPayload = labMemo(({ data, n }) => {
  const rand = labRandom(11), byte = data === "idle" ? () => 0 : data === "text" ? i => LC_TEXT.charCodeAt(i % LC_TEXT.length) : typeof data === "number" ? () => data : () => rand() * 256 | 0;
  const out = new Uint8Array(n);
  for (let i = 0; i * 8 < n; i++) { const b = byte(i); for (let k = 0; k < 8 && i * 8 + k < n; k++) out[i * 8 + k] = b >> k & 1; }
  return out;
}, 12);

// ---------------- scramblers ----------------
// The bits a free-running shift register of `order` stages puts out. Any start but zero will do.
function lcKey(order, n, seed = 3) {
  const far = order, near = LC_TAPS[order], rand = labRandom(seed), s = new Uint8Array(n + order);
  for (let k = 0; k < order; k++) s[k] = rand() < .5 ? 1 : 0;
  s[order - 1] = 1;
  for (let k = order; k < s.length; k++) s[k] = s[k - far] ^ s[k - near];
  return s.subarray(order);
}
// Self-synchronizing: the register holds the last bits sent, so the receiver can fill its own from the line.
function lcScramble(bits, order, seed = 3) {
  const far = order, near = LC_TAPS[order], s = new Uint8Array(bits.length + order);
  s.set(lcKey(order, order, seed));
  for (let k = 0; k < bits.length; k++) s[k + order] = bits[k] ^ s[k + order - far] ^ s[k + order - near];
  return s.subarray(order);
}
function lcDescramble(line, order, past = new Uint8Array(order)) {
  const far = order, near = LC_TAPS[order], at = k => k < 0 ? past[k + order] : line[k];
  return line.map((b, k) => b ^ at(k - far) ^ at(k - near));
}

// ---------------- line codes ----------------
// 8b/10b words for a running disparity of -1, the first bit sent on the left. With +1,
// words that are not balanced are inverted, and so are the two marked balanced ones.
const LC_6B = `100111 011101 101101 110001 110101 101001 011001 111000 111001 100101 010101 110100 001101 101100 011100 010111
  011011 100011 010011 110010 001011 101010 011010 111010 110011 100110 010110 110110 001110 101110 011110 101011`.split(/\s+/);
const LC_4B = "1011 1001 0101 1100 1101 1010 0110 1110".split(" ");
const lcOnes = w => { let n = 0; for (const b of w) n += +b; return n; };
const lcFlip = w => [...w].map(b => 1 - b).join("");
// One byte at a running disparity of -1 or +1. Returns its ten bits and the disparity after it.
function lcWord(byte, rd) {
  const x = byte & 31, y = byte >> 5, pick = (w, special) => rd > 0 && (lcOnes(w) * 2 !== w.length || special) ? lcFlip(w) : w;
  const six = pick(LC_6B[x], x === 7);
  if (lcOnes(six) !== 3) rd = -rd;
  // another word for x.7 where the usual one would make five equal bits in a row
  const swap = y === 7 && (rd < 0 ? [17, 18, 20] : [11, 13, 14]).includes(x);
  const four = pick(swap ? "0111" : LC_4B[y], y === 3);
  if (lcOnes(four) !== 2) rd = -rd;
  return { word: six + four, rd };
}
const LC_CODES = {
  raw: { name: "none", cost: 1, run: Infinity },
  man: { name: "Manchester", cost: 2, run: 2 },
  b8: { name: "8b/10b", cost: 10 / 8, run: 5 },
  b64: { name: "64b/66b", cost: 66 / 64, run: 66 },
};
function lcEncode(bits, code) {
  if (code === "raw") return bits;
  const out = [];
  if (code === "man") for (const b of bits) out.push(b, 1 - b);
  if (code === "b8") for (let k = 0, rd = -1; k + 8 <= bits.length; k += 8) {
    let byte = 0;
    for (let i = 0; i < 8; i++) byte |= bits[k + i] << i;
    const w = lcWord(byte, rd);
    rd = w.rd;
    for (const b of w.word) out.push(+b);
  }
  if (code === "b64") for (let k = 0; k + 64 <= bits.length; k += 64) out.push(0, 1, ...bits.subarray(k, k + 64));
  return Uint8Array.from(out);
}
// Longest row of equal bits.
function lcLongest(line) {
  let best = 1, run = 1;
  for (let k = 1; k < line.length; k++) best = Math.max(best, run = line[k] === line[k - 1] ? run + 1 : 1);
  return best;
}
// Ones less zeros, added up along the line.
const lcSum = line => { let s = 0; return Array.from(line, b => s += b ? 1 : -1); };
// The line bits of a design. `n` of them, or as many as fit.
const lcLine = labMemo(({ data, code, order, n = LC_BITS }) => {
  const payload = lcPayload({ data, n: Math.ceil(n / LC_CODES[code].cost / 64 + 1) * 64 });
  return lcEncode(order ? lcScramble(payload, order) : payload, code).slice(0, n);
}, 24);

// ---------------- the wire ----------------
// The line through a trace that loses `loss` dB at half the payload rate, growing with the
// square root of frequency, and through a capacitor. The pattern repeats, so its spectrum is
// exact. Levels are +-1 as sent.
const lcWave = labMemo(({ data, code, order, loss, cap }) => {
  const line = lcLine({ data, code, order }), S = LAB_OSR, n = line.length * S, re = new Float64Array(n), im = new Float64Array(n), { PI, exp, cos, sin, sqrt } = Math;
  const rate = LC_RATE * LC_CODES[code].cost, k0 = loss / (20 / Math.LN10), tau = LC_OHMS * cap, v = line.length;
  for (let k = 0; k < v; k++) {
    const a = 2 * line[k] - 1, was = 2 * line[(k + v - 1) % v] - 1, next = 2 * line[(k + 1) % v] - 1;
    for (let i = 0; i < S; i++) {          // edges take half a bit
      const u = i / S;
      re[k * S + i] = u < .25 ? (a + was) / 2 + (a - was) / 2 * sin(PI * u * 2) : u > .75 ? (a + next) / 2 - (next - a) / 2 * sin(PI * (1 - u) * 2) : a;
    }
  }
  labFft(re, im);
  for (let k = 0; k < n; k++) {
    const m = k <= n / 2 ? k : k - n, f = m * rate / v, w = 2 * PI * f * tau;
    const loss1 = k0 * sqrt(Math.abs(f) / (LC_RATE / 2)), mag = exp(-loss1), hr = mag * cos(loss1), hi = -mag * sin(loss1) * Math.sign(f);
    const gr = w * w / (1 + w * w), gi = w / (1 + w * w), a = hr * gr - hi * gi, b = hr * gi + hi * gr, x = re[k];
    re[k] = x * a - im[k] * b;
    im[k] = x * b + im[k] * a;
  }
  labFft(re, im, true);
  // the sampling instant with the most room on the worse side of a slicer at zero
  let best = { open: -Infinity, at: 0 };
  for (let at = S / 4; at < S * 2; at++) {
    let one = Infinity, zero = Infinity;
    for (let k = 0; k < v; k++) { const y = re[(k * S + at) % n]; if (line[k]) { if (y < one) one = y; } else if (-y < zero) zero = -y; }
    const open = Math.min(one, zero);
    if (Number.isFinite(open) && open > best.open) best = { open, at };
  }
  if (!Number.isFinite(best.open) || lcLongest(line) >= v) best = { open: 0, at: S / 2 };   // never switches
  return { v: re, line, rate, ...best };
}, 24);
// The same capacitor on a line without a trace, starting empty: [bits, level] corners.
function lcCoupled(line, cap, rate = LC_RATE) {
  const keep = Math.exp(-1 / rate / (LC_OHMS * cap) / 4), at = [];
  let y = 0, was = 0;
  line.forEach((b, k) => {
    y += (b ? 1 : -1) - was;
    was = b ? 1 : -1;
    for (let i = 0; i <= 4; i++) { at.push([k + i / 4, y]); if (i < 4) y *= keep; }
  });
  return at;
}
// Level lost over `run` equal bits.
const lcDroop = (run, cap, rate = LC_RATE) => 1 - Math.exp(-run / rate / (LC_OHMS * cap));

// ---------------- statistics ----------------
// How many runs of each length there are.
function lcRuns(line) {
  const count = [];
  let run = 1;
  for (let k = 1; k <= line.length; k++) if (k < line.length && line[k] === line[k - 1]) run++; else { count[run] = (count[run] || 0) + 1; run = 1; }
  return Array.from(count, c => c || 0);
}
const LC_MANY = 1 << 19;                 // bits or symbols counted
const lcCount = labMemo(({ code }) => lcRuns(lcLine({ data: "random", code, order: 58, n: LC_MANY })));
// Average time until fair coin flips at `rate` give `n` equal ones in a row [s].
const lcWait = (n, rate) => (2 ** n - 1) / rate;

// Which of the first 240 payload bits come out wrong. Either the line has one wrong bit, or
// the receiver starts with the wrong register.
const LC_HIT = 60;
const lcWrong = labMemo(({ side, late }) => {
  const n = 240, order = 58, sent = lcPayload({ data: "random", n }), key = lcKey(order, n), line = side ? sent.map((b, k) => b ^ key[k]) : lcScramble(sent, order).slice();
  if (!late) line[LC_HIT] ^= 1;
  const own = late ? lcKey(order, n, 77) : key, got = side ? line.map((b, k) => b ^ own[k]) : lcDescramble(line, order, late ? undefined : lcKey(order, order));
  return Array.from(got).flatMap((b, k) => b === sent[k] ? [] : [k]);
});

// PAM4 through a decision feedback equalizer whose one tap cancels `tap` of the last symbol.
// A wrong decision feeds back a wrong correction. Precoding sends p = d - p' (mod 4).
const LC_SLIP = 2e-3;                    // symbol error rate without feedback
const LC_NOISE = .5 / labRoot(x => LC_SLIP - 1.5 * eqTail(x), 1, 5);   // rms, in steps between levels
const lcNoise = labMemo(() => labNormals(LC_MANY, 5));
const lcFeedback = labMemo(({ tap, pre }) => {
  const n = LC_MANY, noise = lcNoise({}), rand = labRandom(9), { round, min, max } = Math, sigma = LC_NOISE, count = [];
  let p = 0, was = 0, off = 0, events = 0, wrong = 0, inside = false, now = 0, first = null, trail = null;
  for (let k = 0; k < n; k++) {
    const d = rand() * 4 | 0, x = pre ? (d - p + 4) % 4 : d, y = min(3, max(0, round(x + tap * off + sigma * noise[k])));
    const bad = (pre ? (y + was) % 4 : y) !== d;
    off = x - y;
    p = x;
    was = y;
    if (bad) wrong++;
    if (!inside && off) { inside = true; now = 0; events++; trail = []; }
    if (!inside) continue;
    trail.push({ line: -off, bad });
    if (bad) now++;
    if (off) continue;
    inside = false;                      // the event ends with the first right decision
    count[now] = (count[now] || 0) + 1;
    if (!first && trail.length > (tap > .6 ? 5 : 1)) first = trail;
  }
  return { mean: wrong / events, count: Array.from(count, c => (c || 0) / events), first: first || trail, rate: wrong / n };
});

// PAM4 bit error rate at a signal-to-noise ratio [dB]. Slips go to the next level.
// With levels counted in binary, the middle slip changes two bits.
const lcSlips = snr => eqTail(Math.sqrt(10 ** (snr / 10) / 5));
const lcPamBer = (snr, gray) => lcSlips(snr) * (gray ? .75 : 1);

// ---------------- the lab ----------------
const LC_FEC = 2.4e-4, LC_LIMIT = .1;
const lcFarad = c => c >= .999e-9 ? `${+(c * 1e9).toPrecision(3)} nF` : `${+(c * 1e12).toPrecision(3)} pF`;
const lcPct = (x, d = 0) => `${labSign(100 * x, d)}%`, lcTexPct = (x, d) => lcPct(x, d).replace("%", "\\%").replace("−", "-");
const lcMany = n => n.toLocaleString("en-US"), lcTexMany = n => lcMany(n).replace(/,/g, "{,}");
function lcTime(s) {                     // a duration for people
  for (const [unit, size, below] of [["ns", 1e-9, 1e-6], ["µs", 1e-6, 1e-3], ["ms", 1e-3, 1], ["s", 1, 120], ["minutes", 60, 7200], ["hours", 3600, 172800], ["days", 86400, 2 * LC_YEAR]])
    if (s < below) return `${+(s / size).toPrecision(3)} ${unit}`;
  const y = s / LC_YEAR;
  return y < 1e5 ? `${lcMany(+y.toPrecision(3))} years` : `${labErr(y)} years`;
}
const LC_DATA = { idle: "all zeros", text: "English text", random: "random" };
const LC_KNOBS = {
  data: { label: "Data to send", values: ["idle", "text", "random"], show: v => LC_DATA[v] },
  run: { label: "Equal bits in a row", values: [2, 5, 10, 20, 66, 100, 200, 500, 1000, 2000, 5000], show: lcMany },
  ppm: { label: "Clocks differ by", values: [10, 20, 50, 100, 200, 300], show: v => `${v} ppm` },
  cap: { label: "Coupling capacitor", values: [1e-10, 2.2e-10, 4.7e-10, 1e-9, 2.2e-9, 4.7e-9, 1e-8, 2.2e-8, 4.7e-8, 1e-7], show: lcFarad },
  man: { label: "Manchester code", values: [false, true] },
  byte: { label: "Byte, sent over and over", values: Array.from({ length: 256 }, (_, i) => i), show: v => "0x" + v.toString(16).toUpperCase().padStart(2, "0") },
  code: { label: "Line code", values: ["raw", "man", "b8", "b64"], show: v => LC_CODES[v].name },
  loss: { label: "Trace loss at 5 GHz", values: [0, 2, 4, 6, 8, 10], show: v => `${v} dB` },
  scr: { label: "Scrambler", values: [false, true] },
  order: { label: "Scrambler's register", values: Object.keys(LC_TAPS).map(Number), show: v => `${v} bits` },
  stop: { label: "Longest run the receiver survives", values: labRange(10, 80, 36).map(Math.round), show: v => `${v} bits` },
  late: { label: "Receiver joins midway", values: [false, true] },
  side: { label: "Scrambler runs on its own", values: [false, true] },
  gray: { label: "Gray code", values: [false, true] },
  snr: { label: "Signal-to-noise ratio", values: labRange(16, 20, 41).map(x => +x.toFixed(1)), show: v => `${v.toFixed(1)} dB` },
  tap: { label: "Feedback tap", values: [0, .25, .5, .75, 1], show: v => v.toFixed(2) },
  pre: { label: "Precoding", values: [false, true] },
};
const LC_START = { data: "random", run: 1000, ppm: 100, cap: 1e-9, man: false, byte: 0xB5, code: "raw", loss: 0, scr: false, order: 58, stop: 20, late: false, side: false, gray: false, snr: 17.7, tap: 1, pre: false };
const LC_GUESSES = 1e7;                  // an attacker's tries per second
const LC_SPEC = { open: .55, rate: 10.4e9, run: 66, safe: LC_YEAR, wake: 1e-5 };
const lcHit = order => (2 ** order - 1) / LC_GUESSES;    // average time until a guess is right [s]

const lcRun = labMemo(o => {
  const order = o.scr ? o.order : 0, code = o.man ? "man" : o.code, info = LC_CODES[code], rate = LC_RATE * info.cost;
  const r = { o, order, code, info, rate, drift: o.run * o.ppm * 1e-6, droop: lcDroop(o.run, o.cap), tone: 2 ** o.order / (2 ** o.order - 1) ** 2 };
  const wave = data => lcWave({ data, code, order, loss: o.loss, cap: o.cap }), open = {};
  // Waveforms are large, so lcWave keeps only the last few and this keeps none.
  Object.defineProperty(r, "wave", { get: () => wave(o.data) });
  labLazy(r, "line", () => lcLine({ data: o.data, code, order }));
  labLazy(r, "longest", () => lcLongest(r.line));
  labLazy(r, "worst", () => Object.keys(LC_DATA).map(data => ({ data, open: Math.max(0, wave(data).open) })).reduce((a, b) => b.open < a.open ? b : a));
  labLazy(r, "word", () => lcWord(o.byte, -1));
  labLazy(r, "wrong", () => lcWrong({ side: o.side, late: o.late }));
  labLazy(r, "dfe", () => lcFeedback({ tap: o.tap, pre: o.pre }));
  // time until a hostile packet flattens the line; null where the code allows no long runs
  r.safe = code === "man" || code === "b8" ? null : order ? lcHit(order) : 0;
  return r;
});
const lcChecks = r => [
  [r.worst.open >= LC_SPEC.open, `Eye at least ${lcPct(LC_SPEC.open)} open, any data`, `${labPct(r.worst.open)}, ${LC_DATA[r.worst.data]}`],
  [r.rate <= LC_SPEC.rate, "At most 10.4 GBd", `${(r.rate / 1e9).toFixed(2)} GBd`],
  [r.info.run <= LC_SPEC.run, `An edge within ${LC_SPEC.run} bits, always`, r.info.run > 1e3 ? "no promise" : `within ${r.info.run}`],
  [r.safe === null || r.safe > LC_SPEC.safe, "A killer packet takes over a year", r.safe === null ? "none exists" : r.safe ? lcTime(r.safe) : "first try"],
  [5 * LC_OHMS * r.o.cap <= LC_SPEC.wake, "Settles within 10 µs", lcTime(5 * LC_OHMS * r.o.cap)],
];

// A row of line bits as a square wave around `mid`.
const lcSteps = (line, mid, half) => Array.from(line).flatMap((b, k) => [[k, mid + (b ? half : -half)], [k + 1, mid + (b ? half : -half)]]);
// Line bits as a picture, `width` to a row, ones lit.
function lcRaster(canvas, line, width) {
  const c = labCanvas(canvas);
  if (!c) return;
  const { g, W, H } = c, w = W / width, h = Math.max(4, Math.min(w, 12)), n = Math.min(line.length, Math.floor(H / h) * width);
  g.fillStyle = `rgb(${LAB_INKS.a})`;
  for (let k = 0; k < n; k++) if (line[k]) g.fillRect(k % width * w, Math.floor(k / width) * h, w - .5, h - .5);
}
const lcFigPicture = (width, name) => ({ name, canvas: true, legend: [["a", "one"]], draw(canvas, { now: r }) { lcRaster(canvas, lcLine({ data: r.o.data, code: r.code, order: r.order, n: 32768 }), width); } });
const lcFigEye = { name: "Eye at the receiver, slicer in the middle", canvas: true, draw(canvas, { now: { wave: w } }) {
  labDrawEye(canvas, w.v.subarray(0, 600 * LAB_OSR), w.at, [-2.1, 2.1], LAB_INKS.a, [{ top: w.open, bottom: -w.open, open: w.open, cut: 0 }], .07);
} };
const LC_AGES = [[1e-6, "1 µs"], [1, "1 s"], [86400, "1 day"], [10 * LC_YEAR, "10 yr"], [1e4 * LC_YEAR, "10⁴ yr"], [1e7 * LC_YEAR, "10⁷ yr"]];
const lcFigWait = (at, name, goal) => ({ name, legend: [["a", "average"], ["ink", "now"], ["ok", goal.text]],
  draw(svg, { now: r }) {
    const { from, to, axis, f, x } = at(r);
    labPlot(svg, { x: { from, to, name: axis }, y: { from: 1e-9, to: 1e18, log: true, ticks: LC_AGES, name: "Time" }, marks: [{ y: goal.at, k: "ok" }, { y: 13.8e9 * LC_YEAR, text: "age of the universe" }],
      lines: [{ at: labRange(from, to, 60).map(v => [v, f(v)]), k: "a", wide: true }], dots: [{ x, y: f(x), k: "ink", r: 6, text: lcTime(f(x)) }] });
  } });
const lcBits = w => `\\texttt{${w}}`;
const lcSinc = x => x ? Math.sin(Math.PI * x) / (Math.PI * x) : 1;
// Power density of random data as sent, times the payload's bit rate.
const lcDensity = (f, man) => man ? lcSinc(f / LC_RATE / 2) ** 2 * Math.sin(Math.PI * f / LC_RATE / 2) ** 2 : lcSinc(f / LC_RATE) ** 2;
const lcRateStat = r => ["Line rate", `${(r.rate / 1e9).toFixed(2)} GBd`, `for ${LC_RATE / 1e9} Gb/s of data`];
const lcRunStat = r => ["Longest run", r.longest >= r.line.length ? "never ends" : r.longest === 1 ? "1 bit" : `${r.longest} bits`, `in ${lcMany(r.line.length)} line bits`];
const lcOpenStat = r => ["Eye opening", labPct(r.wave.open), "of the sent level"];
const lcOnesStat = r => ["Ones on the line", lcPct(labMean(Array.from(r.line)), 1), "50% has no steady part"];

const LC_CHAPTERS = [
  {
    name: "No edges", start: { ...LC_START }, knobs: ["run", "ppm"],
    text: "A serial link sends no clock. The receiver finds the bit boundaries from the edges in the data. While the data repeats one bit there are no edges, and it has to count on its own crystal.",
    math: ({ now: r }) => String.raw`<p>Two crystals that differ by $\delta$ drift apart. Over a run of $N$ equal bits the sampling instant moves by</p>
      $$\Delta=N\,\delta=${r.o.run}\times${r.o.ppm}\times10^{-6}$$
      $$=${r.drift.toFixed(3)}\ \text{bits}$$
      <p>At 0.5 it reads the neighboring bit. Noise, jitter and sloping edges need most of that room, so allow a tenth.</p>
      <p>Ethernet allows each crystal $\pm100$ ppm, so two of them can differ by 200 ppm.</p>`,
    ask: "Take that worst pair, 200 ppm. What is the longest run that keeps the drift within 0.1 bit?",
    goal({ now: r, tried }) {
      const ok = r.o.ppm === 200 && r.o.run === 500;
      return [ok, ok ? "500 bits. A receiver can also learn the frequency difference and coast longer, but it always has some limit. All zeros is ordinary data, and nothing so far stops a user from sending a million of them."
        : tried.size > 1 ? r.drift > LC_LIMIT + 1e-9 ? `${r.drift.toFixed(2)} bits is too far.` : r.o.ppm === 200 ? "Within the limit, but the run can be longer." : `Within the limit, but the clocks differ by ${r.o.ppm} ppm. Set 200.` : ""];
    },
    stats: r => [["Drift", r.drift.toFixed(3), "of a bit, at the end of the run"], ["Run", `${lcMany(r.o.run)} bits`, `${lcTime(r.o.run / LC_RATE)} at 10 Gb/s`]],
    figs: [{ name: "The end of the run, and where the receiver samples", legend: [["a", "line"], ["ok", "sampled right"], ["bad", "sampled wrong"]],
      draw(svg, { now: r }) {
        const n = r.o.run, level = k => k >= 0 ? (k + 1) % 2 : k >= -n ? 0 : (k + n) % 2 ? 1 : 0, ks = labRange(-6, 3, 10).map(Math.round);
        labPlot(svg, { x: { from: -6, to: 4, name: "Bits after the end of the run" }, y: { from: -.3, to: 1.4, ticks: [0, 1], name: "Level" }, lines: [{ at: ks.flatMap(k => [[k, level(k)], [k + 1, level(k)]]), k: "a", wide: true }], marks: ks.map(k => ({ x: k })),
          dots: ks.map(k => { const t = k + .5 + (k < -n ? 0 : (k + n + .5) * r.o.ppm * 1e-6), y = level(Math.floor(t)); return { x: t, y, k: Math.floor(t) === k || k < 0 && y === level(k) ? "ok" : "bad", r: 6 }; }).filter(d => d.x < 4) });
      } }, { name: "Drift by length of the run", legend: [["a", "these clocks"], ["ok", "a tenth of a bit"], ["bad", "half a bit"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 1, to: 1e4, log: true, name: "Equal bits in a row" }, y: { from: 1e-5, to: 3, log: true, ticks: labTens(-4, -3, -2, -1, 0), name: "Drift (bits)" }, marks: [{ y: LC_LIMIT, k: "ok" }, { y: .5, k: "bad" }],
          lines: [{ at: [[1, r.o.ppm * 1e-6], [1e4, r.o.ppm * 1e-2]], k: "a", wide: true }], dots: [{ x: r.o.run, y: r.drift, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Wander", start: { ...LC_START, run: 10, cap: 1e-10 }, knobs: ["cap", "run"],
    text: "Most serial links pass through a capacitor, so that the two chips can sit at different voltages. It blocks a steady voltage, and a long run is a steady voltage. The level sags, and the bit after the run starts from the wrong place.",
    math: ({ now: r }) => String.raw`<p>The capacitor charges through both terminations, $R=${LC_OHMS}\ \Omega$ in all:</p>
      $$\tau=RC=${+(LC_OHMS * r.o.cap * 1e9).toPrecision(3)}\ \text{ns}$$
      <p>After $N$ equal bits of length $T$ the level has lost</p>
      $$d=1-e^{-NT/\tau}=${lcTexPct(r.droop, 1)}$$
      <p>and the bits after it sit off center by as much, until the capacitor recovers. This is baseline wander.</p>
      <p>For small losses $d\approx NT/\tau$: ten times the run needs ten times the capacitor.</p>`,
    ask: "Suppose the data never holds more than 66 equal bits. Find the smallest capacitor that then loses at most 10%.",
    goal({ now: r, tried }) {
      const ok = r.o.run === 66 && r.o.cap === 1e-9;
      return [ok, ok ? `1 nF, which loses ${lcPct(r.droop, 1)}. With no limit on the run, no capacitor is big enough. A limit on runs is what a line code can promise.`
        : tried.size > 1 ? r.o.run !== 66 ? `${lcPct(r.droop, 1)} after ${lcMany(r.o.run)} bits. Set the run to 66.` : r.droop > .1 ? `${lcPct(r.droop, 1)} is too much.` : `${lcPct(r.droop, 1)}. A smaller one will do.` : ""];
    },
    stats: r => [["Level lost", lcPct(r.droop, 1), "at the end of the run"], ["Room left", lcPct(1 - r.droop, 1), "for the last bit of the run"], ["Time constant", lcTime(LC_OHMS * r.o.cap), `${lcMany(Math.round(LC_OHMS * r.o.cap * LC_RATE))} bits`]],
    figs: [{ name: "After the capacitor", legend: [["a", "line"], ["ref", "slicer, and the run's two ends"]],
      draw(svg, { now: r }) {
        const n = r.o.run, side = Math.max(20, Math.round(n / 4) * 2), alt = Array.from({ length: side }, (_, k) => k % 2), line = [...alt, ...Array(n - 1).fill(1), ...alt];
        labPlot(svg, { x: { from: -side, to: n + side, name: "Bits after the start of the run" }, y: { from: -2.2, to: 1.4, name: "Level" }, marks: [{ y: 0 }, { x: 0 }, { x: n }], lines: [{ at: lcCoupled(line, r.o.cap).map(([t, y]) => [t - side + 1, y]), k: "a" }] });
      } }, { name: "Level lost by capacitor", legend: [["a", "this run"], ["ok", "10%"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 8e-11, to: 1.2e-7, log: true, ticks: [[1e-10, "100 pF"], [1e-9, "1 nF"], [1e-8, "10 nF"], [1e-7, "100 nF"]], name: "Coupling capacitor" }, y: { from: 0, to: 1, ticks: [0, .25, .5, .75, 1].map(v => [v, lcPct(v)]), name: "Level lost" }, marks: [{ y: .1, k: "ok" }],
          lines: [{ at: labLogRange(8e-11, 1.2e-7, 100).map(c => [c, lcDroop(r.o.run, c)]), k: "a", wide: true }], dots: [{ x: r.o.cap, y: r.droop, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Manchester", start: { ...LC_START }, knobs: ["man", "data"],
    text: "The oldest cure sends every bit twice, the second time inverted: a one becomes 10 and a zero becomes 01. The first Ethernet did the same, with the two swapped.",
    math: ({ now: r }) => String.raw`<p>${r.o.man ? "Every pair holds one 1 and one 0, so the average is exactly zero, and there is an edge in the middle of every bit." : "Uncoded, the average and the edges are whatever the data makes them."}</p>
      <p>For random data at $1/T=10$ Gb/s, the power spectrum as sent is</p>
      ${r.o.man ? String.raw`$$S=T\,\text{sinc}^2\!\left(\tfrac{fT}2\right)\sin^2\!\left(\tfrac{\pi fT}2\right)$$
      <p>The sine makes a hole at zero frequency, which is where the capacitor blocks. The peak moves up to $0.74/T=7.4$ GHz.</p>`
      : String.raw`$$S=T\,\text{sinc}^2(fT)$$<p>Its peak is at zero frequency, which is where the capacitor blocks.</p>`}
      <p>The shortest pulse on the line lasts ${r.o.man ? "$T/2=50$" : "$T=100$"} ps, so the channel has to pass ${r.o.man ? 10 : 5} GHz.</p>`,
    ask: "Send all zeros through it. The long run is gone. What did that cost?",
    answers: [
      ["Twice the bandwidth", ({ now: r }) => !r.o.man ? "Yes. Now switch it on." : `Yes. The line switches at 20 GBd to carry 10 Gb/s. That was fine at 10 Mb/s. Here the transceivers and everything between them would have to work twice as fast.${r.o.data === "idle" ? "" : " Now send all zeros."}`, true],
      ["Half the signal level", () => "The levels are the same as before. Look at how fast the line now has to switch."],
      ["A second wire for the clock", () => "The clock travels inside the data, on the same wire."],
    ],
    goal: s => [s.answered && s.now.o.man && s.now.o.data === "idle", ""],
    stats: r => [lcRateStat(r), lcRunStat(r), lcOnesStat(r)],
    figs: [{ name: "Data and line", legend: [["ref", "data"], ["a", "line"]],
      draw(svg, { now: r }) {
        const n = 24, c = r.info.cost;
        labPlot(svg, { x: { from: 0, to: n, name: "Data bits" }, y: { from: 0, to: 4.4, ticks: [[1, "line"], [3.2, "data"]], name: "" }, lines: [{ at: lcSteps(lcPayload({ data: r.o.data, n }), 3.2, .7), k: "ref" }, { at: lcSteps(r.line.slice(0, n * c), 1, .7).map(([t, y]) => [t / c, y]), k: "a", wide: true }] });
      } }, { name: "Spectrum of random data", legend: [["a", "Manchester"], ["b", "uncoded"]],
      draw(svg, { now: r }) {
        const f = labRange(0, 3e10, 240), of = man => f.map(x => [x / 1e9, lcDensity(x, man)]);
        labPlot(svg, { x: { from: 0, to: 30, name: "Frequency (GHz)" }, y: { from: 0, to: 1.05, name: "Power density" }, lines: [{ at: of(true), k: "a", wide: r.o.man, thin: !r.o.man }, { at: of(false), k: "b", wide: !r.o.man, thin: r.o.man }] });
      } }],
  },
  {
    name: "8b/10b", start: { ...LC_START, code: "b8", byte: 0xB5 }, knobs: ["byte"],
    text: "8b/10b replaces every byte with ten line bits from a table. Only words with four, five or six ones are used. After a word with six, the next one that is not balanced has four, so the difference never builds up.",
    math({ now: r }) {
      const minus = r.word.word, plus = lcWord(r.o.byte, 1).word;
      return String.raw`<p>There are</p>
        $$\binom{10}{5}=252$$
        <p>balanced words, four short of the 256 bytes. So some bytes need words that lean, and those come in two versions. The coder tracks which way the line leans (the running disparity) and picks the version that brings it back.</p>
        <p>This byte is D${r.o.byte & 31}.${r.o.byte >> 5}. After a line with</p>
        $$\begin{aligned}\text{fewer ones}:&\;${lcBits(minus.slice(0, 6))}\,${lcBits(minus.slice(6))}\\\text{more ones}:&\;${lcBits(plus.slice(0, 6))}\,${lcBits(plus.slice(6))}\end{aligned}$$
        <p>with ${lcOnes(minus)} and ${lcOnes(plus)} ones. The table is really two small ones, 5 bits to 6 and 3 to 4, chosen so that data never makes more than five equal bits in a row.</p>`;
    },
    ask: "This byte is sent as 1010101010, balanced. Find a byte that needs one version with six ones and one with four.",
    goal({ now: r, tried }) {
      const ok = r.word.rd > 0;
      return [ok, ok ? `${LC_KNOBS.byte.show(r.o.byte)} goes out as ${r.word.word}, then as ${lcWord(r.o.byte, 1).word}. Over any stretch, ones and zeros differ by a few at most. Some of the words left over mark packet boundaries and idle lines.`
        : tried.size > 1 ? `${r.word.word} has five ones${lcOnes(r.word.word.slice(0, 6)) === 3 ? "" : ": its first six bits lean one way, its last four the other"}.` : ""];
    },
    stats(r) {
      return [["Word", `${lcOnes(r.word.word)} ones`, "of 10, after fewer ones"], ["Longest run", `${lcLongest(lcLine({ data: r.o.byte, code: "b8", order: 0 }))} bits`, "five at most, with any data"], ["Uncoded byte", `${lcPayload({ data: r.o.byte, n: 8 }).reduce((a, b) => a + b, 0)} ones`, "of 8"]];
    },
    figs: [{ name: "The byte repeated, as sent", legend: [["ref", "uncoded"], ["a", "8b/10b"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 0, to: 5, ticks: [0, 1, 2, 3, 4, 5], name: "Bytes" }, y: { from: 0, to: 4.4, ticks: [[1, "8b/10b"], [3.2, "uncoded"]], name: "" }, marks: [1, 2, 3, 4].map(x => ({ x })), lines: [{ at: lcSteps(lcPayload({ data: r.o.byte, n: 40 }), 3.2, .7).map(([t, y]) => [t / 8, y]), k: "ref" },
          { at: lcSteps(lcLine({ data: r.o.byte, code: "b8", order: 0 }).slice(0, 50), 1, .7).map(([t, y]) => [t / 10, y]), k: "a", wide: true }] });
      } }, { name: "Ones less zeros so far", legend: [["ref", "uncoded, this byte"], ["b", "uncoded, random bytes"], ["a", "8b/10b, this byte"]],
      draw(svg, { now: r }) {
        const of = (data, code) => { const per = 8 * LC_CODES[code].cost; return [[0, 0], ...lcSum(lcLine({ data, code, order: 0 }).slice(0, 40 * per)).map((y, k) => [(k + 1) / per, y])]; };
        labPlot(svg, { x: { from: 0, to: 40, name: "Bytes" }, y: { from: -30, to: 30, name: "Ones less zeros" }, marks: [{ y: 0 }], lines: [{ at: of(r.o.byte, "raw"), k: "ref", dash: true }, { at: of("random", "raw"), k: "b" }, { at: of(r.o.byte, "b8"), k: "a", wide: true }] });
      } }],
  },
  {
    name: "64b/66b", start: { ...LC_START, code: "man", loss: 4 }, knobs: ["code", "loss"],
    text: "Ten line bits for eight is 25% extra. 64b/66b puts just two bits, 01 or 10, in front of every 64. They differ, so there is an edge, and they show where each block starts.",
    math: ({ now: r }) => String.raw`<p>To carry 10 Gb/s of data, the line runs at</p>
      $$\begin{aligned}\text{uncoded}&:\;10\\\text{64b/66b}&:\;10\times\tfrac{66}{64}=10.3125\\\text{8b/10b}&:\;10\times\tfrac{10}{8}=12.5\\\text{Manchester}&:\;10\times2=20\end{aligned}$$
      <p>in GBd. The trace has to pass half of that, and its loss grows with $\sqrt f$:</p>
      $$${r.o.loss}\ \text{dB}\times\sqrt{\frac{${(r.rate / 2e9).toFixed(2)}}{5}}=${(r.o.loss * Math.sqrt(r.info.cost)).toFixed(1)}\ \text{dB}$$
      <p>The promise costs less because it is weaker: a certain edge within 66 bits, instead of within five.</p>`,
    ask: "Your transceivers stop at 10.4 GBd. Carry 10 Gb/s with a code that still promises an edge.",
    goal({ now: r, tried }) {
      const ok = r.code === "b64", eye = code => labPct(lcRun({ ...r.o, code }).wave.open);
      return [ok, ok ? `${r.rate / 1e9} GBd. This is what 10 Gb/s Ethernet chose, to keep the line rate down. The eye alone would not decide it: at ${r.o.loss} dB 8b/10b opens ${eye("b8")} and this one ${eye("b64")}. Short runs leave less smear, which makes up for the higher rate as long as nothing equalizes the trace.`
        : r.code === "raw" ? "Slow enough, but it promises nothing." : tried.size > 1 ? `${r.rate / 1e9} GBd is too fast.` : ""];
    },
    stats: r => [lcRateStat(r), ["Extra bits", lcPct(r.info.cost - 1, 1), "on top of the data"], ["Edge promised", r.info.run > 1e3 ? "never" : `within ${r.info.run}`, "bits, whatever the data"], lcOpenStat(r)],
    figs: [lcFigEye, { name: "Trace loss at half the line rate", legend: [["ref", "trace"], ["a", "the codes"], ["ink", "now"]],
      draw(svg, { now: r }) {
        const dot = (code, k, size) => ({ x: 5 * LC_CODES[code].cost, y: -r.o.loss * Math.sqrt(LC_CODES[code].cost), k, r: size, text: code === "raw" ? "uncoded" : code === "b8" ? "" : LC_CODES[code].name });
        labPlot(svg, { x: { from: 0, to: 11, name: "Frequency (GHz)" }, y: { from: -16, to: 1, name: "Trace (dB)" }, lines: [{ at: labRange(0, 11, 120).map(f => [f, -r.o.loss * Math.sqrt(f / 5)]), k: "ref" }],
          dots: [...["man", "b8", ...r.code === "raw" ? [] : ["b64"]].filter(c => c !== r.code).map(c => dot(c, "a", 4)), dot(r.code, "ink", 6)],
          notes: [{ x: 5 * LC_CODES.b8.cost, y: -r.o.loss * Math.sqrt(LC_CODES.b8.cost) - 1.6, text: "8b/10b", k: r.code === "b8" ? "ink" : "a" }] });   // below the line, clear of its neighbor
      } }],
  },
  {
    name: "Scramble", start: { ...LC_START, code: "b64", data: "idle" }, knobs: ["scr", "data"],
    text: "Inside its 64 bits this code leaves the data alone, so all zeros is still all zeros. A scrambler fixes that without adding a bit. It combines each bit with two bits it sent earlier, and the receiver undoes it.",
    math: () => String.raw`<p>With $\oplus$ for exclusive or, $d$ for data and $s$ for the scrambled bits, 64b/66b sends</p>
      $$s_k=d_k\oplus s_{k-39}\oplus s_{k-58}$$
      <p>The receiver has all three, and $x\oplus x=0$:</p>
      $$d_k=s_k\oplus s_{k-39}\oplus s_{k-58}$$
      <p>As a polynomial this is $1+x^{39}+x^{58}$. With all zeros for data, the 58 stages run by themselves and put out a sequence that looks like coin flips.</p>
      <p>The two header bits stay as they are, so that the receiver can find the blocks.</p>`,
    ask: "Keep sending all zeros, and open the eye.",
    goal({ now: r, tried }) {
      const ok = r.o.scr && r.o.data === "idle";
      return [ok, ok ? `${labPct(r.wave.open)} open, at the same line rate. In the picture only the header is left of the pattern: the two columns at the left edge.` : tried.size > 1 && r.o.data !== "idle" ? "Go back to all zeros." : ""];
    },
    stats: r => [lcRunStat(r), lcOpenStat(r), lcOnesStat(r), lcRateStat(r)],
    figs: [lcFigPicture(66, "Line bits, one block of 66 to a row"), lcFigEye],
  },
  {
    name: "Tones", start: { ...LC_START, data: "idle", scr: true, order: 7 }, knobs: ["order"],
    text: "A shift register has a finite number of states, so its output repeats. A repeating signal puts all of its power on a few frequencies, and each of them can disturb a radio nearby. Here is the scrambler alone, without 64b/66b.",
    math: ({ now: r }) => String.raw`<p>A register of $n$ stages with well-chosen taps visits every state but zero:</p>
      $$N=2^n-1=${r.o.order < 24 ? lcTexMany(2 ** r.o.order - 1) : labTex(2 ** r.o.order, 1)}$$
      <p>At 10 GBd it repeats every ${lcTime((2 ** r.o.order - 1) / LC_RATE)}, so its spectrum is a comb with teeth $1/NT$ apart. Each holds</p>
      $$\frac{P_k}{P}=\frac{N+1}{N^2}\,\text{sinc}^2\frac kN$$
      <p>of the power. The first is the strongest:</p>
      $$\frac{P_1}{P}\approx2^{-n}=${labDb(r.tone).toFixed(0)}\ \text{dB}$$
      <p>The total power stays the same. A longer register spreads it over more teeth.</p>`,
    ask: "Find the shortest register that keeps every tone below −40 dB of the total power.",
    goal({ now: r, tried }) {
      const ok = r.o.order === 15, db = `${labSign(labDb(r.tone), 0)} dB`;
      return [ok, ok ? `15 stages, for ${db}. SONET used 7, and the first PCI Express used 16. With the 58 stages of 64b/66b, all zeros repeats only after ${lcTime(2 ** 58 / LC_RATE)}.` : tried.size > 1 ? r.tone > 1e-4 ? `${db} is too strong.` : `${db}. A shorter one will do.` : ""];
    },
    stats: r => [["Strongest tone", `${labSign(labDb(r.tone), 0)} dB`, "of the total power"], ["Repeats after", lcTime((2 ** r.o.order - 1) / LC_RATE), "of all zeros"]],
    figs: [{ name: "Spectrum of scrambled zeros", legend: [["a", "tones"], ["ok", "−40 dB"]],
      draw(svg, { now: r }) {
        const N = 2 ** r.o.order - 1, tooth = f => Math.max(-199, labDb(r.tone * lcSinc(f / 10) ** 2)), few = N < 200;
        labPlot(svg, { x: { from: 0, to: 15, name: few ? "Frequency (GHz)" : "Frequency (GHz), tones too close to draw one by one" }, y: { from: -200, to: 0, name: "Power of each tone (dB)" }, marks: [{ y: -40, k: "ok" }],
          stems: few ? [{ at: Array.from({ length: Math.floor(N * 1.5) }, (_, k) => [(k + 1) * 10 / N, tooth((k + 1) * 10 / N)]), k: "a", base: -200 }] : [], lines: few ? [] : [{ at: labRange(.01, 15, 500).map(f => [f, tooth(f)]), k: "a", wide: true }] });
      } }, lcFigPicture(127, "Line bits, 127 to a row")],
  },
  {
    name: "Luck", start: { ...LC_START, scr: true, stop: 20 }, knobs: ["stop"],
    text: "A scrambler promises nothing. A coin can fall the same way twenty times in a row, and at ten billion flips a second it will. 8b/10b rules long runs out. Scrambling makes them rare, and you decide how rare is enough. Here is the scrambler alone again.",
    math: ({ now: r }) => String.raw`<p>For fair coins, the average wait for $n$ equal bits in a row is $2^n-1$ bits. At $B=${(r.rate / 1e9).toFixed(2)}$ GBd and $n=${r.o.stop}$:</p>
      $$\bar t=\frac{2^{${r.o.stop}}-1}{B}=${labTex(lcWait(r.o.stop, r.rate), 1)}\ \text{s}$$
      <p>Every added bit doubles the wait. The upper plot counts the runs in $${lcTexMany(LC_MANY)}$ bits of each code.</p>
      <p>64b/66b does better than coins: the two header bits always differ, so its runs never pass 66 bits, and those near 66 are rarer than this.</p>`,
    ask: "How long a run must the receiver survive, so that one this long comes less than once in ten years?",
    goal({ now: r, tried }) {
      const t = lcWait(r.o.stop, r.rate), ok = t >= 10 * LC_YEAR && lcWait(r.o.stop - 2, r.rate) < 10 * LC_YEAR;
      return [ok, ok ? `${r.o.stop} bits, once in ${lcTime(t)} on average. In the first chapter two poor crystals could coast for 500 bits, so a scrambled line leaves them plenty of room.` : tried.size > 1 ? t < 10 * LC_YEAR ? `Once in ${lcTime(t)}.` : `Once in ${lcTime(t)}. That is more than needed.` : ""];
    },
    stats: r => [[`${r.o.stop} equal bits`, lcTime(lcWait(r.o.stop, r.rate)), "average wait"], ["Longest, scrambled", `${lcCount({ code: "raw" }).length - 1} bits`, `in ${lcMany(LC_MANY)}`], ["Longest, 8b/10b", `${lcCount({ code: "b8" }).length - 1} bits`, `in ${lcMany(LC_MANY)}`]],
    figs: [{ name: "Runs counted", legend: [["a", "scrambled"], ["b", "8b/10b"], ["ref", "coin flips"]],
      draw(svg) {
        const at = (code, by) => lcCount({ code }).flatMap((c, n) => c ? [[n + by, c]] : []);
        labPlot(svg, { x: { from: 0, to: 24, name: "Length of the run (bits)" }, y: { from: .5, to: 1e6, log: true, ticks: labTens(0, 1, 2, 3, 4, 5), name: "Runs" }, lines: [{ at: labRange(1, 24, 24).map(n => [n, LC_MANY * 2 ** -(n + 1)]), k: "ref", dash: true }], stems: [{ at: at("raw", -.12), k: "a", base: .5 }, { at: at("b8", .12), k: "b", base: .5 }] });
      } }, lcFigWait(r => ({ from: 5, to: 82, axis: "Equal bits in a row", x: r.o.stop, f: n => lcWait(n, r.rate) }), "Average wait for a run", { at: 10 * LC_YEAR, text: "ten years" })],
  },
  {
    name: "Three errors", start: { ...LC_START, code: "b64", scr: true }, knobs: ["late", "side"],
    text: "This receiver mixes three line bits into each data bit, so one wrong line bit spoils three. In the other kind of scrambler the register runs on its own, and both ends just add its output. PCI Express uses that kind.",
    math: ({ now: r }) => r.o.side ? String.raw`<p>The register never sees the data. Both ends add its output $c_k$:</p>
      $$s_k=d_k\oplus c_k,\qquad d_k=s_k\oplus c_k$$
      <p>A line error $e_k$ passes straight through, once:</p>
      $$d_k\oplus e_k$$
      <p>But if the receiver's register is at another place in the sequence, $c'_k\ne c_k$ for half of all bits, and it stays that way. The transmitter has to send a marker that says where to start.</p>`
      : String.raw`<p>With an error $e_k$ on the line, the receiver computes</p>
      $$d_k\oplus e_k\oplus e_{k-39}\oplus e_{k-58}$$
      <p>so one error shows up at once, and again 39 and 58 bits later:</p>
      $$\text{BER}_\text{data}\approx3\,\text{BER}_\text{line}$$
      <p>But everything the receiver needs is in the last 58 bits. Whatever its register held before is gone after that.</p>`,
    ask: "Let the receiver join midway, with each kind of scrambler. What does Ethernet get for its three errors?",
    answers: [
      ["A receiver that needs no starting point", ({ tried }) => new Set([...tried].filter(t => t.o.late).map(t => t.o.side)).size > 1 ? "Yes. After 58 bits it is right, wherever it joined. The other kind needs a marker, but it does not multiply errors." : "Yes. Join midway with each kind to see it.", true],
      ["Weaker tones", () => "Both kinds use the same register, and tones depend on its length."],
      ["Fewer line bits", () => "Neither kind adds a bit."],
    ],
    goal: s => [s.answered && new Set([...s.tried].filter(t => t.o.late).map(t => t.o.side)).size > 1, ""],
    stats: r => [["Data bits wrong", `${r.wrong.length}`, "of the first 240"], ["Last wrong bit", `${r.wrong.at(-1)}`, r.o.late ? "after joining" : `the line error is at ${LC_HIT}`]],
    figs: [{ name: "Wrong bits", legend: [["bad", "data"], ["b", "line"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: 0, to: 240, name: r.o.late ? "Bits since the receiver joined" : "Bits" }, y: { from: 0, to: 3, ticks: [[.8, "data"], [2.2, "line"]], name: "" }, stems: [{ at: r.wrong.map(k => [k, 1.2]), k: "bad", base: .4 }, { at: r.o.late ? [] : [[LC_HIT, 2.6]], k: "b", base: 1.8 }], marks: r.o.late ? [{ x: 58, text: "58 bits" }] : [] });
      } }, { name: "Error rate once it runs", legend: [["a", "this scrambler"], ["ref", "same as the line"]],
      draw(svg, { now: r }) {
        const by = r.o.side ? 1 : 3;
        labPlot(svg, { x: { from: 1e-6, to: 1e-3, log: true, ticks: labTens(-6, -5, -4, -3), name: "Error rate of the line" }, y: { from: 1e-6, to: 1e-2, log: true, ticks: labTens(-6, -5, -4, -3, -2), name: "Error rate of the data" }, lines: [{ at: [[1e-6, 1e-6], [1e-3, 1e-3]], k: "ref", dash: true }, { at: [[1e-6, by * 1e-6], [1e-3, by * 1e-3]], k: "a", wide: true }] });
      } }],
  },
  {
    name: "Killer packets", start: { ...LC_START, cap: 4.7e-10, scr: true, order: 7 }, knobs: ["order"],
    text: "The scrambler is public. Someone who guesses the register's state can send the very bits that cancel it, and the line goes flat. Internet traffic over SONET had this weakness, with a register of 7 stages. Say an attacker makes ten million guesses a second.",
    math: ({ now: r }) => String.raw`<p>If the register puts out $c_k$, choose the data to match:</p>
      $$d_k=c_k\;\Rightarrow\;s_k=c_k\oplus c_k=0$$
      <p>The attacker does not know the state, only that it is one of $2^n-1$. A guess is right once in that many tries, so on average it takes</p>
      $$\bar t=\frac{2^{${r.o.order}}-1}{10^7/\text{s}}=${labTex(lcHit(r.o.order), 1)}\ \text{s}$$
      <p>A wrong guess leaves the line as random as before. This is not encryption: anyone can read the line. It only has to be hard to predict.</p>`,
    ask: "Make the attacker wait more than a year.",
    goal({ now: r, tried }) {
      const t = lcHit(r.o.order), ok = t > LC_YEAR;
      return [ok, ok ? `${lcTime(t)}, with the register of 64b/66b. There even a hit is cut short by the next header. SONET kept its 7 stages and added a second scrambler with 43 for packets.` : tried.size > 1 ? `${lcTime(t)}.` : ""];
    },
    stats: r => [["Average time to a hit", lcTime(lcHit(r.o.order)), "at ten million guesses a second"], ["Chance of a guess", `1 in ${r.o.order < 20 ? lcMany(2 ** r.o.order - 1) : labErr(2 ** r.o.order)}`, ""]],
    figs: [{ name: "After the capacitor: 400 bits from the attacker", legend: [["bad", "right guess"], ["a", "wrong guess"]],
      draw(svg, { now: r }) {
        const n = 400, pad = 100, key = lcKey(r.o.order, n + 2 * pad), of = guess => { const line = key.slice(); for (let k = pad; k < pad + n; k++) line[k] ^= guess[k]; return lcCoupled(line, r.o.cap).map(([t, y]) => [t - pad, y]); };
        labPlot(svg, { x: { from: -pad, to: n + pad, name: "Bits after the packet starts" }, y: { from: -2.4, to: 2.4, name: "Level" }, marks: [{ y: 0 }, { x: 0 }, { x: n }], lines: [{ at: of(lcKey(r.o.order, n + 2 * pad, 8)), k: "a", thin: true }, { at: of(key), k: "bad", wide: true }] });
      } }, lcFigWait(r => ({ from: 5, to: 60, axis: "Stages in the register", x: r.o.order, f: lcHit }), "Average time to a hit", { at: LC_YEAR, text: "a year" })],
  },
  {
    name: "Gray code", start: { ...LC_START }, knobs: ["gray", "snr"],
    text: "PAM4 sends two bits as one of four levels. Which bits go with which level is a code too. Noise almost always slips a symbol to the next level, not two away.",
    math: ({ now: r }) => String.raw`<p>With levels one step $s$ apart, noise $\sigma$ crosses one threshold with probability</p>
      $$q=Q\!\left(\frac{s}{2\sigma}\right)=Q\!\left(\sqrt{\tfrac{\text{SNR}}5}\right)=${labTex(lcSlips(r.o.snr), 1)}$$
      <p>Four levels have six ways to slip, so $\tfrac64q$ of the symbols are wrong. The bits that differ between neighbors:</p>
      ${r.o.gray ? String.raw`$$\texttt{00}\overset1\leftrightarrow\texttt{01}\overset1\leftrightarrow\texttt{11}\overset1\leftrightarrow\texttt{10}$$
      $$\text{BER}=\tfrac12\cdot\tfrac64q\cdot1=\tfrac34q$$` : String.raw`$$\texttt{00}\overset1\leftrightarrow\texttt{01}\overset2\leftrightarrow\texttt{10}\overset1\leftrightarrow\texttt{11}$$
      $$\text{BER}=\tfrac12\cdot\tfrac64q\cdot\tfrac43=q$$`}
      $$=${labTex(lcPamBer(r.o.snr, r.o.gray), 1)}$$`,
    ask: "Get below 2.4×10⁻⁴, a common limit for error correction, with a signal-to-noise ratio of 17.7 dB or less.",
    goal({ now: r, tried }) {
      const b = lcPamBer(r.o.snr, r.o.gray), ok = b < LC_FEC && r.o.snr <= 17.7, need = g => labRoot(x => LC_FEC - lcPamBer(x, g), 14, 22);
      return [ok, ok ? `${labErr(b)}. Swapping two labels removes a quarter of the bit errors and saves ${(need(false) - need(true)).toFixed(2)} dB. It costs nothing, so PAM4 links do it as a matter of course.` : tried.size > 1 ? b >= LC_FEC ? `${labErr(b)} is too many.` : "That took a better signal. Go back to 17.7 dB." : ""];
    },
    stats: r => [["Bit error rate", labErr(lcPamBer(r.o.snr, r.o.gray)), "limit 2.4×10⁻⁴"], ["Symbols wrong", labErr(1.5 * lcSlips(r.o.snr)), "the same for both"], ["Bits per slip", r.o.gray ? "1" : "1.33", "on average"]],
    figs: [{ name: "Levels with noise", legend: [["a", "one bit changes"], ["bad", "two bits change"]],
      draw(svg, { now: r }) {
        const s = 1 / 2 / Math.sqrt(10 ** (r.o.snr / 10) / 5), xs = labRange(-.7, 3.7, 400), names = r.o.gray ? ["00", "01", "11", "10"] : ["00", "01", "10", "11"];
        labPlot(svg, { x: { from: -.7, to: 3.7, ticks: names.map((t, i) => [i, t]), name: "Level at the receiver" }, y: { from: 1e-6, to: 5, log: true, ticks: labTens(-6, -4, -2, 0), name: "Density" }, marks: [0, 1, 2].map(i => ({ x: i + .5, k: !r.o.gray && i === 1 ? "bad" : "a" })),
          lines: names.map((_, i) => ({ at: xs.map(x => [x, Math.exp(-((x - i) ** 2) / 2 / s / s) / s / Math.sqrt(2 * Math.PI)]), k: "ink" })) });
      } }, { name: "Bit error rate", legend: [["a", "Gray"], ["b", "binary"], ["ok", "2.4×10⁻⁴"]],
      draw(svg, { now: r }) {
        const xs = labRange(16, 20, 60), of = g => xs.map(x => [x, lcPamBer(x, g)]);
        labPlot(svg, { x: { from: 16, to: 20, name: "Signal-to-noise ratio (dB)" }, y: { from: 1e-6, to: 1e-2, log: true, ticks: labTens(-6, -5, -4, -3, -2), name: "Bit error rate" }, marks: [{ y: LC_FEC, k: "ok" }], lines: [{ at: of(true), k: "a", wide: r.o.gray }, { at: of(false), k: "b", wide: !r.o.gray }], dots: [{ x: r.o.snr, y: lcPamBer(r.o.snr, r.o.gray), k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Precoding", start: { ...LC_START }, knobs: ["pre", "tap"],
    text: "A decision feedback equalizer (DFE) subtracts what the last symbol left behind. If that decision was wrong it subtracts the wrong amount, and the next symbol tends to go wrong too. Precoding is a code that cleans this up.",
    math: ({ now: r }) => String.raw`<p>With a tap of $h$, a decision wrong by $e$ moves the next sample by $-h\,e$. At $h=1$ that is a full step the other way. It makes another error unless the symbol already sits at that end, so $3/4$ of the time. The mean burst is</p>
      $$\frac1{1-3/4}=4\ \text{symbols}$$
      <p>Its errors alternate: $+1,-1,+1,\dots$ Precoding sends</p>
      $$p_k=(d_k-p_{k-1})\bmod4$$
      <p>and the receiver adds neighbors:</p>
      $$d_k=(p_k+p_{k-1})\bmod4$$
      <p>Inside the burst, neighboring errors cancel. Only its two ends are left. Counted here, over $${lcTexMany(LC_MANY)}$ symbols:</p>
      $$${r.dfe.mean.toFixed(2)}\ \text{wrong symbols per event}$$`,
    ask: "With the full tap, get below 2.2 wrong symbols per event. Then try precoding with no tap at all.",
    goal({ now: r, tried }) {
      const has = tap => [...tried].some(t => t.o.pre && t.o.tap === tap), full = has(1), ok = full && has(0), at = (tap, pre) => lcFeedback({ tap, pre }).mean.toFixed(1);
      return [ok, ok ? `With the full tap, precoding cuts ${at(1, false)} wrong symbols to ${at(1, true)}. Without a tap it turns ${at(0, false)} into ${at(0, true)}, because a single error has two ends as well. So links switch it on only where the tap is large.` : tried.size > 1 ? `${r.dfe.mean.toFixed(1)} wrong symbols per event. ${full ? "Now precoding without a tap." : ""}` : ""];
    },
    stats: r => [["Wrong per event", r.dfe.mean.toFixed(2), "symbols"], ["Largest event", `${r.dfe.count.length - 1}`, "wrong symbols"], ["Symbol error rate", labErr(r.dfe.rate), `of single slips: ${labErr(LC_SLIP)}`]],
    figs: [{ name: "One event", legend: [["b", "error of the decision"], ["bad", "wrong after decoding"]],
      draw(svg, { now: r }) {
        const t = r.dfe.first.slice(0, 16);
        labPlot(svg, { x: { from: -1, to: 16, name: "Symbols" }, y: { from: -1.6, to: 2.6, ticks: [[-1, "−1"], [0, "0"], [1, "+1"], [2, "data"]], name: "Error (levels)" }, marks: [{ y: 0 }], stems: [{ at: t.map((e, k) => [k, e.line]).filter(e => e[1]), k: "b" }], dots: t.flatMap((e, k) => e.bad ? [{ x: k, y: 2, k: "bad", r: 6 }] : []) });
      } }, { name: "Symbols that an event spoils", legend: [["a", "now"]],
      draw(svg, { now: r }) {
        labPlot(svg, { x: { from: -.5, to: 24, name: "Wrong symbols" }, y: { from: 1e-4, to: 1.5, log: true, ticks: labTens(-4, -3, -2, -1, 0), name: "Share of events" }, stems: [{ at: r.dfe.count.flatMap((c, n) => c ? [[n, c]] : []), k: "a", base: 1e-4 }] });
      } }],
  },
  {
    name: "Design", start: { ...LC_START, data: "idle", loss: 4, cap: 1e-10, order: 7 }, knobs: ["code", "scr", "order", "cap", "data"],
    text: "A 10 Gb/s link over a trace that loses 4 dB. Users send whatever they like: nothing, text, or something nasty. The link sleeps to save power, and has to settle quickly when it wakes.",
    math: ({ now: r }) => String.raw`<p><b>The code</b> sets the line rate, $10\times${+r.info.cost.toFixed(5)}=${(r.rate / 1e9).toFixed(2)}$ GBd, and the run it promises.</p>
      <p><b>The scrambler</b> evens out ordinary data. Its length sets how hard it is to cancel.</p>
      <p><b>The capacitor</b> must be large against the runs, here of 66 bits, and small against the wake-up time:</p>
      $$\frac{66\,T}{\tau}=${lcTexPct(66 / r.rate / (LC_OHMS * r.o.cap), 1)}$$
      $$5\,\tau=${+(5e6 * LC_OHMS * r.o.cap).toPrecision(3)}\ \mu\text{s}$$
      <p>The eye shows the data you pick. The list counts the worst of all three.</p>`,
    ask: "Meet every line of the specification.",
    spec: ({ now: r }) => lcChecks(r),
    goal({ now: r }) {
      const ok = lcChecks(r).every(c => c[0]);
      return [ok, ok ? "All met. A little structure for the promises and a long scrambler for everything else, at 3% extra. Faster Ethernet still builds on this, with error correction and Gray-coded PAM4 on top." : ""];
    },
    stats: r => [lcRateStat(r), lcRunStat(r), lcOpenStat(r), ["Worst data", labPct(r.worst.open), LC_DATA[r.worst.data]]],
    figs: [lcFigEye, lcFigPicture(66, "Line bits, 66 to a row")],
  },
];
const lcStats = s => LC_CHAPTERS[s.chapter].stats(s.now);
// What the editor needs: the design's bits, one waveform long.
const lcDesign = r => ({ line: Array.from(r.line), rate: r.rate, loss: r.o.loss, cap: r.o.cap, name: `${r.code === "raw" ? "uncoded" : r.info.name}${r.order ? ", scrambled" : ""}` });
// The line as breakpoints for the editor's PWL source. It waits at zero first, so that the capacitor starts empty.
const LC_LEAD = 1;                       // bits
function lcBreakpoints({ line, rate }) {
  const at = [[0, 0]];
  let was = 0;
  line.forEach((b, k) => {
    const now = b ? 1 : -1;
    if (now !== was) for (let i = 0; i <= 8; i++) at.push([(k + LC_LEAD + (i / 8 - .5) / 2) / rate, was + (now - was) * (1 - Math.cos(Math.PI * i / 8)) / 2]);
    was = now;
  });
  at.push([(line.length + LC_LEAD) / rate, was]);
  return at.map(([t, v]) => `${t.toExponential(6)} ${+v.toFixed(5)}`).join("\n");
}

function initLcLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "lc-lab", title: "Line codes and scrambling", chapters: LC_CHAPTERS, knobs: LC_KNOBS, stats: lcStats, run: lcRun,
      about: `Coders and scramblers work bit by bit. The eyes show ${lcMany(LC_BITS)} line bits that repeat, sent at full level with edges of half a bit, through a trace whose loss grows with the square root of frequency and
        a capacitor into ${LC_OHMS} Ω. They leave out noise, jitter, reflections and equalizers. Waits for runs and for lucky guesses are averages. 64b/66b also has control blocks and 8b/10b control words, which the lab
        never sends. In the PAM4 chapters the noise is Gaussian, and errors with feedback are counted at ${LC_SLIP * 1000} slips per thousand symbols.`,
      edit: ({ now }) => openInEditor(lcDesign(now)),
    });
    stage.open();
  };
}
