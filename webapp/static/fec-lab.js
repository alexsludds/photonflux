// "Error correction on a real link": a full-screen lab that takes the Reed-Solomon (RS) code of
// ec-lab.js to a noisy PAM4 lane, up to the concatenated codes of optical links.
//
// Rates too low to count come from exact sums over the number of wrong symbols.
// tests/fec-lab.test.cjs counts errors against those sums. Needs lab-stage.js, lab-kit.js,
// eq-lab.js (eqTail) and ec-lab.js.

const FC_LIMIT = 1e-12;                  // chance that a code word is lost which the lab accepts
const FC_PAY = 200;                      // data on one lane [Gb/s]

// ---------------- rates ----------------
const fcPick = (() => { const f = [0]; for (let i = 1; i < 1100; i++) f[i] = f[i - 1] + Math.log(i); return (n, k) => f[n] - f[k] - f[n - k]; })();   // ln of n over k
// Chance of more than t wrong symbols among n, each wrong with chance p.
function fcLost(n, t, p) {
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  let s = 0;
  for (let v = t + 1; v <= n; v++) { const term = Math.exp(fcPick(n, v) + v * Math.log(p) + (n - v) * Math.log1p(-p)); s += term; if (v > n * p && term < s * 1e-12) break; }
  return Math.min(1, s);
}
const fcSymbol = ber => -Math.expm1(EC_M * Math.log1p(-ber));      // chance that a symbol of ten bits is wrong
// PAM4 with levels +-1 and +-3 and noise `sigma`: mean square level over noise. 16-QAM has the same error rate at the same SNR.
const fcSigma = snr => Math.sqrt(5 / 10 ** (snr / 10)), fcPam = snr => .75 * eqTail(1 / fcSigma(snr));
const fcSnr = ber => labRoot(x => ber - fcPam(x), 0, 30);
// SNR lost by sending 1/rate times faster over a trace whose loss in dB grows with frequency.
// Noise fills more bandwidth, and an ideal decision feedback receiver pays for the mean loss over its band.
const fcToll = (rate, loss) => -labDb(rate) + loss / 2 * (1 / rate - 1);

// ---------------- bursts ----------------
// A decision feedback equalizer (DFE) with one tap of `tap` main cursors: a wrong decision
// shifts the next sample by 2 * tap towards the opposite error.
function fcChain(snr, tap) {
  const s = fcSigma(snr), first = 1.5 * eqTail(1 / s), again = .75 * (eqTail((1 - 2 * tap) / s) + eqTail((1 + 2 * tap) / s));
  return { first, again, wrong: first / (first + 1 - again) };
}
// Chance of losing an RS word when PAM4 decisions follow that chain. The word owns every
// `depth`-th RS symbol, which is five PAM4 symbols. A 1/(1+D) precoder leaves a wrong symbol only
// where a run of alternating errors starts, and one past its end: where the state changes.
function fcBurst({ snr, tap, depth, precode }, n = 544, t = 15) {
  const { first, again, wrong } = fcChain(snr, tap), T = [[1 - first, first], [1 - again, again]];
  const step = (v, keep) => [0, 1].map(j => [0, 1].reduce((s, i) => s + (keep(i, j) ? v[i] * T[i][j] : 0), 0));
  const through = (i, count, keep) => { let v = [i ? 0 : 1, i]; for (let k = 0; k < count; k++) v = step(v, keep); return v; };
  const good = precode ? (i, j) => i === j : (i, j) => !j, any = () => true;
  const clean = [0, 1].map(i => through(i, 5, good)), all = [0, 1].map(i => through(i, 5, any)), gap = [0, 1].map(i => through(i, 5 * (depth - 1), any));
  // chance that at least one of the five is wrong, summed without taking 1 - clean
  const bad = [0, 1].map(i => { let v = [i ? 0 : 1, i], hit = [0, 0]; for (let k = 0; k < 5; k++) { const h = step(hit, any), b = step(v, (a, c) => !good(a, c)); hit = [h[0] + b[0], h[1] + b[1]]; v = step(v, good); } return hit; });
  const hop = (A, v) => [v[0] * A[0][0] + v[1] * A[1][0], v[0] * A[0][1] + v[1] * A[1][1]];
  let at = Array.from({ length: t + 2 }, () => [0, 0]);              // by wrong symbols so far; the last one is "too many"
  at[0] = [1 - wrong, wrong];
  for (let k = 0; k < n; k++) {
    at = at.map((v, c) => {
      const a = hop(c > t ? all : clean, v), b = c ? hop(bad, at[c - 1]) : [0, 0];
      return hop(gap, [a[0] + b[0], a[1] + b[1]]);
    });
  }
  return { lost: at[t + 1][0] + at[t + 1][1], ber: precode ? (1 - wrong) * first : wrong / 2, run: 1 / (1 - again), first, again, perWord: at };
}
// The same link in random symbols, for the picture and the tests: which PAM4 decisions are wrong, before
// and after the precoder is undone.
function fcSend({ snr, tap }, n, seed) {
  const { round, max, min } = Math, rand = labRandom(seed), noise = labNormals(n, seed + 1), sigma = fcSigma(snr), slip = new Int8Array(n), out = new Uint8Array(n);
  let last = 0, coded = 0, before = 0;   // precoder state at the transmitter, previous decision at the receiver
  for (let k = 0; k < n; k++) {
    const data = rand() * 4 | 0;
    coded = data - coded + 4 & 3;
    const x = coded + sigma / 2 * noise[k] - tap * last, y = max(0, min(3, round(x)));     // levels one apart here
    last = slip[k] = y - coded;
    out[k] = (y + before & 3) !== data;
    before = y;
  }
  return { slip, out };
}

// ---------------- product code ----------------
const FC_SIDE = 64;                      // extended Hamming (64,57) along every row and every column
// One decoder for a line of 64: position i has syndrome i, and the total parity tells odd from even.
function fcLine(line) {
  let s = 0, odd = 0;
  for (let i = 0; i < FC_SIDE; i++) if (line[i]) { s ^= i; odd ^= 1; }
  if (odd) { line[s] ^= 1; return "fixed"; }
  return s ? "stuck" : "clean";          // two errors, or four that cancel, which look clean
}
const FC_SHAPES = { one: [[20, 30]], pair: [[20, 30], [20, 44]], corner: [[20, 30], [20, 44], [41, 30]], square: [[20, 30], [20, 44], [41, 30], [41, 44]] };
function fcScatter(count) {
  const rand = labRandom(1), grid = new Uint8Array(FC_SIDE * FC_SIDE);
  for (let k = 0; k < count;) { const i = rand() * grid.length | 0; if (!grid[i]) { grid[i] = 1; k++; } }
  return grid;
}
// Decode rows, columns, rows and so on. Returns the errors after every pass.
function fcProduct(grid, passes) {
  const out = [grid], line = new Uint8Array(FC_SIDE);
  for (let p = 0; p < passes; p++) {
    const g = Uint8Array.from(out[p]), at = (a, b) => p % 2 ? b * FC_SIDE + a : a * FC_SIDE + b;
    for (let a = 0; a < FC_SIDE; a++) {
      for (let b = 0; b < FC_SIDE; b++) line[b] = g[at(a, b)];
      if (fcLine(line) === "fixed") for (let b = 0; b < FC_SIDE; b++) g[at(a, b)] = line[b];
    }
    out.push(g);
  }
  return out;
}

// ---------------- soft decisions ----------------
const FC_IN = { n: 128, k: 120 };        // extended Hamming inner code: 12 RS symbols and a byte of checks
// Bits of a Gray-coded PAM4 sample are wrong where `slip` says, and `trust` is how much further away the
// nearest level with the other bit is, as a difference of squared distances over 4.
const fcSoftWords = labMemo(({ words }) => {
  const n = words * FC_IN.n / 2, rand = labRandom(21);
  return { noise: labNormals(n, 22), sent: Uint8Array.from({ length: n }, () => rand() * 4 | 0) };
});
function fcRead(level, noise, sigma) {   // [bit 1 wrong, bit 2 wrong, trust 1, trust 2]
  const x = 2 * level - 3 + sigma * noise, a = Math.abs(x);
  return [x > 0 !== level > 1, a < 2 !== (level === 1 || level === 2), a < 2 ? a : 2 * a - 2, Math.abs(a - 2)];
}
// Chase decoding of the extended Hamming code: try every way to flip the `soft` least trusted bits, let the
// hard decoder finish each, and keep the word that overrules the least trust. Decodes errors,
// so all zeros is the word sent. With soft = 0 it is the hard decoder alone.
function fcChase(wrong, trust, soft) {
  const n = FC_IN.n, weak = [], used = new Uint8Array(n);
  for (let k = 0; k < soft; k++) { let best = -1; for (let i = 0; i < n; i++) if (!used[i] && (best < 0 || trust[i] < trust[best])) best = i; used[best] = 1; weak.push(best); }
  let s0 = 0, odd0 = 0, least = Infinity, pick = -1, extra = -1;
  for (let i = 0; i < n; i++) if (wrong[i]) { s0 ^= i; odd0 ^= 1; }
  for (let m = 0; m < 1 << soft; m++) {
    let s = s0, odd = odd0, cost = 0, last = -1;
    for (let k = 0; k < soft; k++) if (m >> k & 1) { s ^= weak[k]; odd ^= 1; cost += trust[weak[k]]; }
    if (odd) {
      last = s;
      const k = weak.indexOf(s);         // flipping a bit twice takes the first flip back
      cost += k >= 0 && m >> k & 1 ? -trust[s] : trust[s];
    } else if (s) continue;
    if (cost < least) { least = cost; pick = m; extra = last; }
  }
  const out = Uint8Array.from(wrong);
  if (pick < 0) return out;              // no candidate: hand the bits on as they came
  for (let k = 0; k < soft; k++) if (pick >> k & 1) out[weak[k]] ^= 1;
  if (extra >= 0) out[extra] ^= 1;
  return out;
}
// Count the wrong bits before the inner decoder, and the wrong RS symbols it leaves behind.
const fcInner = labMemo(({ snr, soft, words }) => {
  const { noise, sent } = fcSoftWords({ words }), sigma = fcSigma(snr), n = FC_IN.n, wrong = new Uint8Array(n), trust = new Float64Array(n);
  let raw = 0, symbols = 0, sample = null;
  for (let w = 0; w < words; w++) {
    let hits = 0;
    for (let i = 0; i < n; i += 2) {
      const j = (w * n + i) / 2, r = fcRead(sent[j], noise[j], sigma);
      wrong[i] = r[0]; wrong[i + 1] = r[1]; trust[i] = r[2]; trust[i + 1] = r[3];
      hits += wrong[i] + wrong[i + 1];
    }
    raw += hits;
    if (!hits) continue;                 // an error-free word passes its checks, and Chase keeps it at no cost
    const out = fcChase(wrong, trust, soft);
    for (let q = 0; q < FC_IN.k; q += EC_M) { let bad = 0; for (let i = q; i < q + EC_M; i++) bad += out[i]; if (bad) symbols++; }
    if (hits > 1 && (!sample || hits === 2 && sample.hits !== 2)) sample = { hits, wrong: wrong.slice(), trust: trust.slice(), out };
  }
  return { raw: raw / words / n, symbol: symbols / words / FC_IN.k * EC_M, sample };
});

// ---------------- limits of any code ----------------
// Net coding gain [dB] of a two-level signal: how much less energy per data bit than no code needs for 1e-15.
const fcGain = (ber, rate) => 20 * Math.log10(ecArg(1e-15) / ecArg(ber)) + labDb(rate);
// Shannon's limit for a code of `rate`, if the decoder sees only bits, or the samples themselves.
function fcShannon(rate, soft) {
  const H = p => p <= 0 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
  const room = ber => {
    if (!soft) return 1 - H(ber);
    const q = ecArg(ber), n = 400;       // amplitude over noise. Average log2(1 + exp(-2qy)) over y = q + noise
    let s = 0;
    for (let i = 0; i < n; i++) { const z = -8 + 16 * (i + .5) / n; s += Math.exp(-z * z / 2) * Math.log2(1 + Math.exp(-2 * q * (q + z))); }
    return 1 - s * 16 / n / Math.sqrt(2 * Math.PI);
  };
  return fcGain(labRoot(p => rate - room(p), 1e-7, .4), rate);
}
const fcLimits = labMemo(({ soft }) => labRange(.015, .3, 16).map(x => [100 * x, fcShannon(1 / (1 + x), soft)]));

// ---------------- the lab ----------------
const FC_RS = { kr4: { name: "RS(528,514)", n: 528, t: 7 }, kp4: { name: "RS(544,514)", n: 544, t: 15 } };
const fcRs = (code, ber) => code === "none" ? -Math.expm1(EC_K * EC_M * Math.log1p(-ber)) : fcLost(FC_RS[code].n, FC_RS[code].t, fcSymbol(ber));
const [fcKr, fcKp] = ["kr4", "kp4"].map(code => Math.exp(labRoot(x => fcRs(code, Math.exp(x)) - FC_LIMIT, Math.log(1e-9), Math.log(.01))));     // bit error rates they accept
const FC_OUTER = fcSymbol(fcKp);         // share of wrong RS symbols that RS(544,514) accepts
const FC_WORDS = 8000;                   // inner words decoded for every setting
const FC_BLOCK = EC_K * EC_M / FC_PAY;   // time to fill one RS word [ns]
// SNR that RS(514 + 2t, 514) needs at the slicer.
const fcNeed = labMemo(({ t }) => fcSnr(Math.exp(labRoot(x => fcLost(EC_K + 2 * t, t, fcSymbol(Math.exp(x))) - FC_LIMIT, Math.log(1e-18), Math.log(.2)))));
const FC_PARITY = [1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 60, 80, 120, 160, 250];
const fcPrice = (t, loss) => { const rate = EC_K / (EC_K + 2 * t), need = fcNeed({ t }), toll = fcToll(rate, loss); return { rate, need, toll, all: need + toll }; };

const FC_CODES = {
  kr4: { name: "RS(528,514)", tag: "RS, t = 7", rate: 514 / 528, wait: FC_BLOCK, depth: 1, n: 528, t: 7, ber: fcKr },
  kp4: { name: "RS(544,514)", tag: "RS, t = 15", rate: 514 / 544, wait: FC_BLOCK, depth: 1, n: 544, t: 15, ber: fcKp },
  kp4x4: { name: "RS(544,514), 4 interleaved", tag: "RS × 4", rate: 514 / 544, wait: 4 * FC_BLOCK, depth: 4, n: 544, t: 15 },
  inner: { name: "RS(544,514) + soft Hamming", tag: "RS + soft", rate: 514 / 544 * 120 / 128, wait: 12 * FC_BLOCK, ber: fcPam(15), needs: 15 },   // counted by the lab itself (tests/fec-lab.test.cjs)
  ofec: { name: "oFEC, soft product code", tag: "oFEC", rate: 111 / 128, wait: 3000, ber: 2e-2, needs: fcSnr(2e-2) },                               // published limit
};
// SNR a code needs at the slicer behind a DFE of `tap`.
const fcAsks = labMemo(({ code, tap }) => {
  const c = FC_CODES[code];
  return c.needs || labRoot(snr => Math.log(FC_LIMIT) - Math.log(fcBurst({ snr, tap, depth: c.depth }, c.n, c.t).lost + 1e-300), 14, 26, 24);
});
const FC_JOBS = {
  board: { name: "Trace on a board", snr: 20, loss: 10, tap: 0, wait: 50, over: .03 },
  cable: { name: "Copper cable, DFE", snr: 19.6, loss: 30, tap: 1, wait: 150, over: .07 },
  fiber: { name: "500 m of fiber", snr: 16.2, loss: 0, tap: 0, wait: 500, over: .2 },
  metro: { name: "Amplified coherent link", snr: 14, loss: 0, tap: 0, wait: 5000, over: .2 },
};
function fcMatch(job, code) {
  const j = FC_JOBS[job], c = FC_CODES[code], have = j.snr - fcToll(c.rate, j.loss), need = fcAsks({ code, tap: j.tap }), over = 1 / c.rate - 1;
  return { have, need, over, wait: c.wait, spare: have - need, ok: [have >= need, c.wait <= j.wait, over <= j.over] };
}

const FC_KNOBS = {
  code: { label: "Code", values: ["none", "kr4", "kp4"], show: v => v === "none" ? "none" : FC_RS[v].name },
  snr: { label: "SNR at the receiver", values: labRange(16, 26, 101).map(x => +x.toFixed(1)), show: v => `${v.toFixed(1)} dB` },
  loss: { label: "Loss of the trace", values: [0, 10, 20, 30, 40], show: v => `${v} dB` },
  t: { label: "Symbols it can fix", values: FC_PARITY, show: v => `${v}` },
  tap: { label: "DFE tap", values: [0, .25, .5, .75, 1], show: v => v.toFixed(2) },
  depth: { label: "Words interleaved", values: [1, 2, 4], show: v => `${v}` },
  precode: { label: "Precoder", values: [false, true] },
  shape: { label: "Errors", values: ["one", "pair", "corner", "square", 40, 60, 100], show: v => ({ one: "one", pair: "two in a row", corner: "three in an L", square: "four in a square" })[v] || `${v} at random` },
  passes: { label: "Decoding passes", values: labRange(0, 10, 11), show: v => `${v}` },
  low: { label: "SNR at the receiver", values: labRange(14.5, 17.5, 13), show: v => `${v.toFixed(2)} dB` },
  soft: { label: "Weakest bits to try", values: [0, 1, 2, 3, 4, 5, 6], show: v => v ? `${v}` : "none" },
  job: { label: "Link", values: Object.keys(FC_JOBS), show: v => FC_JOBS[v].name },
  pick: { label: "Code", values: Object.keys(FC_CODES), show: v => FC_CODES[v].name },
};
const FC_START = { code: "kp4", snr: 17.7, loss: 0, t: 15, tap: 1, depth: 1, precode: false, shape: 40, passes: 0, low: 16, soft: 0, job: "board", pick: "kp4" };
const FC_BURST_SNR = 18.4;

function fcGrid(shape) {
  if (typeof shape === "number") return fcScatter(shape);
  const grid = new Uint8Array(FC_SIDE * FC_SIDE);
  for (const [row, col] of FC_SHAPES[shape]) grid[row * FC_SIDE + col] = 1;
  return grid;
}
const fcPasses = labMemo(({ shape }) => fcProduct(fcGrid(shape), 10)), fcSum = g => g.reduce((a, b) => a + b, 0);

const fcRun = labMemo(o => {
  const r = { o };
  labLazy(r, "ber", () => fcPam(o.snr));
  labLazy(r, "lost", () => fcRs(o.code, r.ber));
  labLazy(r, "price", () => fcPrice(o.t, o.loss));
  labLazy(r, "burst", () => fcBurst({ ...o, snr: FC_BURST_SNR }));
  labLazy(r, "left", () => fcSum(fcPasses({ shape: o.shape })[o.passes]));
  labLazy(r, "inner", () => fcInner({ snr: o.low, soft: o.soft, words: FC_WORDS }));
  labLazy(r, "outer", () => fcLost(544, 15, r.inner.symbol));
  labLazy(r, "match", () => fcMatch(o.job, o.pick));
  return r;
});

// ---------------- text ----------------
const fcPct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const fcRate = b => { if (b < 1e-30) return "under 10⁻³⁰"; const [m, e] = b.toExponential(1).split("e"); return +e ? `${m}×10${labSup(+e)}` : m; };
const fcTex = b => b < 1e-30 ? "0" : b >= .01 ? b.toPrecision(2) : labTex(b);
const fcOften = lost => ecTime(FC_BLOCK * 1e-9 / Math.max(lost, 1e-60));     // how often the lane loses a word
const fcWait = ns => ns < 1000 ? `${ns.toFixed(0)} ns` : `${+(ns / 1000).toFixed(1)} µs`;
const fcGood = lost => lost <= FC_LIMIT ? "within the limit" : "the limit is 10⁻¹²";

// ---------------- figures ----------------
const fcFigTypes = { name: "How close codes come to Shannon's limit", legend: [["a", "limit for bits"], ["b", "limit for samples"], ["ink", "codes"]],
  draw(svg, { now: { o } }) {
    const now = o.pick.replace("x4", "");
    labPlot(svg, { x: { from: 0, to: 26, name: "Overhead (%)" }, y: { from: 4, to: 14, name: "Net coding gain (dB)" }, lines: [{ at: fcLimits({ soft: false }), k: "a" }, { at: fcLimits({ soft: true }), k: "b" }],
      dots: ["kr4", "kp4", "inner", "ofec"].map(id => { const c = FC_CODES[id]; return { x: 100 * (1 / c.rate - 1), y: fcGain(c.ber, c.rate), k: id === now ? "ok" : "ink", r: id === now ? 7 : 5, text: c.tag }; }) });
  } };
// A stretch of simulated decisions with a long burst in it.
const fcLongest = labMemo(({ tap }) => {
  const { slip, out } = fcSend({ snr: 15, tap }, 60000, 4);
  let best = 0, at = 100;
  for (let k = 100, run = 0; k < 59900; k++) { if (slip[k]) { run++; continue; } if (run > best && run <= 22) { best = run; at = k - run; } run = 0; }
  return { slip: slip.slice(at - 7, at + 33), out: out.slice(at - 7, at + 33) };
});

const fcFigRun = { name: "The longest run of errors, simulated at 15 dB", legend: [["bad", "wrong"], ["ref", "right"]],
  draw(svg, { now: { o } }) {
    const { slip, out } = fcLongest({ tap: o.tap }), rows = [[...slip], ...o.precode ? [[...out]] : []], end = rows.at(-1), y = i => rows.length - i, words = ["a", "b", "c", "d"], eight = labRange(0, 7, 8);
    labPlot(svg, { x: { from: -1, to: 40, ticks: labRange(0, 35, 8), name: "PAM4 symbols, five to an RS symbol" }, y: { from: -.6, to: rows.length + .6, ticks: [...rows.map((_, i) => [y(i), i ? "decoded" : "decided"]), [0, "word"]], name: "" },
      bands: eight.map(j => ({ x: [5 * j - .45, 5 * j + 4.45], y: [-.35, .35], k: words[j % o.depth] })),
      dots: rows.flatMap((row, i) => row.map((bad, x) => ({ x, y: y(i), k: bad ? "bad" : "ref", r: bad ? 5 : 2 }))),
      notes: eight.map(j => { const hit = end.slice(5 * j, 5 * j + 5).some(Boolean); return { x: 5 * j + 2, y: -.08, text: "ABCD"[j % o.depth] + (hit ? " ✗" : ""), k: hit ? "bad" : words[j % o.depth] }; }) });
  } };
const fcFigCount = { name: "Wrong symbols in a word", legend: [["ref", "no DFE"], ["a", "now"], ["ok", "limit"]],
  draw(svg, { now }) {
    const row = b => [...b.perWord.slice(0, 16).map((v, i) => [i, Math.max(1e-24, v[0] + v[1])]), [16, Math.max(1e-24, b.lost)]], plain = fcRun({ ...now.o, tap: 0, depth: 1, precode: false }).burst;
    labPlot(svg, { x: { from: -.7, to: 17.2, ticks: [0, 5, 10, 15], name: "Wrong symbols (the last point is 16 or more)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance" }, marks: [{ x: 15.5, k: "bad", text: "uncorrectable" }, { y: FC_LIMIT, k: "ok" }],
      lines: [{ at: row(plain), k: "ref", dash: true }, { at: row(now.burst), k: "a", wide: true }], dots: [{ x: 16, y: now.burst.lost, k: "a", r: 6 }] });
  } };

const fcBurstStats = ({ now: { o, burst: b } }) => [["Bit error rate", fcRate(b.ber), "before correction"], ["Mean run", b.run.toFixed(1), "wrong decisions in a row"], ["Words lost", fcRate(b.lost), fcGood(b.lost)], ["Wait", `${(o.depth * FC_BLOCK).toFixed(0)} ns`, "to collect the words"]];

// ---------------- chapters ----------------
const FC_CHAPTERS = [
  {
    name: "From noise to lost words", start: { ...FC_START }, knobs: ["snr", "code"],
    text: "The last lab placed errors by hand. On a real link, noise does it. The receiver tells four voltage levels apart (PAM4), and noise sometimes pushes a sample over a threshold. The better the signal-to-noise ratio (SNR), the rarer that is. It is given in decibels: 3 dB more is twice the power. RS(544,514) repairs up to 15 wrong symbols in each word.",
    math: s => { const { o, ber, lost } = s.now, rs = FC_RS[o.code]; return ecExplain(s, String.raw`<p>The noise gives a <b>bit error rate</b> of</p>$$p=${fcTex(ber)}$$` + (rs ? String.raw`<p>A symbol has ten bits, so it is wrong about ten times as often. A word has ${rs.n} symbols. On average it has</p>
        $$${rs.n}\times${fcTex(fcSymbol(ber))}=${fcTex(rs.n * fcSymbol(ber))}$$<p>wrong ones. The lower plot shows how often a word has more.</p>` : "<p>Without a code, a single wrong bit spoils the whole block of 5,140.</p>"),
      String.raw`<p>To lose a word, ${rs ? rs.t + 1 : 16} symbols must go wrong at once. If one is rare, that many together are extremely rare:</p>$$P\approx\binom{${rs ? rs.n : 544}}{${rs ? rs.t + 1 : 16}}\,p_s^{${rs ? rs.t + 1 : 16}}$$
        <p>with $p_s$ the chance that one symbol is wrong. That high power makes the curve a cliff: a slightly larger $p_s$ gives a very much larger $P$.</p>
        <p>This lab accepts one lost word in 10¹². RS(544,514) manages that up to a bit error rate of $2.4\times10^{-4}$, the number that Ethernet standards ask of the receiver. Without a code, the link would need ${(fcSnr(FC_LIMIT / 5140) - fcNeed({ t: 15 })).toFixed(1)} dB more SNR.</p>`,
      "A code turns a poor link into a nearly perfect one, up to an edge. Past the edge it fails quickly, so links keep a margin."); },
    ask: "At 17.7 dB, a word has 1.2 wrong symbols on average. How often does one have more than 15? Then lower the SNR by half a decibel.",
    answers: [["One word in a hundred", () => "Far less often. The plot below shows each number of wrong symbols, and every step on its axis is a factor of 10,000."], ["One word in a million", () => "Even less. Read the first red bar in the plot below, for 16 wrong symbols. The bars after it add little."], ["One word in a million million", () => "Yes, or less. On a 200 Gb/s lane that is about one a day. Now take half a decibel away.", true]],
    goal: ({ now: { o, lost }, answered }) => { const there = o.code === "kp4" && o.snr === 17.2; return [answered && there, there ? answered ? `From about one lost word a day to one every ${fcOften(lost)}, for half a decibel. Compare the other codes if you like.` : `One lost word every ${fcOften(lost)} now. Answer the question too.` : answered && o.code === "kp4" && o.snr < 17.2 ? `One lost word every ${fcOften(lost)}. That is more than half a decibel.` : ""]; },
    stats: ({ now: { ber, lost, o } }) => [["Before correction", fcRate(ber), "bit error rate"], ["Words lost", fcRate(lost), fcGood(lost)], ["One lost every", fcOften(lost), `on a ${FC_PAY} Gb/s lane`], ["Wrong symbols", o.code === "none" ? "any" : fcRate(FC_RS[o.code].n * fcSymbol(ber)), o.code === "none" ? "is fatal" : `per word. It can fix ${FC_RS[o.code].t}`]],
    figs: [{ name: "Lost words against SNR", legend: [["ref", "no code"], ["b", "RS(528,514)"], ["a", "RS(544,514)"], ["ok", "limit"]],
      draw(svg, { now: { o, lost } }) {
        const x = labRange(16, 26, 101), of = code => x.map(s => [s, Math.max(1e-24, fcRs(code, fcPam(s)))]);
        labPlot(svg, { x: { from: 16, to: 26, name: "SNR at the receiver (dB)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance to lose a word" }, marks: [{ y: FC_LIMIT, k: "ok" }],
          lines: [{ at: of("none"), k: "ref" }, { at: of("kr4"), k: "b" }, { at: of("kp4"), k: "a" }], dots: [{ x: o.snr, y: lost, k: "ink", r: 6 }] });
      } }, { name: "Wrong symbols in a word", legend: [["ok", "corrected"], ["bad", "uncorrectable"]],
      draw(svg, { now: { o, ber } }) {
        const { n, t } = FC_RS[o.code] || { n: 514, t: 0 }, p = fcSymbol(ber), at = labRange(0, 24, 25).map(v => [v, Math.exp(fcPick(n, v) + v * Math.log(p) + (n - v) * Math.log1p(-p))]).filter(a => a[1] > 1e-20);
        labPlot(svg, { x: { from: -.7, to: 24.7, name: "Wrong symbols" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance" }, marks: [{ x: t + .5, k: "ok", text: t ? `t = ${t}` : "no code" }],
          stems: [{ at: at.filter(a => a[0] <= t), k: "ok", base: 1e-20 }, { at: at.filter(a => a[0] > t), k: "bad", base: 1e-20 }] });
      } }],
  },
  {
    name: "What extra bits cost", start: { ...FC_START, loss: 0, t: 160 }, knobs: ["loss", "t"],
    text: `More spare symbols repair more errors. But the lane must still carry ${FC_PAY} Gb/s of data, so every extra bit makes it run faster. A faster signal lets in more noise, and a copper trace weakens it more.`,
    math: s => { const { o, price: p } = s.now; return ecExplain(s, String.raw`<p>To repair ${o.t} symbols, the code sends ${2 * o.t} spare ones with every 514. The lane runs ${fcPct(1 / p.rate - 1)} faster.</p>
        <p>The receiver needs ${p.need.toFixed(2)} dB for this code, and running faster costs ${p.toll.toFixed(2)} dB. Together:</p>$$${p.need.toFixed(2)}+${p.toll.toFixed(2)}=${p.all.toFixed(2)}\ \text{dB}$$<p>Lower is better.</p>`,
      String.raw`<p>With $R$ the share of data, the lane runs $1/R$ times faster. That costs twice:</p><p>More noise gets in:</p>$$10\log_{10}\frac1R=${(-labDb(p.rate)).toFixed(2)}\ \text{dB}$$
        <p>And a trace with loss $A$ loses more. A good receiver undoes the loss, but it still feels the average over its band, half of the extra loss:</p>$$\frac A2\left(\frac1R-1\right)=${(p.toll + labDb(p.rate)).toFixed(2)}\ \text{dB}$$
        <p>The first spare symbols help a lot, later ones less and less. The price keeps growing. Somewhere they balance.</p>`,
      "Extra bits are not free. The more the trace loses, the fewer spare symbols are worth sending."); },
    ask: "Without loss, this heavy code is the best on the slider. Put in a 30 dB trace, and get within 0.1 dB of the best code for it.",
    goal({ now: { o, price }, tried }) {
      const best = Math.min(...FC_PARITY.map(t => fcPrice(t, o.loss).all)), ok = o.loss === 30 && price.all <= best + .1;
      return [ok, ok ? `${price.all.toFixed(2)} dB, with ${fcPct(1 / price.rate - 1)} extra. RS(544,514) repairs 15 and needs only ${(fcPrice(15, 30).all - best).toFixed(2)} dB more than the best here. It is a good compromise.`
        : o.loss !== 30 ? tried.size > 1 ? "The goal is for a 30 dB trace." : "" : `${price.all.toFixed(2)} dB, ${(price.all - best).toFixed(2)} dB more than the best. ${price.toll > 2 ? "Running faster costs too much." : "It could repair more."}`];
    },
    stats: ({ now: { o, price: p } }) => [["Overhead", fcPct(1 / p.rate - 1), `${2 * o.t} parity symbols`], ["Line rate", `${(FC_PAY / p.rate).toFixed(0)} Gb/s`, `for ${FC_PAY} Gb/s of data`], ["Price", `${p.toll.toFixed(2)} dB`, "for running faster"], ["Link needs", `${p.all.toFixed(2)} dB`, "of SNR before parity is added"]],
    figs: [{ name: "SNR the link needs", legend: [["a", "with this trace"], ["ref", "without loss"], ["ink", "now"]],
      draw(svg, { now: { o, price } }) {
        const of = loss => FC_PARITY.map(t => [200 * t / EC_K, fcPrice(t, loss).all]);
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 15, to: 25, name: "SNR (dB)" }, marks: [{ x: 3000 / EC_K, k: "ok", text: "t = 15" }],
          lines: [{ at: of(0), k: "ref", dash: true }, { at: of(o.loss), k: "a", wide: true }], dots: [{ x: 200 * o.t / EC_K, y: price.all, k: "ink", r: 6 }] });
      } }, { name: "The two sides of the trade", legend: [["ok", "gain over t = 1"], ["bad", "price"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 0, to: 12, name: "dB" }, marks: [{ x: 200 * o.t / EC_K, k: "ink" }],
          lines: [{ at: FC_PARITY.map(t => [200 * t / EC_K, fcNeed({ t: 1 }) - fcNeed({ t })]), k: "ok" }, { at: FC_PARITY.map(t => [200 * t / EC_K, fcPrice(t, o.loss).toll]), k: "bad" }] });
      } }],
  },
  {
    name: "When errors come in bursts", start: { ...FC_START, tap: 0 }, knobs: ["tap", "depth"],
    text: `A trace smears each symbol into the next. Many receivers remove the smear by subtracting a share of their last decision, which is called decision feedback equalization (DFE). If that decision was wrong, they subtract the wrong thing, and the next decision is likely to be wrong too. The SNR stays at ${FC_BURST_SNR} dB.`,
    math: s => { const { o, burst: b } = s.now; return ecExplain(s, String.raw`<p>The tap is the share that the DFE subtracts. After a wrong decision, the next one is wrong with a chance of</p>$$a=${fcTex(b.again)}$$<p>so errors come in runs of ${b.run.toFixed(1)} on average.</p>
        <p>The letters under the upper plot say which word each symbol belongs to. ${o.depth === 1 ? "All go to word A." : `Neighbors go to ${o.depth} different words.`}</p>`,
      String.raw`<p>With a tap of 1 and one word at a time, the bit error rate is only ${fcRate(fcRun({ ...FC_START, tap: 1 }).burst.ber)}. Spread at random, as many errors would lose ${fcRate(fcRs("kp4", fcRun({ ...FC_START, tap: 1 }).burst.ber))} of the words. In runs they lose ${fcRate(fcRun({ ...FC_START, tap: 1 }).burst.lost)}.</p>
        <p>A run hits several neighboring symbols, and a word can afford only 15. <b>Interleaving</b> deals the symbols to several words like cards. Each word then takes only a share of a run.</p>
        <p>The receiver must wait for all of the words to arrive:</p>$$${o.depth}\times${FC_BLOCK.toFixed(1)}=${(o.depth * FC_BLOCK).toFixed(0)}\ \text{ns}$$`,
      "The error rate alone does not tell whether a code will cope. Bursts hurt more, and interleaving spreads them at the cost of delay."); },
    ask: "Raise the tap to 1 and watch the words get lost. Then interleave until the link is back within the limit.",
    goal({ now: { o, burst: b }, tried }) {
      const pass = b.lost <= FC_LIMIT, ok = o.tap === 1 && pass;
      return [ok, ok ? `Back within the limit, with ${fcRate(b.lost)} of the words lost. But the receiver now waits ${(o.depth * FC_BLOCK).toFixed(0)} ns for its words. The next step finds a quicker way.`
        : o.tap < 1 ? tried.size > 1 ? `${fcRate(b.lost)} of the words are lost at a tap of ${o.tap}.` : "" : o.depth === 1 ? `Now ${fcRate(b.lost)} of the words are lost. Interleave them.` : `${fcRate(b.lost)}. Better, but not enough.`];
    },
    stats: s => fcBurstStats(s),
    figs: [fcFigRun, fcFigCount],
  },
  {
    name: "Cancel the middle", start: { ...FC_START, tap: 1, depth: 2 }, knobs: ["depth", "precode"],
    text: "Waiting for four words took 103 ns, and this link allows only 60. A second trick helps. In a run of DFE errors, decisions are too high, too low, too high, in turn. The sender can code its symbols so that such errors cancel. That is called precoding.",
    math: s => { const { o } = s.now; return ecExplain(s, `<p>Two words are interleaved, and the DFE tap is 1. ${o.precode ? "The row “decoded” shows what is left once the precoder is undone." : "Switch the precoder on, and a second row appears in the upper plot."}</p>`,
      String.raw`<p>The receiver adds each decision to the one before it. Inside a run, +1 is followed by −1, and their sum is 0. The errors cancel.</p><p>For those sums to give the data $d$, the sender transmits other symbols $c$. With the levels numbered 0 to 3, and 4 counted as 0 again:</p>$$d_k=c_k+c_{k-1}\pmod4$$<p>An example with a run of three errors:</p>
        $$\begin{array}{r|ccccc}\text{data }d&1&3&3&3&2\\\text{sent }c&1&2&1&2&0\\\text{error}&&+1&-1&+1&\\\text{decided}&1&3&0&3&0\\\hline\text{sums}&1&0&3&3&3\end{array}$$
        <p>Only the first sum of the run and the one just after it are wrong. </p><p>There is a catch: a lone error also has a start and an end, so it counts twice.</p>`,
      "A precoder turns a long run of DFE errors into two. It pays off when errors come in runs."); },
    ask: "Get within the limit without waiting more than 60 ns.",
    goal({ now: { o, burst: b }, tried }) {
      const pass = b.lost <= FC_LIMIT, ok = pass && o.depth <= 2, of = v => fcRate(fcRun({ ...o, ...v }).burst.lost);
      return [ok, ok ? `${fcRate(b.lost)}, in ${(o.depth * FC_BLOCK).toFixed(0)} ns. It takes both tricks: ${of({ precode: false })} without the precoder, ${of({ depth: 1 })} without interleaving.`
        : pass ? `${fcRate(b.lost)}, but it waits ${(o.depth * FC_BLOCK).toFixed(0)} ns.` : tried.size > 1 ? `${fcRate(b.lost)}. Not enough yet.` : ""];
    },
    stats: s => fcBurstStats(s),
    figs: [fcFigRun, fcFigCount],
  },
  {
    name: "Rows and columns", start: { ...FC_START }, knobs: ["shape", "passes"], beside: true,
    text: "Can weak codes add up to a strong one? Put 4,096 bits in a square. Protect every row and every column with a Hamming code that repairs one error. First repair the rows, then the columns, then the rows again. This is a product code.",
    math: s => ecExplain(s, "<p>A line with one error is repaired. A line with two is left alone, because the code notices them but cannot place them. (Each line has one more parity bit than the Hamming code you know, over the whole line. That raises the distance from 3 to 4.) With three it may even add a wrong bit.</p><p>Move the passes one by one, and watch columns finish what rows could not.</p>",
      String.raw`<p>A row that is stuck with two errors needs only one of its columns to repair one of them. Then the row can do the rest. So the errors dissolve, step by step.</p>
        <p>Four errors at the corners of a square block this. Every row and every column involved sees two. This is a <b>stall pattern</b>, and it makes a product code word uncorrectable.</p><p>There are about four million places for such a square. At 40 random errors, the expected number of full ones is</p>
        $$\binom{64}{2}^{2}\left(\frac{40}{4096}\right)^4\approx${((64 * 63 / 2) ** 2 * (40 / 4096) ** 4).toFixed(3)}$$<p>It falls only with the fourth power of the error rate, not with the sixteenth as before. So a better signal helps slowly here. This is called an <b>error floor</b>.</p>`,
      "Simple codes that help each other can repair many errors. What defeats them is not the number of errors but a pattern in which every line is stuck."),
    ask: "Repair the 40 random errors. Then find the smallest pattern that survives all 10 passes.",
    goal({ now: { o, left }, tried }) {
      const all = [...tried], clean = all.some(r => r.o.shape === 40 && !r.left), stall = all.some(r => r.o.shape === "square" && r.o.passes === 10);
      return [clean && stall, clean && stall ? "Forty errors were repaired and four were not. Stronger lines help: if each repairs three errors, the smallest stall pattern has 4 × 4 = 16."
        : clean ? o.shape === 40 ? left ? `${left} left.` : "All repaired. Now try the small patterns, with 10 passes." : !left ? "Gone." : o.passes < 10 ? "Not repaired yet. Give it all 10 passes." : "It survives, but there is a smaller one." : tried.size > 1 ? `${left} left after ${ecPlural(o.passes, "pass", "passes")}.` + (o.shape === 40 ? "" : " Repair the 40 random errors too.") : ""];
    },
    stats({ now: { o, left } }) {
      const at = fcPasses({ shape: o.shape }), change = o.passes ? left - fcSum(at[o.passes - 1]) : 0;
      return [["Wrong bits", `${left}`, "of 4,096"], ["At the start", `${fcSum(at[0])}`, ""], ["Last pass", o.passes ? o.passes % 2 ? "rows" : "columns" : "none", o.passes ? change ? `${Math.abs(change)} ${change < 0 ? "fewer" : "more"}` : "same number as before" : ""], ["Data bits", fcPct((57 / 64) ** 2, 0), "57 × 57 of 64 × 64"]];
    },
    figs: [{ name: "The square", legend: [["bad", "wrong"], ["b", "made wrong by the decoder"], ["ok", "fixed"]],
      draw(svg, { now: { o } }) {
        const g = fcPasses({ shape: o.shape }), is = g[o.passes], dots = [];
        g[0].forEach((was, i) => { if (was || is[i]) dots.push({ x: i % FC_SIDE, y: Math.floor(i / FC_SIDE), k: is[i] ? was ? "bad" : "b" : "ok", r: is[i] ? 5 : 2.5 }); });
        labPlot(svg, { x: { from: -1, to: 64, ticks: [0, 16, 32, 48, 63], name: "Column" }, y: { from: 64, to: -1, ticks: [0, 16, 32, 48, 63], name: "Row" }, dots });
      } }, { name: "Wrong bits after each pass", legend: [["a", "these errors"], ["ink", "now"]],
      draw(svg, { now: { o, left } }) {
        const at = fcPasses({ shape: o.shape }).map((g, i) => [i, fcSum(g)]);
        labPlot(svg, { x: { from: -.3, to: 10.3, ticks: [0, 2, 4, 6, 8, 10], name: "Passes" }, y: { from: 0, to: Math.max(5, at[0][1]) * 1.15, name: "Wrong bits" }, lines: [{ at: at.slice(0, o.passes + 1), k: "a", wide: true }], dots: [{ x: o.passes, y: left, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Use the doubt", start: { ...FC_START }, knobs: ["low", "soft"],
    text: "So far the decoder got plain bits. But the receiver knows more: a sample right next to a threshold is a guess, one far from it is certain. Here a small Hamming code goes first and uses that knowledge. The RS code then repairs what is left.",
    math: s => { const { o, inner, outer } = s.now; return ecExplain(s, String.raw`<p>The upper plot is one word of 128 bits. A tall bar is a bit the receiver trusts. The wrong ones are red, and they are short.</p><p>The decoder flips its ${o.soft || "zero"} least trusted bits in every combination, which makes ${ecPlural(1 << o.soft, "attempt")}. Each time, the Hamming code repairs one more. It keeps the version that contradicts the least trust.</p>
        <p>After that, ${fcTex(inner.symbol).includes("times") ? `$${fcTex(inner.symbol)}$` : fcTex(inner.symbol)} of the RS symbols are still wrong. The RS code can take $${labTex(FC_OUTER)}$.</p>`,
      String.raw`<p>Like the lines of the square, this Hamming code has distance 4. From bits alone it repairs one error, and two are uncorrectable.</p><p>With trust, two errors are often easy. Both are usually among the least trusted bits. So one of the attempts flips one of them back, and the code repairs the other. This is <b>Chase decoding</b>, a kind of <b>soft decision</b> decoding.</p>
        <p>Alone, the RS code needs ${fcNeed({ t: 15 }).toFixed(1)} dB. The pair works at 15.25 dB. Its extra bits cost another 0.28 dB, so it needs 15.53 dB in all.</p>`,
      "Do not throw away how sure the receiver was. Soft decisions repair errors that bits alone cannot."); },
    ask: "Lower the SNR to 15.25 dB. Then stay within the limit with as few attempts as you can.",
    goal({ now: { o, inner, outer }, tried }) {
      const pass = outer <= FC_LIMIT, spare = pass && o.soft && fcRun({ ...o, soft: o.soft - 1 }).outer <= FC_LIMIT, ok = o.low === 15.25 && pass && !spare;
      return [ok, ok ? `${1 << o.soft} attempts for every word. The link now lives with a bit error rate of ${fcRate(inner.raw)}, ${(inner.raw / fcKp).toFixed(0)} times what RS(544,514) can take alone.`
        : o.low !== 15.25 ? tried.size > 1 ? `${pass ? "Within the limit" : "Too many lost"} at ${o.low.toFixed(2)} dB. ${o.low > 15.25 ? "Go lower." : "That is lower than asked."}` : "" : pass ? "It passes. Fewer attempts would do." : `${fcRate(outer)} of the words are lost. ${o.soft ? "Try more of the weak bits." : "Let the decoder try some of the weak bits."}`];
    },
    stats: ({ now: { o, inner, outer } }) => [["Before correction", fcRate(inner.raw), "bit error rate, counted"], ["After Hamming", inner.symbol ? fcRate(inner.symbol) : "none seen", "wrong RS symbols, counted"], ["Words lost", fcRate(outer), fcGood(outer)], ["Attempts", `${1 << o.soft}`, "per Hamming word"]],
    figs: [{ name: "One Hamming word", wide: true, legend: [["ref", "right"], ["bad", "wrong"], ["b", "bits it tries to flip"]],
      draw(svg, { now: { o, inner } }) {
        const { wrong, trust, out } = inner.sample, all = [...trust.keys()], weak = [...all].sort((a, b) => trust[a] - trust[b]).slice(0, o.soft), left = fcSum(out);
        labPlot(svg, { x: { from: -2, to: 129, ticks: [0, 32, 64, 96, 127], name: "Bit" }, y: { from: 0, to: 5.4, ticks: [0, 1, 2, 3, 4], name: "Trust" }, stems: [{ at: all.filter(i => !wrong[i]).map(i => [i, Math.min(4.6, trust[i])]), k: "ref" }, { at: all.filter(i => wrong[i]).map(i => [i, Math.max(.08, trust[i])]), k: "bad" }],
          dots: weak.map(i => ({ x: i, y: trust[i], k: "b", r: 5 })), notes: [{ x: 64, y: 4.9, text: left ? `${left} still wrong after decoding` : "Decoded correctly", k: left ? "bad" : "ok" }] });
      } }, { name: "Wrong symbols the RS code gets", wide: true, legend: [["ref", "no Hamming code"], ["a", "tried"], ["ink", "now"], ["ok", "limit"]],
      draw(svg, { now, tried }) {
        const low = v => Math.max(1.2e-5, v);
        labPlot(svg, { x: { from: 14.3, to: 17.7, name: "SNR at the receiver (dB)" }, y: { from: 1e-5, to: .1, log: true, ticks: labTens(-5, -4, -3, -2, -1), name: "Share of symbols" }, marks: [{ y: FC_OUTER, k: "ok" }], lines: [{ at: labRange(14.5, 17.5, 31).map(s => [s, fcSymbol(fcPam(s))]), k: "ref" }],
          dots: [...[...tried].filter(r => r !== now).map(r => ({ x: r.o.low, y: low(r.inner.symbol), k: "a", r: 4 })), { x: now.o.low, y: low(now.inner.symbol), k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Choose a code", start: { ...FC_START }, knobs: ["job", "pick"],
    text: "Four links, five codes. Each link has its own SNR, and its own limits on waiting and on extra bits. oFEC is a large product code with soft decisions, used in long fiber links. Such links are called coherent.",
    math(s) {
      const { o, match: m } = s.now, j = FC_JOBS[o.job], toll = (j.snr - m.have).toFixed(2);
      return ecExplain(s, String.raw`<p><b>${j.name}</b>, with ${j.snr} dB of SNR.</p><p>Running ${fcPct(m.over)} faster${j.loss ? ` over ${j.loss} dB of loss` : ""} costs ${toll} dB. The code needs ${m.need.toFixed(2)} dB${!j.tap ? "" : FC_CODES[o.pick].needs ? " for random errors, and more with the bursts of this DFE" : " with the bursts of this DFE"}. That leaves</p>
        $$${j.snr}-${toll}-${m.need.toFixed(2)}=${m.spare.toFixed(2)}\ \text{dB}$$<p>The decoder waits ${fcWait(m.wait)} for its bits. This link allows ${fcWait(j.wait)}.</p>`,
        `<p><b>Trace on a board.</b> The signal is good and time is short, so the lightest code will do.</p><p><b>Copper cable.</b> The DFE makes bursts, so the words are interleaved.</p><p><b>500 m of fiber.</b> Light is scarce, so a soft inner code earns its delay.</p>
         <p><b>Coherent link.</b> The fiber itself delays the signal by hundreds of microseconds. Three more do not matter, so it takes the strongest code.</p>
         <p>The lower plot compares the codes. <b>Net coding gain</b> is the signal power a code saves, after paying for its extra bits. <b>Shannon's limit</b> is the most that any code can save. It is higher for a decoder that sees the samples, not only bits.</p>`,
        "There is no best code. SNR, the pattern of the errors, delay and extra bits decide.");
    },
    ask: "Find a code for each of the four links.",
    spec: ({ tried }) => Object.entries(FC_JOBS).map(([job, j]) => { const r = [...tried].find(r => r.o.job === job && r.match.ok.every(Boolean)); return [!!r, j.name, r ? FC_CODES[r.o.pick].tag : ""]; }),
    goal(s) {
      const { o, match: m } = s.now, j = FC_JOBS[o.job], [snr, wait, over] = m.ok;
      if (this.spec(s).every(x => x[0])) return [true, "All four. The editor opens the link on screen, before correction."];
      return [false, snr && wait && over ? "This one works. Next link." : [!snr && `It is ${(-m.spare).toFixed(1)} dB short.`, !wait && `It waits ${fcWait(m.wait)}, and ${fcWait(j.wait)} is allowed.`, !over && `It sends ${fcPct(m.over)} extra, and ${fcPct(j.over, 0)} is allowed.`].filter(Boolean).join(" ")];
    },
    stats: ({ now: { o, match: m } }) => [["To spare", `${labSign(m.spare, 1)} dB`, !m.ok[0] ? "too many words get lost" : FC_JOBS[o.job].tap && FC_CODES[o.pick].needs ? "if errors were random" : "enough"], ["Wait", fcWait(m.wait), `${fcWait(FC_JOBS[o.job].wait)} allowed`], ["Overhead", fcPct(m.over), `${fcPct(FC_JOBS[o.job].over, 0)} allowed`], ["Line rate", `${(FC_PAY * (1 + m.over)).toFixed(0)} Gb/s`, `for ${FC_PAY} Gb/s of data`]],
    figs: [{ name: "SNR this link would need", legend: [["ok", "works"], ["bad", "more than it has"], ["b", "too slow, or too much overhead"]],
      draw(svg, { now: { o } }) {
        const all = Object.keys(FC_CODES).map(code => fcMatch(o.job, code)), { snr } = FC_JOBS[o.job], at = FC_KNOBS.pick.values.indexOf(o.pick), kind = m => !m.ok[0] ? "bad" : m.ok[1] && m.ok[2] ? "ok" : "b";
        labPlot(svg, { x: { from: -.6, to: 4.6, ticks: Object.values(FC_CODES).map((c, i) => [i, c.tag]), name: "" }, y: { from: 12, to: 26, name: "SNR before parity (dB)" }, marks: [{ y: snr, k: "ink", text: "what it has" }], bands: [{ x: [at - .4, at + .4], k: "ref" }],
          stems: ["ok", "bad", "b"].map(k => ({ k, base: 12, at: all.flatMap((m, i) => kind(m) === k ? [[i, snr - m.spare]] : []) })), dots: all.map((m, i) => ({ x: i, y: snr - m.spare, k: kind(m), r: 5 })) });
      } }, fcFigTypes],
  },
];
const fcStats = s => FC_CHAPTERS[s.chapter].stats(s);

// The link of the last chapter as example 13 can show it: PAM4 of +-0.5 V, with the noise that gives its SNR.
const fcDesign = ({ o, match }) => ({ name: FC_JOBS[o.job].name, snr: match.have, noise_rms: Math.sqrt(5 / 36 / 10 ** (match.have / 10)) });

function initFecLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "fec-lab", title: "Error correction on a real link", chapters: FC_CHAPTERS, knobs: FC_KNOBS, stats: fcStats, run: fcRun,
      about: `Every Hamming and product word on screen is really decoded. Rates too low to count are exact sums, for independent errors or for the DFE's chain of errors.
        A lost word in 10¹² is this lab's limit. Standards limit the frame loss ratio instead, which leads to nearly the same bit error rates. The noise is Gaussian. The trust in a bit is how much nearer the sample is, in squared distance, to a level with that bit than to one with the other. The DFE has one tap, and its bursts alternate in sign. Behind the soft
        Hamming code, an ideal interleaver sends the 12 symbols of each inner word to 12 RS words, and ${FC_WORDS.toLocaleString("en-US")} inner words are decoded per setting. Waiting times count only the time to collect a block.
        oFEC is not simulated: its limit of 2×10⁻² is the published one, and its 3 µs is an assumption. The four links are made up. The coherent one carries 16-QAM, which has the error rate of PAM4 at the same SNR.`,
      edit: ({ now }) => openInEditor(fcDesign(now)),
    });
    stage.open();
  };
}
