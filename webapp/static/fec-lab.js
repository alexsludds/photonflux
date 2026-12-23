// "Forward error correction": a full-screen lab on the codes that clean up a link's bit
// errors, from a seven-bit Hamming word to the concatenated codes of optical links.
//
// Every decoder here is real. The lab encodes, breaks and decodes Hamming and Reed-Solomon
// (RS) words in the browser. Rates too low to count come from exact sums over the number of
// wrong symbols. tests/fec-lab.test.cjs counts errors against those sums, and
// tests/test_fec_lab.py decodes with independent code. Needs lab-stage.js, lab-kit.js and
// eq-lab.js (eqTail).

const FC_LIMIT = 1e-12;                  // chance that a code word is lost which the lab accepts
const FC_K = 514, FC_M = 10;             // RS data symbols, and bits in each
const FC_PAY = 200;                      // data on one lane [Gb/s]

// ---------------- small codes ----------------
// Hamming (7,4): position p of 1..7 takes part in check i if bit i of p is set. Checks sit at 1, 2 and 4.
const fcSyndrome = word => { let s = 0; for (let p = 1; p <= 7; p++) if (word >> p - 1 & 1) s ^= p; return s; };
const fcWeight = w => { let n = 0; for (; w; w &= w - 1) n++; return n; };
const FC_SMALL = {
  parity: { name: "Parity (8,7)", n: 8, k: 7, d: 2 }, repeat: { name: "Repeat 3 times", n: 3, k: 1, d: 3 },
  hamming: { name: "Hamming (7,4)", n: 7, k: 4, d: 3 }, extended: { name: "Hamming (8,4)", n: 8, k: 4, d: 4 },
};
// Decode an error pattern of a small code sent as all zeros, which stands for every word of
// a linear code. Returns the pattern left over, or null where the decoder gives up.
function fcSmall(code, e) {
  if (code === "parity") return fcWeight(e) & 1 ? null : e;
  if (code === "repeat") return fcWeight(e) > 1 ? 7 : 0;
  const s = fcSyndrome(e & 127);
  if (code === "hamming") return s ? e ^ 1 << s - 1 : e;
  if (fcWeight(e) & 1) return e ^ (s ? 1 << s - 1 : 128);          // an odd number of errors: take it for one
  return s ? null : e;                                             // an even number, but not a code word: at least two
}
// The fate of every pattern of `errors` wrong bits, as shares.
function fcFates(code, errors) {
  const out = { fixed: 0, flagged: 0, wrong: 0 }, { n } = FC_SMALL[code];
  let all = 0;
  for (let e = 0; e < 1 << n; e++) if (fcWeight(e) === errors) { const r = fcSmall(code, e); out[r === null ? "flagged" : r ? "wrong" : "fixed"]++; all++; }
  for (const k in out) out[k] /= all;
  return out;
}

// ---------------- Reed-Solomon over GF(1024) ----------------
// The field of IEEE 802.3's RS(528,514) and RS(544,514): x^10 + x^3 + 1, first root alpha^0.
const [fcExp, fcLog] = (() => {
  const exp = new Uint16Array(2046), log = new Uint16Array(1024);
  for (let i = 0, x = 1; i < 1023; i++) { exp[i] = exp[i + 1023] = x; log[x] = i; x <<= 1; if (x & 1024) x ^= 0x409; }
  return [exp, log];
})();
const fcMul = (a, b) => a && b ? fcExp[fcLog[a] + fcLog[b]] : 0, fcDiv = (a, b) => a ? fcExp[fcLog[a] + 1023 - fcLog[b]] : 0;
// `data` first, then n - k parity symbols. Index 0 is the highest power of x.
function fcEncode(data, parity) {
  let g = [1];                           // highest power first
  for (let i = 0; i < parity; i++) { const out = [...g, 0]; g.forEach((c, j) => { out[j + 1] ^= fcMul(c, fcExp[i]); }); g = out; }
  const rest = new Array(parity).fill(0);
  for (const d of data) { const f = d ^ rest.shift(); rest.push(0); if (f) for (let j = 0; j < parity; j++) rest[j] ^= fcMul(f, g[j + 1]); }
  return [...data, ...rest];
}
// Syndromes, Berlekamp-Massey, a search for the roots, then Forney's formula. `degree` is how
// many errors the locator claims, `roots` how many it can place. They must agree.
function fcDecode(word, parity) {
  const n = word.length, S = Array.from({ length: parity }, (_, i) => { let s = 0; for (const c of word) s = fcMul(s, fcExp[i]) ^ c; return s; });
  if (S.every(s => !s)) return { ok: true, degree: 0, roots: 0, word: [...word] };
  let L = 0, C = [1], B = [1], m = 1, b = 1;
  for (let r = 0; r < parity; r++) {
    let d = S[r];
    for (let i = 1; i <= L; i++) d ^= fcMul(C[i] || 0, S[r - i]);
    if (!d) { m++; continue; }
    const T = C, f = fcDiv(d, b);
    C = Array.from({ length: Math.max(C.length, B.length + m) }, (_, i) => (C[i] || 0) ^ (i >= m ? fcMul(f, B[i - m] || 0) : 0));
    if (2 * L <= r) { L = r + 1 - L; B = T; b = d; m = 1; } else m++;
  }
  const at = [];
  for (let p = 0; p < n; p++) {          // is alpha^-p a root? Position p counts from the end of the word
    let s = 0;
    for (let i = C.length - 1; i >= 0; i--) s = fcMul(s, fcExp[(1023 - p) % 1023]) ^ C[i];
    if (!s) at.push(p);
  }
  if (at.length !== L || 2 * L > parity) return { ok: false, degree: L, roots: at.length, word: [...word] };
  const out = [...word], W = Array.from({ length: L }, (_, i) => { let s = 0; for (let j = 0; j <= i; j++) s ^= fcMul(C[j] || 0, S[i - j]); return s; });
  for (const p of at) {
    const inv = fcExp[(1023 - p) % 1023], value = a => a.reduceRight((s, c) => fcMul(s, inv) ^ c, 0);
    let slope = 0;                       // derivative of the locator: odd powers only
    for (let i = 1; i < C.length; i += 2) { let term = C[i]; for (let j = 1; j < i; j++) term = fcMul(term, inv); slope ^= term; }
    out[n - 1 - p] ^= fcMul(fcExp[p], fcDiv(value(W), slope));
  }
  return { ok: true, degree: L, roots: at.length, word: out };
}
const fcWord = labMemo(({ parity }) => { const rand = labRandom(3); return fcEncode(Array.from({ length: FC_K }, () => rand() * 1024 | 0), parity); });
// Send a word through `flips`, a mask of wrong bits per symbol.
function fcTry(parity, flips) {
  const sent = fcWord({ parity }), got = sent.map((c, i) => c ^ flips[i]), out = fcDecode(got, parity);
  return { ...out, flips, hit: flips.filter(Boolean).length, bits: flips.reduce((s, f) => s + fcWeight(f), 0), left: out.word.filter((c, i) => c !== sent[i]).length };
}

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
const fcSymbol = ber => -Math.expm1(FC_M * Math.log1p(-ber));      // chance that a symbol of ten bits is wrong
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
    for (let q = 0; q < FC_IN.k; q += FC_M) { let bad = 0; for (let i = q; i < q + FC_M; i++) bad += out[i]; if (bad) symbols++; }
    if (hits > 1 && (!sample || hits === 2 && sample.hits !== 2)) sample = { hits, wrong: wrong.slice(), trust: trust.slice(), out };
  }
  return { raw: raw / words / n, symbol: symbols / words / FC_IN.k * FC_M, sample };
});

// ---------------- limits of any code ----------------
const fcArg = ber => labRoot(x => ber - eqTail(x), 0, 12);
// Net coding gain [dB] of a two-level signal: how much less energy per data bit than no code needs for 1e-15.
const fcGain = (ber, rate) => 20 * Math.log10(fcArg(1e-15) / fcArg(ber)) + labDb(rate);
// Shannon's limit for a code of `rate`, if the decoder sees only bits, or the samples themselves.
function fcShannon(rate, soft) {
  const H = p => p <= 0 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
  const room = ber => {
    if (!soft) return 1 - H(ber);
    const q = fcArg(ber), n = 400;       // amplitude over noise. Average log2(1 + exp(-2qy)) over y = q + noise
    let s = 0;
    for (let i = 0; i < n; i++) { const z = -8 + 16 * (i + .5) / n; s += Math.exp(-z * z / 2) * Math.log2(1 + Math.exp(-2 * q * (q + z))); }
    return 1 - s * 16 / n / Math.sqrt(2 * Math.PI);
  };
  return fcGain(labRoot(p => rate - room(p), 1e-7, .4), rate);
}
const fcLimits = labMemo(({ soft }) => labRange(.015, .3, 16).map(x => [100 * x, fcShannon(1 / (1 + x), soft)]));

// ---------------- the lab ----------------
const FC_RS = { kr4: { name: "RS(528,514)", n: 528, t: 7 }, kp4: { name: "RS(544,514)", n: 544, t: 15 } };
const fcRs = (code, ber) => code === "none" ? -Math.expm1(FC_K * FC_M * Math.log1p(-ber)) : fcLost(FC_RS[code].n, FC_RS[code].t, fcSymbol(ber));
const [fcKr, fcKp] = ["kr4", "kp4"].map(code => Math.exp(labRoot(x => fcRs(code, Math.exp(x)) - FC_LIMIT, Math.log(1e-9), Math.log(.01))));     // bit error rates they accept
const FC_OUTER = fcSymbol(fcKp);         // share of wrong RS symbols that RS(544,514) accepts
const FC_WORDS = 8000;                   // inner words decoded for every setting
const FC_BLOCK = FC_K * FC_M / FC_PAY;   // time to fill one RS word [ns]
// SNR that RS(514 + 2t, 514) needs at the slicer.
const fcNeed = labMemo(({ t }) => fcSnr(Math.exp(labRoot(x => fcLost(FC_K + 2 * t, t, fcSymbol(Math.exp(x))) - FC_LIMIT, Math.log(1e-18), Math.log(.2)))));
const FC_PARITY = [1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 60, 80, 120, 160, 250];
const fcPrice = (t, loss) => { const rate = FC_K / (FC_K + 2 * t), need = fcNeed({ t }), toll = fcToll(rate, loss); return { rate, need, toll, all: need + toll }; };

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
  flip: { label: "Flip bit", values: [0, 1, 2, 3, 4, 5, 6, 7], show: v => v ? `${v}` : "none" },
  small: { label: "Code", values: Object.keys(FC_SMALL), show: v => FC_SMALL[v].name },
  errors: { label: "Wrong bits", values: [1, 2, 3], show: v => `${v}` },
  rs: { label: "Code", values: ["kr4", "kp4"], show: v => FC_RS[v].name },
  code: { label: "Code", values: ["none", "kr4", "kp4"], show: v => v === "none" ? "none" : FC_RS[v].name },
  hits: { label: "Wrong symbols", values: labRange(0, 20, 21), show: v => `${v}` },
  bursts: { label: "Bursts in the word", values: labRange(1, 20, 20), show: v => `${v}` },
  length: { label: "Wrong bits in each", values: [1, 2, 5, 10, 20, 50, 100, 120, 141, 142, 160], show: v => `${v}` },
  snr: { label: "SNR at the slicer", values: labRange(16, 26, 101).map(x => +x.toFixed(1)), show: v => `${v.toFixed(1)} dB` },
  loss: { label: "Loss of the trace", values: [0, 10, 20, 30, 40], show: v => `${v} dB` },
  t: { label: "Symbols it can fix", values: FC_PARITY, show: v => `${v}` },
  tap: { label: "DFE tap", values: [0, .25, .5, .75, 1], show: v => v.toFixed(2) },
  depth: { label: "Words interleaved", values: [1, 2, 4], show: v => `${v}` },
  precode: { label: "Precoder", values: [false, true] },
  shape: { label: "Errors", values: ["one", "pair", "corner", "square", 40, 60, 100], show: v => ({ one: "one", pair: "two in a row", corner: "three in an L", square: "four in a square" })[v] || `${v} at random` },
  passes: { label: "Decoding passes", values: labRange(0, 10, 11), show: v => `${v}` },
  low: { label: "SNR at the slicer", values: labRange(14.5, 17.5, 13), show: v => `${v.toFixed(2)} dB` },
  soft: { label: "Weakest bits to try", values: [0, 1, 2, 3, 4, 5, 6], show: v => v ? `${v}` : "none" },
  job: { label: "Link", values: Object.keys(FC_JOBS), show: v => FC_JOBS[v].name },
  pick: { label: "Code", values: Object.keys(FC_CODES), show: v => FC_CODES[v].name },
};
const FC_START = { flip: 0, small: "hamming", errors: 1, rs: "kr4", code: "kr4", hits: 3, bursts: 4, length: 1, snr: 20, loss: 0, t: 15, tap: 1, depth: 1, precode: false, shape: 40, passes: 0, low: 16, soft: 0, job: "board", pick: "kp4" };
const FC_BURST_SNR = 18.4;

const FC_SENT = 0b1100110;               // the word of the first chapter, bit 7 first
const fcOrder = labMemo(({ n }) => { const rand = labRandom(9), a = Array.from({ length: n }, rand); return [...a.keys()].sort((i, j) => a[i] - a[j]); });
const fcHit = labMemo(({ rs, hits }) => {
  const { n, t } = FC_RS[rs], flips = new Array(n).fill(0);
  for (const i of fcOrder({ n }).slice(0, hits)) flips[i] = 1 + (i * 7919 + 353) % 1023;     // some error, never zero
  return fcTry(2 * t, flips);
});
const fcStrike = labMemo(({ bursts, length }) => {
  const flips = new Array(544).fill(0);
  for (let b = 0; b < bursts; b++) { const from = Math.floor(b * 544 / bursts) * FC_M + 9; for (let i = from; i < from + length; i++) flips[Math.floor(i / FC_M)] |= 1 << 9 - i % FC_M; }
  return fcTry(30, flips);
});
function fcGrid(shape) {
  if (typeof shape === "number") return fcScatter(shape);
  const grid = new Uint8Array(FC_SIDE * FC_SIDE);
  for (const [row, col] of FC_SHAPES[shape]) grid[row * FC_SIDE + col] = 1;
  return grid;
}
const fcPasses = labMemo(({ shape }) => fcProduct(fcGrid(shape), 10)), fcSum = g => g.reduce((a, b) => a + b, 0);

const fcRun = labMemo(o => {
  const r = { o };
  labLazy(r, "word", () => { const got = FC_SENT ^ (o.flip ? 1 << o.flip - 1 : 0); return { got, s: fcSyndrome(got) }; });
  labLazy(r, "fates", () => fcFates(o.small, o.errors));
  labLazy(r, "hit", () => fcHit({ rs: o.rs, hits: o.hits }));
  labLazy(r, "strike", () => fcStrike({ bursts: o.bursts, length: o.length }));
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
function fcOften(lost) {                 // how often the lane loses a word
  const s = FC_BLOCK * 1e-9 / Math.max(lost, 1e-60);
  if (s > 31557600e6) return "over 10⁶ years";
  for (const [unit, name] of [[31557600, "years"], [86400, "days"], [3600, "hours"], [60, "minutes"], [1, "seconds"], [1e-3, "ms"], [1e-6, "µs"]])
    if (s >= unit) return `${s / unit < 10 ? (s / unit).toFixed(1) : Math.round(s / unit).toLocaleString("en-US")} ${name}`;
  return `${(s * 1e9).toFixed(0)} ns`;
}
const fcWait = ns => ns < 1000 ? `${ns.toFixed(0)} ns` : `${+(ns / 1000).toFixed(1)} µs`;
const fcVerdict = t => !t.ok ? "Uncorrectable" : t.hit ? "Corrected" : "No errors";
const fcGood = lost => lost <= FC_LIMIT ? "within the limit" : "the limit is 10⁻¹²";

// ---------------- figures ----------------
const FC_MAP_KEY = [["ref", "data"], ["c", "parity"], ["ok", "wrong, corrected"], ["bad", "wrong, not corrected"]];
function fcMap(svg, t) {                 // every symbol of an RS word
  labPlot(svg, { x: { from: -1, to: 34, ticks: [0, 10, 20, 30], name: "Symbols, 34 to a row" }, y: { from: 16.6, to: -.6, ticks: [0, 5, 10, 15], name: "Row" },
    dots: t.flips.map((f, i) => ({ x: i % 34, y: Math.floor(i / 34), k: f ? t.ok ? "ok" : "bad" : i >= FC_K ? "c" : "ref", r: f ? 5.5 : 2 })) });
}
const fcFigTypes = { name: "How close codes come to Shannon's limit", legend: [["a", "limit for bits"], ["b", "limit for samples"], ["ink", "codes"]],
  draw(svg, { now: r, last }) {
    const now = last ? r.o.pick.replace("x4", "") : "inner";
    labPlot(svg, { x: { from: 0, to: 26, name: "Overhead (%)" }, y: { from: 4, to: 14, name: "Net coding gain (dB)" }, lines: [{ at: fcLimits({ soft: false }), k: "a" }, { at: fcLimits({ soft: true }), k: "b" }],
      dots: ["kr4", "kp4", "inner", "ofec"].map(id => { const c = FC_CODES[id]; return { x: 100 * (1 / c.rate - 1), y: fcGain(c.ber, c.rate), k: id === now ? "ok" : "ink", r: id === now ? 7 : 5, text: c.tag }; }) });
  } };
function fcVenn(svg, { now: { o, word } }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight), R = Math.min(W / 4.6, H / 3.6), X = W / 2, Y = H / 2, a = R * .6;
  const at = { 1: [-a * 1.8, -a], 2: [a * 1.8, -a], 4: [0, a * 1.9], 3: [0, -a * 1.1], 5: [-a * .95, a * .5], 6: [a * .95, a * .5], 7: [0, 0] };
  const rings = [[1, -a, -a * .6, -a - R * .8, "end"], [2, a, -a * .6, a + R * .8, "start"], [4, 0, a, R * .8, "start"]];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = rings.map(([c, x, y, tx, anchor]) => {
    const k = word.s & c ? "bad" : "ok";
    return `<circle class="fc-ring lk-${k}" cx="${X + x}" cy="${Y + y}" r="${R}"/><text class="lk-t-${k}" x="${X + tx}" y="${Y + y + (c === 4 ? 1 : -1) * R * .75}" text-anchor="${anchor}">Check ${c} ${word.s & c ? "fails" : "holds"}</text>`;
  }).join("") + Object.entries(at).map(([p, [x, y]]) => `<g class="fc-bit"><circle class="lk-dot lk-${+p === o.flip ? "bad" : p & p - 1 ? "a" : "c"}" cx="${X + x}" cy="${Y + y}" r="14"/>
    <text x="${X + x}" y="${Y + y + 5}" text-anchor="middle">${word.got >> p - 1 & 1}</text></g><text x="${X + x + 17}" y="${Y + y - 9}">${p}</text>`).join("");
}
// A stretch of simulated decisions with a long burst in it.
const fcLongest = labMemo(({ tap }) => {
  const { slip, out } = fcSend({ snr: 15, tap }, 60000, 4);
  let best = 0, at = 100;
  for (let k = 100, run = 0; k < 59900; k++) { if (slip[k]) { run++; continue; } if (run > best && run <= 22) { best = run; at = k - run; } run = 0; }
  return { slip: slip.slice(at - 7, at + 33), out: out.slice(at - 7, at + 33) };
});

// ---------------- chapters ----------------
const FC_CHAPTERS = [
  {
    name: "Checks that point", start: { ...FC_START }, knobs: ["flip"],
    text: "Four data bits travel with three check bits. Each circle must hold an even number of ones. The sender picks the check bits to make that true, and the receiver looks at the circles again.",
    math: ({ now: { word } }) => String.raw`<p>Number the bits 1 to 7 and write each number as a sum of 1, 2 and 4. Check 1 covers the bits that use a 1, check 2 those that use a 2, check 4 those that use a 4.</p>
      $$\begin{aligned}s_1&=b_1\oplus b_3\oplus b_5\oplus b_7=${word.s & 1}\\s_2&=b_2\oplus b_3\oplus b_6\oplus b_7=${word.s >> 1 & 1}\\s_4&=b_4\oplus b_5\oplus b_6\oplus b_7=${word.s >> 2}\end{aligned}$$
      <p>A failed check counts as 1. Together the three form the <b>syndrome</b>:</p>
      $$s=4s_4+2s_2+s_1=${word.s}$$
      <p>${word.s ? `So bit ${word.s} is wrong. The decoder flips it back.` : "Zero means that nothing needs fixing."}</p>
      <p>Three checks have eight outcomes: no error, or one of seven bits. This is the Hamming (7,4) code.</p>`,
    ask: "Flip one bit so that all three checks fail.",
    goal: ({ now: { o, word } }) => [word.s === 7, word.s === 7 ? "Bit 7 sits in all three circles, and 4 + 2 + 1 = 7. The receiver finds the error without knowing what was sent, so nothing has to be sent again. That is forward error correction (FEC)." : o.flip ? `The failed checks add up to ${word.s}, the bit you flipped.` : ""],
    stats: ({ now: { word } }) => [["Syndrome", `${word.s}`, "sum of the failed checks"], ["Decoder flips", word.s ? `bit ${word.s}` : "nothing", ""], ["Data bits", "4 of 7", "a code rate of 57%"]],
    figs: [{ name: "The word as received", legend: [["a", "data"], ["c", "check"], ["bad", "flipped"]], draw: fcVenn }],
  },
  {
    name: "Three endings", start: { ...FC_START }, knobs: ["small", "errors"],
    text: "A decoder moves to a code word close by. With too many errors, either no word is close enough and it reports the word as uncorrectable, or it finds the wrong one and reports success.",
    math({ now: { o } }) {
      const { n, k, d } = FC_SMALL[o.small], t = Math.floor((d - 1) / 2);
      return String.raw`<p>The <b>distance</b> $d$ of a code is the number of bits between its two closest words. Here</p>
        $$d=${d}$$
        <p>Draw a ball around every word, with radius</p>
        $$t=\left\lfloor\frac{d-1}{2}\right\rfloor=${t}$$
        <p>Balls do not overlap, so up to $t$ errors are always fixed. Beyond that, it depends on where the received word lands.</p>
        <p><b>In a gap</b> between balls, the decoder knows that it has failed.</p>
        <p><b>In another ball</b>, it moves to the wrong word and does not know.</p>
        <p>A decoder that fixes $t$ errors always notices up to</p>
        $$d-t-1=${d - t - 1}$$
        <p>errors. The price is $n-k=${n - k}$ extra ${n - k === 1 ? "bit" : "bits"} for $k=${k}$ of data.</p>`;
    },
    ask: "Find a code that fixes every single error, and the number of errors that it always reports as uncorrectable.",
    goal({ now: { o, fates } }) {
      const ok = o.small === "extended" && fates.flagged === 1;
      return [ok, ok ? "An eighth bit, the parity of the whole word, took the distance from 3 to 4. Two errors now land halfway between words, in a gap. Three land next to the wrong word, and the decoder reports success."
        : fates.flagged === 1 ? "All reported, but this code cannot fix anything." : fates.fixed === 1 ? "All fixed. Add errors."
        : o.small === "hamming" ? "Every one of these ends at a wrong word. Hamming (7,4) has no gaps: every pattern lies within one bit of some word." : o.small === "extended" ? "Too far. These land next to a wrong word." : "The decoder ends at a wrong word and reports success."];
    },
    stats: ({ now: { o, fates } }) => [["Corrected", fcPct(fates.fixed, 0), `of patterns with ${o.errors} wrong`], ["Uncorrectable", fcPct(fates.flagged, 0), "and the decoder knows"], ["Miscorrected", fcPct(fates.wrong, 0), "and nobody knows"], ["Data bits", `${FC_SMALL[o.small].k} of ${FC_SMALL[o.small].n}`, `distance ${FC_SMALL[o.small].d}`]],
    figs: [{ name: "Between two code words", legend: [["ok", "goes to the word sent"], ["bad", "goes to the other"], ["ink", "received"]],
      draw(svg, { now: { o } }) {
        const { d } = FC_SMALL[o.small], t = Math.floor((d - 1) / 2), e = o.errors;
        labPlot(svg, { x: { from: -1.2, to: 5.2, ticks: [0, 1, 2, 3, 4], name: "Bits changed" }, y: { from: -1, to: 1, ticks: [], name: "" }, marks: [{ y: 0 }],
          bands: [{ x: [-t - .3, t + .3], k: "ok" }, { x: [d - t - .3, d + t + .3], k: "bad" }], dots: [{ x: 0, y: 0, k: "ok", r: 9 }, { x: d, y: 0, k: "bad", r: 9 }, ...e <= d ? [{ x: e, y: 0, k: "ink", r: 6 }] : []],
          notes: [{ x: 0, y: .5, text: "sent", k: "ok" }, { x: d, y: .5, text: "nearest other word", k: "bad" }, ...e > d ? [{ x: d, y: -.6, text: `${e} errors go past it`, k: "ink" }] : []] });
      } }, { name: "Every pattern of wrong bits, decoded", legend: [["ok", "corrected"], ["b", "uncorrectable"], ["bad", "miscorrected"]],
      draw(svg, { now: { o } }) {
        const v = FC_KNOBS.errors.values, all = v.map(e => fcFates(o.small, e)), at = (k, by) => all.map((f, i) => [v[i] + by, 100 * f[k]]);
        labPlot(svg, { x: { from: .5, to: 3.5, ticks: v, name: "Wrong bits" }, y: { from: 0, to: 105, ticks: [0, 25, 50, 75, 100], name: "Share of patterns (%)" }, bands: [{ x: [o.errors - .3, o.errors + .3], k: "ref" }],
          stems: [{ at: at("fixed", -.1), k: "ok" }, { at: at("flagged", 0), k: "b" }, { at: at("wrong", .1), k: "bad" }] });
      } }],
  },
  {
    name: "Beyond repair", start: { ...FC_START }, knobs: ["rs", "hits"],
    text: "Ethernet uses Reed-Solomon (RS) codes. They work on symbols of ten bits, and fix a symbol however many of its bits are wrong. This decoder is real: it sees only the received word.",
    math({ now: { o, hit } }) {
      const { n, t } = FC_RS[o.rs];
      return String.raw`<p>Each correction takes two parity symbols, one to find the error and one to find its value:</p>
        $$t=\frac{n-k}{2}=\frac{${n}-514}{2}=${t}$$
        <p>From the received word the decoder computes ${2 * t} syndromes, and from those the shortest polynomial that explains them, the error locator:</p>
        $$\Lambda(x)=\prod_{i}\left(1-X_ix\right)$$
        <p>Its degree is the number of errors it claims. Each root gives the place of one.</p>
        $$\begin{aligned}\text{degree}&=${hit.degree}\\\text{roots found}&=${hit.roots}\end{aligned}$$
        <p>${hit.ok ? "They agree, so every error has a place." : `They disagree. No ${t} or fewer wrong symbols explain this word, so it is <b>uncorrectable</b>.`}</p>
        <p>With more than $t$ errors they agree by accident in at most about one word in $t!$:</p>
        $$\frac1{${t}!}\approx${labTex(1 / Array.from({ length: t }, (_, i) => i + 1).reduce((a, b) => a * b))}$$`;
    },
    ask: "Find the smallest number of wrong symbols that RS(544,514) cannot correct.",
    goal({ now: { o, hit }, tried }) {
      const ok = o.rs === "kp4" && o.hits === 16 && [...tried].some(r => r.o.rs === "kp4" && r.o.hits === 15);
      return [ok, ok ? "Fifteen are fixed and sixteen are not. The decoder does not fix fifteen of the sixteen either: it cannot tell which symbols are wrong. It marks the whole word as bad, and the Ethernet frames inside are dropped."
        : o.rs !== "kp4" ? hit.ok ? "" : "Uncorrectable. RS(528,514) stops at 7. Now try RS(544,514)." : hit.ok ? o.hits ? `${o.hits} fixed.` : "Nothing to fix." : o.hits === 16 ? "Uncorrectable. Check that 15 still works." : "Uncorrectable, but it takes fewer."];
    },
    stats: ({ now: { hit } }) => [["Verdict", fcVerdict(hit), hit.ok ? "" : "the whole word is marked bad"], ["Errors claimed", `${hit.degree}`, "degree of the locator"], ["Errors placed", `${hit.roots}`, "roots inside the word"], ["Still wrong", `${hit.left}`, "symbols after decoding"]],
    figs: [{ name: "The word", legend: FC_MAP_KEY, draw: (svg, { now }) => fcMap(svg, now.hit) },
      { name: "What the decoder finds", legend: [["a", "errors claimed"], ["b", "errors placed"], ["ref", "errors made"]],
        draw(svg, { now: { o } }) {
          const all = FC_KNOBS.hits.values.map(hits => fcHit({ rs: o.rs, hits })), { t } = FC_RS[o.rs];
          labPlot(svg, { x: { from: -.7, to: 20.7, name: "Wrong symbols" }, y: { from: 0, to: 21, name: "Errors" }, bands: [{ x: [o.hits - .4, o.hits + .4], k: "ink" }], marks: [{ x: t + .5, k: "ok", text: `t = ${t}` }], lines: [{ at: [[0, 0], [20, 20]], k: "ref", dash: true }],
            stems: [{ at: all.map((h, i) => [i - .12, h.degree]), k: "a" }, { at: all.map((h, i) => [i + .12, h.roots]), k: "b" }] });
        } }],
  },
  {
    name: "Symbols, not bits", start: { ...FC_START }, knobs: ["bursts", "length"],
    text: "RS(544,514) again, with 5,440 bits in a word. The number of wrong bits does not decide whether the word survives. Where they sit does.",
    math({ now: { o, strike } }) {
      const each = 1 + Math.ceil((o.length - 1) / 10);
      return String.raw`<p>A burst of $B$ wrong bits that starts on the last bit of a symbol touches</p>
        $$1+\left\lceil\frac{B-1}{10}\right\rceil=${each}$$
        <p>${each === 1 ? "symbol" : "symbols"}. That is the worst case, and the one used here. In this word:</p>
        $$${o.bursts}\times${each}=${strike.hit}\ \text{wrong}$$
        <p>against $t=15$.</p>
        <p>So RS(544,514) promises to fix any single burst up to</p>
        $$10\,(t-1)+1=141\ \text{bits}$$
        <p>and any 15 separate wrong bits. A 16th, in a symbol of its own, is one too many.</p>`;
    },
    ask: "Lose the word with as few wrong bits as possible. Then have one corrected that has more than 100.",
    goal({ now: { strike }, tried }) {
      const all = [...tried].map(r => r.strike), few = all.some(t => !t.ok && t.bits === 16), many = all.some(t => t.ok && t.bits > 100);
      return [few && many, few && many ? "Sixteen wrong bits in sixteen symbols were fatal, and many more in one place were not. RS codes suit links whose errors come in bursts. Scattered errors waste them, because each uses up a whole symbol."
        : few ? "Sixteen is the fewest. Now survive more than 100." : many ? "It survived more than 100. Now lose a word with as few as possible." : !strike.ok ? `Lost with ${strike.bits} wrong bits. Fewer will do.` : tried.size > 1 ? `Corrected, with ${strike.bits} wrong ${strike.bits === 1 ? "bit" : "bits"} in ${strike.hit} ${strike.hit === 1 ? "symbol" : "symbols"}.` : ""];
    },
    stats: ({ now: { strike } }) => [["Verdict", fcVerdict(strike), ""], ["Wrong bits", strike.bits.toLocaleString("en-US"), "of 5,440"], ["Wrong symbols", `${strike.hit}`, "it can fix 15"]],
    figs: [{ name: "The word", legend: FC_MAP_KEY, draw: (svg, { now }) => fcMap(svg, now.strike) },
      { name: "Words tried so far", legend: [["ok", "corrected"], ["bad", "uncorrectable"]],
        draw(svg, { now, tried }) {
          labPlot(svg, { x: { from: .8, to: 4000, log: true, name: "Wrong bits" }, y: { from: 0, to: 40, name: "Wrong symbols" }, marks: [{ y: 15.5, k: "ok", text: "t = 15" }],
            dots: [...tried].map(({ strike: t }) => ({ x: t.bits, y: Math.min(39, t.hit), k: t.ok ? "ok" : "bad", r: t === now.strike ? 8 : 4 })) });
        } }],
  },
  {
    name: "The cliff", start: { ...FC_START }, knobs: ["code", "snr"],
    text: "A PAM4 receiver with random noise makes random errors. An RS word is lost when more than t of its symbols are hit. This lab accepts one lost word in 10¹².",
    math({ now: { o, ber, lost } }) {
      const rs = FC_RS[o.code], ps = fcSymbol(ber);
      return String.raw`<p>With four levels and Gray coding, the bit error rate before correction is</p>
        $$p=\tfrac34\,Q\!\left(\sqrt{\text{SNR}/5}\right)=${fcTex(ber)}$$` + (rs ? String.raw`<p>A symbol survives if all ten bits do:</p>
        $$p_s=1-(1-p)^{10}=${fcTex(ps)}$$
        <p>so a word has $n\,p_s=${fcTex(rs.n * ps)}$ wrong symbols on average. It is lost with more than ${rs.t}:</p>
        $$P=\sum_{v=${rs.t + 1}}^{${rs.n}}\binom{${rs.n}}{v}p_s^v(1-p_s)^{${rs.n}-v}$$
        $$=${fcTex(lost)}$$
        <p>For small $p$ the first term rules, and $P$ follows the ${rs.t + 1}th power of $p$. That is the cliff.</p>`
        : String.raw`<p>With no code, one wrong bit spoils the block of 5,140:</p>
        $$P=1-(1-p)^{5140}=${fcTex(lost)}$$`);
    },
    ask: "Find the lowest SNR at which RS(544,514) stays within the limit.",
    goal({ now: { o, ber, lost }, tried }) {
      const pass = lost <= FC_LIMIT, edge = pass && fcRs(o.code, fcPam(o.snr - .1)) > FC_LIMIT, ok = o.code === "kp4" && edge;
      return [ok, ok ? `${o.snr.toFixed(1)} dB, at a bit error rate of ${fcRate(ber)}. The limit of 2.4×10⁻⁴ in Ethernet standards sits right here. Without a code the link would need ${(fcSnr(FC_LIMIT / 5140) - o.snr).toFixed(1)} dB more. Half a decibel lower, it would lose a word every ${fcOften(fcRs("kp4", fcPam(o.snr - .5)))}.`
        : o.code !== "kp4" ? edge ? "This is the edge for this code. Now RS(544,514)." : "" : pass ? `One lost word in ${fcOften(lost)}. It can go lower.` : `Too low: one lost word every ${fcOften(lost)}.`];
    },
    stats: ({ now: { ber, lost, o } }) => [["Before correction", fcRate(ber), "bit error rate"], ["Words lost", fcRate(lost), fcGood(lost)], ["One lost every", fcOften(lost), `on a ${FC_PAY} Gb/s lane`], ["Wrong symbols", o.code === "none" ? "any" : fcRate(FC_RS[o.code].n * fcSymbol(ber)), o.code === "none" ? "is fatal" : `per word. It can fix ${FC_RS[o.code].t}`]],
    figs: [{ name: "Lost words against SNR", legend: [["ref", "no code"], ["b", "RS(528,514)"], ["a", "RS(544,514)"], ["ok", "limit"]],
      draw(svg, { now: { o, lost } }) {
        const x = labRange(16, 26, 101), of = code => x.map(s => [s, Math.max(1e-24, fcRs(code, fcPam(s)))]);
        labPlot(svg, { x: { from: 16, to: 26, name: "SNR at the slicer (dB)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance to lose a word" }, marks: [{ y: FC_LIMIT, k: "ok" }],
          lines: [{ at: of("none"), k: "ref" }, { at: of("kr4"), k: "b" }, { at: of("kp4"), k: "a" }], dots: [{ x: o.snr, y: lost, k: "ink", r: 6 }] });
      } }, { name: "Wrong symbols in a word", legend: [["ok", "corrected"], ["bad", "uncorrectable"]],
      draw(svg, { now: { o, ber } }) {
        const { n, t } = FC_RS[o.code] || { n: 514, t: 0 }, p = fcSymbol(ber), at = labRange(0, 24, 25).map(v => [v, Math.exp(fcPick(n, v) + v * Math.log(p) + (n - v) * Math.log1p(-p))]).filter(a => a[1] > 1e-20);
        labPlot(svg, { x: { from: -.7, to: 24.7, name: "Wrong symbols" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance" }, marks: [{ x: t + .5, k: "ok", text: t ? `t = ${t}` : "no code" }],
          stems: [{ at: at.filter(a => a[0] <= t), k: "ok", base: 1e-20 }, { at: at.filter(a => a[0] > t), k: "bad", base: 1e-20 }] });
      } }],
  },
  {
    name: "Parity has a price", start: { ...FC_START, loss: 0, t: 160 }, knobs: ["loss", "t"],
    text: `The lane must still carry ${FC_PAY} Gb/s of data, so parity makes it run faster. That lets in more noise and moves the signal up to where the trace loses more. The ${FC_K} data symbols can now have any amount of parity.`,
    math: ({ now: { o, price: p } }) => String.raw`<p>The code rate, data over everything:</p>
      $$R=\frac{514}{514+2t}=${p.rate.toFixed(3)}$$
      <p>A lane that runs $1/R$ times faster has more noise bandwidth:</p>
      $$10\log_{10}\frac1R=${(-labDb(p.rate)).toFixed(2)}\ \text{dB}$$
      <p>A trace with loss $A$ loses $A/R$ at the faster rate. An ideal DFE receiver pays for the average over its band, half of that:</p>
      $$\frac A2\left(\frac1R-1\right)=${(p.toll + labDb(p.rate)).toFixed(2)}\ \text{dB}$$
      <p>This code asks for ${p.need.toFixed(2)} dB at the slicer, so before the parity is added the link needs</p>
      $$${p.need.toFixed(2)}+${p.toll.toFixed(2)}=${p.all.toFixed(2)}\ \text{dB}$$`,
    ask: "Without loss, this heavy code is the best on the slider. Put in a 30 dB trace, and get within 0.1 dB of the best code for it.",
    goal({ now: { o, price }, tried }) {
      const best = Math.min(...FC_PARITY.map(t => fcPrice(t, o.loss).all)), ok = o.loss === 30 && price.all <= best + .1;
      return [ok, ok ? `${price.all.toFixed(2)} dB with ${fcPct(1 / price.rate - 1)} overhead. The gain from parity flattens out while its price keeps growing. RS(544,514), with t = 15, needs only ${(fcPrice(15, 30).all - best).toFixed(2)} dB more than the best here.`
        : o.loss !== 30 ? tried.size > 1 ? "The goal is for a 30 dB trace." : "" : `${price.all.toFixed(2)} dB, ${(price.all - best).toFixed(2)} dB more than the best.`];
    },
    stats: ({ now: { o, price: p } }) => [["Overhead", fcPct(1 / p.rate - 1), `${2 * o.t} parity symbols`], ["Line rate", `${(FC_PAY / p.rate).toFixed(0)} Gb/s`, `for ${FC_PAY} Gb/s of data`], ["Price", `${p.toll.toFixed(2)} dB`, "for running faster"], ["Link needs", `${p.all.toFixed(2)} dB`, "of SNR before parity is added"]],
    figs: [{ name: "SNR the link needs", legend: [["a", "with this trace"], ["ref", "without loss"], ["ink", "now"]],
      draw(svg, { now: { o, price } }) {
        const of = loss => FC_PARITY.map(t => [200 * t / FC_K, fcPrice(t, loss).all]);
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 15, to: 25, name: "SNR (dB)" }, marks: [{ x: 3000 / FC_K, k: "ok", text: "t = 15" }],
          lines: [{ at: of(0), k: "ref", dash: true }, { at: of(o.loss), k: "a", wide: true }], dots: [{ x: 200 * o.t / FC_K, y: price.all, k: "ink", r: 6 }] });
      } }, { name: "The two sides of the trade", legend: [["ok", "gain over t = 1"], ["bad", "price"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 0, to: 12, name: "dB" }, marks: [{ x: 200 * o.t / FC_K, k: "ink" }],
          lines: [{ at: FC_PARITY.map(t => [200 * t / FC_K, fcNeed({ t: 1 }) - fcNeed({ t })]), k: "ok" }, { at: FC_PARITY.map(t => [200 * t / FC_K, fcPrice(t, o.loss).toll]), k: "bad" }] });
      } }],
  },
  {
    name: "Errors that spread", start: { ...FC_START, tap: 0 }, knobs: ["tap", "depth", "precode"],
    text: `A decision feedback equalizer (DFE) subtracts its last decision from the next sample. If that decision was wrong, the next one often is too. RS(544,514), always at ${FC_BURST_SNR} dB.`,
    math: ({ now: { o, burst: b } }) => String.raw`<p>A symbol goes wrong with a chance of $${fcTex(b.first)}$. After an error, a tap of ${o.tap} shifts the next sample by ${o.tap} times the level spacing, and the chance is</p>
      $$a=${fcTex(b.again)}$$
      <p>so errors come in runs of, on average,</p>
      $$\frac1{1-a}=${b.run.toFixed(1)}\ \text{symbols}$$
      <p><b>Interleaving</b> deals RS symbols to several words in turn, so they share a burst. The receiver waits for all of them:</p>
      $$${o.depth}\times${FC_BLOCK.toFixed(1)}=${(o.depth * FC_BLOCK).toFixed(0)}\ \text{ns}$$
      <p>The <b>precoder</b> sends $c_k=d_k-c_{k-1}$ modulo 4, and the receiver adds neighbors:</p>
      $$d_k=c_k+c_{k-1}\pmod 4$$
      <p>Errors in a DFE burst alternate up and down, so they cancel in that sum. Only the two ends stay wrong. A lone error has two ends as well, so it counts twice.</p>`,
    ask: "Set the DFE tap to 1. Then get back within the limit without waiting more than 60 ns.",
    goal({ now: { o, burst: b }, tried }) {
      const pass = b.lost <= FC_LIMIT, ok = o.tap === 1 && pass && o.depth <= 2, with_ = v => fcRate(fcRun({ ...o, ...v }).burst.lost);
      return [ok, ok ? `${fcRate(b.lost)}. Interleaving splits the burst between two words, and the precoder removes its middle. Neither is enough alone: ${with_({ precode: false })} without the precoder and ${with_({ depth: 1 })} without interleaving.`
        : o.tap < 1 ? tried.size > 1 ? `${fcRate(b.lost)} at a tap of ${o.tap}.` : "" : pass ? `${fcRate(b.lost)}, but it waits ${(o.depth * FC_BLOCK).toFixed(0)} ns.`
        : `${fcRate(b.lost)}. ` + (o.depth === 1 && !o.precode ? `As many wrong bits at random, ${fcRate(b.ber)}, would lose only ${fcRate(fcRs("kp4", b.ber))}. In bursts they do far more harm, so a bit error rate alone does not tell whether a link works.` : "Not enough yet.")];
    },
    stats: ({ now: { o, burst: b } }) => [["Before correction", fcRate(b.ber), "bit error rate"], ["Mean run", b.run.toFixed(1), "wrong PAM4 symbols"], ["Words lost", fcRate(b.lost), fcGood(b.lost)], ["Wait", `${(o.depth * FC_BLOCK).toFixed(0)} ns`, "to collect the words"]],
    figs: [{ name: "The longest run of errors, simulated at 15 dB", legend: [["bad", "wrong"], ["ref", "right"]],
      draw(svg, { now: { o } }) {
        const { slip, out } = fcLongest({ tap: o.tap }), rows = [[...slip], ...o.precode ? [[...out]] : []], end = rows.at(-1), y = i => rows.length - i, words = ["a", "b", "c", "d"], eight = labRange(0, 7, 8);
        labPlot(svg, { x: { from: -1, to: 40, ticks: labRange(0, 35, 8), name: "PAM4 symbols, five to an RS symbol" }, y: { from: -.6, to: rows.length + .6, ticks: [...rows.map((_, i) => [y(i), i ? "decoded" : "decided"]), [0, "word"]], name: "" },
          bands: eight.map(j => ({ x: [5 * j - .45, 5 * j + 4.45], y: [-.35, .35], k: words[j % o.depth] })),
          dots: rows.flatMap((row, i) => row.map((bad, x) => ({ x, y: y(i), k: bad ? "bad" : "ref", r: bad ? 5 : 2 }))),
          notes: eight.map(j => { const hit = end.slice(5 * j, 5 * j + 5).some(Boolean); return { x: 5 * j + 2, y: -.08, text: "ABCD"[j % o.depth] + (hit ? " ✗" : ""), k: hit ? "bad" : words[j % o.depth] }; }) });
      } }, { name: "Wrong symbols in a word", legend: [["ref", "no DFE"], ["a", "now"], ["ok", "limit"]],
      draw(svg, { now }) {
        const row = b => [...b.perWord.slice(0, 16).map((v, i) => [i, Math.max(1e-24, v[0] + v[1])]), [16, Math.max(1e-24, b.lost)]], plain = fcRun({ ...now.o, tap: 0, depth: 1, precode: false }).burst;
        labPlot(svg, { x: { from: -.7, to: 17.2, ticks: [0, 5, 10, 15], name: "Wrong symbols (the last point is 16 or more)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Chance" }, marks: [{ x: 15.5, k: "bad", text: "uncorrectable" }, { y: FC_LIMIT, k: "ok" }],
          lines: [{ at: row(plain), k: "ref", dash: true }, { at: row(now.burst), k: "a", wide: true }], dots: [{ x: 16, y: now.burst.lost, k: "a", r: 6 }] });
      } }],
  },
  {
    name: "Rows and columns", start: { ...FC_START }, knobs: ["shape", "passes"], beside: true,
    text: "A product code puts bits in a square and protects every row and every column with a small code, here Hamming (64,57). Each line can fix one error. Rows and columns take turns, and each cleans up for the other.",
    math() {
      const p = 40 / FC_SIDE ** 2, squares = (64 * 63 / 2) ** 2;
      return String.raw`<p>Every line has distance 4, so the square has</p>
        $$d=4\times4=16$$
        <p>which promises only 7 corrections in 4,096 bits. Taking turns often fixes many more.</p>
        <p>It stalls when every line that is still wrong has at least two errors. The smallest such pattern sits where two rows cross two columns. There are</p>
        $$\binom{64}{2}^{2}\approx${labTex(squares)}$$
        <p>places for it. If each bit is wrong with chance $p$, the expected number of full ones is</p>
        $$\binom{64}{2}^{2}p^4\approx${fcTex(squares * p ** 4)}$$
        <p>at $p=${fcTex(p)}$, or 40 wrong bits in 4,096.</p>
        <p>This falls with the fourth power of $p$, much more slowly than the RS cliff. In a plot against SNR it looks like a shelf, the <b>error floor</b>.</p>`;
    },
    ask: "Clean up the 40 random errors. Then find the smallest pattern that survives all 10 passes.",
    goal({ now: { o, left }, tried }) {
      const all = [...tried], clean = all.some(r => r.o.shape === 40 && !r.left), stall = all.some(r => r.o.shape === "square" && r.o.passes === 10);
      return [clean && stall, clean && stall ? "Forty errors were fixed and four were not. Both rows see two errors and cannot place them, and so do both columns. Such a stall pattern makes a product code word uncorrectable. Stronger lines help: if each fixes 3, the smallest stall takes 4 × 4 = 16 errors."
        : clean ? o.shape === 40 && left ? `${left} left.` : o.shape === 40 ? "Clean. Now the small patterns, with 10 passes." : !left ? "Gone." : o.passes < 10 ? "Not fixed yet. Give it all 10 passes." : "It survives, but there is a smaller one." : tried.size > 1 ? `${left} left after ${o.passes} ${o.passes === 1 ? "pass" : "passes"}.` + (o.shape === 40 ? "" : " Clean up the 40 random errors too.") : ""];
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
    name: "Listen to doubt", start: { ...FC_START }, knobs: ["low", "soft"],
    text: "A slicer throws information away: a sample next to a threshold is a guess, one far from it is not. Here a small Hamming (128,120) code uses that before the RS code cleans up what remains.",
    math: ({ now: { o, inner, outer } }) => String.raw`<p>The trust in a bit compares how far the sample $y$ is from the nearest level with the other bit, $x_1$, and from the nearest with this one, $x_0$:</p>
      $$\lambda=\tfrac14\left[(y-x_1)^2-(y-x_0)^2\right]$$
      <p><b>Chase decoding</b> tries every way to flip the least trusted bits, ${o.soft} of them here, and lets the Hamming decoder finish each:</p>
      $$2^{${o.soft}}=${1 << o.soft}\ \text{${o.soft ? "attempts" : "attempt"}}$$
      <p>It keeps the word that overrules the least trust in total.</p>
      <p>Then the RS code finds this share of its symbols wrong:</p>
      $$p_s=${fcTex(inner.symbol)}$$
      <p>and it accepts $${labTex(FC_OUTER)}$. It loses words at a rate of</p>
      $$P=${fcTex(outer)}$$
      <p>The inner checks cost $10\log_{10}\frac{128}{120}=0.28$ dB. RS alone needs ${fcNeed({ t: 15 }).toFixed(1)} dB at the slicer.</p>`,
    ask: "Lower the SNR to 15.25 dB, and stay within the limit with as few attempts as you can.",
    goal({ now: { o, inner, outer }, tried }) {
      const pass = outer <= FC_LIMIT, spare = pass && o.soft && fcRun({ ...o, soft: o.soft - 1 }).outer <= FC_LIMIT, ok = o.low === 15.25 && pass && !spare;
      return [ok, ok ? `${1 << o.soft} attempts per word, and the link runs at a bit error rate of ${fcRate(inner.raw)}, ${(inner.raw / fcKp).toFixed(0)} times what RS(544,514) accepts alone. From bits alone, two errors are uncorrectable. With trust, the decoder can tell which two are likely.`
        : o.low !== 15.25 ? tried.size > 1 ? `${pass ? "Within the limit" : "Too many lost"} at ${o.low.toFixed(2)} dB. ${o.low > 15.25 ? "Go lower." : "That is lower than asked."}` : "" : pass ? "It passes. Fewer attempts would do." : `${fcRate(outer)} of the words are lost. ${o.soft ? "Try more of the weak bits." : "Two errors in a word are too many for bits alone."}`];
    },
    stats: ({ now: { o, inner, outer } }) => [["Before correction", fcRate(inner.raw), "bit error rate, counted"], ["After Hamming", inner.symbol ? fcRate(inner.symbol) : "none seen", "wrong RS symbols, counted"], ["Words lost", fcRate(outer), fcGood(outer)], ["Attempts", `${1 << o.soft}`, "per Hamming word"]],
    figs: [{ name: "One Hamming word", wide: true, legend: [["ref", "right"], ["bad", "wrong"], ["b", "bits it tries to flip"]],
      draw(svg, { now: { o, inner } }) {
        const { wrong, trust, out } = inner.sample, all = [...trust.keys()], weak = [...all].sort((a, b) => trust[a] - trust[b]).slice(0, o.soft), left = fcSum(out);
        labPlot(svg, { x: { from: -2, to: 129, ticks: [0, 32, 64, 96, 127], name: "Bit" }, y: { from: 0, to: 5.4, ticks: [0, 1, 2, 3, 4], name: "Trust" }, stems: [{ at: all.filter(i => !wrong[i]).map(i => [i, Math.min(4.6, trust[i])]), k: "ref" }, { at: all.filter(i => wrong[i]).map(i => [i, Math.max(.08, trust[i])]), k: "bad" }],
          dots: weak.map(i => ({ x: i, y: trust[i], k: "b", r: 5 })), notes: [{ x: 64, y: 4.9, text: left ? `${left} still wrong after decoding` : "Decoded correctly", k: left ? "bad" : "ok" }] });
      } }, { name: "Wrong symbols the RS code gets", legend: [["ref", "no Hamming code"], ["a", "tried"], ["ink", "now"], ["ok", "limit"]],
      draw(svg, { now, tried }) {
        const low = v => Math.max(1.2e-5, v);
        labPlot(svg, { x: { from: 14.3, to: 17.7, name: "SNR at the slicer (dB)" }, y: { from: 1e-5, to: .1, log: true, ticks: labTens(-5, -4, -3, -2, -1), name: "Share of symbols" }, marks: [{ y: FC_OUTER, k: "ok" }], lines: [{ at: labRange(14.5, 17.5, 31).map(s => [s, fcSymbol(fcPam(s))]), k: "ref" }],
          dots: [...[...tried].filter(r => r !== now).map(r => ({ x: r.o.low, y: low(r.inner.symbol), k: "a", r: 4 })), { x: now.o.low, y: low(now.inner.symbol), k: "ink", r: 6 }] });
      } }, fcFigTypes],
  },
  {
    name: "Choose the code", start: { ...FC_START }, knobs: ["job", "pick"],
    text: "Four links, five codes. Each link has its own SNR, patience and room for a faster line. oFEC is a product code, with stronger lines than the one before and soft decisions.",
    math({ now: { o, match: m } }) {
      const j = FC_JOBS[o.job], toll = (j.snr - m.have).toFixed(2);
      return String.raw`<p><b>${j.name}</b>. Running ${fcPct(m.over)} faster${j.loss ? ` over ${j.loss} dB of loss` : ""} costs ${toll} dB. The code needs ${m.need.toFixed(2)} dB${!j.tap ? "" : FC_CODES[o.pick].needs ? " for random errors, and more with the bursts of this DFE" : " with the bursts of this DFE"}. That leaves</p>
        $$${j.snr}-${toll}-${m.need.toFixed(2)}=${m.spare.toFixed(2)}\ \text{dB}$$
        <p>A decoder cannot start before its block is there. That takes ${fcWait(m.wait)}, and this link allows ${fcWait(j.wait)}.</p>
        <p>No code beats Shannon's limit. If the decoder sees only bits, wrong at a rate $p$, it is</p>
        $$\begin{aligned}R\le1&+p\log_2p\\&+(1-p)\log_2(1-p)\end{aligned}$$
        <p>A decoder that sees the samples has about 1 dB more to gain, or a little over.</p>`;
    },
    ask: "Find a code for each of the four links.",
    spec: ({ tried }) => Object.entries(FC_JOBS).map(([job, j]) => { const r = [...tried].find(r => r.o.job === job && r.match.ok.every(Boolean)); return [!!r, j.name, r ? FC_CODES[r.o.pick].tag : ""]; }),
    goal(s) {
      const { o, match: m } = s.now, j = FC_JOBS[o.job], [snr, wait, over] = m.ok;
      if (this.spec(s).every(x => x[0])) return [true, "All four. A plain RS code where time is short, interleaved where errors come in bursts, with a soft inner code where light is scarce. Where the fiber alone takes hundreds of microseconds, a large soft product code. The editor opens the link on screen, before correction."];
      return [false, snr && wait && over ? "This one works. Next link." : [!snr && `It is ${(-m.spare).toFixed(1)} dB short.`, !wait && `It waits ${fcWait(m.wait)}, and ${fcWait(j.wait)} is allowed.`, !over && `Its overhead is ${fcPct(m.over)}, and ${fcPct(j.over, 0)} is allowed.`].filter(Boolean).join(" ")];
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
      id: "fec-lab", title: "Forward error correction", chapters: FC_CHAPTERS, knobs: FC_KNOBS, stats: fcStats, run: fcRun,
      about: `RS words use the field and generator of IEEE 802.3, and every Hamming, RS and product word on screen is really decoded. Rates too low to count are exact sums, for independent errors or for the DFE's chain of errors.
        A lost word in 10¹² is this lab's limit. Standards limit the frame loss ratio instead, which leads to nearly the same bit error rates. The noise is Gaussian. The DFE has one tap, and its bursts alternate in sign. Behind the soft
        Hamming code, an ideal interleaver sends the 12 symbols of each inner word to 12 RS words, and ${FC_WORDS.toLocaleString("en-US")} inner words are decoded per setting. Waiting times count only the time to collect a block.
        oFEC is not simulated: its limit of 2×10⁻² is the published one, and its 3 µs is an assumption. The four links are made up. The coherent one carries 16-QAM, which has the error rate of PAM4 at the same SNR.`,
      edit: ({ now }) => openInEditor(fcDesign(now)),
    });
    stage.open();
  };
}
