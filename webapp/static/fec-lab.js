// "Error correction on a real link": a full-screen lab that takes the Reed-Solomon (RS) code of
// ec-lab.js to a noisy PAM4 lane: why it repairs 15 symbols, what that costs, and what else links use.
//
// Rates too low to count come from exact sums over the number of wrong symbols.
// tests/fec-lab.test.cjs counts errors against those sums. Needs lab-stage.js, lab-kit.js,
// eq-lab.js (eqTail) and ec-lab.js.

const FC_LIMIT = 1e-12;                  // chance that a code word is lost which the lab accepts
const FC_PAY = 200;                      // data on one lane [Gb/s]

// ---------------- rates ----------------
const fcPick = (() => { const f = [0]; for (let i = 1; i < 1100; i++) f[i] = f[i - 1] + Math.log(i); return (n, k) => f[n] - f[k] - f[n - k]; })();   // ln of n over k
// Chance of exactly v wrong symbols among n, each wrong with chance p, and of more than t.
const fcExactly = (n, v, p) => Math.exp(fcPick(n, v) + v * Math.log(p) + (n - v) * Math.log1p(-p));
function fcLost(n, t, p) {
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  let s = 0;
  for (let v = t + 1; v <= n; v++) { const term = fcExactly(n, v, p); s += term; if (v > n * p && term < s * 1e-12) break; }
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

// ---------------- the lab ----------------
const FC_RS = { kr4: { name: "RS(528,514)", n: 528, t: 7 }, kp4: { name: "RS(544,514)", n: 544, t: 15 } };
const fcRs = (code, ber) => code === "none" ? -Math.expm1(EC_K * EC_M * Math.log1p(-ber)) : fcLost(FC_RS[code].n, FC_RS[code].t, fcSymbol(ber));
const [fcKr, fcKp] = ["kr4", "kp4"].map(code => Math.exp(labRoot(x => fcRs(code, Math.exp(x)) - FC_LIMIT, Math.log(1e-9), Math.log(.01))));     // bit error rates they accept
const FC_BLOCK = EC_K * EC_M / FC_PAY;   // time to fill one RS word [ns]
// SNR that RS(514 + 2t, 514) needs at the slicer.
const fcNeed = labMemo(({ t }) => fcSnr(Math.exp(labRoot(x => fcLost(EC_K + 2 * t, t, fcSymbol(Math.exp(x))) - FC_LIMIT, Math.log(1e-18), Math.log(.2)))));
const FC_PARITY = [1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 60, 80, 120, 160, 250];
const fcPrice = (t, loss) => { const rate = EC_K / (EC_K + 2 * t), need = fcNeed({ t }), toll = fcToll(rate, loss); return { rate, need, toll, all: need + toll }; };

// Why 15: this many repairs, on a link with this bit error rate, whose lanes send 25 billion symbols a second before parity.
const FC_RAW = 2e-4, FC_LANE = 25e9, FC_CLOCK = 156.25e6;
const fcDrop = (t, ber = FC_RAW) => fcLost(EC_K + 2 * t, t, fcSymbol(ber));
const fcTimes = t => FC_LANE / FC_CLOCK * (EC_K + 2 * t) / 512;                                       // 512 symbols of data become 514 with their labels
const FC_CHIP = { 7: [1, 87], 15: [2.9, 112], 23: [14.5, 208], 31: [33.4, 258] };                        // published size (RS(528,514) = 1) and delay [ns] of a decoder
const FC_LEAST = labRange(1, 31, 31).find(t => fcDrop(t) <= FC_LIMIT);

const FC_CODES = {
  kr4: { name: "RS(528,514)", tag: "RS, t = 7", rate: 514 / 528, wait: FC_BLOCK, depth: 1, n: 528, t: 7, ber: fcKr },
  kp4: { name: "RS(544,514)", tag: "RS, t = 15", rate: 514 / 544, wait: FC_BLOCK, depth: 1, n: 544, t: 15, ber: fcKp },
  kp4x4: { name: "RS(544,514), 4 interleaved", tag: "RS × 4", rate: 514 / 544, wait: 4 * FC_BLOCK, depth: 4, n: 544, t: 15 },
  ofec: { name: "oFEC, a product code", tag: "oFEC", rate: 111 / 128, wait: 3000, ber: 2e-2, needs: fcSnr(2e-2) },                               // published limit
};
// SNR a code needs at the slicer behind a DFE of `tap`.
const fcAsks = labMemo(({ code, tap }) => {
  const c = FC_CODES[code];
  return c.needs || labRoot(snr => Math.log(FC_LIMIT) - Math.log(fcBurst({ snr, tap, depth: c.depth }, c.n, c.t).lost + 1e-300), 14, 26, 24);
});
const FC_JOBS = {
  board: { name: "Trace on a board", snr: 20, loss: 10, tap: 0, wait: 50, over: .03 },
  cable: { name: "Copper cable, DFE", snr: 19.6, loss: 30, tap: 1, wait: 150, over: .07 },
  fiber: { name: "500 m of fiber", snr: 18.3, loss: 0, tap: 0, wait: 60, over: .07 },
  metro: { name: "Amplified coherent link", snr: 14, loss: 0, tap: 0, wait: 5000, over: .2 },
};
function fcMatch(job, code) {
  const j = FC_JOBS[job], c = FC_CODES[code], have = j.snr - fcToll(c.rate, j.loss), need = fcAsks({ code, tap: j.tap }), over = 1 / c.rate - 1;
  return { have, need, over, wait: c.wait, spare: have - need, ok: [have >= need, c.wait <= j.wait, over <= j.over] };
}

const FC_KNOBS = {
  code: { label: "Code", values: ["none", "kr4", "kp4"], show: v => v === "none" ? "none" : FC_RS[v].name },
  snr: { label: "SNR at the receiver", values: labRange(16, 26, 101).map(x => +x.toFixed(1)), show: v => `${v.toFixed(1)} dB` },
  fix: { label: "Correction capability, t", values: labRange(1, 31, 31), show: v => `${v}` },
  loss: { label: "Trace loss", values: [0, 10, 20, 30, 40], show: v => `${v} dB` },
  t: { label: "Correction capability, t", values: FC_PARITY, show: v => `${v}` },
  tap: { label: "DFE tap", values: [0, .25, .5, .75, 1], show: v => v.toFixed(2) },
  depth: { label: "Interleaving depth", values: [1, 2, 4], show: v => `${v}` },
  precode: { label: "Precoder", values: [false, true] },
  shape: { label: "Errors", values: ["one", "pair", "corner", "square", 40, 60, 100], show: v => ({ one: "one", pair: "two in a row", corner: "three in an L", square: "four in a square" })[v] || `${v} at random` },
  passes: { label: "Decoding passes", values: labRange(0, 10, 11), show: v => `${v}` },
  job: { label: "Link", values: Object.keys(FC_JOBS), show: v => FC_JOBS[v].name },
  pick: { label: "Code", values: Object.keys(FC_CODES), show: v => FC_CODES[v].name },
};
const FC_START = { code: "kp4", snr: 17.7, loss: 0, t: 15, tap: 1, depth: 1, precode: false, shape: 40, passes: 0, fix: 2, job: "board", pick: "kp4" };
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
  labLazy(r, "match", () => fcMatch(o.job, o.pick));
  return r;
});

// ---------------- text ----------------
const fcPct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const fcRate = b => { if (b < 1e-30) return "< 10⁻³⁰"; const [m, e] = b.toExponential(1).split("e"); return +e ? `${m}×10${labSup(+e)}` : m; };
const fcTex = b => b < 1e-30 ? "0" : b >= .01 ? b.toPrecision(2) : labTex(b);
const fcOften = lost => ecTime(FC_BLOCK * 1e-9 / Math.max(lost, 1e-60));     // how often the lane loses a word
const fcWait = ns => ns < 1000 ? `${ns.toFixed(0)} ns` : `${+(ns / 1000).toFixed(1)} µs`;
const fcGood = lost => lost <= FC_LIMIT ? "within the limit" : "the limit is 10⁻¹²";

// ---------------- figures ----------------
// Chance of each number of wrong symbols among n, on both sides of the t that can be repaired.
function fcDrawWrong(svg, n, t, p, most = 24, low = -20, step = 4) {
  const base = 10 ** low, at = labRange(0, most, most + 1).map(v => [v, fcExactly(n, v, p)]).filter(a => a[1] > base);
  labPlot(svg, { x: { from: -.7, to: most + .7, name: "Symbol errors" }, y: { from: base, to: 1, log: true, ticks: labTens(...[5, 4, 3, 2, 1, 0].map(i => -i * step)), name: "Probability" }, marks: [{ x: t + .5, k: "ok", text: t ? `t = ${t}` : "no code" }],
    stems: [{ at: at.filter(a => a[0] <= t), k: "ok", base }, { at: at.filter(a => a[0] > t), k: "bad", base }] });
}
// A stretch of simulated decisions with a long burst in it.
const fcLongest = labMemo(({ tap }) => {
  const { slip, out } = fcSend({ snr: 15, tap }, 60000, 4);
  let best = 0, at = 100;
  for (let k = 100, run = 0; k < 59900; k++) { if (slip[k]) { run++; continue; } if (run > best && run <= 22) { best = run; at = k - run; } run = 0; }
  return { slip: slip.slice(at - 7, at + 33), out: out.slice(at - 7, at + 33) };
});

const fcFigRun = { name: "Example burst simulated at 15 dB", legend: [["bad", "wrong"], ["ref", "right"]],
  draw(svg, { now: { o } }) {
    const { slip, out } = fcLongest({ tap: o.tap }), rows = [[...slip], ...o.precode ? [[...out]] : []], end = rows.at(-1), y = i => rows.length - i, words = ["a", "b", "c", "d"], eight = labRange(0, 7, 8);
    labPlot(svg, { x: { from: -1, to: 40, ticks: labRange(0, 35, 8), name: "PAM4 symbols, five to an RS symbol" }, y: { from: -.6, to: rows.length + .6, ticks: [...rows.map((_, i) => [y(i), i ? "decoded" : "decided"]), [0, "word"]], name: "" },
      bands: eight.map(j => ({ x: [5 * j - .45, 5 * j + 4.45], y: [-.35, .35], k: words[j % o.depth] })),
      dots: rows.flatMap((row, i) => row.map((bad, x) => ({ x, y: y(i), k: bad ? "bad" : "ref", r: bad ? 5 : 2 }))),
      notes: eight.map(j => { const hit = end.slice(5 * j, 5 * j + 5).some(Boolean); return { x: 5 * j + 2, y: -.08, text: "ABCD"[j % o.depth] + (hit ? " ✗" : ""), k: hit ? "bad" : words[j % o.depth] }; }) });
  } };
const fcFigCount = { name: "Symbol errors per codeword", legend: [["ref", "no DFE"], ["a", "selected"], ["ok", "limit"]],
  draw(svg, { now }) {
    const row = b => [...b.perWord.slice(0, 16).map((v, i) => [i, Math.max(1e-24, v[0] + v[1])]), [16, Math.max(1e-24, b.lost)]], plain = fcRun({ ...now.o, tap: 0, depth: 1, precode: false }).burst;
    labPlot(svg, { x: { from: -.7, to: 17.2, ticks: [0, 5, 10, 15], name: "Symbol errors (last point ≥ 16)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Probability" }, marks: [{ x: 15.5, k: "bad", text: "beyond t" }, { y: FC_LIMIT, k: "ok" }],
      lines: [{ at: row(plain), k: "ref", dash: true }, { at: row(now.burst), k: "a", wide: true }], dots: [{ x: 16, y: now.burst.lost, k: "a", r: 6 }] });
  } };

const fcBurstStats = ({ now: { o, burst: b } }) => [["Bit error rate", fcRate(b.ber), "before correction"], ["Mean run", b.run.toFixed(1), "wrong decisions in a row"], ["Loss probability", fcRate(b.lost), fcGood(b.lost)], ["Delay", `${(o.depth * FC_BLOCK).toFixed(0)} ns`, "to collect codewords"]];

// ---------------- chapters ----------------
const FC_CHAPTERS = [
  {
    name: "How often does FEC fail?", start: { ...FC_START }, knobs: ["snr", "code"],
    text: "RS(544,514) corrects up to 15 symbol errors per codeword. Assume independent bit errors on a 200 Gb/s link. Our target is at most one lost codeword in 10¹². We count a codeword as lost whenever it contains 16 or more symbol errors.",
    math: s => { const { o, ber } = s.now, rs = FC_RS[o.code]; return ecExplain(s, String.raw`<p>A PAM4 receiver selects the nearest of four voltage levels. Noise can push a sample across a decision threshold. As the signal-to-noise ratio (SNR) falls, these mistakes become more frequent.</p>
        <p>At ${o.snr.toFixed(1)} dB the bit error rate is $p=${fcTex(ber)}$.</p>` + (rs ? String.raw`<p>A 10-bit Reed–Solomon symbol is correct only if all ten bits are correct. Multiply the symbol error probability $1-(1-p)^{10}$ by the number of symbols to get the mean error count.</p>
        $$${rs.n}\times${fcTex(fcSymbol(ber))}\approx${fcTex(rs.n * fcSymbol(ber))}$$
        <p>Each bar gives the probability of one error count. Add the red bars, starting at ${rs.t + 1}, to get the probability of losing a codeword.</p>` : "<p>Without FEC, any bit error in the 5,140-bit block counts as a loss.</p>"),
      String.raw`<p>At 17.7 dB, RS(544,514) sees about 1.2 symbol errors per codeword. Very few codewords reach 16. A drop of just 0.5 dB makes those rare cases much more frequent.</p>
        <p>RS(544,514) meets the loss target up to a bit error rate of $${fcTex(fcKp)}$. An uncoded link needs ${(fcSnr(FC_LIMIT / 5140) - fcNeed({ t: 15 })).toFixed(1)} dB more SNR for the same target.</p>`,
      "We can reverse the calculation. Given a bit error rate, how much parity do we need?"); },
    ask: "At 17.7 dB with RS(544,514), how often do 16 or more symbol errors occur in one codeword? Choose the closest estimate, then lower the SNR to 17.2 dB.",
    answers: [["Once in 100", () => "Find 16 on the symbol error plot. The bar there is well below 10⁻²."], ["Once in a million", () => "One in a million is 10⁻⁶. The first red bar is below 10⁻¹²."], ["Once in a trillion or less", () => "At 17.7 dB the loss probability is about 3×10⁻¹³. Compare the time between losses at 17.2 dB.", true]],
    goal: ({ now: { o, lost }, answered }) => {
      const there = o.code === "kp4" && o.snr === 17.2;
      return [answered && there, there && answered ? `The mean time between losses fell from about 23 hours to ${fcOften(lost)} on the same 200 Gb/s lane.` : answered ? "Select RS(544,514) and set the SNR to 17.2 dB." : ""];
    },
    stats: ({ now: { ber, lost, o } }) => [["Bit error rate", fcRate(ber), "before FEC"], ["Loss probability", fcRate(lost), fcGood(lost)], ["Mean interval", fcOften(lost), `between losses at ${FC_PAY} Gb/s`], ["Symbol errors", o.code === "none" ? "–" : fcRate(FC_RS[o.code].n * fcSymbol(ber)), o.code === "none" ? "uncoded block" : `mean per codeword, t = ${FC_RS[o.code].t}`]],
    figs: [{ name: "Loss probability vs. SNR", legend: [["ref", "no code"], ["b", "RS(528,514)"], ["a", "RS(544,514)"], ["ok", "limit"]],
      draw(svg, { now: { o, lost } }) {
        const x = labRange(16, 26, 101), of = code => x.map(s => [s, Math.max(1e-24, fcRs(code, fcPam(s)))]);
        labPlot(svg, { x: { from: 16, to: 26, name: "SNR at the receiver (dB)" }, y: { from: 1e-20, to: 1, log: true, ticks: labTens(-20, -16, -12, -8, -4, 0), name: "Loss probability" }, marks: [{ y: FC_LIMIT, k: "ok" }],
          lines: [{ at: of("none"), k: "ref" }, { at: of("kr4"), k: "b" }, { at: of("kp4"), k: "a" }], dots: [{ x: o.snr, y: lost, k: "ink", r: 6 }] });
      } }, { name: "Symbol errors per codeword", legend: [["ok", "corrected"], ["bad", "beyond t"]],
      draw(svg, { now: { o, ber } }) {
        const { n, t } = FC_RS[o.code] || { n: 514, t: 0 };
        fcDrawWrong(svg, n, t, fcSymbol(ber));
      } }],
  },
  {
    name: "Sizing the parity block", start: { ...FC_START }, knobs: ["fix"],
    text: "Suppose the bit error rate is 2×10⁻⁴. We’ll keep 514 data symbols per codeword and vary the number of parity symbols. To correct up to t symbol errors, a Reed–Solomon code needs 2t parity symbols.",
    math: s => { const { fix: t } = s.now.o, n = EC_K + 2 * t, p = fcSymbol(FC_RAW); return ecExplain(s, String.raw`<p><b>From bits to symbols.</b> All ten bits must be correct for a symbol to be correct. Subtract that probability from one to get the symbol error probability.</p>
        $$p_s=1-(1-0.0002)^{10}\approx${fcTex(p)}$$
        <p><b>From symbols to codewords.</b> For $t=${t}$, the codeword contains $n=514+2\times${t}=${n}$ symbols. We expect $np_s\approx${(n * p).toFixed(2)}$ symbol errors per codeword.</p>
        <p>Let $X$ count those errors. For exactly $i$ errors, choose the $i$ positions, then multiply by the probabilities that those positions are wrong and all others are correct.</p>
        $$P(X=i)=\binom{n}{i}p_s^i(1-p_s)^{n-i}$$
        <p><b>Beyond the correction limit.</b> The first red bar is $X=${t + 1}$. Sum that bar and all the bars to its right.</p>
        $$P(X>${t})${fcDrop(t) < 1e-30 ? "<10^{-30}" : `\\approx${fcTex(fcDrop(t))}`}$$`,
      String.raw`<p>Compare $t=13$ with $t=14$. The extra two parity symbols let the decoder correct every pattern of 14 errors. That reduces the loss probability by a factor of about ${(fcDrop(FC_LEAST - 1) / fcDrop(FC_LEAST)).toFixed(0)}.</p>
        <p>At ${FC_PAY} Gb/s a codeword takes ${FC_BLOCK.toFixed(1)} ns. Even a loss probability of $10^{-12}$ means one loss every ${ecTime(FC_BLOCK * 1e-9 / FC_LIMIT)} on average.</p>`,
      `Although a typical codeword has about one symbol error, meeting our target requires t ≥ ${FC_LEAST}.`); },
    ask: "Starting at t = 2, increase t until the probability of losing a codeword first falls below 10⁻¹².",
    goal({ now: { o } }) {
      const lost = fcDrop(o.fix), ok = o.fix === FC_LEAST;
      return [ok, ok ? `At t = ${o.fix - 1}, the loss probability is ${fcRate(fcDrop(o.fix - 1))}. At t = ${o.fix}, it drops to ${fcRate(lost)}.`
        : lost > FC_LIMIT ? `At t = ${o.fix}, the link loses a codeword every ${fcOften(lost)} on average. Increase t.` : "This code meets the target. Reduce t to find the minimum."];
    },
    stats: ({ now: { o } }) => [["Code", `RS(${EC_K + 2 * o.fix},514)`, `${2 * o.fix} parity symbols`], ["Symbol errors", ((EC_K + 2 * o.fix) * fcSymbol(FC_RAW)).toFixed(1), "mean per codeword"], ["Loss probability", fcRate(fcDrop(o.fix)), fcGood(fcDrop(o.fix))], ["Mean interval", fcOften(fcDrop(o.fix)), `on a ${FC_PAY} Gb/s lane`]],
    figs: [{ name: "Symbol errors per codeword", legend: [["ok", "correctable"], ["bad", "lost"]], draw: (svg, { now: { o } }) => fcDrawWrong(svg, EC_K + 2 * o.fix, o.fix, fcSymbol(FC_RAW), 34, -40, 8) },
      { name: "Loss probability vs. t", legend: [["a", "tried"], ["ink", "selected"], ["ok", "limit"]],
        draw(svg, { now: { o }, tried, solved }) {
          const all = solved ? FC_KNOBS.fix.values : [...new Set([...tried].map(r => r.o.fix))];
          labPlot(svg, { x: { from: 0, to: 32, ticks: [0, 5, 10, 15, 20, 25, 30], name: "Correction capability, t" }, y: { from: 1e-30, to: 1, log: true, ticks: labTens(-30, -24, -18, -12, -6, 0), name: "Loss probability" }, marks: [{ y: FC_LIMIT, k: "ok", text: "one in 10¹²" }],
            dots: [...all.filter(t => t !== o.fix && fcDrop(t) > 1e-30).map(t => ({ x: t, y: fcDrop(t), k: "a", r: 4 })), { x: o.fix, y: Math.max(1e-30, fcDrop(o.fix)), k: "ink", r: 7 }] });
        } }],
  },
  {
    name: "Why Ethernet uses t = 15", start: { ...FC_START, fix: FC_LEAST }, knobs: ["fix"],
    text: `Our error model requires t ≥ ${FC_LEAST}. Why does Ethernet use 15? Consider a design with a 25 Gb/s payload and one bit per clock cycle. An integer multiple of the 156.25 MHz reference simplifies clock generation. We’ll use that as a design constraint.`,
    math: s => { const { fix: t } = s.now.o, n = EC_K + 2 * t, x = fcTimes(t), whole = Number.isInteger(x); return ecExplain(s, String.raw`<p><b>Why divide by 512?</b> Each group of 256 payload bits gets a header bit. For 5,120 payload bits, that adds 20 bits. The resulting 5,140 bits form the 514 data symbols at the FEC input.</p>
        <p>Including parity, the transmitter must send ${n} symbols in the time available for 512 payload symbols. The clock frequency is</p>$$25\times\frac{${n}}{512}=${+(FC_LANE / 1e9 * n / 512).toFixed(6)}\ \text{GHz}$$
        <p>Divide by the reference frequency to find the multiplier.</p>$$\frac{25\,000}{156.25}\times\frac{${n}}{512}=\frac{5\times${n}}{16}=${+x.toFixed(4)}$$<p>${whole ? "This multiplier is an integer." : "This design would need a fractional multiplier."}</p>`,
      String.raw`<p>For $5n/16$ to be an integer, $n=514+2t$ must be divisible by 16. Four values of $t$ qualify in this range. The table gives decoder sizes relative to RS(528,514) and delays from a 2015 IEEE contribution.</p>
        $$\begin{array}{c|cccc}t&n&\text{clock}&\text{size}&\text{delay}\\\hline${Object.entries(FC_CHIP).map(([t, [size, delay]]) => String.raw`${t}&${EC_K + 2 * t}&${fcTimes(+t)}&${size}\times&${delay}\text{ ns}`).join(String.raw`\\`)}\end{array}$$
        <p>At $t=7$ the loss probability is ${fcRate(fcDrop(7))}, above our target. Both 15 and 23 qualify, but the decoder for 23 is ${(FC_CHIP[23][0] / FC_CHIP[15][0]).toFixed(0)} times the size of the decoder for 15.</p>
        <p><b>Historical context.</b> This exercise reconstructs the tradeoff. In 2012, Brown and Wang proposed changing from 412 data symbols and $t=16$ to 514 and $t=15$. That allowed hardware reuse with RS(528,514) at a coding gain penalty below 0.1 dB. The 2015 study compared the four options for a different link.</p>`,
      "With t = 15, the encoder adds 30 parity symbols to 514 data symbols. This gives RS(544,514)."); },
    ask: "Find the smallest decoder that meets the loss target and uses an integer clock multiplier.",
    spec: ({ now: { o } }) => [[fcDrop(o.fix) <= FC_LIMIT, "Loss probability ≤ 10⁻¹²", fcRate(fcDrop(o.fix))], [Number.isInteger(fcTimes(o.fix)), "Integer multiplier", `${+fcTimes(o.fix).toFixed(2)}`]],
    goal({ now: { o }, tried }) {
      const noise = fcDrop(o.fix) <= FC_LIMIT, clock = Number.isInteger(fcTimes(o.fix)), ok = o.fix === 15;
      return [ok, ok ? "At t = 15, the clock runs at 170 × 156.25 MHz. This is the first integer multiplier that meets the loss target." : noise && clock ? `Both constraints hold. Can you reduce the decoder size below ${FC_CHIP[o.fix][0]}× the baseline?`
        : clock ? "The multiplier is an integer, but the loss probability exceeds 10⁻¹²." : noise ? tried.size > 1 ? "The loss target is met. Look for an integer clock multiplier." : "" : "Increase t to meet the loss target, then check the multiplier."];
    },
    stats: ({ now: { o } }) => [["Code", `RS(${EC_K + 2 * o.fix},514)`, `${2 * o.fix} parity symbols`], ["Loss probability", fcRate(fcDrop(o.fix)), fcGood(fcDrop(o.fix))], ["Clock", `${+fcTimes(o.fix).toFixed(2)}×`, "156.25 MHz"], ["Decoder size", FC_CHIP[o.fix] ? `${FC_CHIP[o.fix][0]}×` : "–", FC_CHIP[o.fix] ? "that of RS(528,514)" : "not published"]],
    figs: [{ name: "Clock multiplier vs. t", legend: [["ok", "integer"], ["ref", "fractional"], ["bad", "above loss target"], ["ink", "selected"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: 0, to: 32, ticks: [0, 7, 15, 23, 31], name: "Correction capability, t" }, y: { from: 160, to: 182, ticks: [160, 165, 170, 175, 180], name: "Multiple of 156.25 MHz" }, bands: [{ x: [0, FC_LEAST - .5], k: "bad" }],
          dots: [...FC_KNOBS.fix.values.map(t => { const whole = Number.isInteger(fcTimes(t)); return { x: t, y: fcTimes(t), k: whole ? "ok" : "ref", r: whole ? 8 : 3 }; }), { x: o.fix, y: fcTimes(o.fix), k: "ink", r: 5 }] });
      } }, { name: "Size of the decoder", legend: [["a", "relative to RS(528,514)"], ["ink", "selected"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: 0, to: 32, ticks: [0, 7, 15, 23, 31], name: "Correction capability, t" }, y: { from: 0, to: 36, name: "Times as large" }, marks: [{ x: o.fix, k: "ink" }], stems: [{ at: Object.entries(FC_CHIP).map(([t, c]) => [+t, c[0]]), k: "a" }],
          dots: Object.entries(FC_CHIP).map(([t, c]) => ({ x: +t, y: c[0], k: "a", r: 5, text: `${c[0]}×` })) });
      } }],
  },
  {
    name: "Parity and bandwidth", start: { ...FC_START, loss: 0, t: 160 }, knobs: ["loss", "t"],
    text: `Return to the ${FC_PAY} Gb/s link. More parity lets the receiver tolerate more noise, but the transmitter must send more bits each second. That requires a wider receiver bandwidth and pushes the signal into frequencies where a copper trace has more loss.`,
    math: s => { const { o, price: p } = s.now; return ecExplain(s, String.raw`<p>With ${2 * o.t} parity symbols per 514 data symbols, the line rate increases by ${fcPct(1 / p.rate - 1)}. The code needs ${p.need.toFixed(2)} dB at the receiver. Add the ${p.toll.toFixed(2)} dB penalty for the higher rate to find the required SNR at the original rate.</p>
        $$${p.need.toFixed(2)}+${p.toll.toFixed(2)}\approx${p.all.toFixed(2)}\ \text{dB}$$`,
      String.raw`<p>The code rate $R=514/(514+2t)$ is the fraction of transmitted symbols carrying data. The bandwidth grows by a factor of $1/R$. With uniform noise power per hertz, the noise penalty is</p>$$10\log_{10}\frac1R=${(-labDb(p.rate)).toFixed(2)}\ \text{dB}$$
        <p>We model trace loss in dB as proportional to frequency. For an original band-edge loss of $A$ dB, the average additional loss across the band is</p>$$\frac A2\left(\frac1R-1\right)=${(p.toll + labDb(p.rate)).toFixed(2)}\ \text{dB}$$`,
      "Beyond the minimum of the SNR curve, the bandwidth and trace penalties outweigh the benefit of additional parity."); },
    ask: "Set the trace loss to 30 dB. Adjust t until the required SNR is within 0.1 dB of the minimum.",
    goal({ now: { o, price }, tried }) {
      const best = Math.min(...FC_PARITY.map(t => fcPrice(t, o.loss).all)), ok = o.loss === 30 && price.all <= best + .1;
      return [ok, ok ? `With ${fcPct(1 / price.rate - 1)} overhead, the link requires ${price.all.toFixed(2)} dB. For comparison, RS(544,514) needs ${(fcPrice(15, 30).all - best).toFixed(2)} dB above the minimum.`
        : o.loss !== 30 ? tried.size > 1 ? "Set the trace loss to 30 dB." : "" : `The required SNR is ${(price.all - best).toFixed(2)} dB above the minimum. Follow the curve toward lower SNR.`];
    },
    stats: ({ now: { o, price: p } }) => [["Overhead", fcPct(1 / p.rate - 1), `${2 * o.t} parity symbols`], ["Line rate", `${(FC_PAY / p.rate).toFixed(0)} Gb/s`, `for ${FC_PAY} Gb/s of data`], ["SNR penalty", `${p.toll.toFixed(2)} dB`, "for running faster"], ["Required SNR", `${p.all.toFixed(2)} dB`, "of SNR before parity is added"]],
    figs: [{ name: "SNR the link needs", legend: [["a", "with this trace"], ["ref", "without loss"], ["ink", "selected"]],
      draw(svg, { now: { o, price } }) {
        const of = loss => FC_PARITY.map(t => [200 * t / EC_K, fcPrice(t, loss).all]);
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 15, to: 25, name: "SNR (dB)" }, marks: [{ x: 3000 / EC_K, k: "ok", text: "t = 15" }],
          lines: [{ at: of(0), k: "ref", dash: true }, { at: of(o.loss), k: "a", wide: true }], dots: [{ x: 200 * o.t / EC_K, y: price.all, k: "ink", r: 6 }] });
      } }, { name: "Coding gain and rate penalty", legend: [["ok", "gain over t = 1"], ["bad", "rate penalty"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: .3, to: 100, log: true, ticks: [1, 3, 10, 30, 100], name: "Overhead (%)" }, y: { from: 0, to: 12, name: "dB" }, marks: [{ x: 200 * o.t / EC_K, k: "ink" }],
          lines: [{ at: FC_PARITY.map(t => [200 * t / EC_K, fcNeed({ t: 1 }) - fcNeed({ t })]), k: "ok" }, { at: FC_PARITY.map(t => [200 * t / EC_K, fcPrice(t, o.loss).toll]), k: "bad" }] });
      } }],
  },
  {
    name: "Interleaving burst errors", start: { ...FC_START, tap: 0 }, knobs: ["tap", "depth"],
    text: `So far we’ve assumed independent bit errors. On a copper trace, part of each pulse extends into the next sample. A decision feedback equalizer (DFE) subtracts an estimate of that contribution using the previous decision. A wrong decision can therefore cause another error.`,
    math: s => { const { o, burst: b } = s.now; return ecExplain(s, String.raw`<p>The DFE tap sets the weight of the previous decision. At ${FC_BURST_SNR} dB, the probability of another error immediately after one is $a=${fcTex(b.again)}$. The mean burst length is $1/(1-a)\approx${b.run.toFixed(1)}$ decisions.</p>
        <p>Each dot represents a two-bit PAM4 symbol. Five dots form a ten-bit RS symbol. The letters identify which codeword receives each RS symbol. <b>Interleaving</b> alternates between codewords so a burst affects fewer symbols in each one.</p>`,
      String.raw`<p>With a tap of 1, the bit error rate is ${fcRate(fcRun({ ...FC_START, tap: 1 }).burst.ber)}. Independent errors at that rate would give a loss probability of ${fcRate(fcRs("kp4", fcRun({ ...FC_START, tap: 1 }).burst.ber))}. With bursts and no interleaving, it rises to ${fcRate(fcRun({ ...FC_START, tap: 1 }).burst.lost)}.</p>
        <p>Interleaving leaves the physical errors in place. The receiver now collects ${o.depth} codeword${o.depth === 1 ? "" : "s"} in</p>$$${o.depth}\times${FC_BLOCK.toFixed(1)}\approx${(o.depth * FC_BLOCK).toFixed(0)}\ \text{ns}$$`,
      "Interleaving reduces the probability of exceeding 15 symbol errors in one codeword, at the cost of additional delay."); },
    ask: "Set the DFE tap to 1. Increase the interleaving depth until the loss probability falls below 10⁻¹².",
    goal({ now: { o, burst: b }, tried }) {
      const pass = b.lost <= FC_LIMIT, ok = o.tap === 1 && pass;
      return [ok, ok ? `Interleaving four codewords reduces the loss probability to ${fcRate(b.lost)}. Collecting them takes ${(o.depth * FC_BLOCK).toFixed(0)} ns.`
        : o.tap < 1 ? tried.size > 1 ? "Set the tap to 1 to compare the interleaving depths." : "" : `The loss probability is ${fcRate(b.lost)}. Try a greater interleaving depth.`];
    },
    stats: s => fcBurstStats(s),
    figs: [fcFigRun, fcFigCount],
  },
  {
    name: "Precoding for DFE bursts", start: { ...FC_START, tap: 1, depth: 2 }, knobs: ["depth", "precode"],
    text: "Four interleaved codewords take 103 ns to collect. Suppose the link allows only 60 ns. We can shorten bursts before RS decoding by exploiting a property of the DFE. If one decision is too high, the equalizer subtracts too much, so the next decision tends to be too low.",
    math: s => { const { o } = s.now; return ecExplain(s, `<p>A <b>precoder</b> changes what the transmitter sends so the receiver can recover each data symbol by adding consecutive decisions. Errors of +1 and −1 cancel in this sum.</p><p>${o.precode ? "Compare the red dots in the decision row with those remaining after decoding." : "Enable the precoder to see which errors remain after the receiver adds consecutive decisions."}</p>`,
      String.raw`<p>Label the PAM4 levels 0 through 3. To send data $d_k$, the transmitter chooses $c_k=d_k-c_{k-1}$ modulo 4. After adding adjacent decisions, the receiver keeps the remainder after division by four.</p>
        $$d_k=c_k+c_{k-1}\pmod4$$<p>Start with $c_0=0$ and follow a burst of three errors.</p>
        $$\begin{array}{r|ccccc}\text{data }d&1&3&3&3&2\\\text{sent }c&1&2&1&2&0\\\text{error}&&+1&-1&+1&\\\text{decided}&1&3&0&3&0\\\hline\text{sums}&1&0&3&3&3\end{array}$$
        <p>Compare the sums with the data. Only the second and fifth positions differ. An isolated error also changes two sums, so precoding can increase the error count when bursts are rare.</p>`,
      "An alternating burst leaves two errors, one at its start and one immediately after its end."); },
    ask: "Choose a precoder setting and interleaving depth that meet both limits, 10⁻¹² loss probability and 60 ns delay.",
    goal({ now: { o, burst: b }, tried }) {
      const pass = b.lost <= FC_LIMIT, ok = pass && o.depth <= 2, of = v => fcRate(fcRun({ ...o, ...v }).burst.lost);
      return [ok, ok ? `Two interleaved codewords and precoding give ${fcRate(b.lost)} loss probability in ${(o.depth * FC_BLOCK).toFixed(0)} ns. Without precoding the probability is ${of({ precode: false })}. Without interleaving it is ${of({ depth: 1 })}.`
        : pass ? `Collecting these codewords takes ${(o.depth * FC_BLOCK).toFixed(0)} ns. Reduce the depth.` : tried.size > 1 ? `The loss probability of ${fcRate(b.lost)} exceeds the target.` : ""];
    },
    stats: s => fcBurstStats(s),
    figs: [fcFigRun, fcFigCount],
  },
  {
    name: "When product codes stall", start: { ...FC_START }, knobs: ["shape", "passes"], beside: true,
    text: "Interleaving distributes errors across independent codewords. A product code gives each bit two sets of checks. Arrange 4,096 bits in a 64 × 64 array and encode each row and column with an extended Hamming code. The decoder alternates between rows and columns.",
    math: s => ecExplain(s, "<p>Each row or column can correct one error and detect two. With three errors it can miscorrect a bit. Advance one pass at a time. Odd passes decode rows and even passes decode columns.</p>",
      String.raw`<p>Suppose two errors share a row. The row decoder leaves them alone. If a column decoder corrects one, the next row pass can correct the other.</p>
        <p>Four errors at the corners of a rectangle form a <b>stall pattern</b>. Each affected row and column has two errors, so no pass can change the array.</p>
        <p>There are $\binom{64}{2}$ ways to choose two rows and as many to choose two columns. For independent bit errors with probability $p=40/4096$, the expected number of rectangles with all four corners in error is</p>
        $$\binom{64}{2}^{2}p^4\approx${((64 * 63 / 2) ** 2 * (40 / 4096) ** 4).toFixed(3)}$$`,
      "The same decoder can correct dozens of scattered errors and stall on four errors in a rectangle."),
    ask: "Increase the pass count until all 40 random errors are corrected. Then set 10 passes and find the smallest pattern that remains.",
    goal({ now: { o, left }, tried }) {
      const all = [...tried], clean = all.some(r => r.o.shape === 40 && !r.left), stall = all.some(r => r.o.shape === "square" && r.o.passes === 10);
      return [clean && stall, clean && stall ? "All 40 scattered errors cleared. The four corners remained because each affected row and column contained two errors."
        : clean ? o.shape === 40 ? left ? `${left} errors remain.` : "Now set 10 passes and compare the smaller patterns." : !left ? "This pattern cleared. Try another." : o.passes < 10 ? "Check whether the pattern survives all 10 passes." : "A smaller pattern also survives." : tried.size > 1 ? o.shape === 40 ? `${left} errors remain after ${ecPlural(o.passes, "pass", "passes")}.` : "First select 40 random errors and decode until none remain." : ""];
    },
    stats({ now: { o, left } }) {
      const at = fcPasses({ shape: o.shape }), change = o.passes ? left - fcSum(at[o.passes - 1]) : 0;
      return [["Bit errors", `${left}`, "of 4,096"], ["At the start", `${fcSum(at[0])}`, ""], ["Last pass", o.passes ? o.passes % 2 ? "rows" : "columns" : "none", o.passes ? change ? `${Math.abs(change)} ${change < 0 ? "fewer" : "more"}` : "same number as before" : ""], ["Data bits", fcPct((57 / 64) ** 2, 0), "57 × 57 of 64 × 64"]];
    },
    figs: [{ name: "Product code array", legend: [["bad", "wrong"], ["b", "made wrong by the decoder"], ["ok", "fixed"]],
      draw(svg, { now: { o } }) {
        const g = fcPasses({ shape: o.shape }), is = g[o.passes], dots = [];
        g[0].forEach((was, i) => { if (was || is[i]) dots.push({ x: i % FC_SIDE, y: Math.floor(i / FC_SIDE), k: is[i] ? was ? "bad" : "b" : "ok", r: is[i] ? 5 : 2.5 }); });
        labPlot(svg, { x: { from: -1, to: 64, ticks: [0, 16, 32, 48, 63], name: "Column" }, y: { from: 64, to: -1, ticks: [0, 16, 32, 48, 63], name: "Row" }, dots });
      } }, { name: "Bit errors after each pass", legend: [["a", "these errors"], ["ink", "selected"]],
      draw(svg, { now: { o, left } }) {
        const at = fcPasses({ shape: o.shape }).map((g, i) => [i, fcSum(g)]);
        labPlot(svg, { x: { from: -.3, to: 10.3, ticks: [0, 2, 4, 6, 8, 10], name: "Passes" }, y: { from: 0, to: Math.max(5, at[0][1]) * 1.15, name: "Bit errors" }, lines: [{ at: at.slice(0, o.passes + 1), k: "a", wide: true }], dots: [{ x: o.passes, y: left, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Choose a code", start: { ...FC_START }, knobs: ["job", "pick"],
    text: "Each link has a limit on delay and on the extra bits it can transmit. Among the codes that fit, check whether the available SNR is sufficient. The fourth option, oFEC, uses a product code and information about the reliability of each bit decision.",
    math(s) {
      const { o, match: m } = s.now, j = FC_JOBS[o.job], toll = (j.snr - m.have).toFixed(2);
      return ecExplain(s, String.raw`<p><b>${j.name}</b> starts with ${j.snr} dB of SNR. The ${fcPct(m.over)} overhead costs ${toll} dB. Subtract that penalty and the decoder’s required SNR to find the <b>SNR margin</b>.</p>
        $$${j.snr}-${toll}-${m.need.toFixed(2)}\approx${m.spare.toFixed(2)}\ \text{dB}$$<p>A negative margin means the link needs more SNR. ${j.tap && FC_CODES[o.pick].needs ? "The oFEC estimate assumes independent errors and may underestimate the required SNR on this cable." : ""}</p>`,
        `<p><b>Board trace.</b> Only RS(528,514) fits the 3% overhead budget.</p><p><b>Copper cable.</b> Four-way interleaving spreads DFE bursts across codewords within the 150 ns budget.</p><p><b>500 m fiber.</b> RS(528,514) needs more SNR than the link provides. RS(544,514) works without interleaving.</p>
         <p><b>Coherent link.</b> Only oFEC tolerates this much noise. Its assumed 3 µs delay fits the 5 µs budget.</p>`,
        "To select a code, check the error pattern and SNR at the coded line rate, then verify overhead and delay.");
    },
    ask: "For each link, select a code with a nonnegative SNR margin that meets both the delay and overhead limits.",
    spec: ({ tried }) => Object.entries(FC_JOBS).map(([job, j]) => { const r = [...tried].find(r => r.o.job === job && r.match.ok.every(Boolean)); return [!!r, j.name, r ? FC_CODES[r.o.pick].tag : ""]; }),
    goal(s) {
      const { o, match: m } = s.now, j = FC_JOBS[o.job], [snr, wait, over] = m.ok;
      if (this.spec(s).every(x => x[0])) return [true, "You found a feasible code for each link. The editor shows the selected link before FEC."];
      return [false, snr && wait && over ? "This code meets all three constraints. Select another link." : [!snr && `SNR is ${(-m.spare).toFixed(1)} dB below the requirement.`, !wait && `Delay is ${fcWait(m.wait)} against a ${fcWait(j.wait)} limit.`, !over && `Overhead is ${fcPct(m.over)} against a ${fcPct(j.over, 0)} limit.`].filter(Boolean).join(" ")];
    },
    stats: ({ now: { o, match: m } }) => [["SNR margin", `${labSign(m.spare, 1)} dB`, !m.ok[0] ? "below requirement" : FC_JOBS[o.job].tap && FC_CODES[o.pick].needs ? "if errors were random" : "enough"], ["Delay", fcWait(m.wait), `${fcWait(FC_JOBS[o.job].wait)} allowed`], ["Overhead", fcPct(m.over), `${fcPct(FC_JOBS[o.job].over, 0)} allowed`], ["Line rate", `${(FC_PAY * (1 + m.over)).toFixed(0)} Gb/s`, `for ${FC_PAY} Gb/s of data`]],
    figs: [{ name: "SNR this link would need", legend: [["ok", "works"], ["bad", "more than it has"], ["b", "too slow, or too much overhead"]],
      draw(svg, { now: { o } }) {
        const all = Object.keys(FC_CODES).map(code => fcMatch(o.job, code)), { snr } = FC_JOBS[o.job], at = FC_KNOBS.pick.values.indexOf(o.pick), kind = m => !m.ok[0] ? "bad" : m.ok[1] && m.ok[2] ? "ok" : "b";
        labPlot(svg, { x: { from: -.6, to: 3.6, ticks: Object.values(FC_CODES).map((c, i) => [i, c.tag]), name: "" }, y: { from: 12, to: 26, name: "SNR before parity (dB)" }, marks: [{ y: snr, k: "ink", text: "available SNR" }], bands: [{ x: [at - .4, at + .4], k: "ref" }],
          stems: ["ok", "bad", "b"].map(k => ({ k, base: 12, at: all.flatMap((m, i) => kind(m) === k ? [[i, snr - m.spare]] : []) })), dots: all.map((m, i) => ({ x: i, y: snr - m.spare, k: kind(m), r: 5 })) });
      } }],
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
      about: `The product code uses an extended Hamming decoder. We compute RS loss by summing probabilities for independent errors or a two-state model of DFE error propagation.
        We count a codeword as lost whenever errors exceed t. The 10⁻¹² target applies to codewords in this exercise. Ethernet specifications use frame loss. The noise is Gaussian. The DFE has one tap, and its bursts alternate in sign. Waiting times count only the time to collect a block.
        Which clock multiples are whole numbers, and the size and delay of the decoders, follow Wang et al., IEEE 802.3bs, January 2015 (wang_x_3bs_01a_0115). The story of 16 and 15 is from Brown and Wang, IEEE 802.3bj, May 2012 (brown_01a_0512). oFEC is not simulated: its limit of 2×10⁻² is the published one, and its 3 µs is an assumption. The four links are design examples. The coherent one carries 16-QAM, which has the error rate of PAM4 at the same SNR.`,
      edit: ({ now }) => openInEditor(fcDesign(now)),
    });
    stage.open();
  };
}
