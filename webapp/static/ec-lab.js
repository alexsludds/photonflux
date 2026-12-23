// "How error correction works": a first lab on error correction, for people who are new to it. Each
// step has one idea, a question to answer before the explanation shows, and a word small enough
// to follow by hand. It goes from repeating a bit to the Reed-Solomon (RS) code of Ethernet.
// fec-lab.js goes on from here and uses the RS code below. tests/ec-lab.test.cjs and
// tests/test_fec_lab.py check it. Needs lab-stage.js, lab-kit.js and eq-lab.js (eqTail).

const EC_K = 514, EC_M = 10;             // RS data symbols, and bits in each
const ecWeight = w => { let n = 0; for (; w; w &= w - 1) n++; return n; };

// ---------------- Reed-Solomon over GF(1024) ----------------
// The field of IEEE 802.3's RS(528,514) and RS(544,514): x^10 + x^3 + 1, first root alpha^0.
const [ecExp, ecLog] = (() => {
  const exp = new Uint16Array(2046), log = new Uint16Array(1024);
  for (let i = 0, x = 1; i < 1023; i++) { exp[i] = exp[i + 1023] = x; log[x] = i; x <<= 1; if (x & 1024) x ^= 0x409; }
  return [exp, log];
})();
const ecMul = (a, b) => a && b ? ecExp[ecLog[a] + ecLog[b]] : 0, ecDiv = (a, b) => a ? ecExp[ecLog[a] + 1023 - ecLog[b]] : 0;
// `data` first, then n - k parity symbols. Index 0 is the highest power of x.
function ecEncode(data, parity) {
  let g = [1];                           // highest power first
  for (let i = 0; i < parity; i++) { const out = [...g, 0]; g.forEach((c, j) => { out[j + 1] ^= ecMul(c, ecExp[i]); }); g = out; }
  const rest = new Array(parity).fill(0);
  for (const d of data) { const f = d ^ rest.shift(); rest.push(0); if (f) for (let j = 0; j < parity; j++) rest[j] ^= ecMul(f, g[j + 1]); }
  return [...data, ...rest];
}
// Syndromes, Berlekamp-Massey, a search for the roots, then Forney's formula. `degree` is how
// many errors the locator claims, `roots` how many it can place. They must agree.
function ecDecode(word, parity) {
  const n = word.length, S = Array.from({ length: parity }, (_, i) => { let s = 0; for (const c of word) s = ecMul(s, ecExp[i]) ^ c; return s; });
  if (S.every(s => !s)) return { ok: true, degree: 0, roots: 0, word: [...word] };
  let L = 0, C = [1], B = [1], m = 1, b = 1;
  for (let r = 0; r < parity; r++) {
    let d = S[r];
    for (let i = 1; i <= L; i++) d ^= ecMul(C[i] || 0, S[r - i]);
    if (!d) { m++; continue; }
    const T = C, f = ecDiv(d, b);
    C = Array.from({ length: Math.max(C.length, B.length + m) }, (_, i) => (C[i] || 0) ^ (i >= m ? ecMul(f, B[i - m] || 0) : 0));
    if (2 * L <= r) { L = r + 1 - L; B = T; b = d; m = 1; } else m++;
  }
  const at = [];
  for (let p = 0; p < n; p++) {          // is alpha^-p a root? Position p counts from the end of the word
    let s = 0;
    for (let i = C.length - 1; i >= 0; i--) s = ecMul(s, ecExp[(1023 - p) % 1023]) ^ C[i];
    if (!s) at.push(p);
  }
  if (at.length !== L || 2 * L > parity) return { ok: false, degree: L, roots: at.length, word: [...word] };
  const out = [...word], W = Array.from({ length: L }, (_, i) => { let s = 0; for (let j = 0; j <= i; j++) s ^= ecMul(C[j] || 0, S[i - j]); return s; });
  for (const p of at) {
    const inv = ecExp[(1023 - p) % 1023], value = a => a.reduceRight((s, c) => ecMul(s, inv) ^ c, 0);
    let slope = 0;                       // derivative of the locator: odd powers only
    for (let i = 1; i < C.length; i += 2) { let term = C[i]; for (let j = 1; j < i; j++) term = ecMul(term, inv); slope ^= term; }
    out[n - 1 - p] ^= ecMul(ecExp[p], ecDiv(value(W), slope));
  }
  return { ok: true, degree: L, roots: at.length, word: out };
}
const ecWord = labMemo(({ parity }) => { const rand = labRandom(3); return ecEncode(Array.from({ length: EC_K }, () => rand() * 1024 | 0), parity); });
// Send a word through `flips`, a mask of wrong bits per symbol.
function ecTry(parity, flips) {
  const sent = ecWord({ parity }), got = sent.map((c, i) => c ^ flips[i]), out = ecDecode(got, parity);
  return { ...out, flips, hit: flips.filter(Boolean).length, bits: flips.reduce((s, f) => s + ecWeight(f), 0), left: out.word.filter((c, i) => c !== sent[i]).length };
}

// ---------------- text ----------------
const ecVerdict = t => !t.ok ? "Uncorrectable" : t.left ? "Miscorrected" : t.hit ? "Corrected" : "No errors";
const ecPlural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const ecList = a => a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a.at(-1);
const ecErr = b => { const [m, e] = b.toExponential(0).split("e"); return `${m === "1" ? "" : m + "×"}10${labSup(+e)}`; };
function ecTime(s) {                     // a length of time for people
  if (s > 31557600e6) return "over 10⁶ years";
  for (const [unit, name] of [[31557600, "year"], [86400, "day"], [3600, "hour"], [60, "minute"], [1, "second"], [1e-3, "ms"], [1e-6, "µs"]])
    if (s >= unit * .995) { const n = s / unit, t = n < 9.95 ? n.toFixed(1).replace(/\.0$/, "") : Math.round(n).toLocaleString("en-US"); return `${t} ${name}${unit < 1 || t === "1" ? "" : "s"}`; }
  return `${(s * 1e9).toFixed(s < 9.95e-9 ? 1 : 0)} ns`;
}
// The middle column: what to look at now, then the reasons once the step is solved, so that nobody reads the answer first.
const ecExplain = (s, look, why, remember) => look + (s.solved ? `${why}<p><b>${remember}</b></p>` : "");

// ---------------- figures ----------------
// Rows of bits as tiles. rows: [{ name, note, k, bits: [{ v, k, go, says }] }]. A tile with `go` can be clicked and changes those settings.
function ecTiles(svg, rows) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight), most = Math.max(...rows.map(r => r.bits.length)), gap = Math.min(150, H / rows.length), top = (H - gap * rows.length) / 2;
  const below = rows.some(r => r.note) ? 26 : 0, step = Math.min(84, (W - 24) / most, (gap - 26 - below) / .86), size = step * .86;      // room for the text above and below a row
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "group");
  svg.innerHTML = rows.map((row, i) => {
    const y = top + gap * i + 26 + (gap - 26 - below - size) / 2, left = (W - step * row.bits.length + step - size) / 2;
    return `<text class="ec-say" x="${W / 2}" y="${y - 10}" text-anchor="middle">${row.name}</text>` + row.bits.map((b, j) => `<g ${b.go ? `role="button" tabindex="0" data-at="${j}" data-go='${JSON.stringify(b.go)}' aria-label="${b.says}"` : ""}>
      <rect class="ec-tile lk-${b.k}" x="${left + j * step}" y="${y}" width="${size}" height="${size}" rx="8"/><text class="ec-face" x="${left + j * step + size / 2}" y="${y + size / 2 + 8}" text-anchor="middle">${b.v}</text></g>`).join("")
      + (row.note ? `<text class="ec-say lk-t-${row.k}" x="${W / 2}" y="${y + size + 20}" text-anchor="middle">${row.note}</text>` : "");
  }).join("");
}
const ecBits = (n, mask, value) => Array.from({ length: n }, (_, i) => value(i) ^ mask >> i & 1);
// Tiles of a received word whose bits flip when clicked. `name` is the setting that holds the flips.
const ecFlips = (name, n, mask, value) => ecBits(n, mask, value).map((v, i) => ({ v, k: mask >> i & 1 ? "bad" : "a", go: { [name]: mask ^ 1 << i }, says: `Flip bit ${i + 1}, now ${v}` }));

const EC_MAP_KEY = [["ref", "data"], ["c", "parity"], ["ok", "wrong, corrected"], ["bad", "wrong, not corrected"]];
function ecMap(svg, t) {                 // every symbol of an RS word
  labPlot(svg, { x: { from: -1, to: 34, ticks: [0, 10, 20, 30], name: "Symbols, 34 to a row" }, y: { from: 16.6, to: -.6, ticks: [0, 5, 10, 15], name: "Row" },
    dots: t.flips.map((f, i) => ({ x: i % 34, y: Math.floor(i / 34), k: f ? t.ok ? "ok" : "bad" : i >= EC_K ? "c" : "ref", r: f ? 5.5 : 2 })) });
}

// ---------------- the steps' own small codes ----------------
const EC_SHOWN = [0, 1, 2, 513, 514, 543];             // the symbols of an RS word that the first step draws. Data up to 513, then spare
const ecFlipped = o => EC_SHOWN.map((_, i) => o[`in${i}`]);           // wrong bits of each, as masks
const EC_SPEED = 200e9;                  // data rate of the link in the first step [b/s]
const EC_DATA = [1, 0, 1, 1, 0, 0, 1];   // the seven bits of the parity step. Four ones, so the parity bit is 0
const ecParity = flips => [...EC_DATA, 0].reduce((w, b, i) => w | (b ^ flips >> i & 1) << i, 0);     // the eight received bits as one number
// Hamming (7,4): bit p of 1..7 lies in circle A if p contains a 1, in B for a 2, in C for a 4.
const ecCircles = p => ["A", "B", "C"].filter((_, i) => p >> i & 1), ecFailed = word => { let s = 0; for (let p = 1; p <= 7; p++) if (word >> p - 1 & 1) s ^= p; return s; };
const EC_CASES = [{ sent: 0b1100110, wrong: 5 }, { sent: 0b0011001, wrong: 2 }, { sent: 0b0000111, wrong: 7 }];
const EC_SETS = { all: { name: "all eight", words: [0, 1, 2, 3, 4, 5, 6, 7], d: 1, data: 3 }, even: { name: "even parity", words: [0, 3, 5, 6], d: 2, data: 2 }, two: { name: "000 and 111", words: [0, 7], d: 3, data: 1 } };
const ecName = w => [4, 2, 1].map(b => w & b ? 1 : 0).join("");
// The allowed words closest to `at`.
function ecNearest(set, at) {
  const far = EC_SETS[set].words.map(w => ecWeight(w ^ at)), least = Math.min(...far);
  return EC_SETS[set].words.filter((_, i) => far[i] === least);
}
// Six points that should lie on one line, y = 2 + x. `aligned` puts the wrong ones on another line through the first point.
const EC_LINE = x => 2 + x, EC_NEED = 4;
function ecPoints(off, aligned) {
  const wrong = aligned ? { 2: 5, 3: 7, 4: 9, 5: 11 } : { 2: 9, 5: 3, 3: 1, 6: 12 }, moved = (aligned ? [2, 3, 4, 5] : [2, 5, 3, 6]).slice(0, off);
  const at = [1, 2, 3, 4, 5, 6].map(x => ({ x, y: moved.includes(x) ? wrong[x] : EC_LINE(x), bad: moved.includes(x) }));
  let best = { on: 0 };                  // the line through any two points that most points agree with
  for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) {
    const m = (at[j].y - at[i].y) / (at[j].x - at[i].x), c = at[i].y - m * at[i].x, on = at.filter(p => Math.abs(m * p.x + c - p.y) < 1e-9).length;
    if (on > best.on) best = { on, m, c };
  }
  const found = best.on >= EC_NEED;
  return { at, best, found, right: found && best.m === 1 && best.c === 2 };
}
const ecOrder = (() => { const rand = labRandom(9), a = Array.from({ length: 544 }, rand); return [...a.keys()].sort((i, j) => a[i] - a[j]); })();
const ecHit = labMemo(({ hits }) => {
  const flips = new Array(544).fill(0);
  for (const i of ecOrder.slice(0, hits)) flips[i] = 1 + (i * 7919 + 353) % 1023;            // some error, never zero
  return ecTry(30, flips);
});
const ecStrike = labMemo(({ bursts, length }) => {
  const flips = new Array(544).fill(0);
  for (let b = 0; b < bursts; b++) { const from = Math.floor(b * 544 / bursts) * EC_M + 9; for (let i = from; i < from + length; i++) flips[Math.floor(i / EC_M)] |= 1 << 9 - i % EC_M; }
  return ecTry(30, flips);
});
const ecArg = ber => labRoot(x => ber - eqTail(x), 0, 12);            // half an eye over the noise that gives this error rate
const ecPower = ber => (ecArg(ber) / ecArg(1e-4)) ** 2;

const ecRun = labMemo(o => {
  const r = { o };
  labLazy(r, "vote", () => { const n = o.copies, wrong = ecWeight(o.miss & (1 << n) - 1); return { n, wrong, end: 2 * wrong < n ? "right" : 2 * wrong === n ? "tie" : "wrong" }; });
  labLazy(r, "near", () => ecNearest(o.set, o.at));
  labLazy(r, "line", () => ecPoints(o.off, o.aligned));
  labLazy(r, "hit", () => ecHit({ hits: o.hits }));
  labLazy(r, "strike", () => ecStrike({ bursts: o.bursts, length: o.length }));
  return r;
});
const ecGuess = ({ o }) => Math.floor(o.guess / 8) === o.word ? o.guess % 8 : 0;             // a guess counts for the word it was made on

const ecAll = n => labRange(0, n - 1, n), EC_CLICK = n => ({ label: "", hidden: true, values: ecAll(n), show: v => `${v}` });     // set by clicks in the figure
const EC_KNOBS = {
  ber: { label: "Bit error rate (BER)", values: labRange(2, 18, 17).map(e => +`1e-${e}`), show: ecErr },
  open: EC_CLICK(6), bit: EC_CLICK(10), ...Object.fromEntries(EC_SHOWN.map((_, i) => [`in${i}`, EC_CLICK(1024)])),
  trip: EC_CLICK(8), par: EC_CLICK(256), guess: EC_CLICK(32), at: EC_CLICK(8), miss: EC_CLICK(32),
  word: { label: "Received word", values: [1, 2, 3], show: v => `${v} of 3` },
  set: { label: "Words the sender may use", values: Object.keys(EC_SETS), show: v => EC_SETS[v].name },
  copies: { label: "Copies sent", values: [3, 4, 5], show: v => `${v}` },
  off: { label: "Wrong points", values: [0, 1, 2, 3, 4], show: v => `${v}` },
  aligned: { label: "Align the errors", values: [false, true] },
  hits: { label: "Wrong symbols", values: labRange(0, 20, 21), show: v => `${v}` },
  bursts: { label: "Bursts in the word", values: labRange(1, 20, 20), show: v => `${v}` },
  length: { label: "Bits per burst", values: [1, 2, 5, 10, 20, 50, 100, 120, 141, 142, 160], show: v => `${v}` },
};
const EC_START = { open: 1, bit: 0, ...Object.fromEntries(EC_SHOWN.map((_, i) => [`in${i}`, 0])), ber: 1e-4, trip: 0, par: 0, guess: 0, word: 1, set: "all", at: 0, copies: 3, miss: 0, off: 0, aligned: false, hits: 0, bursts: 4, length: 1 };

function ecVenn(svg, { now }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight), R = Math.min(W / 4.6, H / 3.6), X = W / 2, Y = H / 2, a = R * .6, r = Math.min(19, R * .24), { sent, wrong } = EC_CASES[now.o.word - 1], guess = ecGuess(now), done = guess === wrong, got = done ? sent : sent ^ 1 << wrong - 1, bad = ecFailed(got);
  const at = { 1: [-a * 1.8, -a], 2: [a * 1.8, -a], 4: [0, a * 1.9], 3: [0, -a * 1.1], 5: [-a * .95, a * .5], 6: [a * .95, a * .5], 7: [0, 0] };
  const rings = [["A", 1, -a, -a * .6, -a - R * .8, "end"], ["B", 2, a, -a * .6, a + R * .8, "start"], ["C", 4, 0, a, R * .8, "start"]];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "group");
  svg.innerHTML = rings.map(([name, c, x, y, tx, anchor]) => {
    const k = bad & c ? "bad" : "ok", ones = [1, 2, 3, 4, 5, 6, 7].filter(p => p & c && got >> p - 1 & 1).length;
    return `<circle class="ec-ring lk-${k}" cx="${X + x}" cy="${Y + y}" r="${R}"/><text class="ec-say lk-t-${k}" x="${X + tx}" y="${Y + y + (c === 4 ? 1 : -1) * R * .75}" text-anchor="${anchor}">${name}: ${W < 480 ? ones : ecPlural(ones, "one")}, ${bad & c ? "odd" : "even"}</text>`;
  }).join("") + Object.entries(at).map(([p, [x, y]]) => `<g role="button" tabindex="0" data-at="${p}" data-go='{"guess":${8 * now.o.word + +p}}' aria-label="Bit ${p}, value ${got >> p - 1 & 1}, in ${ecCircles(p).length > 1 ? "circles" : "circle"} ${ecList(ecCircles(p))}. Mark as wrong">
    <circle class="ec-bit lk-${+p === guess ? done ? "ok" : "bad" : p & p - 1 ? "a" : "c"}" cx="${X + x}" cy="${Y + y}" r="${r}"/><text class="ec-face" x="${X + x}" y="${Y + y + 8}" text-anchor="middle">${got >> p - 1 & 1}</text></g><text x="${X + x + r + 2}" y="${Y + y - r * .7}">${p}</text>`).join("");
}
// A bit, the symbol it belongs to, and the codeword that belongs to, each opened up from the one below it.
function ecZoom(svg, { now: { o } }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(200, svg.clientHeight), X = W / 2, cell = n => Math.min(64, (W - 24) / n, H * .17), sent = ecWord({ parity: 30 }), masks = ecFlipped(o), mask = masks[o.open], value = sent[EC_SHOWN[o.open]] ^ mask;
  const slots = [0, 1, 2, null, 3, 4, null, 5], sym = cell(10), word = cell(8), top = Math.max(0, (H - 480) / 2), y = [top + 6, top + Math.min(H * .36, 170), top + Math.min(H * .72, 340)];
  const tile = (x, y, step, k, text, more = "", face = "ec-face", on = false) => { const size = step * .88, l = x + step * .06; return `<g ${more}><rect class="ec-tile lk-${k}" x="${l}" y="${y}" width="${size}" height="${size}" rx="6"/>${on ? `<rect class="ec-here" x="${l - 3}" y="${y - 3}" width="${size + 6}" height="${size + 6}" rx="8"/>` : ""}<text class="${face}" x="${l + size / 2}" y="${y + size / 2 + (face === "ec-face" ? 8 : 5)}" text-anchor="middle">${text}</text></g>`; };
  const go = (at, set, says) => `role="button" tabindex="0" data-at="${at}" data-go='${JSON.stringify(set)}' aria-label="${says}"`, bit = i => value >> (9 - i) & 1, bad = i => mask >> (9 - i) & 1;
  const x1 = X - sym / 2, x2 = X - 5 * sym, x3 = X - 4 * word, slot = slots.indexOf(o.open), fan = (a, b, y1, c, d, y2) => `<path class="lk-line lk-ref lk-thin" d="M${a} ${y1}L${c} ${y2}M${b} ${y1}L${d} ${y2}"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "group");
  svg.innerHTML = fan(x1, x1 + sym, y[0] + sym * .9, x2 + o.bit * sym, x2 + (o.bit + 1) * sym, y[1] - 4) + fan(x2, x2 + 10 * sym, y[1] + sym * .9, x3 + slot * word, x3 + (slot + 1) * word, y[2] - 4)
    + tile(x1, y[0], sym, bad(o.bit) ? "bad" : "a", bit(o.bit)) + `<text class="ec-say" x="${x1 + sym + 8}" y="${y[0] + sym / 2 + 4}">One bit</text>`
    + ecAll(10).map(i => tile(x2 + i * sym, y[1], sym, bad(i) ? "bad" : "a", bit(i), go(i, { [`in${o.open}`]: mask ^ 1 << (9 - i), bit: i }, `Flip bit ${i + 1} of this symbol, now ${bit(i)}`))).join("")
    + `<text class="ec-say" x="${X}" y="${y[1] + sym + 14}" text-anchor="middle">One symbol: 10 bits</text>`
    + slots.map((n, j) => n === null ? `<text class="ec-say" x="${x3 + (j + .5) * word}" y="${y[2] + word / 2}" text-anchor="middle">…</text>`
      : tile(x3 + j * word, y[2], word, masks[n] ? "bad" : EC_SHOWN[n] < EC_K ? "ref" : "c", EC_SHOWN[n] + 1, go(20 + n, { open: n }, `Open symbol ${EC_SHOWN[n] + 1}, ${masks[n] ? "wrong" : "right"}`), "ec-face ec-small", n === o.open)).join("")
    + `<text class="ec-say" x="${X}" y="${y[2] + word + 16}" text-anchor="middle">One codeword: 544 symbols</text>`;
}
function ecCube(svg, { now: { o, near } }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight), S = Math.min((W - 130) / 1.5, (H - 90) / 1.42), X = W / 2 - S * .74, Y = H / 2 + S * .7;
  const at = w => { const [x, y, z] = [w >> 2 & 1, w >> 1 & 1, w & 1]; return [X + S * (x + .48 * z), Y - S * (y + .4 * z)]; }, { words } = EC_SETS[o.set], line = (a, b, k) => { const [p, q] = [at(a), at(b)]; return `<path class="${k}" d="M${p[0]} ${p[1]}L${q[0]} ${q[1]}"/>`; };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "group");
  svg.innerHTML = ecAll(8).flatMap(w => [1, 2, 4].filter(b => !(w & b)).map(b => line(w, w | b, "lk-grid"))).join("")
    + near.filter(w => ecWeight(w ^ o.at) === 1).map(w => line(o.at, w, `lk-wide lk-${near.length > 1 ? "b" : w ? "bad" : "ok"}`)).join("")
    + ecAll(8).map(w => { const [x, y] = at(w), on = words.includes(w); return `<g role="button" tabindex="0" data-at="${w}" data-go='{"at":${w}}' aria-label="Receive ${ecName(w)}">${w === o.at ? `<circle class="ec-here" cx="${x}" cy="${y}" r="32"/>` : ""}
      <circle class="ec-bit lk-${on ? w ? "a" : "ok" : "ref"}" cx="${x}" cy="${y}" r="${on ? 25 : 21}" ${on ? "" : 'fill-opacity=".25"'}/><text class="${on ? "ec-face" : "ec-face ec-plain"}" style="font-size:15px" x="${x}" y="${y + 5}" text-anchor="middle">${ecName(w)}</text></g>`; }).join("");
}

// ---------------- chapters ----------------
const EC_CHAPTERS = [
  {
    name: "Bits, symbols and codewords", start: { ...EC_START }, knobs: ["open", "bit", ...EC_SHOWN.map((_, i) => `in${i}`)],
    text: "How can an Ethernet receiver correct 141 consecutive bit errors yet fail on just 16 scattered errors? Start with the diagram. Each bit is a 0 or a 1. This code groups ten bits into a symbol and processes 544 symbols together as one codeword.",
    math(s) {
      const { o } = s.now, at = EC_SHOWN[o.open];
      return ecExplain(s, String.raw`<p>The bottom row shows positions in the codeword. Positions 1 through 514 carry data. The sender calculates 30 more values from the data and appends them as <b>parity symbols</b>.</p>
        $$514+30=544\ \text{symbols}$$
        <p>Each symbol represents a number from 0 to 1,023. You selected ${at < EC_K ? "data" : "parity"} symbol ${at + 1}.</p>
        <p>Sent value <b>${ecWord({ parity: 30 })[at]}</b><br>Received value <b>${ecWord({ parity: 30 })[at] ^ ecFlipped(o)[o.open]}</b></p>`,
        "<p>Two flips in the same group change one number. A flip in a second group changes a second number. The decoder has to recover both values.</p>",
        "For this code, count how many groups of ten differ from what the sender transmitted.");
    },
    ask: "Click two different bits in the middle row. Then select another symbol in the bottom row and flip one of its bits. Compare the two error counts.",
    goal({ now: { o }, tried }) {
      const count = r => { const m = ecFlipped(r.o).map(ecWeight); return [m.reduce((a, b) => a + b), m.filter(Boolean).length]; }, all = [...tried].map(count), [bits, symbols] = count({ o }), pair = r => ecFlipped(r.o).some(m => ecWeight(m) > 1);
      const same = [...tried].some(pair), two = all.some(([, n]) => n > 1), ok = same && two;
      return [ok, ok ? `${ecPlural(bits, "wrong bit")}, ${ecPlural(symbols, "wrong symbol")}. Each affected group counts once.` : !bits ? "" : symbols > 1 ? `${ecPlural(symbols, "wrong symbol")}. Now flip a second bit in one of them.`
        : bits > 1 ? `${bits} wrong bits, but still one wrong symbol. Now open another symbol and flip a bit there.` : `One wrong bit changes one symbol. ${same ? "Now open another symbol and flip a bit there." : "Flip another bit of the same symbol."}`];
    },
    stats: ({ now: { o } }) => { const m = ecFlipped(o).map(ecWeight); return [["Wrong bits", `${m.reduce((a, b) => a + b)}`, "of 5,440"], ["Wrong symbols", `${m.filter(Boolean).length}`, "of 544"], ["Codeword", m.some(Boolean) ? "changed" : "unchanged", "514 data + 30 parity"]]; },
    figs: [{ name: "From bit to codeword", legend: [["a", "bit"], ["ref", "data symbol"], ["c", "parity symbol"], ["bad", "wrong"]], draw: ecZoom }],
  },
  {
    name: "Why add parity?", start: { ...EC_START }, knobs: ["ber"],
    text: "Suppose a 200 Gb/s receiver makes one error per 10,000 bits on average. That fraction is the bit error rate (BER). Before we design a code, let’s estimate how often the receiver would make a mistake without one.",
    math: s => ecExplain(s, String.raw`<p>Each dot represents a bit. One panel of 10,000 bits takes just 50 ns to transmit at 200 Gb/s.</p>
      <p>For a link sending $B$ bits per second with bit error rate $p$, the average error count per second is $Bp$. For example, at 1 Gb/s and $p=10^{-4}$,</p>
      $$10^9\times10^{-4}=100{,}000.$$
      <p>Our link is 200 times faster. The lower plot shows how much signal power it would take to reduce the BER with the noise held fixed.</p>`,
      String.raw`<p>At 200 Gb/s the initial rate is</p>$$2\times10^{11}\times10^{-4}=2\times10^7.$$
        <p>Getting below one error per day requires $Bp\times86{,}400 < 1$. In this noise model, reaching $10^{-17}$ takes ${ecPower(1e-17).toFixed(1)} times the initial signal power.</p>`,
      "Forward error correction (FEC) uses extra transmitted bits to recover the data without asking the sender to retransmit it."),
    ask: "At a BER of 10⁻⁴, how many errors do you expect per second? Choose an answer, then lower the BER until the average interval exceeds one day.",
    answers: [["About 20", () => "Much more. Multiply 200 billion by one ten-thousandth."], ["About 20 thousand", () => "More. Multiply 200 billion by one ten-thousandth."], ["About 20 million", () => "20 million errors per second. Now use the slider to reach less than one per day.", true]],
    goal({ now: { o }, answered }) {
      const rare = EC_SPEED * o.ber * 86400 < 1;
      return [answered && rare, answered && rare ? "At this setting the expected interval between errors exceeds 24 hours." : rare ? "That is rare enough. Now answer the question." : ""];
    },
    stats: ({ now: { o } }) => [["Wrong bits", EC_SPEED * o.ber >= 1 ? (EC_SPEED * o.ber).toLocaleString("en-US", { maximumSignificantDigits: 1 }) : "under 1", "every second"], ["One wrong bit every", ecTime(1 / EC_SPEED / o.ber), ""], ["Signal power", `${ecPower(o.ber).toFixed(1)}×`, "of what 10⁻⁴ needs"]],
    figs: [{ name: "10,000 bits", canvas: true, legend: [["ref", "right"], ["bad", "wrong"]],
      draw(canvas, { now: { o } }) {
        const c = labCanvas(canvas);
        if (!c) return;
        const { g, W, H } = c, wide = 160, high = 62.5, rand = labRandom(12), wrong = new Set(Array.from({ length: Math.round(1e4 * o.ber) }, () => rand() * 1e4 | 0)), S = Math.min(W / wide, H / high), x0 = (W - S * wide) / 2, y0 = (H - S * high) / 2;
        g.fillStyle = "rgba(138,138,163,.45)";
        for (let i = 0; i < 1e4; i++) if (!wrong.has(i)) g.fillRect(x0 + S * (i % wide) + S * .3, y0 + S * Math.floor(i / wide) + S * .3, S * .4, S * .4);
        g.fillStyle = "rgb(248,113,113)";
        for (const i of wrong) { g.beginPath(); g.arc(x0 + S * (i % wide + .5), y0 + S * (Math.floor(i / wide) + .5), Math.max(3, S), 0, 7); g.fill(); }
      } }, { name: "What a stronger signal does", legend: [["a", "chance of a wrong bit"], ["ink", "now"]],
      draw(svg, { now: { o } }) {
        labPlot(svg, { x: { from: 0, to: 6, name: "Signal power, relative" }, y: { from: 1e-18, to: 1, log: true, ticks: labTens(-16, -12, -8, -4, 0), name: "Chance of a wrong bit" }, lines: [{ at: labRange(.1, 5.8, 80).map(x => [x, eqTail(ecArg(1e-4) * Math.sqrt(x))]), k: "a" }], dots: [{ x: ecPower(o.ber), y: o.ber, k: "ink", r: 6 }] });
      } }],
  },
  {
    name: "Correction by majority vote", start: { ...EC_START }, knobs: ["trip"],
    text: "To see how extra bits help, encode a single data bit. Send 111 for a 1 and 000 for a 0. The decoder counts the received ones and zeros and chooses the majority.",
    math: s => ecExplain(s, "<p>Suppose the receiver sees <b>101</b>. This differs from 111 in one position and from 000 in two positions. If single errors are more likely than double errors, 111 is the better estimate.</p><p>The red tiles show you where errors occurred. The decoder only sees the bit values.</p>",
      String.raw`<p>With two flips, 111 can become 001. The same 001 could have come from 000 with a single flip. The decoder chooses 000 and returns the wrong data bit.</p>
      <p>Repetition uses three transmitted bits per data bit. The fraction carrying new information is the <b>code rate</b>.</p>$$R=\frac{\text{data bits}}{\text{transmitted bits}}=\frac13$$`,
      "What should a decoder do if the vote ends in a tie?"),
    ask: "The sender transmitted 111. Flip one received bit, then a second. When does the decoded bit change?",
    goal({ now: { o }, tried }) {
      const n = ecWeight(o.trip), seen = [...tried].map(r => ecWeight(r.o.trip)), ok = seen.includes(1) && seen.some(x => x > 1);
      return [ok, n > 1 ? `The majority is now 0. The decoder outputs 0 even though the sender sent 1.${ok ? "" : " Try a single flip."}` : n ? "Two ones outvote one zero. The decoder recovers the original 1." : ""];
    },
    stats: ({ now: { o } }) => { const n = ecWeight(o.trip); return [["Votes for 1", `${3 - n}`, ""], ["Votes for 0", `${n}`, ""], ["Receiver", n > 1 ? "wrong" : "right", n > 1 ? "incorrect majority" : n ? "error fixed" : ""], ["Bits sent", "3", "for one bit of data"]]; },
    figs: [{ name: "One bit, three copies", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o } }) { const n = ecWeight(o.trip); ecTiles(svg, [{ name: "Sent", bits: [1, 1, 1].map(v => ({ v, k: "ref" })) }, { name: "Received (click to flip)", bits: ecFlips("trip", 3, o.trip, () => 1) }, { name: "Decoded bit", bits: [{ v: n > 1 ? 0 : 1, k: n > 1 ? "bad" : "ok" }] }]); } }],
  },
  {
    name: "When decoding fails", start: { ...EC_START, copies: 4 }, knobs: ["copies", "miss"],
    text: "The vote can return the wrong bit without warning. Can the receiver ever tell when it lacks enough information? Try sending four copies of a 1. A received value of 1110 favors 1111, but 1100 is equally close to 1111 and 0000.",
    math: s => ecExplain(s, `<p>Each step to the right on the plot changes one more 1 to a 0. The marker is ${ecPlural(s.now.vote.wrong, "flip")} from all ones and ${ecPlural(s.now.vote.n - s.now.vote.wrong, "flip")} from all zeros.</p><p>The colored regions show which value wins. A tie leaves the decoder without a majority.</p>`,
      "<p><b>Detected failure.</b> With two errors in four copies, the decoder reports an uncorrectable codeword. It cannot choose between the two possibilities.</p><p><b>Miscorrection.</b> With three errors, the decoder chooses 0000. That is a valid codeword, so the vote gives no warning.</p>",
      "Beyond the correction guarantee, the decoder may flag a failure or return incorrect data."),
    ask: "With four copies, flip two bits to create a tie, then a third to see what the decoder reports.",
    goal({ now: { vote }, tried }) {
      const ends = new Set([...tried].map(r => r.vote.end)), ok = ends.has("tie") && ends.has("wrong");
      return [ok, vote.end === "tie" ? `A tie, ${vote.wrong} to ${vote.wrong}. The decoder flags the codeword as uncorrectable.${ok ? "" : " Flip a third bit."}` : vote.end === "wrong" ? `${vote.wrong} wrong copies win the vote. The decoder outputs 0 without flagging an error.${ok ? "" : vote.n % 2 ? " With this number of copies there is never a tie." : " Now find a tie."}` : vote.wrong ? `${ecPlural(vote.wrong, "wrong copy", "wrong copies")}, fixed.` : tried.size > 1 ? "Click the received bits." : ""];
    },
    stats: ({ now: { vote } }) => [["Outcome", { right: vote.wrong ? "Corrected" : "No errors", tie: "Uncorrectable", wrong: "Miscorrected" }[vote.end], { right: "", tie: "tie detected", wrong: "no error flag" }[vote.end]], ["Distance", `${vote.n}`, "copies differ in every bit"], ["Always fixes", `${Math.floor((vote.n - 1) / 2)}`, "wrong copies"]],
    figs: [{ name: "One bit, several copies", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o, vote } }) { ecTiles(svg, [{ name: "Received (click to flip)", bits: ecFlips("miss", vote.n, o.miss & (1 << vote.n) - 1, () => 1) }, { name: "Decoded bit", bits: [{ v: { right: 1, tie: "?", wrong: 0 }[vote.end], k: { right: "ok", tie: "b", wrong: "bad" }[vote.end] }] }]); } },
    { name: "Between the two words", legend: [["ok", "decodes to 1"], ["bad", "decodes to 0"], ["ink", "received"]],
      draw(svg, { now: { vote: { n, wrong } } }) {
        const t = Math.floor((n - 1) / 2);
        labPlot(svg, { x: { from: -.7, to: n + .7, ticks: ecAll(n + 1), name: "Wrong copies" }, y: { from: -1, to: 1, ticks: [], name: "" }, marks: [{ y: 0 }], bands: [{ x: [-.45, t + .45], k: "ok" }, { x: [n - t - .45, n + .45], k: "bad" }],
          dots: [{ x: 0, y: 0, k: "ok", r: 9 }, { x: n, y: 0, k: "bad", r: 9 }, { x: wrong, y: 0, k: "ink", r: 6 }], notes: [{ x: 0, y: .5, text: "sent", k: "ok" }, { x: n, y: .5, text: "all zeros", k: "bad" }, ...n % 2 ? [] : [{ x: n / 2, y: .5, text: "tie", k: "b" }]] });
      } }],
  },
  {
    name: "Detecting errors with parity", start: { ...EC_START }, knobs: ["par"],
    text: "Triple repetition adds two bits per data bit. Suppose we can afford only one extra bit for seven data bits. We can still detect a single error by choosing the eighth bit so the total number of ones is even. This is even parity.",
    math: s => ecExplain(s, `<p>The seven data bits <b>1011001</b> contain four ones. Four is even, so the sender appends 0. If the data had contained five ones, the sender would have appended 1.</p><p>The received sequence currently contains <b>${ecPlural(ecWeight(ecParity(s.now.o.par)), "one")}</b>.</p>`,
      "<p>Each flip changes the count by one. An odd number of flips changes the parity. An even number restores it.</p><p>If the check fails, flipping any one of the eight bits would restore even parity. Which one should we choose?</p>",
      "A single parity check can detect a single error. Locating it requires more information."),
    ask: "Flip one bit and count the ones. Flip a different bit and count again. Does the parity check detect both changes?",
    goal({ now: { o }, tried }) {
      const seen = [...tried].map(r => ecWeight(r.o.par)), n = ecWeight(o.par), ok = seen.includes(1) && seen.includes(2);
      return [ok, n === 0 ? ok ? "No flips. This is the word as it was sent." : "" : n % 2 ? `Odd parity detects an error. ${ok ? "" : "Flip a second bit to test the check again."}` : "The count is even again. The altered sequence passes the check."];
    },
    stats: ({ now: { o } }) => { const n = ecWeight(o.par); return [["Ones received", `${ecWeight(ecParity(o.par))}`, ecWeight(ecParity(o.par)) % 2 ? "odd" : "even"], ["Receiver", n % 2 ? "alarmed" : "content", n % 2 ? "cannot tell which bit" : n ? "but the data is wrong" : ""], ["Bits sent", "8", "for seven bits of data"]]; },
    figs: [{ name: "Seven data bits and a parity bit", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o } }) { const odd = ecWeight(o.par) % 2; ecTiles(svg, [{ name: "Sent (the last one is the parity bit)", bits: [...EC_DATA, 0].map((v, i) => ({ v, k: i === 7 ? "c" : "ref" })) }, { name: "Received (click to flip)", bits: ecFlips("par", 8, o.par, i => [...EC_DATA, 0][i]), note: odd ? "Odd number of ones: something is wrong" : "Even number of ones: looks fine", k: odd ? "bad" : "ok" }]); } }],
  },
  {
    name: "Locating an error with Hamming (7,4)", start: { ...EC_START }, knobs: ["guess", "word"],
    text: "Instead of checking all bits together, check three overlapping groups. Each circle must contain an even number of ones. A single flipped bit changes the parity of every circle that contains it. Each bit belongs to a different combination of circles.",
    math(s) {
      const bad = ecFailed(1 << EC_CASES[s.now.o.word - 1].wrong - 1);
      return ecExplain(s, `<p>For example, bit 3 belongs to A and B. If it flips, A and B fail while C still passes. Bit 7 also belongs to A and B, but flipping it would change C as well.</p><p>Before correction, word ${s.now.o.word} failed ${ecCircles(bad).length === 1 ? "check" : "checks"} <b>${ecList(ecCircles(bad))}</b>.</p>`,
        "<p>The three pass/fail results form the <b>syndrome</b>. There are eight possible results. Assuming at most one error, seven identify individual bit positions and one indicates no error.</p><p>Bits 1, 2 and 4 hold parity. The other four carry data, giving Hamming (7,4) a rate of 4/7.</p>",
        "Hamming (7,4) and triple repetition both correct one bit error. For four data bits, Hamming sends seven bits and triple repetition sends twelve.");
    },
    ask: "Exactly one bit changed in each example. Click the bit that belongs to all the failed checks and none of the passing ones. Use the slider to solve all three.",
    goal({ now, tried }) {
      const { wrong } = EC_CASES[now.o.word - 1], guess = ecGuess(now), solved = EC_CASES.map((c, i) => [...tried].some(r => r.o.word === i + 1 && ecGuess(r) === c.wrong)), all = solved.every(Boolean), left = solved.flatMap((x, i) => x ? [] : [i + 1]);
      return [all, all ? "All three checks pass after correction in each example." : guess === wrong ? `Correcting bit ${wrong} restored even parity in all three circles. Select word ${left[0]} next.` : guess ? `Bit ${guess} lies in ${ecList(ecCircles(guess))}, so flipping it would upset ${ecCircles(guess).length === 1 ? "just that one" : "those"}. But ${ecList(ecCircles(wrong))} failed. Which bit lies in ${ecCircles(wrong).length === 1 ? "that circle alone" : ecCircles(wrong).length === 3 ? "all three" : "exactly those two"}?` : ""];
    },
    stats: ({ now }) => { const { wrong } = EC_CASES[now.o.word - 1], done = ecGuess(now) === wrong; return [["Odd circles", done ? "none" : ecCircles(wrong).join(" "), done ? "repaired" : "as received"], ["Your pick", ecGuess(now) ? `bit ${ecGuess(now)}` : "none", ""], ["Bits sent", "7", "for four bits of data"]]; },
    figs: [{ name: "The received word", legend: [["a", "data bit"], ["c", "parity bit"], ["ok", "even circle"], ["bad", "odd circle"]], draw: ecVenn }],
  },
  {
    name: "Minimum distance", start: { ...EC_START, at: 1 }, knobs: ["set", "at"],
    text: "Why can triple repetition and Hamming (7,4) each correct one error? Compare their valid codewords. The Hamming distance between two words is the number of positions where they differ. The smallest distance between any pair of valid codewords is the minimum distance d.",
    math: s => ecExplain(s, `<p>Each corner represents three bits. Moving along one edge flips one bit. The ring marks the received sequence. Click a corner to change it.</p><p>For example, 001 is one edge from 000 and one from 011. If both are valid, either could have produced 001 after a single error.</p><p>With the current selection, <b>d = ${EC_SETS[s.now.o.set].d}</b>.</p>`,
      String.raw`<p>With only 000 and 111 allowed, a single flip leaves the received sequence one edge from the original and two from the other codeword.</p><p>More generally, if up to $t$ positions change, the original is at most $t$ steps away. Every other codeword is at least $d-t$ steps away. To keep the original strictly closer, we need</p>
        $$t < d-t \quad\Rightarrow\quad 2t < d.$$
        <p>The largest integer that satisfies this condition is</p>$$t=\left\lfloor\frac{d-1}{2}\right\rfloor.$$`,
      "A minimum distance of three guarantees one correction. A distance of five guarantees two."),
    ask: "The sender sent 000 and the receiver saw 001. What minimum distance guarantees correction of any single error? Choose an answer, then adjust the set of valid words with the ring on 001.",
    answers: [["1 flip", () => "Then a single flip can turn one allowed word into another."], ["2 flips", () => "Then a single flip can land halfway between two of them. Which one was it?"], ["3 flips", () => "Yes. One flip away from the right word is still two away from any other. Select the pair of valid words separated by three edges.", true]],
    goal({ now: { o, near }, answered }) {
      const ok = answered && o.set === "two" && ecWeight(o.at) === 1, sent = near.includes(0), more = answered ? " Allow fewer words." : "";
      return [ok, ok ? `${ecName(o.at)} is one flip from 000 and two from 111, so the receiver goes back to 000. Every corner now belongs to one of the two words.`
        : o.at === 0 ? "This is the word that was sent. Click another corner." : EC_SETS[o.set].words.includes(o.at) ? `${ecName(o.at)} is an allowed word, so the receiver accepts it.${o.set === "two" ? " That took three flips." : more}` : near.length > 1 ? `${ecName(o.at)} is not allowed, so there was an error. But ${ecList(near.map(ecName))} are equally near.${more}` : sent ? `Back to 000, which is right.${answered ? "" : " Now answer the question."}` : `${ecName(o.at)} is nearer to 111. Two flips are too many.`];
    },
    stats: ({ now: { o, near } }) => [["Distance", `${EC_SETS[o.set].d}`, "fewest flips between allowed words"], ["Data", `${EC_SETS[o.set].data} of 3`, `bits, with ${EC_SETS[o.set].words.length} words to choose from`], ["Receiver", near.length > 1 ? "undecided" : near[0] ? "wrong" : "right", near.length > 1 ? "tie detected" : near[0] ? "no error flag" : ""]],
    figs: [{ name: "All words of three bits", legend: [["ok", "sent"], ["a", "other allowed words"], ["ref", "forbidden"], ["b", "undecided"]], draw: ecCube }],
  },
  {
    name: "Reed–Solomon coding with six points", start: { ...EC_START }, knobs: ["off", "aligned"],
    text: "We can apply the same distance rule to numbers. Take a line with slope 1 and intercept 2. At x = 1 through 6, its values are 3, 4, 5, 6, 7 and 8. The sender transmits those six values. The receiver knows the x positions and has to recover the line.",
    math: s => ecExplain(s, String.raw`<p>Two points determine a line. Any two distinct lines agree at most once, so two valid sequences differ in at least five positions.</p>
      $$d=6-1=5,\qquad t=2$$
      <p>With two errors, four points still lie on the original line. A different line can contain the two bad points and at most one of the four good ones. That’s why the decoder requires four matches.</p><p>The best fit currently has <b>${s.now.line.best.on} matches</b>.</p>`,
      "<p>Three scattered errors leave too few matches. When the three changed points line up with one unchanged point, the decoder finds four matches on the wrong line. This is the same miscorrection we saw in majority voting.</p>",
      "Reed–Solomon codes extend this idea by using polynomials to represent more than two data values."),
    ask: "Move two points off the line, then three. At three errors, switch on Align the errors. Why does the decoder change its decision?",
    goal({ now: { o, line }, tried }) {
      const all = [...tried], stuck = all.some(r => r.o.off === 3 && !r.o.aligned), fooled = all.some(r => r.o.off === 3 && r.o.aligned), ok = stuck && fooled;
      return [ok, line.right ? o.off ? `${line.best.on} points still identify the original line.` : "" : line.found ? `${line.best.on} points agree on a different line. The decoder miscorrects.${ok ? "" : " Compare three errors with alignment off and on."}`
        : `No line contains four points. The decoder reports a failure.${ok ? "" : o.off === 3 ? " Now align the errors." : " Try three errors."}`];
    },
    stats: ({ now: { o, line } }) => [["Outcome", line.right ? o.off ? "Corrected" : "No errors" : line.found ? "Miscorrected" : "Uncorrectable", ""], ["Best line", ecPlural(line.best.on, "point"), `it takes ${EC_NEED}`], ["Points sent", "6", "for two numbers of data"]],
    figs: [{ name: "Six points of a line", legend: [["ok", "line sent"], ["a", "right points"], ["bad", "wrong points"], ["b", "line the receiver finds"]],
      draw(svg, { now: { line } }) {
        labPlot(svg, { x: { from: .4, to: 6.6, ticks: [1, 2, 3, 4, 5, 6], name: "Point" }, y: { from: 0, to: 14, name: "Value" }, lines: [{ at: [[.4, EC_LINE(.4)], [6.6, EC_LINE(6.6)]], k: "ok", dash: true }, ...line.found ? [{ at: [.4, 6.6].map(x => [x, line.best.m * x + line.best.c]), k: "b" }] : []],
          dots: line.at.map(p => ({ x: p.x, y: p.y, k: p.bad ? "bad" : "a", r: 8 })), notes: line.found ? [] : [{ x: 3.5, y: 13, text: "no line found", k: "bad" }] });
      } }],
  },
  {
    name: "The 15-symbol limit in Ethernet", start: { ...EC_START, hits: 3 }, knobs: ["hits"],
    text: "Return to the 544-symbol codeword from the opening diagram. RS(544,514) means that the encoder takes 514 data symbols and produces 544 symbols in total. We can calculate its correction guarantee using the same argument as for the line.",
    math: s => ecExplain(s, String.raw`<p>A line has two coefficients. With 514 coefficients we can represent a polynomial of degree at most 513. Reed–Solomon uses arithmetic on a finite set of values, here the 1,024 possible ten-bit symbols.</p>
      <p>Wherever two polynomials agree, subtracting them gives zero. A nonzero polynomial of degree 513 or less has at most 513 zeros. So two distinct codewords can agree in at most 513 positions. Across 544 positions, the minimum distance is</p>
      $$d=544-513=31.$$
      <p>Apply the rule $2t < d$. What is the largest integer $t$ that works?</p>`,
      String.raw`$$t=\left\lfloor\frac{31-1}{2}\right\rfloor=15$$
      <p>In general, with $k$ data symbols and $n$ transmitted symbols, $d=n-k+1$. Each pair of parity symbols adds one guaranteed correction.</p><p>To find the errors, the decoder builds a polynomial whose roots identify error locations. Its degree predicts how many locations to find. With the 16 errors used here, it predicts ${ecHit({ hits: 16 }).degree} but finds ${ecHit({ hits: 16 }).roots}. The mismatch triggers a failure.</p>`,
      "Every pattern of up to 15 symbol errors is correctable. At 16, the decoder can report failure or miscorrect."),
    ask: "How many symbol errors can the decoder always correct? Choose an answer, then test that number and one more.",
    answers: [["30", () => "30 is the number of parity symbols. The correction guarantee requires twice the error count to be below 31."], ["15", () => "Twice 15 is 30, just below 31. Compare 15 and 16 on the slider.", true], ["1", () => "That was the limit for distance three. Here the minimum distance is 31."]],
    goal({ tried, answered }) {
      const ok = answered && [15, 16].every(n => [...tried].some(r => r.o.hits === n));
      return [ok, ok ? "All 15 errors were corrected. The 16-error example failed the decoder’s location check." : answered ? "Test both 15 and 16 symbol errors." : ""];
    },
    stats: ({ now: { o, hit } }) => [["Outcome", ecVerdict(hit), hit.ok ? "" : "the whole word is lost"], ["Predicted errors", `${hit.degree}`, "step 1"], ["Locations found", `${hit.roots}`, "step 2"], ["Still wrong", `${hit.left}`, "symbols after decoding"]],
    figs: [{ name: "One codeword", legend: EC_MAP_KEY, draw: (svg, { now }) => ecMap(svg, now.hit) },
      { name: "Checking the error locations", legend: [["a", "predicted errors"], ["b", "locations found"], ["ref", "true number"]],
        draw(svg, { now: { o }, tried, solved }) {
          const seen = solved ? EC_KNOBS.hits.values : [...new Set([...tried].map(r => r.o.hits))], all = seen.map(hits => [hits, ecHit({ hits })]);
          labPlot(svg, { x: { from: -.7, to: 20.7, name: solved ? "Wrong symbols" : "Wrong symbols (those you have tried)" }, y: { from: 0, to: 21, name: "Errors" }, bands: [{ x: [o.hits - .4, o.hits + .4], k: "ink" }], lines: [{ at: [[0, 0], [20, 20]], k: "ref", dash: true }],
            stems: [{ at: all.map(([i, h]) => [i - .12, h.degree]), k: "a" }, { at: all.map(([i, h]) => [i + .12, h.roots]), k: "b" }] });
        } }],
  },
  {
    name: "Scattered errors and bursts", start: { ...EC_START }, knobs: ["bursts", "length"],
    text: "We can now answer the opening question. A burst is a run of consecutive bit errors. Each burst here begins at the last bit of a symbol, so even a two-bit burst crosses a symbol boundary.",
    math({ now: { o, strike }, ...s }) {
      const each = 1 + Math.ceil((o.length - 1) / 10);
      return ecExplain(s, `<p>The first bit affects one symbol. Divide the remaining bits by ten and round up to count the additional symbols. For example, 12 consecutive errors occupy 1 + 10 + 1 bits across three symbols.</p><p>With the current settings, ${o.bursts} × ${each} = <b>${strike.hit} affected symbols</b>. Each dot on the map represents one symbol.</p>`,
        String.raw`<p>Sixteen isolated errors in different symbols exceed the limit by one. The 141-bit burst occupies the last bit of one symbol and all ten bits of the next fourteen.</p>$$1+14\times10=141$$
          <p>That brings us to exactly 15 symbols. Try 142 bits to see where this burst crosses the next boundary.</p>`,
        "On a noisy link, how often will more than 15 symbols change in one codeword? The next lab calculates that probability.");
    },
    ask: "Compare 16 bursts of one bit each with a single burst of 141 bits. In each case, predict how many symbols change before checking the map.",
    goal({ tried }) {
      const seen = (bursts, length) => [...tried].some(({ o }) => o.bursts === bursts && o.length === length);
      const scattered = seen(16, 1), burst = seen(1, 141);
      return [scattered && burst, scattered && burst ? "The 16 scattered errors affected 16 symbols. The 141-bit burst affected only 15."
        : scattered ? "Now set one burst of 141 bits." : burst ? "Now set 16 bursts of one bit each." : ""];
    },
    stats: ({ now: { strike } }) => [["Outcome", ecVerdict(strike), ""], ["Wrong bits", strike.bits.toLocaleString("en-US"), "of 5,440"], ["Wrong symbols", `${strike.hit}`, "up to 15 correctable"]],
    figs: [{ name: "One codeword", legend: EC_MAP_KEY, draw: (svg, { now }) => ecMap(svg, now.strike) },
      { name: "Error patterns tested", legend: [["ok", "corrected"], ["bad", "uncorrectable"]],
        draw(svg, { now, tried }) {
          labPlot(svg, { x: { from: .8, to: 4000, log: true, name: "Wrong bits" }, y: { from: 0, to: 40, name: "Symbol errors (39 or more grouped at 39)" }, marks: [{ y: 15.5, k: "ok", text: "15-symbol limit" }],
            dots: [...tried].map(({ strike: t }) => ({ x: t.bits, y: Math.min(39, t.hit), k: t.ok ? "ok" : "bad", r: t === now.strike ? 8 : 4 })) });
        } }],
  },
];
const ecStats = s => EC_CHAPTERS[s.chapter].stats(s);

function initEcLab() {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "ec-lab", title: "How error correction works", chapters: EC_CHAPTERS, knobs: EC_KNOBS, stats: ecStats, run: ecRun,
      about: `The Ethernet examples run a Reed–Solomon decoder. The RS code uses the field and generator of IEEE 802.3. The six-point example illustrates polynomial evaluation using ordinary arithmetic. The second step assumes Gaussian noise and a signal with two levels.`,
    });
    stage.open();
  };
}
