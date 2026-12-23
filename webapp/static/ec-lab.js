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
const ecVerdict = t => !t.ok ? "Uncorrectable" : t.hit ? "Corrected" : "No errors";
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
const ecExplain = (s, look, why, remember) => `<h4>Look at this</h4>${look}` + (s.solved ? `<h4>Why</h4>${why}<h4>Remember</h4><p><b>${remember}</b></p>` : `<p>The explanation appears here when you have solved this step.</p>`);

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

const EC_MAP_KEY = [["ref", "data"], ["c", "spare"], ["ok", "wrong, corrected"], ["bad", "wrong, not corrected"]];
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
const EC_SETS = { all: { name: "all eight", words: [0, 1, 2, 3, 4, 5, 6, 7], d: 1, data: 3 }, even: { name: "four of them", words: [0, 3, 5, 6], d: 2, data: 2 }, two: { name: "000 and 111", words: [0, 7], d: 3, data: 1 } };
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
  ber: { label: "Chance that a bit is wrong", values: labRange(2, 18, 17).map(e => +`1e-${e}`), show: ecErr },
  open: EC_CLICK(6), bit: EC_CLICK(10), ...Object.fromEntries(EC_SHOWN.map((_, i) => [`in${i}`, EC_CLICK(1024)])),
  trip: EC_CLICK(8), par: EC_CLICK(256), guess: EC_CLICK(32), at: EC_CLICK(8), miss: EC_CLICK(32),
  word: { label: "Received word", values: [1, 2, 3], show: v => `${v} of 3` },
  set: { label: "Words the sender may use", values: Object.keys(EC_SETS), show: v => EC_SETS[v].name },
  copies: { label: "Copies sent", values: [3, 4, 5], show: v => `${v}` },
  off: { label: "Wrong points", values: [0, 1, 2, 3, 4], show: v => `${v}` },
  aligned: { label: "Wrong points line up", values: [false, true] },
  hits: { label: "Wrong symbols", values: labRange(0, 20, 21), show: v => `${v}` },
  bursts: { label: "Bursts in the word", values: labRange(1, 20, 20), show: v => `${v}` },
  length: { label: "Wrong bits in each", values: [1, 2, 5, 10, 20, 50, 100, 120, 141, 142, 160], show: v => `${v}` },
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
// A bit, the symbol it belongs to, and the code word that belongs to, each opened up from the one below it.
function ecZoom(svg, { now: { o } }) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(200, svg.clientHeight), X = W / 2, cell = n => Math.min(64, (W - 24) / n, H * .17), sent = ecWord({ parity: 30 }), masks = ecFlipped(o), mask = masks[o.open], value = sent[EC_SHOWN[o.open]] ^ mask;
  const slots = [0, 1, 2, null, 3, 4, null, 5], sym = cell(10), word = cell(8), top = Math.max(0, (H - 480) / 2), y = [top + 6, top + Math.min(H * .36, 170), top + Math.min(H * .72, 340)];
  const tile = (x, y, step, k, text, more = "", face = "ec-face", on = false) => { const size = step * .88, l = x + step * .06; return `<g ${more}><rect class="ec-tile lk-${k}" x="${l}" y="${y}" width="${size}" height="${size}" rx="6"/>${on ? `<rect class="ec-here" x="${l - 3}" y="${y - 3}" width="${size + 6}" height="${size + 6}" rx="8"/>` : ""}<text class="${face}" x="${l + size / 2}" y="${y + size / 2 + (face === "ec-face" ? 8 : 5)}" text-anchor="middle">${text}</text></g>`; };
  const go = (at, set, says) => `role="button" tabindex="0" data-at="${at}" data-go='${JSON.stringify(set)}' aria-label="${says}"`, bit = i => value >> 9 - i & 1, bad = i => mask >> i & 1;
  const x1 = X - sym / 2, x2 = X - 5 * sym, x3 = X - 4 * word, slot = slots.indexOf(o.open), fan = (a, b, y1, c, d, y2) => `<path class="lk-line lk-ref lk-thin" d="M${a} ${y1}L${c} ${y2}M${b} ${y1}L${d} ${y2}"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "group");
  svg.innerHTML = fan(x1, x1 + sym, y[0] + sym * .9, x2 + o.bit * sym, x2 + (o.bit + 1) * sym, y[1] - 4) + fan(x2, x2 + 10 * sym, y[1] + sym * .9, x3 + slot * word, x3 + (slot + 1) * word, y[2] - 4)
    + tile(x1, y[0], sym, bad(o.bit) ? "bad" : "a", bit(o.bit)) + `<text class="ec-say" x="${x1 + sym + 8}" y="${y[0] + sym / 2 + 4}">One bit</text>`
    + ecAll(10).map(i => tile(x2 + i * sym, y[1], sym, bad(i) ? "bad" : "a", bit(i), go(i, { [`in${o.open}`]: mask ^ 1 << i, bit: i }, `Flip bit ${i + 1} of this symbol, now ${bit(i)}`))).join("")
    + `<text class="ec-say" x="${X}" y="${y[1] + sym + 14}" text-anchor="middle">One symbol: 10 bits</text>`
    + slots.map((n, j) => n === null ? `<text class="ec-say" x="${x3 + (j + .5) * word}" y="${y[2] + word / 2}" text-anchor="middle">…</text>`
      : tile(x3 + j * word, y[2], word, masks[n] ? "bad" : EC_SHOWN[n] < EC_K ? "ref" : "c", EC_SHOWN[n] + 1, go(20 + n, { open: n }, `Open symbol ${EC_SHOWN[n] + 1}, ${masks[n] ? "wrong" : "right"}`), "ec-face ec-small", n === o.open)).join("")
    + `<text class="ec-say" x="${X}" y="${y[2] + word + 16}" text-anchor="middle">One code word: 544 symbols</text>`;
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
    name: "Bit, symbol, code word", start: { ...EC_START }, knobs: ["open", "bit", ...EC_SHOWN.map((_, i) => `in${i}`)],
    text: "Three words come up again and again in error correction. A bit is a 0 or a 1. A symbol is a group of bits that is treated as one number. A code word is a group of symbols that is sent and repaired together. These are the sizes that fast Ethernet uses.",
    math(s) {
      const { o } = s.now, at = EC_SHOWN[o.open];
      return ecExplain(s, String.raw`<p>Click a bit to flip it. Click a symbol in the bottom row to open it.</p><p>Symbol ${at + 1} is open. It holds ${at < EC_K ? "data" : "spare bits, which the sender adds so that errors can be repaired"}. Its ten bits, read as one number, are ${ecWord({ parity: 30 })[at] ^ ecFlipped(o)[o.open]}.</p>
        <p>The code word has</p>$$514\ \text{data}+30\ \text{spare}=544$$<p>symbols, or</p>$$544\times10=5440\ \text{bits}$$`,
        "<p>A symbol is one number. If any of its bits is wrong, the number is wrong. A second wrong bit in it changes nothing about that.</p><p>This code repairs whole symbols. So what counts is how many <b>symbols</b> of a code word are wrong, not how many bits.</p><p>Most of the next steps use tiny code words of three to eight bits, where every symbol is a single bit. You can follow those by hand. Then we come back to this one.</p>",
        "10 bits make a symbol. 544 symbols make a code word. One wrong bit or ten: the symbol is wrong.");
    },
    ask: "Flip two bits in one symbol, and watch the number of wrong symbols. Then open another symbol and flip a bit there.",
    goal({ now: { o }, tried }) {
      const count = r => { const m = ecFlipped(r.o).map(ecWeight); return [m.reduce((a, b) => a + b), m.filter(Boolean).length]; }, all = [...tried].map(count), [bits, symbols] = count({ o }), pair = r => ecFlipped(r.o).some(m => ecWeight(m) > 1);
      const same = [...tried].some(pair), two = all.some(([, n]) => n > 1), ok = same && two;
      return [ok, ok ? `${ecPlural(bits, "wrong bit")}, ${ecPlural(symbols, "wrong symbol")}. Only a bit in another symbol raises the second number.` : !bits ? "" : symbols > 1 ? `${ecPlural(symbols, "wrong symbol")}. Now flip a second bit in one of them.`
        : bits > 1 ? `${bits} wrong bits, but still one wrong symbol. Now open another symbol and flip a bit there.` : `One wrong bit makes one wrong symbol. ${same ? "Now open another symbol and flip a bit there." : "Flip another bit of the same symbol."}`];
    },
    stats: ({ now: { o } }) => { const m = ecFlipped(o).map(ecWeight); return [["Wrong bits", `${m.reduce((a, b) => a + b)}`, "of 5,440"], ["Wrong symbols", `${m.filter(Boolean).length}`, "of 544"], ["Code word", m.some(Boolean) ? "repairable" : "right", "it can repair 15 symbols"]]; },
    figs: [{ name: "From bit to code word", legend: [["a", "bit"], ["ref", "data symbol"], ["c", "spare symbol"], ["bad", "wrong"]], draw: ecZoom }],
  },
  {
    name: "The problem", start: { ...EC_START }, knobs: ["ber"],
    text: "A link carries 200 billion bits per second. Noise turns a few of them into their opposite, and one wrong bit is enough to spoil a packet. A good receiver gets about one bit in 10,000 wrong.",
    math: s => ecExplain(s, `<p>The picture shows 10,000 bits. At ${ecErr(1e-4)}, one of them is wrong. That looks harmless.</p><p>Then count how many such pictures go by every second.</p>`,
      String.raw`<p>Wrong bits per second:</p>$$2\times10^{11}\times10^{-4}=2\times10^{7}$$
        <p>The honest way to get rid of them is a stronger signal. To go from 10⁻⁴ to 10⁻¹⁷, it needs</p>$$${ecPower(1e-17).toFixed(1)}\ \text{times the power}$$<p>and most links do not have that to give.</p>
        <p>There is a cheaper way. Send a few extra bits that let the receiver repair the damage. That is <b>forward error correction</b> (FEC): forward, because nothing has to be sent again.</p>`,
      "At high speed, even rare errors are constant. FEC repairs them with extra bits instead of extra power."),
    ask: "How many wrong bits is that every second? Answer, then move the slider until less than one bit a day is wrong.",
    answers: [["About 20", () => "Much more. Multiply 200 billion by one ten-thousandth."], ["About 20 thousand", () => "More. Multiply 200 billion by one ten-thousandth."], ["About 20 million", () => "Yes. Now see how rare errors must be before they stop mattering.", true]],
    goal({ now: { o }, answered }) {
      const rare = EC_SPEED * o.ber * 86400 < 1;
      return [answered && rare, answered && rare ? "It takes a chance of 10⁻¹⁷. Between that and what the receiver delivers lie 13 powers of ten." : rare ? "That is rare enough. Now answer the question." : ""];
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
    name: "Say it three times", start: { ...EC_START }, knobs: ["trip"],
    text: "The simplest cure is the one people use on a bad phone line. The sender repeats every bit three times, and the receiver takes the majority. Here the bit is 1.",
    math: s => ecExplain(s, "<p>Click a received bit to let the noise flip it. The bottom row is what the receiver believes.</p>",
      String.raw`<p>One wrong copy loses the vote, two win it. Say each copy is wrong with chance $p=1\%$. The three pairs of copies can each go wrong together:</p>
        $$3\,p^2=3\times0.01^2=0.03\%$$<p>So the vote makes errors about 33 times rarer. The price is three bits sent for each bit of data. That share is the <b>code rate</b>:</p>$$R=\tfrac13$$`,
      "Extra bits can fix errors, up to a limit. Past the limit the receiver is wrong and does not notice."),
    ask: "Flip one bit and see what the receiver makes of it. Then fool the receiver.",
    goal({ now: { o }, tried }) {
      const n = ecWeight(o.trip), seen = [...tried].map(r => ecWeight(r.o.trip)), ok = seen.includes(1) && seen.some(x => x > 1);
      return [ok, n === 3 ? `Fooled. All three copies are wrong, and they agree. Two are enough.${ok ? "" : " Now see what happens with only one."}` : ok && n > 1 ? "Fooled. The wrong copies outvote the right one, and nothing tells the receiver that this vote was a bad one." : n > 1 ? "Fooled. Now see what happens with only one wrong copy." : n ? "Two copies say 1 and one says 0. The vote is right, and the error is gone." : ""];
    },
    stats: ({ now: { o } }) => { const n = ecWeight(o.trip); return [["Votes for 1", `${3 - n}`, ""], ["Votes for 0", `${n}`, ""], ["Receiver", n > 1 ? "wrong" : "right", n > 1 ? "and sure of it" : n ? "error fixed" : ""], ["Bits sent", "3", "for one bit of data"]]; },
    figs: [{ name: "One bit, three copies", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o } }) { const n = ecWeight(o.trip); ecTiles(svg, [{ name: "Sent", bits: [1, 1, 1].map(v => ({ v, k: "ref" })) }, { name: "Received (click to flip)", bits: ecFlips("trip", 3, o.trip, () => 1) }, { name: "The receiver believes", bits: [{ v: n > 1 ? 0 : 1, k: n > 1 ? "bad" : "ok" }] }]); } }],
  },
  {
    name: "Notice an error", start: { ...EC_START }, knobs: ["par"],
    text: "Tripling every bit is expensive. What can a single extra bit do? The sender counts the ones in seven data bits, and adds an eighth bit so that the total is always even.",
    math: s => ecExplain(s, `<p>Here the data has four ones, already even, so the extra bit is 0. It is called a <b>parity bit</b>.</p><p>The receiver counts again. It has ${ecPlural(ecWeight(ecParity(s.now.o.par)), "one")} now.</p>`,
      "<p>Every flip changes the count of ones by one, from even to odd or back. One flip makes it odd. A second one makes it even again, whichever bits they were.</p><p>An odd count says that something is wrong. It cannot say where, because every bit counts the same.</p>",
      "One parity check notices an odd number of errors. It cannot tell which bit to fix."),
    ask: "Flip one bit. Then flip a second one. When does the receiver notice?",
    goal({ now: { o }, tried }) {
      const seen = [...tried].map(r => ecWeight(r.o.par)), n = ecWeight(o.par), ok = seen.includes(1) && seen.includes(2);
      return [ok, n === 0 ? ok ? "No flips. This is the word as it was sent." : "" : n % 2 ? `The count is odd, so the receiver knows of an error. ${ok ? "" : "But which bit is it? It has no idea. Now flip another."}` : "The count is even again. The receiver sees nothing wrong, and passes bad data on."];
    },
    stats: ({ now: { o } }) => { const n = ecWeight(o.par); return [["Ones received", `${ecWeight(ecParity(o.par))}`, ecWeight(ecParity(o.par)) % 2 ? "odd" : "even"], ["Receiver", n % 2 ? "alarmed" : "content", n % 2 ? "cannot tell which bit" : n ? "but the data is wrong" : ""], ["Bits sent", "8", "for seven bits of data"]]; },
    figs: [{ name: "Seven data bits and a parity bit", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o } }) { const odd = ecWeight(o.par) % 2; ecTiles(svg, [{ name: "Sent (the last one is the parity bit)", bits: [...EC_DATA, 0].map((v, i) => ({ v, k: i === 7 ? "c" : "ref" })) }, { name: "Received (click to flip)", bits: ecFlips("par", 8, o.par, i => [...EC_DATA, 0][i]), note: odd ? "Odd number of ones: something is wrong" : "Even number of ones: looks fine", k: odd ? "bad" : "ok" }]); } }],
  },
  {
    name: "Find the error", start: { ...EC_START }, knobs: ["guess", "word"],
    text: "Now be the receiver. Seven bits lie in three overlapping circles, and the sender made the number of ones in every circle even. Exactly one bit was flipped on the way. Which one?",
    math(s) {
      const bad = ecFailed(1 << EC_CASES[s.now.o.word - 1].wrong - 1);
      return ecExplain(s, `<p>In word ${s.now.o.word}, ${ecCircles(bad).length === 1 ? "circle" : "circles"} ${ecList(ecCircles(bad))} arrived with an odd number of ones.</p><p>A flipped bit upsets every circle it lies in, and no other.</p>`,
        `<p>Three circles can each be even or odd. That gives 2 × 2 × 2 = 8 patterns. One of them means "no error", and the other seven each point at one of the seven bits.</p>
         <p>The pattern of failed checks is called the <b>syndrome</b>, like the symptoms of a patient. The code is <b>Hamming (7,4)</b>: seven bits sent, four of them data. The other three (1, 2 and 4) are parity bits, one for each circle.</p>
         <p>It fixes one error, as three copies do, but it sends only 1.75 bits for each bit of data instead of 3.</p>`,
        "Overlapping parity checks point at the wrong bit. Knowing where is enough: a wrong bit has only one other value.");
    },
    ask: "Click the bit that was flipped. Solve all three words.",
    goal({ now, tried }) {
      const { wrong } = EC_CASES[now.o.word - 1], guess = ecGuess(now), solved = EC_CASES.map((c, i) => [...tried].some(r => r.o.word === i + 1 && ecGuess(r) === c.wrong)), all = solved.every(Boolean), left = solved.flatMap((x, i) => x ? [] : [i + 1]);
      return [all, all ? "All three. You repaired the words without knowing what was sent." : guess === wrong ? `Yes, bit ${wrong}. Flip it back and every circle is even again. Next, word ${left[0]}.` : guess ? `Bit ${guess} lies in ${ecList(ecCircles(guess))}, so flipping it would upset ${ecCircles(guess).length === 1 ? "just that one" : "those"}. But ${ecList(ecCircles(wrong))} failed. Which bit lies in ${ecCircles(wrong).length === 1 ? "that circle alone" : ecCircles(wrong).length === 3 ? "all three" : "exactly those two"}?` : ""];
    },
    stats: ({ now }) => { const { wrong } = EC_CASES[now.o.word - 1], done = ecGuess(now) === wrong; return [["Odd circles", done ? "none" : ecCircles(wrong).join(" "), done ? "repaired" : "as received"], ["Your pick", ecGuess(now) ? `bit ${ecGuess(now)}` : "none", ""], ["Bits sent", "7", "for four bits of data"]]; },
    figs: [{ name: "The received word", legend: [["a", "data bit"], ["c", "parity bit"], ["ok", "even circle"], ["bad", "odd circle"]], draw: ecVenn }],
  },
  {
    name: "Keep words apart", start: { ...EC_START, at: 1 }, knobs: ["set", "at"],
    text: "Why do extra bits work at all? Here are all eight words of three bits. One flip moves you along one edge. The sender may use only some of the words, and it sent 000. The ring marks what arrived.",
    math: s => ecExplain(s, `<p>Click a corner to choose what arrives. The receiver moves to the nearest allowed word.</p><p>With ${EC_SETS[s.now.o.set].name} allowed, any two allowed words are at least ${ecPlural(EC_SETS[s.now.o.set].d, "edge")} apart.</p>`,
      String.raw`<p>The allowed words are called <b>code words</b>. The smallest number of flips between two of them is the <b>distance</b> $d$ of the code.</p>
        <p>$d=1$: a flip leads to another allowed word. Nobody notices.</p><p>$d=2$: a flip leads to a forbidden word, but several allowed ones are equally near. The error is noticed, not fixed. That was the parity bit.</p>
        <p>$d=3$: after a flip, the right word is still the nearest. That was "say it three times".</p><p>In general, a code fixes</p>$$t=\frac{d-1}2$$<p>errors, rounded down: less than half the way to the next word.</p>`,
      "A code is a choice of words that are far apart. Errors can be fixed as long as the right word stays the nearest."),
    ask: "Choose the words so that any single flip can be fixed. How far apart must two allowed words be?",
    answers: [["1 flip", () => "Then a single flip can turn one allowed word into another."], ["2 flips", () => "Then a single flip can land halfway between two of them. Which one was it?"], ["3 flips", () => "Yes. One flip away from the right word is still two away from any other. Now choose allowed words that are this far apart.", true]],
    goal({ now: { o, near }, answered }) {
      const ok = answered && o.set === "two" && ecWeight(o.at) === 1, sent = near.includes(0), more = answered ? " Allow fewer words." : "";
      return [ok, ok ? `${ecName(o.at)} is one flip from 000 and two from 111, so the receiver goes back to 000. Every corner now belongs to one of the two words.`
        : o.at === 0 ? "This is the word that was sent. Click another corner." : EC_SETS[o.set].words.includes(o.at) ? `${ecName(o.at)} is an allowed word, so the receiver accepts it.${o.set === "two" ? " That took three flips." : more}` : near.length > 1 ? `${ecName(o.at)} is not allowed, so there was an error. But ${ecList(near.map(ecName))} are equally near.${more}` : sent ? `Back to 000, which is right.${answered ? "" : " Now answer the question."}` : `${ecName(o.at)} is nearer to 111. Two flips are too many.`];
    },
    stats: ({ now: { o, near } }) => [["Distance", `${EC_SETS[o.set].d}`, "fewest flips between allowed words"], ["Data", `${EC_SETS[o.set].data} of 3`, `bits, with ${EC_SETS[o.set].words.length} words to choose from`], ["Receiver", near.length > 1 ? "undecided" : near[0] ? "wrong" : "right", near.length > 1 ? "knows of an error" : near[0] ? "without knowing" : ""]],
    figs: [{ name: "All words of three bits", legend: [["ok", "sent"], ["a", "other allowed words"], ["ref", "forbidden"], ["b", "undecided"]], draw: ecCube }],
  },
  {
    name: "Give up, or get it wrong", start: { ...EC_START }, knobs: ["copies", "miss"],
    text: "What happens past the limit? Go back to votes, now with three, four or five copies. A tie is possible, and a tie is something the receiver can see.",
    math: s => ecExplain(s, `<p>The lower plot is the line between "all ones" and "all zeros". The received word sits on it, ${ecPlural(s.now.vote.wrong, "flip")} from the word that was sent.</p><p>In a colored zone the receiver decides. Between the zones it cannot.</p>`,
      String.raw`<p>There are three endings.</p><p><b>Corrected.</b> The right word is the nearest.</p><p><b>Uncorrectable.</b> No word is clearly the nearest. The receiver knows it has failed. It marks the word as bad, and the packets inside are dropped.</p>
        <p><b>Miscorrected.</b> A wrong word is the nearest. The receiver reports success and hands over wrong data. This is the worst one.</p><p>With copies, an even number leaves a gap between the zones. An odd number leaves none:</p>
        $$\begin{array}{c|cc}\text{copies}&\text{fixes}&\text{also notices}\\\hline3&1&-\\4&1&2\\5&2&-\end{array}$$<p>Longer codes also have words that lie outside every zone, whether the distance is even or odd. So they notice most failures, but not all.</p>`,
      "A code word is uncorrectable when errors push it out of reach of every allowed word. That is a safe failure. Landing within reach of a wrong word is not."),
    ask: "Find a case where the receiver knows that it cannot decide. Then find one where it is wrong and does not know.",
    goal({ now: { vote }, tried }) {
      const ends = new Set([...tried].map(r => r.vote.end)), ok = ends.has("tie") && ends.has("wrong");
      return [ok, vote.end === "tie" ? `A tie, ${vote.wrong} to ${vote.wrong}. This word is uncorrectable, and the receiver knows it.${ok ? "" : " Now make it wrong."}` : vote.end === "wrong" ? `${vote.wrong} wrong copies win the vote. The receiver is wrong and does not know.${ok ? "" : vote.n % 2 ? " With this number of copies there is never a tie." : " Now find a tie."}` : vote.wrong ? `${ecPlural(vote.wrong, "wrong copy", "wrong copies")}, fixed.` : tried.size > 1 ? "Click the received bits." : ""];
    },
    stats: ({ now: { vote } }) => [["Ending", { right: vote.wrong ? "Corrected" : "No errors", tie: "Uncorrectable", wrong: "Miscorrected" }[vote.end], { right: "", tie: "the receiver knows", wrong: "nobody knows" }[vote.end]], ["Distance", `${vote.n}`, "copies differ in every bit"], ["Always fixes", `${Math.floor((vote.n - 1) / 2)}`, "wrong copies"]],
    figs: [{ name: "One bit, several copies", legend: [["a", "as sent"], ["bad", "flipped"]],
      draw(svg, { now: { o, vote } }) { ecTiles(svg, [{ name: "Received (click to flip)", bits: ecFlips("miss", vote.n, o.miss & (1 << vote.n) - 1, () => 1) }, { name: "The receiver believes", bits: [{ v: { right: 1, tie: "?", wrong: 0 }[vote.end], k: { right: "ok", tie: "b", wrong: "bad" }[vote.end] }] }]); } },
    { name: "Between the two words", legend: [["ok", "decodes to 1"], ["bad", "decodes to 0"], ["ink", "received"]],
      draw(svg, { now: { vote: { n, wrong } } }) {
        const t = Math.floor((n - 1) / 2);
        labPlot(svg, { x: { from: -.7, to: n + .7, ticks: ecAll(n + 1), name: "Wrong copies" }, y: { from: -1, to: 1, ticks: [], name: "" }, marks: [{ y: 0 }], bands: [{ x: [-.45, t + .45], k: "ok" }, { x: [n - t - .45, n + .45], k: "bad" }],
          dots: [{ x: 0, y: 0, k: "ok", r: 9 }, { x: n, y: 0, k: "bad", r: 9 }, { x: wrong, y: 0, k: "ink", r: 6 }], notes: [{ x: 0, y: .5, text: "sent", k: "ok" }, { x: n, y: .5, text: "all zeros", k: "bad" }, ...n % 2 ? [] : [{ x: n / 2, y: .5, text: "tie", k: "b" }]] });
      } }],
  },
  {
    name: "Points on a line", start: { ...EC_START }, knobs: ["off", "aligned"],
    text: "Real links use a cleverer way to keep words apart. Say the data is two numbers. They define a line. The sender transmits six points of that line, though two would do. Some arrive in the wrong place.",
    math: s => ecExplain(s, `<p>The receiver does not know which points are wrong. It looks for a line that at least ${EC_NEED} of the 6 points agree on.</p><p>The best line now has ${s.now.line.best.on} points on it.</p>`,
      String.raw`<p>Two different lines cross at most once. So the six points of two different lines differ in at least five places:</p>$$d=6-1=5$$<p>That is a distance, as before, and it fixes</p>$$t=\frac{5-1}2=2$$
        <p>Why ask for ${EC_NEED} points? Two lines share at most one point, so both could have three of the six, but never four.</p><p>Every repair uses up two spare points:</p>$$t=\frac{\text{sent}-\text{data}}2=\frac{6-2}2=2$$<p>More data needs a bendier curve: three numbers define a parabola, and so on. This is a <b>Reed-Solomon</b> (RS) code. Real ones use 10-bit numbers with their own rules for adding and multiplying, so that every division comes out exactly.</p>`,
      "A Reed-Solomon code sends extra points of a curve. Every two spare points repair one wrong one."),
    ask: "How many wrong points can it repair? Find the first number it cannot, and then let those points line up.",
    goal({ now: { o, line }, tried }) {
      const all = [...tried], stuck = all.some(r => r.o.off === 3 && !r.o.aligned), fooled = all.some(r => r.o.off === 3 && r.o.aligned), ok = stuck && fooled;
      return [ok, line.right ? o.off ? `${ecPlural(o.off, "wrong point")}, and ${line.best.on} still agree on the right line. The receiver puts the others back.` : "" : line.found ? `The wrong points and one right one form a line of their own, ${line.best.on} points long. The receiver believes it: miscorrected.${ok ? " Random errors almost never line up like this, least of all with hundreds of points." : stuck ? " Now fool it with only three." : " Try three scattered points as well."}`
        : `No line has ${EC_NEED} points on it: uncorrectable.${ok ? "" : o.off === 3 ? " Now let the wrong points line up." : stuck ? " Now let three wrong points line up." : " Is this the smallest number?"}`];
    },
    stats: ({ now: { o, line } }) => [["Ending", line.right ? o.off ? "Corrected" : "No errors" : line.found ? "Miscorrected" : "Uncorrectable", ""], ["Best line", ecPlural(line.best.on, "point"), `it takes ${EC_NEED}`], ["Points sent", "6", "for two numbers of data"]],
    figs: [{ name: "Six points of a line", legend: [["ok", "line sent"], ["a", "right points"], ["bad", "wrong points"], ["b", "line the receiver finds"]],
      draw(svg, { now: { line } }) {
        labPlot(svg, { x: { from: .4, to: 6.6, ticks: [1, 2, 3, 4, 5, 6], name: "Point" }, y: { from: 0, to: 14, name: "Value" }, lines: [{ at: [[.4, EC_LINE(.4)], [6.6, EC_LINE(6.6)]], k: "ok", dash: true }, ...line.found ? [{ at: [.4, 6.6].map(x => [x, line.best.m * x + line.best.c]), k: "b" }] : []],
          dots: line.at.map(p => ({ x: p.x, y: p.y, k: p.bad ? "bad" : "a", r: 8 })), notes: line.found ? [] : [{ x: 3.5, y: 13, text: "no line found", k: "bad" }] });
      } }],
  },
  {
    name: "The real thing", start: { ...EC_START, hits: 3 }, knobs: ["hits"],
    text: "This is the code in fast Ethernet links, RS(544,514). It sends 544 numbers for 514 numbers of data. Each number is a symbol of ten bits, as in the first step. The decoder here is a real one, and sees only what arrives.",
    math: s => ecExplain(s, `<p>The same idea, with a much bendier curve. All 544 symbols together are one code word.</p><p>With ${ecPlural(s.now.o.hits, "wrong symbol")} the decoder says: ${s.now.hit.ok ? s.now.o.hits ? "corrected" : "no errors" : "uncorrectable"}.</p>`,
      String.raw`<p>Spare symbols, two for each repair:</p>$$t=\frac{544-514}2=15$$<p>Why 30 spare symbols and not 20 or 40? The next lab works that out.</p><p>How can it know that it has failed? It works in two steps.</p>
        <p>1. From the spare symbols it works out <b>how many</b> errors would explain what arrived. It can count to 15.</p><p>2. It searches the word for <b>where</b> they are.</p>
        <p>Up to 15 errors, both agree. With 16, step 1 claims ${ecHit({ hits: 16 }).degree} and step 2 places ${ecHit({ hits: 16 }).roots}. The two do not match, so no explanation fits, and the word is uncorrectable.</p><p>They match by accident in at most about one word in a million million. So this code almost never miscorrects.</p>`,
      "RS(544,514) repairs up to 15 wrong symbols. With 16 it repairs none, and the whole word is lost."),
    ask: "How many wrong symbols can it repair? Answer, then test the limit from both sides.",
    answers: [["30", () => "It has 30 spare symbols. But every repair takes two: one to find the error, one to find the right value."], ["15", ({ now: { o } }) => o.hits === 16 ? "Yes. Check that 15 still works." : "Yes, half of the 30 spare symbols. Now test it.", true], ["1", () => "That was Hamming (7,4). This one has 30 spare symbols."]],
    goal({ now: { o, hit }, tried, answered }) {
      const ok = answered && o.hits === 16 && [...tried].some(r => r.o.hits === 15);
      return [ok, ok ? "Fifteen were all repaired. With sixteen, not a single one is, because the decoder cannot tell which symbols are wrong. That is an uncorrectable code word." : !hit.ok && o.hits > 16 ? "Uncorrectable. Find the smallest number that is." : ""];
    },
    stats: ({ now: { o, hit } }) => [["Ending", ecVerdict(hit), hit.ok ? "" : "the whole word is lost"], ["Errors it claims", `${hit.degree}`, "step 1"], ["Errors it places", `${hit.roots}`, "step 2"], ["Still wrong", `${hit.left}`, "symbols after decoding"]],
    figs: [{ name: "One code word", legend: EC_MAP_KEY, draw: (svg, { now }) => ecMap(svg, now.hit) },
      { name: "What the decoder makes of it", legend: [["a", "errors it claims"], ["b", "errors it places"], ["ref", "true number"]],
        draw(svg, { now: { o }, tried, solved }) {
          const seen = solved ? EC_KNOBS.hits.values : [...new Set([...tried].map(r => r.o.hits))], all = seen.map(hits => [hits, ecHit({ hits })]);
          labPlot(svg, { x: { from: -.7, to: 20.7, name: solved ? "Wrong symbols" : "Wrong symbols (those you have tried)" }, y: { from: 0, to: 21, name: "Errors" }, bands: [{ x: [o.hits - .4, o.hits + .4], k: "ink" }], lines: [{ at: [[0, 0], [20, 20]], k: "ref", dash: true }],
            stems: [{ at: all.map(([i, h]) => [i - .12, h.degree]), k: "a" }, { at: all.map(([i, h]) => [i + .12, h.roots]), k: "b" }] });
        } }],
  },
  {
    name: "Count symbols, not bits", start: { ...EC_START }, knobs: ["bursts", "length"],
    text: "The same code word is 5,440 bits long. Which is worse for it, 16 wrong bits or 141? Place some bursts of wrong bits and find out.",
    math({ now: { o, strike }, ...s }) {
      const each = 1 + Math.ceil((o.length - 1) / 10);
      return ecExplain(s, `<p>A symbol is ten bits in a row. It is wrong if any of its bits is, and a repair replaces all ten.</p><p>Each of your bursts touches ${ecPlural(each, "symbol")}, so ${o.bursts} × ${each} = ${strike.hit} are wrong. Every burst starts on the last bit of a symbol, which is the worst place.</p>`,
        String.raw`<p>Sixteen lone bits hit up to sixteen symbols: one too many.</p><p>A burst that starts on the last bit of a symbol fills whole symbols after that. With 15 symbols it can be</p>$$1+14\times10=141$$<p>bits long, and still be repaired.</p>
          <p>That is why links use RS codes: their errors often come in bursts. Scattered errors are the expensive kind, because each one costs a whole repair.</p>`,
        "What counts is the number of wrong symbols. Errors that sit together are cheap, scattered ones are expensive.");
    },
    ask: "Lose the word with as few wrong bits as you can. Then have one repaired that has more than 100.",
    goal({ now: { strike }, tried }) {
      const all = [...tried].map(r => r.strike), few = all.some(t => !t.ok && t.bits === 16), many = all.some(t => t.ok && t.bits > 100);
      return [few && many, few && many ? "So the answer is: it depends on where they are. You now know what makes a code word uncorrectable. The next lab, Error correction on a real link, puts this code to work against noise."
        : few ? "Sixteen is the fewest. Now survive more than 100." : many ? "It survived more than 100. Now lose a word with as few as possible." : !strike.ok ? `Lost with ${strike.bits} wrong bits. Fewer will do.` : tried.size > 1 ? `Repaired, with ${ecPlural(strike.bits, "wrong bit")} in ${ecPlural(strike.hit, "symbol")}.` : ""];
    },
    stats: ({ now: { strike } }) => [["Ending", ecVerdict(strike), ""], ["Wrong bits", strike.bits.toLocaleString("en-US"), "of 5,440"], ["Wrong symbols", `${strike.hit}`, "it can repair 15"]],
    figs: [{ name: "One code word", legend: EC_MAP_KEY, draw: (svg, { now }) => ecMap(svg, now.strike) },
      { name: "Words tried so far", legend: [["ok", "corrected"], ["bad", "uncorrectable"]],
        draw(svg, { now, tried }) {
          labPlot(svg, { x: { from: .8, to: 4000, log: true, name: "Wrong bits" }, y: { from: 0, to: 40, name: "Wrong symbols" }, marks: [{ y: 15.5, k: "ok", text: "15 can be repaired" }],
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
      about: `Every word on screen is really decoded. The RS code uses the field and generator of IEEE 802.3. The line of the eighth step uses ordinary numbers to show the idea. An RS code uses the 1,024 values of ten bits with
        their own arithmetic, in which two different curves of the same kind still meet only a limited number of times. The second step assumes Gaussian noise and a signal with two levels.`,
    });
    stage.open();
  };
}
