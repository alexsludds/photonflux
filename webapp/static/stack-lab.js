// "From one GPU's memory to another's": a full-screen lab on the layers of a link.
//
// An RDMA write crosses 400GBASE-DR4 Ethernet, bit for bit: RoCEv2 packets, Ethernet frames,
// 64B/66B blocks, the 257-bit transcoder, the scrambler, two interleaved RS(544,514) codewords,
// 16 PCS lanes and four PAM4 lanes, then all of it in reverse. tests/test_stack_lab.py checks
// the coding against independent code.
// Needs lab-stage.js, lab-kit.js and eq-lab.js (eqTail).

// ---------------- bytes, bits and checksums ----------------
const skBe = (v, n) => Array.from({ length: n }, (_, i) => Math.floor(v / 256 ** (n - 1 - i)) % 256);   // big-endian bytes
const skHex = (a, sep = " ") => Array.from(a, b => b.toString(16).padStart(2, "0")).join(sep);
const skBits = bytes => { const out = new Uint8Array(bytes.length * 8); for (let i = 0; i < out.length; i++) out[i] = bytes[i >> 3] >> (i & 7) & 1; return out; };  // least significant bit first, as on the wire
const skBytes = bits => { const out = new Uint8Array(bits.length >> 3); for (let i = 0; i < out.length * 8; i++) out[i >> 3] |= bits[i] << (i & 7); return out; };
const skDiffer = (a, b) => { let n = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++; return n; };
const SK_CRC = Uint32Array.from({ length: 256 }, (_, i) => { for (let k = 0; k < 8; k++) i = i & 1 ? 0xEDB88320 ^ i >>> 1 : i >>> 1; return i; });
function skCrc(bytes) {                  // CRC-32 of Ethernet and of the RoCE ICRC, least significant byte first
  let c = 0xFFFFFFFF;
  for (const b of bytes) c = SK_CRC[(c ^ b) & 255] ^ c >>> 8;
  return skBe((c ^ 0xFFFFFFFF) >>> 0, 4).reverse();
}

// ---------------- packets ----------------
const SK_HEADS = [["preamble", 8], ["Ethernet", 14], ["IPv4", 20], ["UDP", 8], ["BTH", 12], ["RETH", 16], ["payload", 0], ["ICRC", 4], ["FCS", 4]];
const SK_EACH = 8 + 14 + 20 + 8 + 12 + 4 + 4 + 12;   // bytes around every payload, with the average gap of 12
const SK_RETH = 16;                                  // and once per message
const SK_PSN = 1000;
// One RoCEv2 packet of an RDMA write, as a frame from the preamble to the FCS.
function skFrame(payload, k, count, total) {
  const first = k === 0, last = k === count - 1, reth = first ? [...skBe(0x7f3a10000000, 8), ...skBe(0x21a07, 4), ...skBe(total, 4)] : [];
  const op = count === 1 ? 0x0A : first ? 0x06 : last ? 0x08 : 0x07;           // RDMA WRITE Only, First, Last, Middle
  const bth = [op, 0, 0xFF, 0xFF, 0, ...skBe(0x12, 3), last ? 0x80 : 0, ...skBe(SK_PSN + k, 3)];
  const udp = [...skBe(49152, 2), ...skBe(4791, 2), ...skBe(8 + bth.length + reth.length + payload.length + 4, 2), 0, 0];
  const ip = [0x45, 0x6A, ...skBe(20 + 8 + bth.length + reth.length + payload.length + 4, 2), 0, k, 0x40, 0, 64, 17, 0, 0, 10, 0, 0, 1, 10, 0, 0, 2];
  let sum = 0;
  for (let i = 0; i < 20; i += 2) sum += ip[i] << 8 | ip[i + 1];
  while (sum >> 16) sum = (sum & 0xFFFF) + (sum >> 16);
  [ip[10], ip[11]] = skBe(~sum & 0xFFFF, 2);
  // The ICRC reads the fields that routers may change as ones.
  const ipOnes = ip.slice(), udpOnes = udp.slice(), bthOnes = bth.slice();
  for (const i of [1, 8, 10, 11]) ipOnes[i] = 255;
  udpOnes[6] = udpOnes[7] = bthOnes[4] = 255;
  const icrc = skCrc([...Array(8).fill(255), ...ipOnes, ...udpOnes, ...bthOnes, ...reth, ...payload]);
  const eth = [2, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 1, 8, 0], body = [...eth, ...ip, ...udp, ...bth, ...reth, ...payload, ...icrc];
  return Uint8Array.from([...Array(7).fill(0x55), 0xD5, ...body, ...skCrc(body)]);
}

// ---------------- 64B/66B and 256B/257B ----------------
const SK_TERM = [0x87, 0x99, 0xAA, 0xB4, 0xCC, 0xD2, 0xE1, 0xFF];    // block type by the data bytes that come before the end
const SK_IDLE = () => ({ data: false, type: 0x1E, bytes: Uint8Array.of(0x1E, 0, 0, 0, 0, 0, 0, 0), frame: -1 });
// Frames to 66-bit blocks. Each frame starts on a block, and gaps average 12 bytes.
function skEncode(frames, count) {
  const out = [];
  let deficit = 0;
  frames.forEach((f, frame) => {
    const start = out.length * 8;
    out.push({ data: false, type: 0x78, bytes: Uint8Array.of(0x78, ...f.slice(1, 8)), frame });
    let i = 8;
    for (; i + 8 <= f.length; i += 8) out.push({ data: true, bytes: f.slice(i, i + 8), frame });
    const b = new Uint8Array(8);
    b[0] = SK_TERM[f.length - i];
    b.set(f.slice(i), 1);
    out.push({ data: false, type: b[0], bytes: b, frame });
    const next = start + f.length + 12, over = next % 8, down = deficit + over < 8;
    deficit += down ? over : over - 8;
    while (out.length * 8 < next - over + (down ? 0 : 8)) out.push(SK_IDLE());
  });
  if (out.length > count) throw new Error("the frames do not fit");
  while (out.length < count) out.push(SK_IDLE());
  return out;
}
// Four blocks to 257 bits. The eight header bits become one or five, and the first control
// block pays for them with half of its type, which the other half implies.
function skTranscode(blocks) {
  const out = new Uint8Array(blocks.length / 4 * 257);
  let n = 0;
  for (let i = 0; i < blocks.length; i += 4) {
    const four = blocks.slice(i, i + 4), c = four.findIndex(b => !b.data);
    out[n++] = c < 0 ? 1 : 0;
    if (c >= 0) for (const b of four) out[n++] = b.data ? 1 : 0;
    four.forEach((b, j) => skBits(b.bytes).forEach((bit, k) => { if (j !== c || k < 4 || k > 7) out[n++] = bit; }));
  }
  return out;
}
const SK_TYPES = [0x1E, 0x78, ...SK_TERM];
function skUntranscode(bits) {
  const out = [];
  for (let i = 0; i < bits.length; i += 257) {
    let n = i + 1, flags = [1, 1, 1, 1], bad = false;
    if (!bits[i]) { flags = [...bits.slice(n, n + 4)]; n += 4; }
    const c = flags.indexOf(0);
    if (!bits[i] && c < 0) bad = true;
    flags.forEach((data, j) => {
      const b = new Uint8Array(64);
      for (let k = 0; k < 64; k++) if (j !== c || k < 4 || k > 7) b[k] = bits[n++] ?? 0;
      const bytes = skBytes(b);
      if (j === c) { const type = SK_TYPES.find(t => (t & 15) === bytes[0]); if (type === undefined) bad = true; else bytes[0] = type; }
      out.push(data ? { data: true, bytes, bad } : { data: false, type: bytes[0], bytes, bad: bad || !SK_TYPES.includes(bytes[0]) });
    });
  }
  return out;
}
// Blocks back to frames. A bad block spoils the frame it falls in.
function skDecode(blocks) {
  const out = [];
  let f = null, bad = false;
  for (const b of blocks) {
    if (b.bad) { bad = true; continue; }
    if (!b.data && b.type === 0x78) { f = [0x55, ...b.bytes.slice(1)]; bad = false; continue; }
    if (!f) continue;
    if (b.data) { for (const x of b.bytes) f.push(x); continue; }
    const n = SK_TERM.indexOf(b.type);
    if (n >= 0) { f.push(...b.bytes.slice(1, 1 + n)); out.push({ bytes: Uint8Array.from(f), bad }); }
    f = null;
  }
  return out;
}

// ---------------- scrambler: 1 + x^39 + x^58 ----------------
const skSeed = () => { const r = labRandom(58); return Uint8Array.from({ length: 58 }, () => r() < .5 ? 0 : 1); };
function skScramble(bits) {
  const s = new Uint8Array(bits.length + 58);
  s.set(skSeed());
  for (let i = 0; i < bits.length; i++) s[i + 58] = bits[i] ^ s[i + 19] ^ s[i];
  return s.slice(58);
}
function skDescramble(bits) {
  const s = new Uint8Array(bits.length + 58);
  s.set(skSeed());
  s.set(bits, 58);
  return bits.map((b, i) => b ^ s[i + 19] ^ s[i]);
}

// ---------------- RS(544,514) over GF(1024) ----------------
const SK_N = 544, SK_K = 514, SK_T = 15, SK_EXP = new Uint16Array(2046), SK_LOG = new Uint16Array(1024);
for (let i = 0, x = 1; i < 1023; i++) { SK_EXP[i] = SK_EXP[i + 1023] = x; SK_LOG[x] = i; x <<= 1; if (x & 1024) x ^= 0x409; }   // x^10 + x^3 + 1
const skMul = (a, b) => a && b ? SK_EXP[SK_LOG[a] + SK_LOG[b]] : 0;
const skInv = a => SK_EXP[1023 - SK_LOG[a]];
const SK_GEN = (() => {                  // the product of (x - a^i), i = 0..29, highest power first
  let g = [1];
  for (let i = 0; i < 2 * SK_T; i++) g = [...g, 0].map((c, k) => c ^ (k ? skMul(g[k - 1], SK_EXP[i]) : 0));
  return g;
})();
function skParity(m) {                   // 514 symbols in, the codeword of 544 out
  const c = new Uint16Array(SK_N), r = new Uint16Array(2 * SK_T);
  for (const x of m) {
    const f = x ^ r[0];
    for (let i = 0; i < r.length; i++) r[i] = (r[i + 1] || 0) ^ skMul(f, SK_GEN[i + 1]);
  }
  c.set(m); c.set(r, SK_K);
  return c;
}
const skAt = (p, x) => { let y = 0; for (let i = p.length - 1; i >= 0; i--) y = skMul(y, x) ^ p[i]; return y; };   // lowest power first
// The corrected word and the number of symbols changed, or null when the decoder gives up.
function skCorrect(word) {
  const S = Array.from({ length: 2 * SK_T }, (_, j) => { let y = 0; for (const c of word) y = skMul(y, SK_EXP[j]) ^ c; return y; });
  if (S.every(x => !x)) return { word, fixed: 0 };
  let C = [1], B = [1], L = 0, m = 1, b = 1;                                   // Berlekamp-Massey
  for (let n = 0; n < S.length; n++) {
    let d = S[n];
    for (let i = 1; i <= L; i++) d ^= skMul(C[i] || 0, S[n - i]);
    if (!d) { m++; continue; }
    const f = skMul(d, skInv(b)), next = C.slice();
    B.forEach((x, i) => { next[i + m] = (next[i + m] || 0) ^ skMul(f, x); });
    if (2 * L <= n) { B = C; b = d; L = n + 1 - L; m = 1; } else m++;
    C = Array.from(next, x => x || 0);
  }
  while (C.length > 1 && !C.at(-1)) C.pop();
  if (L > SK_T || C.length - 1 !== L) return null;
  const O = S.slice(0, L).map((_, k) => { let y = 0; for (let i = 0; i <= k; i++) y ^= skMul(C[i] || 0, S[k - i]); return y; });
  const slope = C.map((c, i) => i & 1 ? c : 0).slice(1), out = word.slice();
  let fixed = 0;
  for (let p = 0; p < SK_N; p++) {       // try every position, then find how far off it is
    const back = SK_EXP[(1023 - p) % 1023];
    if (skAt(C, back)) continue;
    out[SK_N - 1 - p] ^= skMul(SK_EXP[p], skMul(skAt(O, back), skInv(skAt(slope, back))));
    fixed++;
  }
  return fixed === L ? { word: out, fixed } : null;
}

// ---------------- the whole way down ----------------
const SK_PAIR = 2 * SK_K * 10, SK_PAIRS = 4, SK_MTU = 1024;                   // message bits in two codewords; the run is four such pairs
const SK_LANE = 2 * SK_N * 10 / 16;                                           // bits of a pair on each PCS lane
// Which codeword symbol goes where: 16 at a time, A and B alternating, swapped on every second row.
const skPlace = i => { const row = i >> 4; return [(i + row) & 1, row * 8 + ((i & 15) >> 1)]; };
function skToLanes(pairs) {
  const lanes = Array.from({ length: 16 }, () => new Uint8Array(pairs.length * SK_LANE));
  pairs.forEach((pair, p) => {
    for (let i = 0; i < 2 * SK_N; i++) {
      const [ab, k] = skPlace(i), at = p * SK_LANE + (i >> 4) * 10;
      for (let b = 0; b < 10; b++) lanes[i & 15][at + b] = pair[ab][k] >> b & 1;
    }
  });
  return lanes;
}
const skFromLanes = lanes => Array.from({ length: Math.floor(lanes[0].length / SK_LANE) }, (_, p) => {
  const pair = [new Uint16Array(SK_N), new Uint16Array(SK_N)];
  for (let i = 0; i < 2 * SK_N; i++) {
    const [ab, k] = skPlace(i), at = p * SK_LANE + (i >> 4) * 10;
    for (let b = 0; b < 10; b++) pair[ab][k] |= lanes[i & 15][at + b] << b;
  }
  return pair;
});
const SK_GRAY = [0, 1, 3, 2];            // PAM4 level by bit pair, first bit times two: 00 01 11 10; its own inverse
// Four PCS lanes, bit by bit in turn, onto each PAM4 lane, and back.
const skToSymbols = lanes => [0, 1, 2, 3].map(p => Uint8Array.from({ length: lanes[0].length * 2 }, (_, s) => {
  const bit = k => lanes[4 * p + k % 4][k >> 2];
  return SK_GRAY[bit(2 * s) * 2 + bit(2 * s + 1)];
}));
const skFromSymbols = phys => Array.from({ length: 16 }, (_, j) => Uint8Array.from({ length: phys[0].length / 2 }, (_, t) => {
  const k = 4 * t + j % 4, two = SK_GRAY[phys[j >> 2][k >> 1]];
  return k & 1 ? two & 1 : two >> 1;
}));
const skSend = labMemo(({ data }) => {
  const total = 4 * SK_MTU, floats = data === "zeros" ? new Float32Array(total / 4) : Float32Array.from(labNormals(total / 4, 7), x => x * .01);
  const memory = new Uint8Array(floats.buffer);
  const frames = [0, 1, 2, 3].map(k => skFrame(memory.slice(k * SK_MTU, (k + 1) * SK_MTU), k, 4, total));
  const blocks = skEncode(frames, SK_PAIRS * 160), coded = skTranscode(blocks), scrambled = skScramble(coded);
  const pairs = Array.from({ length: SK_PAIRS }, (_, p) => {
    const m = [new Uint16Array(SK_K), new Uint16Array(SK_K)];
    for (let i = 0; i < 2 * SK_K; i++) for (let b = 0; b < 10; b++) m[i & 1][i >> 1] |= scrambled[p * SK_PAIR + i * 10 + b] << b;
    return m.map(skParity);
  });
  const lanes = skToLanes(pairs);
  return { floats, memory, frames, blocks, coded, scrambled, pairs, lanes, symbols: skToSymbols(lanes) };
});
const skMessage = pairs => {             // the 514 message symbols of each codeword, back in one stream
  const bits = new Uint8Array(pairs.length * SK_PAIR);
  pairs.forEach((pair, p) => { for (let i = 0; i < 2 * SK_K; i++) for (let b = 0; b < 10; b++) bits[p * SK_PAIR + i * 10 + b] = pair[i & 1][i >> 1] >> b & 1; });
  return bits;
};
const skWhole = (f) => f && f.length > 12 && skHex(skCrc(f.slice(8, -4))) === skHex(f.slice(-4));

// ---------------- and back up, with errors ----------------
const SK_HIT = 1;                        // the pair of codewords that gets the noise
const skTrip = labMemo(({ data, hits, burst, fec }) => {
  const tx = skSend({ data }), per = tx.symbols[0].length / SK_PAIRS, rand = labRandom(11), symbols = tx.symbols.map(a => a.slice());
  const where = new Set();
  if (burst) for (let i = 0; i < hits; i++) where.add(per + 400 + i);          // in a row, all on lane 0
  else while (where.size < hits) where.add(Math.floor(rand() * 4 * per));      // anywhere in the pair
  for (const w of where) {               // noise moves a symbol to a neighbouring level
    const [lane, at] = burst ? [0, w] : [w % 4, per + (w >> 2)], v = symbols[lane][at];
    symbols[lane][at] = v === 0 ? 1 : v === 3 ? 2 : v + (rand() < .5 ? 1 : -1);
  }
  const lanes = skFromSymbols(symbols), pairs = skFromLanes(lanes), wrong = pairs[SK_HIT].map((c, i) => skDiffer(c, tx.pairs[SK_HIT][i]));
  const fixed = pairs.map(pair => fec ? pair.map(skCorrect) : [null, null]);
  const lost = fixed.map(f => fec && f.some(x => !x)), after = pairs.map((pair, p) => pair.map((c, i) => fixed[p][i]?.word || c));
  const stream = skMessage(after), clear = skDescramble(stream), blocks = skUntranscode(clear);
  blocks.forEach((b, i) => { if (lost[Math.floor(i / 160)]) b.bad = true; });  // a failed codeword condemns its whole pair
  const frames = skDecode(blocks), good = tx.frames.map(f => { const hex = skHex(f, ""); return frames.some(r => !r.bad && skWhole(r.bytes) && skHex(r.bytes, "") === hex); });
  const missing = good.indexOf(false);
  return {
    wrong, lost, fixed: fixed[SK_HIT].map(x => x ? x.fixed : null), good, resend: missing < 0 ? 0 : 4 - missing, missing,
    // what is wrong at each layer, from the light up
    symbols: hits, bits: tx.lanes.reduce((n, l, i) => n + skDiffer(l, lanes[i]), 0), left: skDiffer(stream, tx.scrambled), spread: skDiffer(clear, tx.coded),
    blocks: blocks.filter((b, i) => b.bad || b.data !== tx.blocks[i].data || skHex(b.bytes) !== skHex(tx.blocks[i].bytes)).length, frames: good.filter(g => !g).length,
  };
}, 24);

// ---------------- lanes that arrive at different times ----------------
const SK_COMMON = skBits([0x9A, 0x4A, 0x26, 0x65, 0xB5, 0xD9]);                // 48 bits that all markers share
const SK_NAMES = (() => { const r = labRandom(119); return Array.from({ length: 16 }, () => Uint8Array.from({ length: 72 }, () => r() < .5 ? 0 : 1)); })();
const SK_LATE = [.35, 0, 1, .6], SK_CROSS = [2, 0, 3, 1], SK_NS = 26.5625;     // delay of each fibre as a share of the skew; crossed fibres; bits per ns
const skDeskew = labMemo(({ skew, buffer, cross }) => {
  const tx = skSend({ data: "gradients" }), rand = labRandom(5), tail = Math.ceil(200 * SK_NS), noise = n => Uint8Array.from({ length: n }, () => rand() < .5 ? 0 : 1);
  // what the receiver finds on its 16 inputs
  const seen = Array.from({ length: 16 }, (_, j) => {
    const fibre = j >> 2, from = (cross ? SK_CROSS[fibre] : fibre) * 4 + j % 4, late = Math.round(SK_LATE[fibre] * skew * SK_NS);
    return Uint8Array.from([...noise(100 + late), ...SK_COMMON, ...SK_NAMES[from], ...tx.lanes[from], ...noise(tail - late)]);
  });
  const found = seen.map(bits => {
    for (let i = 0; i + 120 < bits.length; i++) {
      let miss = 0;
      for (let k = 0; k < 48 && miss < 4; k++) if (bits[i + k] !== SK_COMMON[k]) miss++;
      if (miss < 4) return { at: i, lane: SK_NAMES.findIndex(n => skDiffer(n, bits.slice(i + 48, i + 120)) < 8) };
    }
    return { at: 0, lane: -1 };
  });
  const last = Math.max(...found.map(f => f.at)), lanes = Array(16);
  // Early lanes wait in the buffer. A lane that would have to wait longer comes out too soon.
  const off = found.map(f => last - f.at - Math.min(buffer, last - f.at));
  found.forEach((f, j) => { const start = f.at + 120 + off[j]; lanes[f.lane] = seen[j].slice(start, start + tx.lanes[0].length); });
  const words = skFromLanes(lanes).flat().map(skCorrect), good = words.filter((w, i) => w && !skDiffer(w.word, tx.pairs[i >> 1][i & 1])).length;
  return { found, off, need: Math.max(...found.map(f => last - f.at)), good, words: words.length };
});

// ---------------- rates, losses and delays ----------------
const SK_BUS = { 3: 8, 4: 16, 5: 32 }, SK_ASK = 512, SK_WAIT = 800e-9;         // GT/s per lane; bytes per read; time from a read to its data [s]
const skBus = ({ gen, mps, reads }) => {
  const raw = SK_BUS[gen] * 1e9 * 16 * 128 / 130 / 8, pipe = raw * mps / (mps + 20), ask = reads * SK_ASK / SK_WAIT;
  return { raw, pipe, ask, rate: Math.min(pipe, ask) };                        // bytes per second
};
const skWire = (msg, mtu) => { const packets = Math.ceil(msg / mtu); return { packets, wire: msg + packets * SK_EACH + SK_RETH, good: 400e9 * msg / (msg + packets * SK_EACH + SK_RETH) }; };
const SK_CODES = { "8b10b": ["8b/10b", 10 / 8], "64b66b": ["64b/66b", 66 / 64], "256b257b": ["256b/257b", 257 / 256] };
const skLine = code => 400 * SK_CODES[code][1] * SK_N / SK_K;                  // Gb/s

const SK_LOSS_MAX = 1.7e-12, SK_BER_MAX = 2.4e-4;
const SK_FACT = [0]; for (let i = 1; i <= SK_N; i++) SK_FACT.push(SK_FACT[i - 1] + Math.log(i));
// Chance of exactly k wrong symbols in a codeword, from random bit errors.
const skErrs = (ber, k) => { const s = -Math.expm1(10 * Math.log1p(-ber)); return Math.exp(SK_FACT[SK_N] - SK_FACT[k] - SK_FACT[SK_N - k] + k * Math.log(s) + (SK_N - k) * Math.log1p(-s)); };
const skFail = ber => { if (ber >= .4) return 1; let p = 0; for (let k = SK_T + 1; k <= SK_N; k++) p += skErrs(ber, k); return Math.min(1, p); };
// Chance of losing a frame of `bytes` (preamble included). A bad codeword takes its pair of 1,280 bytes with it.
function skFrameLoss(ber, fec, bytes = 72) {
  if (!fec) return -Math.expm1(bytes * 8 * 66 / 64 * Math.log1p(-ber));
  const pair = -Math.expm1(2 * Math.log1p(-Math.min(1 - 1e-16, skFail(ber))));
  return -Math.expm1((1 + bytes / 1280) * Math.log1p(-Math.min(1 - 1e-16, pair)));
}

// The board between chip and module: loss at the Nyquist frequency sets the eye, bandwidth the noise.
const SK_NYQ = 26.5625e9, SK_BOARD = 16, SK_HISS = .0125, SK_AUI = 1e-5;
const skBoard = f => SK_BOARD * (.4 * Math.sqrt(f / SK_NYQ) + .6 * f / SK_NYQ);
const skPma = labMemo(({ lanes, pam4, gray }) => {
  const baud = 425e9 / lanes / (pam4 ? 2 : 1), nyq = baud / 2, loss = skBoard(nyq), gap = 10 ** (-loss / 20) / (pam4 ? 3 : 1), sigma = SK_HISS * Math.sqrt(nyq / SK_NYQ), tail = eqTail(gap / sigma);
  return { baud, nyq, loss, gap, sigma, ber: Math.min(.5, pam4 ? tail * (gray ? .75 : 1) : tail) };
});
// The optical lane: thermal noise of the receiver, and what the bandwidth leaves of the neighbours.
const SK_PMD = { oma: 1e-3, resp: .8, noise: 25e-12, bw: 32e9, isi: [.03, .07, -.03] };
const skPmd = labMemo(({ loss }) => {
  const oma = SK_PMD.oma * 10 ** (-loss / 10), current = oma * SK_PMD.resp / 2, sigma = SK_PMD.noise * Math.sqrt(SK_PMD.bw), ber = labPam4Ber(1, SK_PMD.isi, sigma / current);
  return { oma, current, sigma, ber, lost: skFrameLoss(ber, true) };
});
// A waveform with raised-cosine pulses, for the eyes. Levels run from -1 to 1.
function skWave(levels, sigma, isi = [], n = 420) {
  const r = labRandom(3), a = Float64Array.from({ length: n }, () => Math.floor(r() * levels) / (levels - 1) * 2 - 1), hiss = labNormals(n * 2, 9), v = new Float64Array(n * LAB_OSR);
  const b = a.map((x, k) => x + (isi.length ? isi[0] * (a[k + 1] || 0) + isi[1] * (a[k - 1] || 0) + isi[2] * (a[k - 2] || 0) : 0));
  for (let i = 0; i < v.length; i++) {
    const t = i / LAB_OSR, k = Math.floor(t), w = (1 - Math.cos(Math.PI * (t - k))) / 2, u = 2 * t, j = Math.floor(u), c = (1 - Math.cos(Math.PI * (u - j))) / 2;
    v[i] = b[k] * (1 - w) + (b[k + 1] ?? b[k]) * w + sigma * (hiss[j] * (1 - c) + (hiss[j + 1] ?? 0) * c) / Math.hypot(1 - c, c);
  }
  return v;
}

// Everything between posting the write and the last byte landing. The fixed times are typical ones.
const SK_DELAYS = [["Post the work request", 250e-9], ["Read GPU memory over PCIe", SK_WAIT], ["Two NIC pipelines", 300e-9], ["Codes: fill, then decode", 100e-9], ["Two module DSPs", 120e-9], ["Fiber", 0], ["Write GPU memory over PCIe", 350e-9]];
const skWholeTrip = labMemo(({ gen, reads, mtu, msg, loss, metres }) => {
  const bus = skBus({ gen, mps: 256, reads }).rate * 8, { good } = skWire(msg, mtu), rate = Math.min(bus, good), light = skPmd({ loss });
  const parts = SK_DELAYS.map(([name, t]) => [name, name === "Fiber" ? metres * 1.468 / 299792458 : t]), delay = parts.reduce((s, p) => s + p[1], 0), move = msg * 8 / rate;
  return { bus, good, rate, light, parts, delay, move, time: delay + move, share: move / (delay + move) };
});

const skLink = ({ gen, reads, mtu, msg, loss, metres }) => ({ gen, reads, mtu, msg, loss, metres });

// ---------------- pictures ----------------
const skGb = (x, digits = 0) => `${(x / 1e9).toFixed(digits)} Gb/s`, skGB = x => `${(x / 1e9).toFixed(1)} GB/s`, skInt = x => Math.round(x).toLocaleString("en-US"), skTexInt = x => skInt(x).replace(/,/g, "{,}");
const skSize = b => b < 1024 ? `${b} B` : b < 1 << 20 ? `${b / 1024} KB` : `${b / (1 << 20)} MB`;
const skTime = t => t < 1e-6 ? `${(t * 1e9).toFixed(0)} ns` : t < 1e-3 ? `${(t * 1e6).toFixed(1)} µs` : t < 1 ? `${(t * 1e3).toFixed(1)} ms` : `${t.toFixed(1)} s`;
const skErr = x => x < 1e-30 ? "practically 0" : x < 1e-15 ? `10${labSup(Math.round(Math.log10(x)))}` : labErr(x);
// Draw into an <svg> at its own size.
function skSvg(svg, draw) {
  const W = Math.max(300, svg.clientWidth), H = Math.max(180, svg.clientHeight);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = draw(W, H);
}
const skBox = (x, y, w, h, k, extra = "") => `<rect class="sk-box lk-${k} ${extra}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(.5, w).toFixed(1)}" height="${h.toFixed(1)}"/>`;
const skText = (x, y, text, anchor = "start", k = "") => `<text${k ? ` class="${k}"` : ""} x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}">${text}</text>`;
// Horizontal bars: [{ name, value, text, k }], with a line at `mark`.
const skBars = (svg, rows, { max, mark, note = "" }) => skSvg(svg, (W, H) => {
  const left = Math.min(190, W * .38), wide = W - left - 96, h = (H - 30) / rows.length, X = v => left + v / max * wide;
  return rows.map((r, i) => skText(left - 10, 14 + h * (i + .5) + 4, r.name, "end") + skBox(left, 14 + h * i + h * .16, X(r.value) - left, h * .68, r.k, "sk-full") + (mark ? skText(X(r.value) - 10, 14 + h * (i + .5) + 4, r.text, "end", "sk-here") : skText(X(r.value) + 8, 14 + h * (i + .5) + 4, r.text))).join("")
    + (mark ? `<path class="lk-mark lk-ok" d="M${X(mark).toFixed(1)} 12V${H - 16}"/>` + skText(X(mark), H - 3, note, "middle", "lk-t-ok") : "");
});
// Lines of monospaced text. rows: [label, [[colour, text], ...]]. Cut to the width.
const skPrint = (svg, rows) => skSvg(svg, (W, H) => {
  const chars = Math.floor((W - 12) / 7.3), step = Math.min(22, (H - 4) / rows.length);
  return rows.map((row, i) => {
    let left = chars;
    const parts = row.map(([k, t]) => { const cut = t.slice(0, Math.max(0, left)); left -= t.length; return `<tspan class="lk-t-${k}">${cut}</tspan>`; }).join("");
    return `<text class="sk-mono" x="6" y="${(i * step + 14).toFixed(1)}" xml:space="preserve">${parts}</text>`;
  }).join("");
});

// The bytes of block i of the first packet, each in the colour of what it holds.
function skColours(tx, i) {
  const b = tx.blocks[i], end = tx.frames[0].length, first = b.data ? 0 : 1;
  return Array.from(b.bytes, (x, j) => {
    const at = i * 8 + j - (b.data || i === 0 ? 0 : 1);      // place in the frame
    return [j < first || b.frame !== 0 || at < 8 || at >= end ? "c" : at < 78 ? "b" : at < end - 8 ? "a" : "d", x.toString(16).padStart(2, "0")];
  });
}

// ---------------- the layers ----------------
// name, what its peer on the other side understands, unit, rate, what it knows, does not know, and does on the way up
const SK_LAYERS = [
  { name: "GPU memory (HBM)", peer: "tensor", unit: "Addresses and values", rate: "about 3 TB/s", knows: "A virtual address and a length. The GPU's memory controllers hash neighbouring lines onto different HBM channels, so one tensor is read from all of them at once.", blind: "It has no idea that a network exists.", up: "The bytes land at the address that the packet named. The GPU may use them once the NIC reports that the write is complete." },
  { name: "PCIe and DMA", peer: "completions", unit: "Transaction packets of 256 bytes", rate: "63 GB/s, Gen5 ×16", knows: "The NIC reads the GPU's memory itself, through an address window on the PCIe bus (GPUDirect RDMA). The CPU never touches the data. Each read returns as completions with a tag.", blind: "It does not know what the bytes are for.", up: "The NIC now writes to GPU memory. PCIe writes are posted: they need no answer, so no round trip limits them." },
  { name: "RDMA transport", peer: "message, PSN", unit: "RoCEv2 packets", rate: "up to 392 Gb/s of payload", knows: "Which memory on the far side the bytes belong to, and a packet sequence number (PSN) for each piece. It can send a lost packet again.", blind: "It does not know the route or the cable.", up: "Checks the sequence number and the end-to-end checksum (ICRC), and uses the remote key to check where the bytes may go." },
  { name: "Ethernet MAC", peer: "frame, FCS", unit: "Frames of bytes", rate: "400 Gb/s", knows: "Where a frame begins and ends, and whether its 32-bit checksum (FCS) is right. If not, it drops the frame in silence.", blind: "It never asks for a frame again. That is the layer above.", up: "Recomputes the FCS over the whole frame and compares." },
  { name: "PCS: 64b/66b", peer: "66-bit blocks", unit: "Blocks of 66 bits", rate: "412.5 Gb/s", knows: "Which blocks carry data and which carry control: start, end, idle. This is the last place on the way down that can tell a packet from a gap.", blind: "Addresses and checksums are just data.", up: "Uses the block types to find where each frame starts and ends." },
  { name: "PCS: scrambler", peer: "257-bit blocks", unit: "A stream of 257-bit blocks", rate: "401.6 Gb/s", knows: "Only the last 58 bits it sent. It makes any data look random, so that the receiver's clock and amplifiers can live with it.", blind: "Packets are gone. Idle time looks like data.", up: "XORs each bit with the ones 39 and 58 before it. Those have already arrived, so no setup is needed." },
  { name: "PCS: RS-FEC", peer: "codewords", unit: "Codewords of 544 ten-bit symbols", rate: "425 Gb/s", knows: "514 symbols of message and 30 of parity. It can repair any 15 wrong symbols in a codeword.", blind: "It does not know what the message means. Data, idles and headers are all just symbols.", up: "Corrects the codewords. After this point the errors of the wire are gone, or the whole block is marked bad." },
  { name: "PCS lanes", peer: "markers", unit: "16 lanes of bits", rate: "16 × 26.5625 Gb/s", knows: "The order of the 16 lanes, and a marker on each so that the far side can find that order again.", blind: "It does not know how many wires or fibers come next.", up: "Finds the markers, delays the early lanes, and puts all 16 in order." },
  { name: "PMA", peer: "PAM4 symbols", unit: "PAM4 symbols", rate: "4 × 53.125 GBd", knows: "Bits and the clock. It interleaves four PCS lanes onto each physical lane, two bits per symbol, and recovers the clock at the far end.", blind: "It does not know which lane is which, or that there is an FEC.", up: "Recovers the clock, decides each PAM4 symbol and hands the bits to their PCS lanes." },
  { name: "PMD", peer: "light", unit: "Optical power", rate: "4 fibers, 1310 nm", knows: "Volts, watts and noise. This is the modulator, the fiber, the photodiode and its amplifier: the part that photonflux simulates.", blind: "Symbols are all it sees. It cannot tell a good one from a bad one.", up: "Turns light into current, and current into voltage." },
];
const skLayer = at => at < 10 ? at : 19 - at;
// The start of the same packet, as each layer holds it.
const skDump = labMemo(({ layer }) => {
  const tx = skSend({ data: "gradients" }), f = tx.frames[0], hex = (a, b) => skHex(f.slice(a, b)), bits = (a, from, n) => a.slice(from, from + n).join("");
  const say = t => [["ref", t]];
  if (layer === 0) return [say("address         float32 gradients"), ...[0, 1, 2, 3, 4].map(r => [["ref", (0x7f3a10000000 + r * 24).toString(16) + "    "], ["a", [...tx.floats.slice(r * 6, r * 6 + 6)].map(x => x.toFixed(5).padStart(9)).join(" ")]]), say("the first one in memory: " + skHex(tx.memory.slice(0, 4)))];
  if (layer === 1) return [say("header (tag)  256 bytes of completion data, then a link CRC"), ...[0, 1, 2, 3].map(r => [["b", `tag ${String(r >> 1).padStart(3)}      `], ["a", skHex(tx.memory.slice(r * 256, r * 256 + 24))], ["ref", " …"], ["d", " LCRC"]])];
  if (layer === 2) return [say("IPv4 / UDP    10.0.0.1 → 10.0.0.2, port 4791"), [["b", hex(22, 50)]], say("BTH           opcode, queue pair, sequence number " + SK_PSN), [["b", hex(50, 62)]], say("RETH          remote address, key, length"), [["b", hex(62, 78)]], [["ref", "payload       "], ["a", hex(78, 96)], ["ref", " …"]]];
  if (layer === 3) return [say("preamble"), [["c", hex(0, 8)]], say("to, from, type"), [["b", hex(8, 22)]], [["ref", "the packet    "], ["b", hex(22, 40)], ["ref", " …"]], [["ref", "FCS           "], ["d", skHex(f.slice(-4))]]];
  if (layer === 4) return [say("header  eight bytes"), ...tx.blocks.slice(0, 5).map((b, i) => [["c", (b.data ? "01" : "10") + "      "], ...skColours(tx, i).map(([k, x]) => [k, x + " "]), ["ref", b.data ? "" : "   start of a packet"]]), [["c", "10      "], ...skColours(tx, 138).map(([k, x]) => [k, x + " "]), ["ref", "   its end, 6 bytes + idle"]]];
  if (layer === 5) return [say("before: header bits, then blocks 0 to 3"), [["c", bits(tx.coded, 0, 5)], ["b", bits(tx.coded, 5, 90)]], [["b", bits(tx.coded, 95, 95)]], say("after the scrambler"), [["ink", bits(tx.scrambled, 0, 95)]], [["ink", bits(tx.scrambled, 95, 95)]]];
  if (layer === 6) return [say("ten-bit symbols, dealt in turn to codewords A and B"), ...[0, 1].flatMap(i => { const c = Array.from(tx.pairs[0][i], x => x.toString(16).padStart(3, "0")); return [[["ink", "AB"[i] + "  " + c.slice(0, 18).join(" ")], ["ref", " …"]], [["ref", "   30 of parity: "], ["d", c.slice(514, 526).join(" ")], ["ref", " …"]]]; })];
  if (layer === 7) return tx.lanes.slice(0, 7).map((l, i) => [["ref", `lane ${i}  `], ["c", "marker "], ["ink", bits(l, 0, 78)]]);
  if (layer === 8) return [say("levels 0 to 3, one digit per symbol"), ...tx.symbols.map((s, i) => [["ref", `lane ${i}  `], ["ink", s.slice(0, 85).join("")]])];
  return null;
});
const skFigStack = { name: "The path", legend: [["ink", "you are here"]], draw(svg, { now: r }) {
  skSvg(svg, (W, H) => {
    const h = H / 10.6, w = Math.min(190, W * .33), at = r.o.at;
    const col = far => SK_LAYERS.map((L, i) => {
      const x = far ? W - w - 4 : 4, y = 4 + i * h, on = at === (far ? 19 - i : i);
      return skBox(x, y, w, h * .78, on ? "ink" : i > 3 && i < 8 ? "c" : i > 7 ? "b" : "a", on ? "sk-on" : "") + skText(x + w / 2, y + h * .39 + 4, L.name, "middle", on ? "sk-here" : "");
    }).join("");
    const mid = SK_LAYERS.map((L, i) => { const y = 4 + i * h + h * .39, on = skLayer(at) === i, k = i === 9 ? "b" : on ? "ink" : "ref";
      if (i === 1) return skText(W / 2, y + 4, "local bus", "middle", on ? "lk-t-ink" : "");
      return `<path class="lk-${k}${i === 9 ? "" : " lk-dash"}" style="stroke-width:${i === 9 ? 3 : 1.2}" d="M${w + 8} ${y.toFixed(1)}H${W - w - 8}"/>` + skText(W / 2, y - 5, L.peer, "middle", on ? "lk-t-ink" : ""); }).join("");
    return col(false) + col(true) + mid + skText(4 + w / 2, H - 4, "sending GPU ↓", "middle") + skText(W - 4 - w / 2, H - 4, "receiving GPU ↑", "middle");
  });
} };
const skFigHere = { name: "The same packet, as this layer holds it", legend: [["a", "tensor"], ["b", "headers"], ["c", "coding"], ["d", "check bits"]], draw(svg, { now: r }) {
  const rows = skDump({ layer: skLayer(r.o.at) });
  if (rows) return skPrint(svg, rows);
  const { symbols } = skSend({ data: "gradients" }), at = [];
  for (let i = 0; i < 40; i++) for (const t of [.15, .85]) at.push([i + t, .3 + symbols[0][i] / 3]);
  labPlot(svg, { x: { from: 0, to: 40, name: "Time (symbols of 18.8 ps)" }, y: { from: 0, to: 1.5, name: "Power (mW)" }, lines: [{ at, k: "b", wide: true }] });
} };

const skFigBus = { name: "How much the bus delivers", legend: [["a", "with this bus"], ["ink", "now"], ["ok", "needed"]], draw(svg, { now: r }) {
  const b = r.bus, max = 70;
  labPlot(svg, { x: { from: 0, to: 270, name: "Reads in flight" }, y: { from: 0, to: max, name: "GPU memory read (GB/s)" }, marks: [{ y: 50, k: "ok", text: "400 Gb/s" }, { y: b.pipe / 1e9, text: "the bus itself" }],
    lines: [{ at: labRange(0, 270, 200).map(n => [n, skBus({ ...r.o, reads: n }).rate / 1e9]), k: "a", wide: true }], dots: [{ x: r.o.reads, y: b.rate / 1e9, k: "ink", r: 6 }] });
} };
const skFigPipes = { name: "Pipes along the way, in one direction", draw(svg, { now: r }) {
  const rows = [["HBM", 3350, "a"], ["This PCIe ×16 bus", r.bus.pipe / 1e9, "b"], ["What the reads ask for", r.bus.ask / 1e9, "c"], ["400G Ethernet", 50, "ok"]];
  skSvg(svg, (W, H) => {               // a logarithmic scale, 10 GB/s to 10 TB/s
    const left = Math.min(170, W * .38), X = v => left + Math.log10(v / 5) / 3 * (W - left - 90), h = (H - 8) / 4;
    return rows.map(([n, v, k], i) => skText(left - 10, h * (i + .5) + 8, n, "end") + skBox(left, h * i + h * .2 + 4, X(v) - left, h * .6, k, "sk-full") + skText(X(v) + 8, h * (i + .5) + 8, v > 1000 ? "3.35 TB/s" : `${v.toFixed(0)} GB/s`)).join("");
  });
}, legend: [["ref", "logarithmic scale"]] };

const skFigPacket = { name: "One packet on the wire, to scale", legend: [["a", "payload"], ["b", "headers"], ["d", "checks"], ["c", "preamble and gap"]], draw(svg, { now: r }) {
  const pay = Math.min(r.o.mtu, r.o.msg), parts = SK_HEADS.map(([n, b]) => [n, n === "payload" ? pay : b, n === "payload" ? "a" : n === "preamble" ? "c" : n === "ICRC" || n === "FCS" ? "d" : "b"]).concat([["gap", 12, "c"]]), sum = parts.reduce((s, p) => s + p[1], 0);
  skSvg(svg, (W, H) => {
    let x = 4;
    const w = W - 8, y = 20, h = Math.max(24, H * .22), top = parts.map(([n, b, k]) => { const s = skBox(x, y, b / sum * w, h, k, "sk-full"); x += b / sum * w; return s; }).join("");
    const heads = parts.filter(p => p[0] !== "payload"), cell = w / heads.length, y2 = y + h + 44;
    return skText(4, 13, `${skInt(sum)} bytes, ${labFloor(pay / sum * 100, 1)}% of them payload`) + top + skText(4, y2 - 12, "Everything that is not payload, enlarged:")
      + heads.map(([n, b, k], i) => skBox(4 + i * cell, y2, cell - 4, h, k, "sk-full") + skText(4 + i * cell + cell / 2 - 2, y2 + h + 15, n, "middle") + skText(4 + i * cell + cell / 2 - 2, y2 + h + 30, `${b} B`, "middle")).join("");
  });
} };
const SK_MTUS = [256, 512, 1024, 2048, 4096], SK_SIZES = Array.from({ length: 17 }, (_, i) => 64 * 2 ** i);
const skFigGood = { name: "Payload rate by message size", legend: [["a", "this packet size"], ["ref", "other packet sizes"], ["ok", "target"]], draw(svg, { now: r }) {
  labPlot(svg, { x: { from: 64, to: 4194304, log: true, ticks: [[64, "64 B"], [1024, "1 KB"], [16384, "16 KB"], [262144, "256 KB"], [4194304, "4 MB"]], name: "Message size" }, y: { from: 0, to: 400, name: "Payload (Gb/s)" },
    marks: [{ y: 390, k: "ok" }], lines: SK_MTUS.map(m => ({ at: SK_SIZES.map(s => [s, skWire(s, m).good / 1e9]), k: m === r.o.mtu ? "a" : "ref", wide: m === r.o.mtu, thin: m !== r.o.mtu })), dots: [{ x: r.o.msg, y: skWire(r.o.msg, r.o.mtu).good / 1e9, k: "ink", r: 6 }] });
} };

const skFigBlocks = { name: "The packet's first blocks and its last", legend: [["c", "coding"], ["b", "headers"], ["a", "payload"], ["d", "check bits"]], draw(svg, { now: r }) {
  const tx = skSend({ data: "gradients" }), { blocks } = tx, pick = [0, 1, 2, 9, 10, 137, 138, 139], names = { 0x78: "start", 0xE1: "end, after 6 bytes", 0x1E: "idle" }, code = r.o.code;
  skPrint(svg, pick.map((i, n) => {
    const b = blocks[i], bytes = skColours(tx, i), head = code === "64b66b" ? (b.data ? "01 " : "10 ") : code === "8b10b" ? "" : "   ";
    if (code === "8b10b") return [["ref", `${String(i * 8).padStart(5)}  `], ...bytes.flatMap(x => [x, ["ink", "++ "]])];
    return [["ref", `block ${String(i).padStart(3)}  `], ["c", head], ...bytes.map(([k, x]) => [k, x + " "]), ["ref", b.data ? "" : `   ${names[b.type]}`]];
  }).concat(code === "8b10b" ? [[["ref", "       ++ two extra bits on every byte"]]] : code === "64b66b" ? [[["ref", "           two header bits on every block"]]] : [[["ref", "           one header bit for four blocks of data"]]]));
} };
const skFigStairs = { name: "Rate after each step", legend: [["ok", "four lanes of 53.125 GBd PAM4"]], draw(svg, { now: r }) {
  const [name, x] = SK_CODES[r.o.code], rows = [["MAC", 400, "a"], ...r.o.code === "256b257b" ? [["64b/66b", 412.5, "c"]] : [], [name, 400 * x, "c"], ["RS(544,514) parity", skLine(r.o.code), "d"]];
  skBars(svg, rows.map(([name, value, k]) => ({ name, value, k, text: `${+value.toFixed(2)} Gb/s` })), { max: 540, mark: 425, note: "425 Gb/s" });
} };

const skRuns = bits => { let best = 0, n = 0, last = -1; for (const b of bits) { n = b === last ? n + 1 : 1; last = b; if (n > best) best = n; } return best; };
const skLine2 = labMemo(({ data, scr }) => {
  const tx = skSend({ data }), bits = scr ? tx.scrambled : tx.coded, wander = [];
  let base = 0, worst = 0, ones = 0;
  bits.forEach((b, i) => { ones += b; base += ((b ? 1 : -1) - base) / 1000; worst = Math.max(worst, Math.abs(base)); if (i % 40 === 0) wander.push([i / 1000, base]); });
  let edges = 0;
  for (let i = 1; i < bits.length; i++) edges += bits[i] !== bits[i - 1];
  return { bits, wander, worst, run: skRuns(bits), ones: ones / bits.length, edges: edges / (bits.length - 1) };
});
const skFigBits = { name: "The bits on their way to the FEC, 257 per row", canvas: true, draw(canvas, { now: r }) {
  const c = labCanvas(canvas);
  if (!c) return;
  const { bits } = r.line, rows = Math.floor(bits.length / 257), art = document.createElement("canvas");
  art.width = 257; art.height = rows;
  const g = art.getContext("2d"), img = g.createImageData(257, rows);
  for (let i = 0; i < 257 * rows; i++) { const v = bits[i] ? [110, 203, 245] : [18, 24, 30]; img.data.set([...v, 255], i * 4); }
  g.putImageData(img, 0, 0);
  c.g.imageSmoothingEnabled = false;
  c.g.drawImage(art, 0, 0, c.W, c.H);
}, legend: [["a", "a one"]] };
const skFigWander = { name: "Average level behind an AC-coupled input", legend: [["a", "running average"]], draw(svg, { now: r }) {
  labPlot(svg, { x: { from: 0, to: r.line.bits.length / 1000, name: "Time (thousands of bits)" }, y: { from: -1, to: 1, name: "Average (0 is balanced)" }, marks: [{ y: 0 }], lines: [{ at: r.line.wander, k: "a" }] });
} };
const skFigSpread = { name: "One wrong bit at bit 0, after the descrambler", legend: [["bad", "wrong"]], draw(svg, { now: r }) {
  const tx = skSend({ data: r.o.data }), bent = tx.scrambled.slice(), at = 500;
  let out = [0];
  if (r.o.scr) { bent[at] ^= 1; const clear = skDescramble(bent); out = labRange(0, 69, 70).map(k => Math.round(k)).filter(k => clear[at + k] !== tx.coded[at + k]); }
  labPlot(svg, { x: { from: -5, to: 70, name: "Bits later" }, y: { from: 0, to: 1.4, ticks: [[0, "right"], [1, "wrong"]], name: "" }, stems: [{ at: out.map(k => [k, 1]), k: "bad" }], dots: out.map(k => ({ x: k, y: 1, k: "bad", r: 5, text: String(k) })) });
} };

const skFigHist = { name: "Wrong symbols in one codeword", legend: [["a", "chance"], ["bad", "beyond repair"]], draw(svg, { now: r }) {
  const p = labRange(0, 30, 31).map(k => Math.round(k)).map(k => [k, skErrs(r.o.ber, k)]);
  labPlot(svg, { x: { from: -.7, to: 30.5, name: "Wrong 10-bit symbols out of 544" }, y: { from: 1e-20, to: 2, log: true, ticks: labTens(0, -5, -10, -15, -20), name: "Probability" }, bands: [{ x: [SK_T + .5, 30.5], k: "bad" }],
    stems: [{ at: p.filter(q => q[0] <= SK_T && q[1] > 1e-20), k: "a", base: 1e-20 }, { at: p.filter(q => q[0] > SK_T && q[1] > 1e-20), k: "bad", base: 1e-20 }] });
} };
const SK_BERS = [1e-6, 1e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 2.4e-4, 3e-4, 4e-4, 6e-4, 1e-3, 2e-3], SK_BY_LOSS = { from: 1e-18, to: 1, log: true, ticks: labTens(0, -6, -12, -18), name: "Frames lost" };
const skFigFall = { name: "Frames lost, for the smallest frames", legend: [["d", "with FEC"], ["ref", "without"], ["ok", "allowed"], ["ink", "now"]], draw(svg, { now: r }) {
  const at = fec => labLogRange(1e-6, 5e-3, 120).map(b => [b, skFrameLoss(b, fec)]), y = skFrameLoss(r.o.ber, r.o.fec);
  labPlot(svg, { x: { from: 1e-6, to: 5e-3, log: true, ticks: labTens(-6, -5, -4, -3), name: "Bit error rate from the PMA" }, y: SK_BY_LOSS, marks: [{ y: SK_LOSS_MAX, k: "ok", text: "1.7×10⁻¹²" }],
    lines: [{ at: at(false), k: "ref", wide: !r.o.fec }, { at: at(true), k: "d", wide: r.o.fec }], dots: [{ x: r.o.ber, y: Math.max(2e-18, y), k: "ink", r: 6 }] });
} };

const skFigLanes = { name: "16 lanes, before and after the buffers", legend: [["b", "marker"], ["ok", "in line"], ["bad", "too soon"]], draw(svg, { now: r }) {
  const d = r.desk, max = 200 * SK_NS;
  skSvg(svg, (W, H) => {
    const gap = 26, half = (W - gap - 50) / 2, h = (H - 34) / 16, X = b => b / max * half * .8, k = 48, last = Math.max(...d.found.map(f => f.at)) - 100;
    return skText(k, 12, "as they arrive") + skText(k + half + gap, 12, "after deskew and reordering") + d.found.map((f, j) => {
      const y = 20 + j * h, x = X(f.at - 100), row = f.lane, y2 = 20 + row * h, x2 = X(last - d.off[j]), good = !d.off[j];
      return skText(k - 6, y + h * .36 + 4, f.lane, "end") + skBox(k + x, y, half - x, h * .72, "a") + skBox(k + x, y, 6, h * .72, "b", "sk-full")
        + skBox(k + half + gap + x2, y2, half - x2, h * .72, good ? "ok" : "bad") + skBox(k + half + gap + x2, y2, 6, h * .72, "b", "sk-full");
    }).join("") + skText(k, H - 3, "time →");
  });
} };
const skFigWait = { name: "How long each lane has to wait", legend: [["a", "needed"], ["ink", "buffer"]], draw(svg, { now: r }) {
  const last = Math.max(...r.desk.found.map(f => f.at));
  labPlot(svg, { x: { from: -.7, to: 15.7, name: "Receiver input" }, y: { from: 0, to: 8500, name: "Bits" }, marks: [{ y: r.o.buffer, k: "ink", text: `${skInt(r.o.buffer)} bits` }], stems: [{ at: r.desk.found.map((f, j) => [j, last - f.at]), k: "a" }] });
} };

const skFigMux = { name: "16 PCS lanes onto the physical ones", legend: [["c", "PCS lanes"], ["b", "physical lanes"]], draw(svg, { now: r }) {
  const n = r.o.lanes, each = 16 / n;
  skSvg(svg, (W, H) => {
    const w = Math.min(120, W * .24), x1 = 6 + w, x2 = W - 6 - w * 1.7, Y = (i, k) => 6 + (i + .5) * (H - 12) / k, h = (H - 12) / 16;
    return Array.from({ length: 16 }, (_, i) => `<path class="lk-c lk-thin" d="M${x1} ${Y(i, 16).toFixed(1)}C${(x1 + x2) / 2} ${Y(i, 16).toFixed(1)} ${(x1 + x2) / 2} ${Y(Math.floor(i / each), n).toFixed(1)} ${x2} ${Y(Math.floor(i / each), n).toFixed(1)}"/>` + skBox(6, Y(i, 16) - h * .36, w, h * .72, "c") + skText(6 + w / 2, Y(i, 16) + 4, `${i}`, "middle")).join("")
      + Array.from({ length: n }, (_, i) => skBox(x2, Y(i, n) - Math.min(16, h * .5), w * 1.7, Math.min(32, h), "b") + (n < 16 ? skText(x2 + w * .85, Y(i, n) + 4, `${+(r.pma.baud / 1e9).toFixed(3)} GBd`, "middle") : "")).join("");
  });
} };
const skFigBoard = { name: "Loss of the board", legend: [["a", "loss"], ["ink", "where this signal needs it"]], draw(svg, { now: r }) {
  labPlot(svg, { x: { from: 0, to: 110, name: "Frequency (GHz)" }, y: { from: -56, to: 0, name: "Gain (dB)" }, lines: [{ at: labRange(0, 110, 150).map(f => [f, -skBoard(f * 1e9)]), k: "a", wide: true }], dots: [{ x: r.pma.nyq / 1e9, y: -r.pma.loss, k: "ink", r: 6, text: `${labFloor(r.pma.loss, 1)} dB at ${(r.pma.nyq / 1e9).toFixed(1)} GHz` }] });
} };
const skFigEyeE = { name: "Eye at the slicer", canvas: true, draw(canvas, { now: r }) {
  const p = r.pma, amp = p.gap * (r.o.pam4 ? 3 : 1);
  labDrawEye(canvas, skWave(r.o.pam4 ? 4 : 2, Math.min(3, p.sigma / amp)), 0, [-1.6, 1.6], LAB_INKS.a, [], .12);
} };
const skFigEyeO = { name: "Optical eye at the receiver", canvas: true, draw(canvas, { now: r }) { labDrawEye(canvas, skWave(4, r.pmd.sigma / r.pmd.current, SK_PMD.isi), 0, [-1.5, 1.5], LAB_INKS.b, [], .12); } };
const SK_DB = labRange(0, 12, 25);
const skFigCliff = { name: "Errors by optical loss", legend: [["b", "bits, before FEC"], ["d", "frames, after FEC"], ["ok", "allowed"]], draw(svg, { now: r }) {
  labPlot(svg, { x: { from: 0, to: 12, name: "Loss between the modules (dB)" }, y: { from: 1e-18, to: 1, log: true, ticks: labTens(0, -4, -8, -12, -16), name: "Error rate" }, marks: [{ y: SK_LOSS_MAX, k: "ok" }],
    lines: [{ at: SK_DB.map(l => [l, skPmd({ loss: l }).ber]), k: "b", wide: true }, { at: labRange(0, 12, 97).map(l => [l, skPmd({ loss: l }).lost]), k: "d", wide: true }], dots: [{ x: r.o.loss, y: Math.max(2e-18, r.pmd.ber), k: "b", r: 6 }, { x: r.o.loss, y: Math.max(2e-18, r.pmd.lost), k: "d", r: 6 }] });
} };

const skFigClimb = { name: "What is wrong at each layer, from the light up", legend: [["bad", "wrong"], ["ok", "clean"]], draw(svg, { now: r }) {
  const t = r.trip, rows = [["GPU memory", t.resend, t.resend ? `${t.resend} of 4 packets late` : "every byte right"], ["RDMA transport", t.resend, t.resend ? `asks again from packet ${SK_PSN + t.missing}` : "sequence complete"], ["MAC", t.frames, `${t.frames} ${t.frames === 1 ? "frame" : "frames"} dropped`],
    ["64b/66b decoder", t.blocks, `${t.blocks} blocks`], ["Descrambler", t.spread, `${t.spread} bits`], [r.o.fec ? "After FEC" : "FEC bypassed", t.left, `${t.left} message bits`], ["Into the FEC", Math.max(...t.wrong), `${t.wrong[0]} and ${t.wrong[1]} symbols`], ["PMA", t.bits, `${t.bits} bits`], ["PMD", t.symbols, `${t.symbols} PAM4 symbols`]];
  skSvg(svg, (W, H) => {
    const h = H / rows.length, left = Math.min(140, W * .36), wide = W - left - 180;
    return rows.map(([n, v, text], i) => skText(left - 10, h * (i + .5) + 4, n, "end") + skBox(left, h * i + h * .18, 6 + Math.max(0, wide) * Math.log10(1 + v) / Math.log10(600), h * .64, v ? "bad" : "ok", "sk-full") + skText(left + 14 + Math.max(0, wide) * Math.log10(1 + v) / Math.log10(600), h * (i + .5) + 4, text)).join("");
  });
} };
const skFigResend = { name: "Four packets of one message, and the repair", legend: [["a", "delivered"], ["bad", "lost"], ["ref", "arrived, thrown away"], ["c", "reply"]], draw(svg, { now: r }) {
  const { good, missing, resend } = r.trip;
  skSvg(svg, (W, H) => {
    const top = 26, low = H - 26, n = 4 + resend, x0 = 60, step = (W - x0 - 60) / 10, fly = step * 1.1, line = (x, k, down = true) => `<path class="lk-${k}" d="M${x.toFixed(1)} ${down ? top : low}L${(x + fly).toFixed(1)} ${down ? low : top}"/>`;
    let s = `<path class="lk-grid" d="M${x0 - 10} ${top}H${W - 6}M${x0 - 10} ${low}H${W - 6}"/>` + skText(4, top + 4, "sender") + skText(4, low + 4, "receiver");
    good.forEach((g, i) => { s += line(x0 + i * step, g ? missing >= 0 && i > missing ? "ref" : "a" : "bad") + skText(x0 + i * step, top - 8, SK_PSN + i, "middle"); });
    if (!resend) return s + line(x0 + 3 * step + fly + 8, "c", false) + skText(x0 + 3 * step + fly + 12, low + 18, `ACK ${SK_PSN + 3}`);
    // the first packet out of order gives the gap away
    const next = good.findIndex((g, i) => g && i > missing), ask = next < 0 ? 3 : next, nak = x0 + ask * step + fly + 4, again = nak + fly + 8;
    s += line(nak, "c", false) + skText(nak, low + 18, next < 0 ? "silence: timeout" : `NAK ${SK_PSN + missing}`, "start");
    for (let i = 0; i < resend; i++) s += line(again + i * step, "a") + skText(again + i * step, top - 8, SK_PSN + missing + i, "middle");
    return s;
  });
} };

const skFigDelay = { name: "Time from posting the write to the last byte", draw(svg, { now: r }) {
  const t = r.whole, rows = [...t.parts, ["Move the message", t.move]].map(([name, v], i, a) => ({ name, value: v * 1e6, k: i === a.length - 1 ? "a" : name === "Fiber" ? "b" : "c", text: skTime(v) }));
  skBars(svg, rows, { max: Math.max(...rows.map(x => x.value)) });
}, legend: [["c", "waiting"], ["b", "fiber"], ["a", "moving data"]] };
const skFigUse = { name: "Rate that one message gets, waiting included", legend: [["a", "this link"], ["ref", "the wire's payload rate"], ["ink", "now"]], draw(svg, { now: r }) {
  labPlot(svg, { x: { from: 4096, to: 8388608, log: true, ticks: [[4096, "4 KB"], [65536, "64 KB"], [1048576, "1 MB"], [8388608, "8 MB"]], name: "Message size" }, y: { from: 0, to: 420, name: "Gb/s" }, marks: [{ y: r.whole.rate / 1e9 }],
    lines: [{ at: labRange(12, 23, 60).map(e => { const msg = Math.round(2 ** e), t = skWholeTrip({ ...skLink(r.o), msg }); return [msg, msg * 8 / t.time / 1e9]; }), k: "a", wide: true }], dots: [{ x: r.o.msg, y: r.o.msg * 8 / r.whole.time / 1e9, k: "ink", r: 6 }] });
} };

// ---------------- the lab ----------------
const SK_KNOBS = {
  at: { label: "Where the data is", values: Array.from({ length: 20 }, (_, i) => i), show: v => `${v + 1} of 20` },
  gen: { label: "PCIe generation, ×16", values: [3, 4, 5], show: v => `Gen${v}` },
  mps: { label: "Bytes per PCIe packet", values: [128, 256, 512], show: v => `${v} B` },
  reads: { label: "Reads in flight", values: [16, 32, 64, 96, 128, 256], show: String },
  mtu: { label: "Largest payload per packet", values: SK_MTUS, show: skSize },
  msg: { label: "Message size", values: SK_SIZES, show: skSize },
  code: { label: "Line code", values: Object.keys(SK_CODES), show: v => SK_CODES[v][0] },
  data: { label: "What the GPU sends", values: ["zeros", "gradients"], show: v => v === "zeros" ? "all zeros" : "random gradients" },
  scr: { label: "Scrambler", values: [false, true] },
  fec: { label: "FEC", values: [false, true] },
  ber: { label: "Bit error rate from the PMA", values: SK_BERS, show: labErr },
  skew: { label: "Skew between lanes", values: [0, 20, 50, 100, 140, 180], show: v => `${v} ns` },
  cross: { label: "Fibers crossed", values: [false, true] },
  buffer: { label: "Deskew buffer per lane", values: [256, 512, 1024, 2048, 4096, 5120, 8192], show: v => `${skInt(v)} bits` },
  lanes: { label: "Physical lanes", values: [2, 4, 8, 16], show: String },
  pam4: { label: "PAM4 instead of two levels", values: [false, true] },
  gray: { label: "Gray coding", values: [false, true] },
  loss: { label: "Loss between the modules", values: SK_DB, show: v => `${v.toFixed(1)} dB` },
  hits: { label: "PAM4 symbols hit by noise", values: [0, 1, 4, 10, 20, 30, 40, 60, 100, 160], show: String },
  burst: { label: "All hits in a row", values: [false, true] },
  metres: { label: "Fiber length", values: [2, 10, 50, 100, 200, 500], show: v => `${v} m` },
};
const SK_START = { at: 0, gen: 5, mps: 256, reads: 128, mtu: 4096, msg: 1 << 20, code: "256b257b", data: "gradients", scr: true, fec: true, ber: 1e-5, skew: 50, cross: false, buffer: 5120, lanes: 4, pam4: true, gray: true, loss: 3, hits: 4, burst: false, metres: 50 };
const SK_SPEC = { rate: 385e9, share: .8, time: 50e-6 };
const skRun = labMemo(o => {
  const r = { o };
  labLazy(r, "bus", () => skBus(o));
  labLazy(r, "pack", () => skWire(o.msg, o.mtu));
  labLazy(r, "line", () => skLine2({ data: o.data, scr: o.scr }));
  labLazy(r, "desk", () => skDeskew({ skew: o.skew, buffer: o.buffer, cross: o.cross }));
  labLazy(r, "pma", () => skPma({ lanes: o.lanes, pam4: o.pam4, gray: o.gray }));
  labLazy(r, "pmd", () => skPmd({ loss: o.loss }));
  labLazy(r, "trip", () => skTrip({ data: o.data, hits: o.hits, burst: o.burst, fec: o.fec }));
  labLazy(r, "whole", () => skWholeTrip(skLink(o)));
  return r;
}, 200);
const skWrongs = ber => 425e9 * ber;     // per second
const skSymbolBer = ber => -Math.expm1(10 * Math.log1p(-ber));
const skEvery = lost => {                // how often a frame is lost, at full rate with the smallest frames
  const t = 1 / (400e9 / 8 / 84 * lost);
  return !(t < 3e9) ? "less than one frame in a century" : t > 3e7 ? `one frame every ${skInt(t / 3.156e7)} years` : t > 172800 ? `one frame every ${skInt(t / 86400)} days` : t > 120 ? `one frame every ${skInt(t / 60)} minutes` : t > 1 ? `one frame every ${skInt(t)} seconds` : `${skInt(1 / t)} frames every second`;
};

const SK_CHAPTERS = [
  {
    name: "Map", start: { ...SK_START, at: 0 }, knobs: ["at"],
    text: `GPU A writes a tensor into GPU B's memory over 400 Gb/s Ethernet. On the way the data passes ten layers. Each network layer talks only to its twin on the other side, and treats
      whatever comes from above as plain bits. Follow one packet down, across, and back up.`,
    math({ now: { o } }) {
      const n = skLayer(o.at), L = SK_LAYERS[n];
      return `<p><b>${L.name}</b></p><p>Unit: ${L.unit}</p><p>Rate: ${L.rate}</p><h4>What it knows</h4><p>${L.knows}</p><h4>What it does not know</h4><p>${L.blind}</p>${o.at < 10 ? "" : `<h4>On the way up</h4><p>${L.up}</p>`}`;
    },
    ask: "Take the data all the way to GPU B. Then answer: on the way down, which layer is the last that can tell a packet from a gap?",
    answers: [
      ["The Ethernet MAC", () => "The MAC knows, but it is not the last. How does the receiver find the start of a frame in a stream of bits?"],
      ["The 64b/66b encoder", () => "Right. It writes start and end into its blocks. From the scrambler on, there is only a constant stream of bits, whether or not anybody is sending.", true],
      ["The FEC", () => "The FEC cuts the stream every 5,140 bits, wherever a packet happens to be."],
      ["The PMA", () => "The PMA sees bits and a clock, nothing else."],
    ],
    goal: ({ tried, answered }) => { const there = [...tried].some(r => r.o.at === 19); return [there && answered, there && answered ? "You have been through the whole stack. The PCS, PMA and PMD together are the PHY. The next chapters open the layers one at a time." : ""]; },
    stats: ({ o }) => { const L = SK_LAYERS[skLayer(o.at)], [rate, more = ""] = L.rate.split(", "); return [["Now at", L.name.replace(" (HBM)", ""), o.at < 10 ? "going down, sending GPU" : "going up, receiving GPU"], ["Unit", L.peer, L.unit], ["Rate", rate, more], ["Step", `${o.at + 1} / 20`, ""]]; },
    figs: [skFigStack, skFigHere],
  },
  {
    name: "Memory", start: { ...SK_START, gen: 4, mps: 256, reads: 32 }, knobs: ["gen", "reads", "mps"],
    text: `Software, usually on the CPU, posts a work request: this address, this length, that remote GPU. The network card (NIC) then reads the tensor straight out of GPU memory over PCIe. Every read
      request travels to the GPU, through its L2 cache and memory controllers, and the data comes back about 800 ns later.`,
    math: ({ now: { o, bus } }) => String.raw`<p>The bus. Gen${o.gen} runs 16 lanes at ${SK_BUS[o.gen]} GT/s with 128b/130b coding:</p>
      $$16\cdot${SK_BUS[o.gen]}\cdot\tfrac{128}{130}\cdot\tfrac18=${(bus.raw / 1e9).toFixed(1)}\ \text{GB/s}$$
      <p>Every ${o.mps} bytes carry 20 of framing, header and CRC:</p>
      $$${(bus.raw / 1e9).toFixed(1)}\cdot\frac{${o.mps}}{${o.mps}+20}=${(bus.pipe / 1e9).toFixed(1)}\ \text{GB/s}$$
      <p>The reads. With $N$ requests of ${SK_ASK} bytes in flight and a round trip $t$, Little's law gives</p>
      $$\frac{N\cdot${SK_ASK}\ \text{B}}{t}=\frac{${o.reads}\cdot${SK_ASK}}{800\ \text{ns}}=${(bus.ask / 1e9).toFixed(1)}\ \text{GB/s}$$
      <p>The slower of the two wins. To fill 400 Gb/s,</p>
      $$N\ge\frac{50\ \text{GB/s}\cdot800\ \text{ns}}{512\ \text{B}}\approx79$$`,
    ask: "Read fast enough to feed 400 Gb/s of Ethernet, which is 50 GB/s.",
    goal: ({ now: { bus, o } }) => [bus.rate >= 50e9, bus.rate >= 50e9 ? `${skGB(bus.rate)}. That is less than 2% of what the GPU's own memory can do. Getting data off the chip is the hard part, not reading it.`
      : bus.pipe < 50e9 ? `Gen${o.gen} tops out at ${skGB(bus.pipe)}, however many reads are in flight.` : `The bus could carry ${skGB(bus.pipe)}, but there are too few reads in flight to keep it busy.`],
    stats: ({ bus, o }) => [["Delivered", skGB(bus.rate), skGb(bus.rate * 8)], ["Bus limit", skGB(bus.pipe), `Gen${o.gen} ×16, one direction`], ["Read limit", skGB(bus.ask), `${o.reads} reads in flight`], ["In flight", skSize(o.reads * SK_ASK), "must be held by the NIC"]],
    figs: [skFigPipes, skFigBus],
  },
  {
    name: "Packets", start: { ...SK_START, mtu: 1024, msg: 1024 }, knobs: ["mtu", "msg"],
    text: `The NIC cuts the message into packets. RoCEv2 puts the RDMA headers inside UDP, so that ordinary Ethernet switches can carry them. The first packet names the remote address, its
      key and the length. After that a sequence number is enough. The MAC adds a checksum and keeps a gap between frames.`,
    math({ now: { o, pack } }) {
      const each = (o.msg + pack.packets * SK_EACH + SK_RETH) / pack.packets;
      return String.raw`<p>${SK_EACH} bytes around every payload:</p>
      $$\underbrace{8}_{\text{pre}}+\underbrace{14}_{\text{Eth}}+\underbrace{28}_{\text{IP, UDP}}+\underbrace{12}_{\text{BTH}}+\underbrace{8}_{\text{checks}}+\underbrace{12}_{\text{gap}}$$
      <p>and once per message 16 more, for the address (RETH). A message of $S$ bytes in $n$ packets gets</p>
      $$400\cdot\frac{S}{S+${SK_EACH}n+16}=${(pack.good / 1e9).toFixed(1)}\ \text{Gb/s}$$
      <p>Two checksums, two jobs. The <b>FCS</b> covers one hop, and every router writes a new one. The <b>ICRC</b> goes from NIC to NIC and skips the fields that routers change.</p>
      <p>At this size the NIC handles</p>
      $$\frac{400\ \text{Gb/s}}{8\cdot${skTexInt(each)}\ \text{B}}=${(400e9 / 8 / each / 1e6).toFixed(0)}\ \text{M packets/s}$$`;
    },
    ask: "Deliver at least 390 Gb/s of payload.",
    goal: ({ now: { o, pack } }) => [pack.good >= 390e9, pack.good >= 390e9 ? `${skGb(pack.good, 1)}. Large packets pay the ${SK_EACH} bytes less often. The price is that each lost frame takes ${skSize(o.mtu)} with it.`
      : o.msg < o.mtu ? "The message does not even fill one packet." : `${skGb(pack.good, 1)}. The headers cost too much at this packet size.`],
    stats: ({ o, pack }) => [["Payload rate", skGb(pack.good, 1), "of 400 on the wire"], ["Packets", skInt(pack.packets), `for ${skSize(o.msg)}`], ["Overhead", `${((400e9 / pack.good - 1) * 100).toFixed(1)}%`, "added to the payload"], ["One packet lasts", skTime((Math.min(o.mtu, o.msg) + SK_EACH) * 8 / 400e9), "at 400 Gb/s"]],
    figs: [skFigPacket, skFigGood],
  },
  {
    name: "Blocks", start: { ...SK_START, code: "8b10b" }, knobs: ["code"],
    text: `Now the PHY begins, with the physical coding sublayer (PCS). A wire is never empty: bits flow all the time, so the PCS must mark where frames start, where they end and when the line is
      idle. It spends extra bits on that. The FEC needs its own share later, and four lanes carry 425 Gb/s, no more.`,
    math({ now: { o } }) {
      const [name, x] = SK_CODES[o.code], part = { "8b10b": "10}{8", "64b66b": "66}{64", "256b257b": "257}{256" }[o.code];
      return String.raw`<p>${o.code === "8b10b" ? "8b/10b turns every byte into ten bits. Gigabit Ethernet and early PCIe did this." : o.code === "64b66b" ? "64b/66b puts two bits before every eight bytes: 01 for data, 10 for a block that starts with a type." : "Four 66-bit blocks waste most of their eight header bits. One bit is enough when all four are data. A control block makes room by dropping half of its type."}</p>
      $$\text{${name}}:\quad400\times\tfrac{${part}}=${+(400 * x).toFixed(2)}$$
      <p>The FEC sends 544 symbols for every 514:</p>
      $$${+(400 * x).toFixed(2)}\times\tfrac{544}{514}=${skLine(o.code).toFixed(1)}\ \text{Gb/s}$$
      ${o.code === "256b257b" ? String.raw`<p>The numbers were chosen to fit, since $514=2\cdot257$:</p>$$\frac{257}{256}\cdot\frac{544}{514}=\frac{544}{512}=\frac{17}{16}$$<p>So the symbol clock is a whole multiple of a 156.25 MHz reference:</p>$$\frac{425}{4\cdot2}=53.125=340\times0.15625$$` : ""}
      <p>Every 163,840 blocks of 257 bits, the PCS also inserts alignment markers. It deletes idles to make room, so they add nothing to the rate.</p>`;
    },
    ask: "Find a code that leaves room for the FEC.",
    goal: ({ now: { o } }) => [skLine(o.code) <= 425.001, skLine(o.code) <= 425.001 ? "Exactly 425 Gb/s: 6.25% above the MAC rate, nearly all of it for the FEC. The receiver undoes the steps in reverse and gets back every start, end and idle." : `${skLine(o.code).toFixed(1)} Gb/s does not fit. ${o.code === "8b10b" ? "A quarter of overhead is a lot." : "It is close. Do four blocks really need eight header bits?"}`],
    stats: ({ o }) => [["After coding", `${+(400 * SK_CODES[o.code][1]).toFixed(1)}`, "Gb/s"], ["After FEC", skLine(o.code).toFixed(1), "Gb/s, limit 425"], ["Code overhead", `${((SK_CODES[o.code][1] - 1) * 100).toFixed(1)}%`, SK_CODES[o.code][0]], ["Per lane", (skLine(o.code) / 8).toFixed(2), "GBd, PAM4 on four lanes"]],
    figs: [skFigBlocks, skFigStairs],
  },
  {
    name: "Scramble", start: { ...SK_START, data: "zeros", scr: false }, knobs: ["scr", "data"],
    text: `Tensors are often full of zeros. Sent as they are, the line would sit at one level, and the receiver would lose its clock and its zero line. The PCS XORs every bit with two
      earlier ones. The result looks random, whatever the GPU sends.`,
    math: ({ now: { o, line } }) => String.raw`<p>Each sent bit depends on two sent before it:</p>
      $$s_n=d_n\oplus s_{n-39}\oplus s_{n-58}$$
      <p>The receiver has the same $s$, so it undoes this with no key and no start signal:</p>
      $$d_n=s_n\oplus s_{n-39}\oplus s_{n-58}$$
      <p>In random bits, a run of $k$ equal ones has a chance of about $2^{-k}$ per position. In ${skInt(line.bits.length)} bits you expect a longest run near</p>
      $$\log_2 ${skTexInt(line.bits.length)}\approx${Math.log2(line.bits.length).toFixed(0)}$$
      <p>Measured: ${line.run}.</p>
      <p>${o.scr ? "In the second formula each received bit is used three times. A wrong one does its damage three times." : "Without a scrambler, one wrong bit stays one wrong bit."}</p>`,
    ask: "Make a tensor of zeros safe to send. Then: one bit is received wrong. How many are wrong after the descrambler?",
    answers: [
      ["One", ({ now: { o } }) => o.scr ? "Look at the plot of wrong bits. The bit is used again later." : "That is true with the scrambler off."],
      ["Three", () => "Right: at once, 39 bits later and 58 bits later.", true],
      ["All that follow", () => "The descrambler only looks at received bits, never at its own output. The error leaves after 58 bits."],
    ],
    goal: ({ now: { o, line }, answered }) => { const safe = o.scr && o.data === "zeros"; return [safe && answered, safe && answered ? `The longest run fell from ${skLine2({ data: "zeros", scr: false }).run} bits to ${line.run}, and one wrong bit becomes three: at 0, 39 and 58. So the FEC sits below the scrambler. At the receiver it repairs bits before they multiply.` : o.data !== "zeros" ? "These values are random, but the idle blocks around them are not, so even this needs the scrambler. A tensor of zeros is the hardest case." : ""]; },
    stats: ({ line }) => [["Longest run", `${line.run} bits`, "without a change"], ["Transitions", `${(line.edges * 100).toFixed(0)}%`, "of bits; the clock needs them"], ["Ones", `${(line.ones * 100).toFixed(0)}%`, "of all bits"], ["Worst drift", line.worst.toFixed(2), "of the average; 1 is a stuck line"]],
    figs: [{ ...skFigBits, wide: true }, skFigWander, skFigSpread],
  },
  {
    name: "FEC", start: { ...SK_START, fec: false, ber: 1e-5 }, knobs: ["fec", "ber"],
    text: `A 53 GBd PAM4 lane makes mistakes all the time. Forward error correction (FEC) adds 30 check symbols to every 514, enough to find and repair any 15 wrong ones. It works without
      asking the sender, which would take far longer.`,
    math: ({ now: { o } }) => String.raw`<p>RS(544,514) works on 10-bit symbols. One is wrong if any of its bits is:</p>
      $$p_s=1-(1-p)^{10}=${labTex(skSymbolBer(o.ber))}$$
      <p>That makes ${(544 * skSymbolBer(o.ber)).toFixed(2)} per codeword on average. The decoder fails beyond $t=\tfrac{544-514}2=15$:</p>
      $$\begin{aligned}P_{cw}&=\sum_{k=16}^{544}\tbinom{544}{k}p_s^k(1-p_s)^{544-k}\\&=${labTex(skFail(o.ber))}\end{aligned}$$
      <p>Two codewords are interleaved, and if one fails, both are thrown away. A 64-byte frame is lost with</p>
      $$P_f\approx2.1\,P_{cw}=${labTex(skFrameLoss(o.ber, true))}$$
      <p>Without FEC a single wrong bit is enough:</p>
      $$P_f=${labTex(skFrameLoss(o.ber, false))}$$
      <p>A pair fills in $10{,}880/425=25.6$ ns. That wait is the price in latency.</p>`,
    ask: "802.3 allows a frame loss of 1.7×10⁻¹². Find the highest bit error rate that still meets it.",
    goal({ now: { o } }) {
      const lost = skFrameLoss(o.ber, o.fec), next = SK_BERS[SK_BERS.indexOf(o.ber) + 1], ok = b => b !== undefined && skFrameLoss(b, true) <= SK_LOSS_MAX * 1.02;   // the limit is a rounded number
      return [o.fec && ok(o.ber) && !ok(next), !o.fec ? `${skErr(lost)} of all frames are lost.` : !ok(o.ber) ? "Too many codewords have more than 15 wrong symbols." : ok(next) ? `Frame loss is ${skErr(lost)}. There is room for more errors.`
        : `${labErr(o.ber)}, the very number in the standard's optical clauses. The line gets ${skInt(skWrongs(o.ber) / 1e6)} million bits wrong every second, and the layers above lose ${skEvery(lost)}. PMD designers aim at this number, not at zero errors.`];
    },
    stats: ({ o }) => [["Bits wrong", skWrongs(o.ber) >= 1e6 ? `${skInt(skWrongs(o.ber) / 1e6)} M/s` : `${skInt(skWrongs(o.ber) / 1e3)} k/s`, "on the line"], ["Symbols wrong", (544 * skSymbolBer(o.ber)).toFixed(2), "per codeword, 15 allowed"], ["Frames lost", skErr(skFrameLoss(o.ber, o.fec)), "allowed: 1.7×10⁻¹²"], ["Added delay", o.fec ? "25.6 ns" : "none", o.fec ? "to fill two codewords, plus decoding" : "without FEC"]],
    figs: [skFigFall, skFigHist],
  },
  {
    name: "Lanes", start: { ...SK_START, skew: 50, cross: false, buffer: 1024 }, knobs: ["skew", "cross", "buffer"],
    text: `The PCS deals its codewords onto 16 PCS lanes, ten bits at a time. No layer below has to deliver them in order, or at the same time: fibers differ in length and
      may be plugged in crossed. A marker on every lane, once every 2,785,280 bits, lets the receiver sort it out.`,
    math: ({ now: { o, desk } }) => String.raw`<p>Each PCS lane runs at $425/16=26.5625$ Gb/s, so a skew of ${o.skew} ns is</p>
      $$${o.skew}\times26.5625=${skTexInt(o.skew * SK_NS)}\ \text{bits}$$
      <p>A marker has 120 bits: 48 that are the same on all lanes, so they are easy to search for, 48 that name the lane, and 24 of padding. The receiver</p>
      <p>1. searches each input for the common part,</p><p>2. reads the lane's name and reorders,</p><p>3. holds early lanes back until the latest one arrives.</p>
      <p>Step 3 takes memory:</p>
      $$16\times${skTexInt(o.buffer)}=${(16 * o.buffer / 1000).toFixed(0)}\ \text{kbit}$$
      <p>Markers come every</p>
      $$\frac{2{,}785{,}280}{26.5625\ \text{Gb/s}}=105\ \mu\text{s}$$
      <p>so a link needs a few hundred microseconds to align.</p>
      <p>Codewords decoded: ${desk.good} of ${desk.words}.</p>`,
    ask: "802.3 allows 180 ns of skew between lanes, from all causes. Survive it with crossed fibers, using the smallest buffer that works.",
    goal({ now: { o, desk } }) {
      const all = desk.good === desk.words, min = SK_KNOBS.buffer.values.find(b => b >= desk.need), hard = o.skew === 180 && o.cross, met = all && hard && o.buffer === min;
      return [met, met ? `All ${desk.words} codewords decode. Crossed fibers cost nothing, because the lanes carry their own names. This is what the layering buys: the layers below may use 16, 8 or 4 wires, in any order, and the PCS does not care.`
        : !all ? `Some lanes would have to wait ${skInt(desk.need)} bits. They leave the buffer too soon, and every codeword is a mix of the wrong symbols.` : hard ? "It works, with more memory than it needs." : `All codewords decode${o.cross ? ", in spite of the crossed fibers" : ""}. Now the full test: 180 ns and crossed fibers.`];
    },
    stats: ({ o, desk }) => [["Skew", `${skInt(desk.need)} bits`, `${o.skew} ns`], ["Buffer", `${skInt(o.buffer)} bits`, `${(16 * o.buffer / 1000).toFixed(0)} kbit in all`], ["Lanes in line", `${desk.off.filter(x => !x).length} / 16`, ""], ["Codewords", `${desk.good} / ${desk.words}`, "decoded"]],
    figs: [skFigLanes, skFigWait],
  },
  {
    name: "Symbols", start: { ...SK_START, lanes: 8, pam4: false, gray: false }, knobs: ["lanes", "pam4", "gray"],
    text: `The physical medium attachment (PMA) turns lanes of bits into symbols with a clock. It takes bits from the PCS lanes in turn, without looking at them. First they cross
      the circuit board, from the NIC to the optical module. This module has room for four lanes.`,
    math: ({ now: { o, pma } }) => String.raw`<p>${o.lanes} lanes with ${o.pam4 ? "2 bits" : "1 bit"} per symbol:</p>
      $$\frac{425}{${o.lanes}\cdot${o.pam4 ? 2 : 1}}=${+(pma.baud / 1e9).toFixed(3)}\ \text{GBd}$$
      <p>The board loses ${pma.loss.toFixed(1)} dB at half of that. ${o.pam4 ? "PAM4 has three eyes, each a third as tall:" : "Two levels use the full height:"}</p>
      $$${o.pam4 ? String.raw`\tfrac13\cdot` : ""}10^{-${pma.loss.toFixed(1)}/20}=${pma.gap.toFixed(3)}$$
      <p>PAM4 pays $20\log_{10}3=9.5$ dB of height to halve the symbol rate. Half the bandwidth also lets in 3 dB less noise, so it is worth it if the board loses more than about 6.5 dB between the two frequencies.</p>
      <p>${!o.pam4 ? "With two levels a wrong symbol is one wrong bit." : o.gray ? "Gray coding: 00, 01, 11, 10. Neighbouring levels differ in one bit, so a slip costs one." : "Counting order: 00, 01, 10, 11. A slip between the middle levels changes both bits, so a slip costs 4/3 bits on average."}</p>
      $$\text{BER}=${pma.ber < 1e-99 ? "0" : labTex(pma.ber)}$$`,
    ask: "Carry everything on four lanes with an error rate below 10⁻⁵, the limit from chip to module.",
    goal: ({ now: { o, pma } }) => { const met = o.lanes <= 4 && pma.ber < SK_AUI; return [met, met ? `${labErr(pma.ber)} at 53.125 GBd. The module recovers these symbols and sends them again as light. It passes their errors on, so this stretch may use only a small part of what the FEC can repair.`
      : o.lanes > 4 ? `The error rate is ${skErr(pma.ber)}, but ${o.lanes} lanes do not fit the module.` : o.lanes === 2 ? "Two lanes need frequencies that the board swallows." : !o.pam4 ? `The board loses ${pma.loss.toFixed(0)} dB at ${(pma.nyq / 1e9).toFixed(0)} GHz.` : `${labErr(pma.ber)}. Very close. How many bits does one slip cost?`]; },
    stats: ({ o, pma }) => [["Symbol rate", `${+(pma.baud / 1e9).toFixed(2)} GBd`, `on ${o.lanes} lanes`], ["Board loss", `${pma.loss.toFixed(1)} dB`, `at ${(pma.nyq / 1e9).toFixed(1)} GHz`], ["Eye height", `${(pma.gap * 100).toFixed(1)}%`, `level to threshold; noise ${(pma.sigma * 100).toFixed(1)}% rms`], ["Bit error rate", skErr(pma.ber), "limit 10⁻⁵"]],
    figs: [skFigMux, skFigBoard, { ...skFigEyeE, wide: true }],
  },
  {
    name: "Light", start: { ...SK_START, loss: 3 }, knobs: ["loss"], edit: true,
    text: `The physical medium dependent sublayer (PMD) is the only layer that touches the fiber. A laser and a modulator turn four voltage levels into four powers. A photodiode and an
      amplifier turn them back. Everything above sees this layer as one number: its bit error rate.`,
    math: ({ now: { pmd, o } }) => String.raw`<p>The outer levels are ${(SK_PMD.oma * 1e3).toFixed(0)} mW apart at the transmitter (OMA). After ${o.loss.toFixed(1)} dB,</p>
      $$\text{OMA}=10^{-${o.loss.toFixed(1)}/10}=${(pmd.oma * 1e3).toFixed(3)}\ \text{mW}$$
      <p>The photodiode makes ${SK_PMD.resp} A/W. From a level to its threshold is a sixth of the swing:</p>
      $$\frac{${SK_PMD.resp}\cdot\text{OMA}}6=${(pmd.current / 3 * 1e6).toFixed(1)}\ \mu\text{A}$$
      <p>against receiver noise of</p>
      $$25\ \tfrac{\text{pA}}{\sqrt{\text{Hz}}}\cdot\sqrt{32\ \text{GHz}}=${(pmd.sigma * 1e6).toFixed(1)}\ \mu\text{A}$$
      <p>Neighbouring symbols close the eye a little more. All of it together:</p>
      $$\text{BER}=${labTex(pmd.ber)}$$
      <p>One dB of light is two dB of electrical signal-to-noise ratio. That is why the curve falls off a cliff.</p>`,
    ask: "How much loss can the link take before it breaks the allowed frame loss of 1.7×10⁻¹²? Find the last setting that works.",
    goal({ now: { o, pmd } }) {
      const next = skPmd({ loss: o.loss + .5 }), ok = pmd.lost <= SK_LOSS_MAX, edge = ok && next.lost > SK_LOSS_MAX;
      return [edge, edge ? `${o.loss.toFixed(1)} dB. The eye looks poor and ${skInt(skWrongs(pmd.ber) / 1e6)} million bits per second are wrong, but the frames are clean. Half a dB more and the link loses ${skEvery(next.lost)}. Links with FEC do not fade, they fall.`
        : ok ? `Clean, with a bit error rate of ${skErr(pmd.ber)}. There is margin left.` : `The FEC is overwhelmed. Lost: ${skEvery(pmd.lost)}.`];
    },
    stats: ({ pmd, o }) => [["Received OMA", `${labSign(10 * Math.log10(pmd.oma * 1e3), 1)} dBm`, `after ${o.loss.toFixed(1)} dB`], ["Bit error rate", skErr(pmd.ber), "limit 2.4×10⁻⁴"], ["Frames lost", skErr(pmd.lost), "after FEC"], ["Bits wrong", skWrongs(pmd.ber) < 1 ? "under 1 /s" : skWrongs(pmd.ber) > 1e6 ? `${skInt(skWrongs(pmd.ber) / 1e6)} M/s` : `${skInt(skWrongs(pmd.ber))} /s`, "before FEC"]],
    figs: [skFigEyeO, skFigCliff],
  },
  {
    name: "Errors", start: { ...SK_START, hits: 4, burst: false, fec: true }, knobs: ["hits", "burst", "fec"],
    text: `Now up again, bit for bit. Four packets of 1,024 bytes cross the link inside eight codewords, and noise hits some PAM4 symbols of the second pair. Each layer repairs what it can.
      What it cannot repair it must report, because the layer above trusts it.`,
    math: ({ now: { o, trip } }) => String.raw`<p>The pair that was hit has ${trip.wrong[0]} and ${trip.wrong[1]} wrong symbols. The limit is 15 in each.</p>
      <p>${o.burst ? `A burst of ${o.hits} PAM4 symbols on one lane is ${2 * o.hits} bits, shared by four PCS lanes. Each PCS lane fills one 10-bit symbol after another, so the damage stays packed into few symbols, and the two codewords split it.` : "Scattered hits are the worst case. Nearly every one ruins a 10-bit symbol of its own."}</p>
      <p>${!o.hits ? "Nothing was hit." : !o.fec ? "Without FEC, wrong bits reach the descrambler and grow by up to three. The MAC's checksum catches them." : trip.frames ? "The decoder knows that it failed, so the PCS marks all 160 blocks of the pair as errors. Every frame that touches them dies." : "The decoder repaired everything. No layer above will ever know."}</p>
      <p>The FCS lets a random error pass with a chance of</p>
      $$2^{-32}=2.3\times10^{-10}$$
      <p>RDMA in its basic form goes back to the first gap and sends everything from there again. With a round trip of 2 µs, that throws away about</p>
      $$400\ \text{Gb/s}\cdot2\ \mu\text{s}=100\ \text{KB}$$`,
    ask: "Keep the FEC on and break the link: make a frame disappear. Then: which layer gets the data back?",
    answers: [
      ["The FEC", () => "It already tried. It cannot repair more than 15 symbols, and it cannot ask for anything."],
      ["The MAC", () => "The MAC only drops the frame. It does not even tell the sender."],
      ["The RDMA transport", ({ now: { trip } }) => trip.missing < 0 ? "Right. Nothing is lost here, so it has nothing to do." : `Right. The receiving NIC sees a gap in the sequence numbers and asks for packet ${SK_PSN + trip.missing}.`, true],
    ],
    goal: ({ now: { o, trip }, answered }) => { const broke = o.fec && trip.frames > 0; return [broke && answered, broke && answered ? `Losing one pair of codewords cost ${trip.frames} frames and ${trip.resend} packets sent again. The GPUs never notice, except for the delay. ${o.burst ? "It took a long burst." : `Now try the same ${o.hits} hits in a row.`}` : broke ? "" : !o.fec ? "The FEC is off. Turn it back on." : o.hits ? `The FEC fixed ${trip.fixed[0]} and ${trip.fixed[1]} symbols. All four packets arrived.` : ""]; },
    stats: ({ trip, o }) => [["Symbols wrong", `${trip.wrong[0]} + ${trip.wrong[1]}`, "in codewords A and B, 15 allowed"], ["FEC", !o.fec ? "off" : trip.lost[SK_HIT] ? "failed" : o.hits ? "repaired" : "idle", ""], ["Frames dropped", `${trip.frames} of 4`, "by the MAC"], ["Sent again", String(trip.resend), "packets"]],
    figs: [skFigClimb, skFigResend],
  },
  {
    name: "Trip", start: { ...SK_START, gen: 4, reads: 64, mtu: 1024, msg: 4096, loss: 9.5, metres: 50 }, knobs: ["gen", "reads", "mtu", "msg", "loss", "metres"],
    text: `Everything at once, from the memory of GPU A to the memory of GPU B, without a switch between them. In a real cluster a training step waits for such transfers, so both the rate
      and the time to the last byte count.`,
    math: ({ now: { o, whole: t } }) => String.raw`<p>The slowest stage sets the rate:</p>
      $$\begin{aligned}\text{PCIe}&=${(t.bus / 1e9).toFixed(0)}\ \text{Gb/s}\\\text{Ethernet}&=${(t.good / 1e9).toFixed(0)}\ \text{Gb/s}\\R&=${(t.rate / 1e9).toFixed(0)}\ \text{Gb/s}\end{aligned}$$
      <p>All the waiting adds up to</p>
      $$t_0=${(t.delay * 1e6).toFixed(2)}\ \mu\text{s}$$
      <p>of which ${o.metres} m of glass is ${skTime(t.parts.find(p => p[0] === "Fiber")[1])}, at 4.9 ns per metre. The message takes</p>
      $$T=t_0+\frac SR=${(t.time * 1e6).toFixed(1)}\ \mu\text{s}$$
      <p>Half of the time is waiting when</p>
      $$S=R\,t_0=${(t.rate * t.delay / 8192).toFixed(0)}\ \text{KB}$$
      <p>The two GPUs see one operation: write these bytes there. The ten layers below stay out of sight.</p>`,
    ask: "Meet all four targets.",
    spec: ({ now: { whole: t } }) => [
      [t.rate >= SK_SPEC.rate, "Payload rate of 385 Gb/s", skGb(t.rate, 1)],
      [t.light.lost <= SK_LOSS_MAX, "Frame loss of 1.7×10⁻¹² or less", skErr(t.light.lost)],
      [t.share >= SK_SPEC.share, "80% of the time moving data", labPct(t.share)],
      [t.time <= SK_SPEC.time, "Last byte within 50 µs", skTime(t.time)],
    ],
    goal({ now: { o, whole: t } }) {
      const ok = t.rate >= SK_SPEC.rate && t.light.lost <= SK_LOSS_MAX && t.share >= SK_SPEC.share && t.time <= SK_SPEC.time;
      return [ok, ok ? `Done: ${skSize(o.msg)} from memory to memory in ${skTime(t.time)}, at ${skGb(t.rate, 0)}. The editor opens the bottom layer of this link, one optical lane with ${o.loss.toFixed(1)} dB of loss.`
        : t.light.lost > SK_LOSS_MAX ? "Too much loss: the FEC cannot keep up." : t.bus < SK_SPEC.rate ? "The NIC cannot get the data out of the GPU fast enough." : t.good < SK_SPEC.rate ? "The headers take too much of the wire." : t.share < SK_SPEC.share ? "The message is so short that most of the time is waiting." : "A message this long takes too long to finish."];
    },
    stats: ({ whole: t }) => [["Payload rate", skGb(t.rate), t.bus < t.good ? "limited by PCIe" : "limited by the wire"], ["Last byte", skTime(t.time), "after posting"], ["Waiting", skTime(t.delay), `${labPct(1 - t.share)} of the time`], ["Frames lost", skErr(t.light.lost), `bit error rate ${skErr(t.light.ber)}`]],
    figs: [skFigDelay, skFigUse],
  },
];
const skStats = s => SK_CHAPTERS[s.chapter].stats(s.now);
// One lane of the PMD for the editor. Its modulator needs 1.25 mW of laser for about 1 mW between the outer levels.
const skDesign = ({ o }) => ({ loss: o.loss, km: .5, laser: SK_PMD.oma * 1.25, noise: SK_PMD.noise, bw: SK_PMD.bw });

function initStackLab(openInEditor) {
  let stage = null;
  return async () => {
    stage ||= labBoard({
      id: "stack-lab", title: "From one GPU's memory to another's", chapters: SK_CHAPTERS, knobs: SK_KNOBS, stats: skStats, run: skRun,
      about: `An RDMA write over RoCEv2 and 400GBASE-DR4 Ethernet, between two GPUs with their own network cards. Packets, checksums, 64b/66b blocks, transcoding, scrambling, the Reed-Solomon code, the PCS lanes and the PAM4 mapping
        are computed bit for bit in your browser, following IEEE 802.3 clause 119. Four packets stand in for a long message. The markers' lane names are made up, and they are sent in front of the codewords instead of inside. The scrambler's start value is random.
        PCIe is modelled by its bandwidth, with 512-byte reads and a fixed 800 ns round trip; flow control and acknowledgements are left out. The delays in the last chapter are typical values, not measurements. The board's loss (${SK_BOARD} dB at
        26.6 GHz) and the noise figures are chosen to be typical, and the receivers are ideal apart from noise and a little interference. Errors from the board are not added to those of the light. The standard plans for about 3 dB of loss between DR4 modules; this link has no transmitter penalty and no margin for aging, so it survives more. Links inside a server or rack, such as NVLink, use other packets but the same kind of layers.`,
      edit: ({ now }) => openInEditor(skDesign(now)),
    });
    stage.open();
  };
}
