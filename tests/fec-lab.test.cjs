const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, open, chapters, run } = require("./board-lab.cjs")("fec");
const knobs = get("FC_KNOBS"), near = (got, want, by, what) => assert.ok(Math.abs(got / want - 1) < by, `${what}: ${got} against ${want}`);

test("the RS codes are those of IEEE 802.3", () => {
  // Table 91-1, from the highest power down. A single 1 at the end of the data leaves the generator itself as parity.
  const parity = n => [...get("fcEncode")([...new Array(513).fill(0), 1], n)].slice(514);
  assert.deepEqual(parity(14), [904, 6, 701, 32, 656, 925, 900, 614, 391, 592, 265, 945, 290, 432]);
  assert.deepEqual(parity(30), [575, 552, 187, 230, 552, 1, 108, 565, 282, 249, 593, 132, 94, 720, 495, 385, 942, 503, 883, 361, 788, 610, 193, 392, 127, 185, 158, 128, 834, 523]);
});

test("the RS decoder fixes t errors anywhere and flags t + 1", () => {
  const trial = get(`(parity, hits, seed) => {
    const n = 514 + parity, rand = labRandom(seed), flips = new Array(n).fill(0);
    for (let k = 0; k < hits;) { const i = rand() * n | 0; if (!flips[i]) { flips[i] = 1 + (rand() * 1023 | 0); k++; } }
    const r = fcTry(parity, flips); return [r.ok, r.left];
  }`);
  for (let seed = 1; seed <= 25; seed++) for (const [parity, t] of [[14, 7], [30, 15]]) {
    assert.deepEqual([...trial(parity, 1 + seed % t, seed)], [true, 0]);
    assert.deepEqual([...trial(parity, t, seed)], [true, 0]);
    assert.deepEqual([...trial(parity, t + 1, seed)], [false, t + 1]);
  }
});

test("burst sums match counted errors, with a real DFE and precoder", () => {
  // Too few words are lost at useful SNRs, so count at a low one, with codes that can fix less or more.
  const count = get(`(snr, tap, depth, precode, t, words) => {
    const n = 544, { slip, out } = fcSend({ snr, tap }, n * 5 * words, 11), bad = precode ? out : slip, hits = new Uint16Array(words);
    for (let s = 0; s < n * words; s++) {
      const w = Math.floor(s / n / depth) * depth + s % depth;
      if (bad[5 * s] || bad[5 * s + 1] || bad[5 * s + 2] || bad[5 * s + 3] || bad[5 * s + 4]) hits[w]++;
    }
    return hits.filter(h => h > t).length / words;
  }`), words = 1000;
  for (const [tap, depth, precode, t] of [[0, 1, false, 9], [1, 1, false, 13], [1, 1, true, 9], [1, 4, false, 18], [.5, 2, false, 9], [1, 2, true, 11]]) {
    const want = get("fcBurst")({ snr: 16, tap, depth, precode }, 544, t).lost, got = count(16, tap, depth, precode, t, words);
    assert.ok(want > .02 && want < .9, `${tap}, ${depth}, ${precode} is worth counting: ${want}`);
    assert.ok(Math.abs(got - want) < 4 * Math.sqrt(want * (1 - want) / words) + .05 * want, `tap ${tap}, ${depth} words, precoder ${precode}: counted ${got}, computed ${want}`);
  }
  // without a DFE the chain is the plain binomial sum
  const plain = get("fcBurst({ snr: 18, tap: 0, depth: 1, precode: false })");
  near(plain.lost, get("fcLost")(544, 15, 1 - (1 - plain.first) ** 5), .001, "random errors");
});

test("bursts lose far more words than random errors at the same rate", () => {
  const at = o => run({ ...chapters[6].start, tap: 1, ...o }).burst, { lost, ber } = at({}), random = get("fcRs")("kp4", ber);
  assert.ok(random < 1e-10 && lost > 1e3 * random, `${lost} against ${random}`);
  assert.ok(at({ depth: 2 }).lost > 1e-12 && at({ precode: true }).lost > 1e-12 && at({ depth: 2, precode: true }).lost < 1e-12);
});

test("the limits are the known ones", () => {
  near(get("fcKp"), 2.4e-4, .03, "RS(544,514)");
  near(get("fcGain")(2e-2, 111 / 128), 11.1, .01, "published gain of oFEC [dB]");
  // Shannon for bits at rate 1/2: 11% wrong, a textbook value
  near(get("fcShannon")(.5, false), get("fcGain")(.11003, .5), .001, "bits, rate 1/2");
  // and 0.187 dB of Eb/N0 for a two-level signal decoded from its samples
  near(20 * Math.log10(get("fcArg")(1e-15)) - 10 * Math.log10(2) - get("fcShannon")(.5, true), .187, .1, "samples, rate 1/2");
});

test("soft decoding needs the SNR that the last chapter assumes", () => {
  const at = snr => get("fcInner")({ snr, soft: 4, words: 24000 }).symbol, cap = get("FC_OUTER"), { needs } = get("FC_CODES.inner");
  assert.ok(at(needs + .1) < cap && at(needs - .2) > cap, `${at(needs + .1)}, ${at(needs - .2)} around ${cap}`);
  near(get("fcInner")({ snr: 15, soft: 0, words: 24000 }).raw, get("fcPam")(15), .03, "errors before correction");
});

test("Chase decoding keeps the cheapest word it can reach", () => {
  // Try every subset of the six weakest bits with any one more bit, or none, and check each against the code itself.
  const both = get(`seed => {
    const rand = labRandom(seed), trust = Float64Array.from({ length: 128 }, rand), wrong = new Uint8Array(128);
    for (let k = 0; k < 4; k++) wrong[rand() * 128 | 0] = 1;
    const weak = [...trust.keys()].sort((a, b) => trust[a] - trust[b]).slice(0, 6);
    const valid = w => { let s = 0, odd = 0; for (let i = 0; i < 128; i++) if (w[i]) { s ^= i; odd ^= 1; } return !s && !odd; };
    const cost = w => { let s = 0; for (let i = 0; i < 128; i++) if (w[i] !== wrong[i]) s += trust[i]; return s; };
    let best = Infinity;
    for (let m = 0; m < 64; m++) for (let extra = -1; extra < 128; extra++) {
      const w = wrong.slice();
      weak.forEach((i, k) => { w[i] ^= m >> k & 1; });
      if (extra >= 0) w[extra] ^= 1;
      if (valid(w)) best = Math.min(best, cost(w));
    }
    const out = fcChase(wrong, trust, 6);
    return [valid(out), cost(out), best];
  }`);
  for (let seed = 1; seed <= 40; seed++) { const [valid, got, best] = both(seed); assert.ok(valid && Math.abs(got - best) < 1e-9, `seed ${seed}: ${got}, ${best}`); }
});

// Settings that finish a chapter, over every slider position. `tried` holds what else the goal wants to have seen.
function met(i, seen = []) {
  const c = chapters[i], out = [];
  const walk = (names, o) => {
    if (names.length) { for (const v of knobs[names[0]].values) walk(names.slice(1), { ...o, [names[0]]: v }); return; }
    const now = run(o);
    if (c.goal({ now, tried: new Set([run(c.start), ...seen.map(v => run({ ...c.start, ...v })), now]) })[0]) out.push(c.knobs.map(k => o[k]));
  };
  walk(c.knobs, c.start);
  return JSON.parse(JSON.stringify(out));
}
test("only the right settings finish a chapter", () => {
  assert.deepEqual(met(0), [[7]]);
  assert.deepEqual(met(1), [["extended", 2]]);
  assert.deepEqual(met(2, [{ rs: "kp4", hits: 15 }]), [["kp4", 16]]);
  assert.deepEqual(met(3, [{ bursts: 1, length: 141 }]), [[8, 2], [16, 1]]);          // two bits on a border hit two symbols
  assert.deepEqual(met(4), [["kp4", 17.7]]);
  assert.deepEqual(met(5), [[30, 18], [30, 20], [30, 25], [30, 30]]);
  assert.deepEqual(met(6), [[1, 2, true]]);
  assert.deepEqual(met(7, [{ shape: 40, passes: 4 }]), [["square", 10]]);
  assert.deepEqual(met(8), [[15.25, 3]]);
});
test("each link has one code that works", () => {
  const works = Object.keys(get("FC_JOBS")).map(job => Object.keys(get("FC_CODES")).filter(code => get("fcMatch")(job, code).ok.every(Boolean)));
  assert.deepEqual(works, [["kr4"], ["kp4x4"], ["inner"], ["ofec"]]);
});

test("a design reaches the circuit", () => {
  const { ADC1, RXFFE1, CH1 } = open("fec", get("fcDesign")(run({ ...chapters[9].start, job: "fiber", pick: "inner" }))).instances;
  near(ADC1.settings.noise_rms, .0614, .01, "noise");
  assert.deepEqual([CH1.settings.loss_db, RXFFE1.settings.n_taps], [0, 5]);
});
