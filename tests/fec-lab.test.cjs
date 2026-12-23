const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, open, chapters, run } = require("./board-lab.cjs")("fec");
const knobs = get("FC_KNOBS"), near = (got, want, by, what) => assert.ok(Math.abs(got / want - 1) < by, `${what}: ${got} against ${want}`);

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
  const at = o => run({ ...chapters[4].start, tap: 1, ...o }).burst, { lost, ber } = at({}), random = get("fcRs")("kp4", ber);
  assert.ok(random < 1e-10 && lost > 1e3 * random, `${lost} against ${random}`);
  assert.ok(at({ depth: 2 }).lost > 1e-12 && at({ precode: true }).lost > 1e-12 && at({ depth: 2, precode: true }).lost < 1e-12);
});

test("the precoder example in the text is right", () => {
  const sent = [1, 2, 1, 2, 0], decided = [1, 3, 0, 3, 0], sums = c => c.map((x, k) => (x + (c[k - 1] || 0)) % 4);
  assert.deepEqual([sums(sent), sums(decided)], [[1, 3, 3, 3, 2], [1, 0, 3, 3, 3]]);
});

test("the math of 15 repairs", () => {
  near(get("fcKp"), 2.4e-4, .03, "RS(544,514)");
  // smallest t for one lost word in 10^12, from scipy's binom.sf(t, 514 + 2t, 1 - (1 - p)^10)
  for (const [ber, t] of [[1e-5, 6], [4e-5, 9], [1e-4, 11], [2e-4, 14], [3e-4, 17], [1e-3, 29]]) assert.ok(get("fcDrop")(t, ber) <= 1e-12 && get("fcDrop")(t - 1, ber) > 1e-12, `${t} at ${ber}`);
  // the published clock multiples, and no others are whole
  assert.deepEqual([7, 15, 23, 31].map(t => get("fcTimes")(t)), [165, 170, 175, 180]);
  assert.deepEqual([...get("FC_KNOBS.fix.values")].filter(t => Number.isInteger(get("fcTimes")(t))), [7, 15, 23, 31]);
  // the text: every link between the limits of 7 and 15 repairs ends at 15
  for (const ber of [get("fcKr") * 1.01, get("fcKp") * .99]) assert.equal([7, 15, 23, 31].find(t => get("fcDrop")(t, ber) <= 1e-12), 15);
});

// Settings that finish a chapter, over every slider position. `tried` holds what else the goal wants to have seen.
function met(i, seen = []) {
  const c = chapters[i], out = [];
  const walk = (names, o) => {
    if (names.length) { for (const v of knobs[names[0]].values) walk(names.slice(1), { ...o, [names[0]]: v }); return; }
    const now = run(o);
    if (c.goal({ now, tried: new Set([run(c.start), ...seen.map(v => run({ ...c.start, ...v })), now]), answered: true })[0]) out.push(c.knobs.map(k => o[k]));
  };
  walk(c.knobs, c.start);
  return JSON.parse(JSON.stringify(out));
}
test("only the right settings finish a chapter", () => {
  assert.deepEqual(met(0), [[17.2, "kp4"]]);
  assert.deepEqual([met(1), met(2)], [[[14]], [[15]]]);
  assert.deepEqual(met(3), [[30, 18], [30, 20], [30, 25], [30, 30]]);
  assert.deepEqual(met(4), [[1, 4]]);
  assert.deepEqual(met(5), [[2, true]]);
  assert.deepEqual(met(6, [{ shape: 40, passes: 4 }]), [["square", 10]]);
});
test("each link has one code that works", () => {
  const works = Object.keys(get("FC_JOBS")).map(job => Object.keys(get("FC_CODES")).filter(code => get("fcMatch")(job, code).ok.every(Boolean)));
  assert.deepEqual(works, [["kr4"], ["kp4x4"], ["kp4"], ["ofec"]]);
});

test("a design reaches the circuit", () => {
  const { ADC1, RXFFE1, CH1 } = open("fec", get("fcDesign")(run({ ...chapters[7].start, job: "fiber", pick: "kp4" }))).instances;
  near(ADC1.settings.noise_rms, .0466, .01, "noise");
  assert.deepEqual([CH1.settings.loss_db, RXFFE1.settings.n_taps], [0, 5]);
});
