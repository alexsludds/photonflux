const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, open, chapters, run } = require("./board-lab.cjs")("lc");

const LC = get(`({ lcWord, lcOnes, lcEncode, lcLine, lcLongest, lcSum, lcKey, lcScramble, lcDescramble, lcPayload, lcWave, lcCoupled, lcDroop, lcDensity, lcFeedback, lcPamBer, lcWrong, lcCount,
  LC_CODES, LC_TAPS, LC_START, LC_KNOBS, LC_RATE, lcDesign, lcChecks, labFft, labRandom, labNormals, lcSinc })`);
const near = (a, b, tol, what = "") => assert.ok(Math.abs(a - b) <= tol, `${what} ${a} is not within ${tol} of ${b}`);

test("8b/10b words are the standard's, can be decoded, and stay balanced", () => {
  // published words: D0.0, D21.5, D3.7, D11.7, D17.7 (the last two with the alternate ending)
  for (const [byte, rd, word] of [[0x00, -1, "1001110100"], [0x00, 1, "0110001011"], [0xB5, -1, "1010101010"], [0xE3, -1, "1100011110"], [0xEB, 1, "1101001000"], [0xF1, -1, "1000110111"], [0x4A, -1, "0101010101"]])
    assert.equal(LC.lcWord(byte, rd).word, word);
  const decode = new Map();
  for (let byte = 0; byte < 256; byte++) for (const rd of [-1, 1]) {
    const w = LC.lcWord(byte, rd), lean = 2 * LC.lcOnes(w.word) - 10;
    assert.ok(lean === 0 ? w.rd === rd : lean === -2 * rd && w.rd === -rd, `${byte} at ${rd}`);
    assert.ok(!decode.has(w.word) || decode.get(w.word) === byte, `${w.word} means two bytes`);
    decode.set(w.word, byte);
  }
  // every pair of bytes from both disparities. A run of six cannot reach across a whole word.
  for (const rd of [-1, 1]) for (let a = 0; a < 256; a++) for (let b = 0; b < 256; b++) {
    const u = LC.lcWord(a, rd), v = LC.lcWord(b, u.rd);
    assert.doesNotMatch(u.word + v.word, /0{6}|1{6}/, `${a}, ${b}`);
  }
  const line = LC.lcLine({ data: "random", code: "b8", order: 0, n: 200000 });
  let lo = 0, hi = 0;
  for (const s of LC.lcSum(line)) { lo = Math.min(lo, s); hi = Math.max(hi, s); }
  assert.ok(hi - lo <= 6, `the running sum spans ${hi - lo}`);
});

test("scramblers undo themselves, and their registers visit every state", () => {
  const sent = LC.lcPayload({ data: "text", n: 4096 });
  for (const order of Object.keys(LC.LC_TAPS).map(Number)) {
    const back = LC.lcDescramble(LC.lcScramble(sent, order), order);
    assert.deepEqual(Array.from(back.slice(order)), Array.from(sent.slice(order)), `order ${order}`);
    if (order > 15) continue;
    const N = 2 ** order - 1, key = LC.lcKey(order, N + order), seen = new Set();
    let state = 0;
    for (let k = 0; k < N + order - 1; k++) { state = (state << 1 | key[k]) & N; if (k >= order - 1) seen.add(state); }
    assert.equal(seen.size, N, `order ${order}`);
  }
  assert.deepEqual([...LC.lcWrong({ side: false, late: false })], [60, 99, 118]);
  assert.deepEqual([...LC.lcWrong({ side: true, late: false })], [60]);
  assert.ok(LC.lcWrong({ side: false, late: true }).at(-1) < 58);
  assert.ok(LC.lcWrong({ side: true, late: true }).at(-1) > 200);
});

test("every code keeps its promise about runs, with hostile data too", () => {
  for (const [code, { cost, run: most }] of Object.entries(LC.LC_CODES)) {
    if (code === "raw") continue;
    for (const byte of [0, 255, 0x55, 7, 0xF1, "random", "text"]) {
      const line = LC.lcLine({ data: byte, code, order: 0, n: 20000 });
      assert.equal(line.length, 20000);
      assert.ok(LC.lcLongest(line) <= most, `${code}, ${byte}`);
    }
    near(LC.lcEncode(new Uint8Array(6400), code).length / 6400, cost, 1e-12, code);
  }
});

test("the tones and spectra in the text are those of the bits", () => {
  // a tone's share of the power, from the sequence itself
  for (const order of [7, 9, 11]) {
    const N = 2 ** order - 1, key = LC.lcKey(order, N);
    for (const k of [1, 5, 40]) {
      let re = 0, im = 0;
      key.forEach((b, i) => { re += (2 * b - 1) * Math.cos(2 * Math.PI * k * i / N); im += (2 * b - 1) * Math.sin(2 * Math.PI * k * i / N); });
      near((re * re + im * im) / N / N / ((N + 1) / N / N), 1, 1e-6, `order ${order}, tone ${k}`);
    }
    near(run({ ...LC.LC_START, order }).tone, (N + 1) / N / N, 1e-12);
  }
  // averaged power of coded random bits as a staircase, in bands, against the formulas
  for (const man of [false, true]) {
    const S = 8, M = 4096, code = man ? "man" : "raw", per = man ? S / 2 : S, line = LC.lcLine({ data: "random", code, order: 0, n: 1 << 17 }), power = new Float64Array(M / 2), parts = Math.floor(line.length * per / M);
    for (let p = 0; p < parts; p++) {
      const re = Float64Array.from({ length: M }, (_, i) => 2 * line[Math.floor((p * M + i) / per)] - 1), im = new Float64Array(M);
      LC.labFft(re, im);
      for (let k = 0; k < M / 2; k++) power[k] += (re[k] ** 2 + im[k] ** 2) / M / S / parts;
    }
    for (const at of [.1, .3, .5, .7]) {
      const bins = [...Array(80).keys()].map(i => Math.round(at * M / S) + i - 40), mean = f => bins.reduce((s, k) => s + f(k), 0) / 80;
      near(mean(k => power[k]), mean(k => LC.lcDensity(k * S / M * LC.LC_RATE, man)), .06, `${code} at ${at}`);
    }
  }
});

test("runs, slips and bursts match their formulas", () => {
  const runs = LC.lcCount({ code: "raw" });
  for (const n of [1, 3, 6, 9]) near(runs[n] / (2 ** 19 / 2 ** (n + 1)), 1, .12, `runs of ${n}`);
  assert.equal(LC.lcCount({ code: "b8" }).length - 1, 5);
  // average wait for n equal coin flips
  const wait = get("(n, tries) => { const r = labRandom(3); let all = 0; for (let t = 0; t < tries; t++) { let run = 0, was = -1; while (run < n) { const b = r() < .5 ? 0 : 1; run = b === was ? run + 1 : 1; was = b; all++; } } return all / tries; }")(8, 20000);
  near(wait / (2 ** 8 - 1), 1, .04, "wait for 8");
  // without feedback an event is one symbol, or two with precoding. With the full tap it is 1 / (1 - 3/4).
  near(LC.lcFeedback({ tap: 0, pre: false }).mean, 1, .02);
  near(LC.lcFeedback({ tap: 0, pre: false }).rate, 2e-3, 2e-4);
  near(LC.lcFeedback({ tap: 0, pre: true }).mean, 2, .03);
  near(LC.lcFeedback({ tap: 1, pre: false }).mean, 4, .35);
  near(LC.lcFeedback({ tap: 1, pre: true }).mean, 2, .1);
  // bit errors counted for both labelings
  const count = get(`(snr, bits, n) => { const r = labRandom(4), z = labNormals(n, 7), s = Math.sqrt(5 / 4 / 10 ** (snr / 10)), { round, min, max } = Math; let bad = 0;
    for (let k = 0; k < n; k++) { const x = r() * 4 | 0, y = min(3, max(0, round(x + s * z[k]))), d = bits[x] ^ bits[y]; bad += (d & 1) + (d >> 1); } return bad / n / 2; }`);
  for (const [gray, bits] of [[true, [0, 1, 3, 2]], [false, [0, 1, 2, 3]]]) near(count(13, bits, 4e5) / LC.lcPamBer(13, gray), 1, .06, `gray ${gray}`);
});

test("the waveform droops as the formula says, and a lone run closes the eye", () => {
  const line = [...Array(66).fill(1), 0];
  near(LC.lcCoupled(line, 1e-9).filter(([t]) => t === 66)[0][1], 1 - LC.lcDroop(66, 1e-9), 1e-9);
  assert.equal(LC.lcWave({ data: "idle", code: "raw", order: 0, loss: 0, cap: 1e-9 }).open, 0);
});

test("the specification holds for exactly the designs the chapters explain", () => {
  const { code, scr, order, cap } = LC.LC_KNOBS, last = chapters.at(-1).start, good = [];
  for (const c of code.values) for (const s of scr.values) for (const n of s ? order.values : [58]) for (const f of cap.values) {
    const r = run({ ...LC.LC_START, ...last, code: c, scr: s, order: n, cap: f });
    // the eye is slow to compute, so ask for it only where all else is met
    if (LC.lcChecks({ ...r, o: r.o, worst: { open: 1, data: "idle" } }).every(x => x[0]) && LC.lcChecks(r).every(x => x[0])) good.push(`${c} ${s} ${n} ${f}`);
  }
  assert.deepEqual(good, [1e-9, 2.2e-9, 4.7e-9, 1e-8].map(f => `b64 true 58 ${f}`));
});

test("a design reaches the circuit", () => {
  const r = run({ ...LC.LC_START, ...chapters.at(-1).start, code: "b64", scr: true, order: 58, cap: 2.2e-9 }), sch = open("lc", LC.lcDesign(r));
  const { PAT1, CC1, CH1, EQ1 } = sch.instances;
  assert.deepEqual([PAT1.type, CC1.settings.C, EQ1, sch.globals.baud], ["vpwl", 2.2e-9, undefined, 10.3125e9]);
  near(CH1.settings.loss_db / Math.sqrt(CH1.settings.f_nyq / 5e9), 4, 1e-3);
  assert.ok(sch.wires.every(w => [w.from, w.to].every(e => sch.instances[e.split(",")[0]])));
  const t = PAT1.settings.data.split("\n").map(x => +x.split(" ")[0]);
  assert.ok(t.every((x, k) => !k || x > t[k - 1]));
});
