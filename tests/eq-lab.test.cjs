const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp"), read = f => fs.readFileSync(path.join(webapp, f), "utf8");
const ctx = vm.createContext({ saved: JSON.parse(read("static/eq-lab.json")) });
for (const f of ["lab-stage.js", "eq-lab.js"]) vm.runInContext(read("static/" + f), ctx);
const d = vm.runInContext("eqData = eqUnpack(saved)", ctx);
const [chapters, PASS, GOAL, FEWEST] = vm.runInContext("[EQ_CHAPTERS, EQ_PASS, EQ_GOAL, EQ_FEWEST]", ctx);
const off = { loss: 12, post: 0, peaking: 0, ffe: 1, dfe: 0 }, run = o => ctx.eqRun({ ...off, ...o });
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);

test("the saved responses match example 13", () => {
  const parts = JSON.parse(read("examples/13_ctle_copper_channel.json")).schematic.instances;
  assert.deepEqual(ctx.saved.circuit, Object.fromEntries(Object.entries(parts).map(([k, i]) => [k, i.settings])));
});

test("the normal tail and the linear solver are right", () => {
  near(ctx.eqTail(0), 0.5, 1e-7);
  near(ctx.eqTail(3) / 1.349898e-3, 1, 1e-6);
  near(ctx.eqTail(-3), 1 - 1.349898e-3, 1e-9);
  const x = ctx.eqSolve([[4, 1], [1, 3]], [1, 2]);
  near(x[0], 1 / 11, 1e-12); near(x[1], 7 / 11, 1e-12);
});

test("a bit error rate is rounded up", () => {
  assert.deepEqual([2.4e-4, 2.41e-4, 9.96e-5, 1, 3e-13].map(ctx.eqBer), ["2.4×10⁻⁴", "2.5×10⁻⁴", "1.0×10⁻⁴", "1.0×10⁰", "under 10⁻¹²"]);
});

test("noise through the CTLE matches its spectrum", () => {
  const f1 = d.fp1, f2 = d.fp2, n0 = vm.runInContext("EQ_NOISE", ctx) ** 2, df = 2e7, end = 4e12;
  for (const k of [1, 4]) for (const m of [0, 1, 3]) {
    let sum = 0;
    for (let f = df / 2; f < end; f += df)
      sum += df * Math.cos(2 * Math.PI * f * m * d.ui) * (1 / k ** 2 + (f / f1) ** 2) / ((1 + (f / f1) ** 2) * (1 + (f / f2) ** 2));
    near(d.noise(k)[m] / d.noise(k)[0], n0 * sum / d.noise(k)[0], .004);
  }
});

test("a designed equalizer beats its neighbours, and a DFE tap cancels its neighbour", () => {
  const r = run({ ffe: 3, dfe: 1, loss: 16 }), { shape, fed } = ctx.eqSymbol(d, r);
  assert.ok(r.snr > run({ ffe: 3, loss: 16 }).snr && r.snr > run({ dfe: 1, loss: 16 }).snr);
  const one = ctx.eqSymbol(d, run({ dfe: 1 }));
  near(one.after(1), 0, 0.02);
  near(one.after(.5) - one.after(.5, true), one.fed[0], 1e-12);     // a sharp step, held for one symbol
  near(one.after(1.5) - one.after(1.5, true), -one.fed[0], 1e-12);
  assert.equal(one.after(.4), one.shape(.4));
  near(shape(0), 1, 1e-12);
  assert.equal(fed.length, 1);
});

test("each equalizer costs what its chapter says", () => {
  const plain = run({}).noise;
  assert.ok(run({ post: -.35 }).noise > plain && run({ peaking: 10 }).noise > run({ post: -.35 }).noise);
  assert.ok(run({ dfe: 4 }).noise < plain * 1.01);
  assert.ok(run({ peaking: 14 }).smear > run({ peaking: 12 }).smear);       // over-equalized
  assert.ok(ctx.eqSymbol(d, run({ peaking: 14 })).shape(1) < -.03);
});

test("one more tap never lowers the SNR", () => {
  for (const loss of [12, 20]) for (const [post, peaking] of [[0, 0], [-.2, 0], [-.35, 10]])
    for (const ffe of [1, 2, 3, 4, 5]) for (let dfe = 0; dfe <= 6; dfe++) {
      const { snr } = run({ loss, post, peaking, ffe, dfe });
      if (dfe) assert.ok(snr > run({ loss, post, peaking, ffe, dfe: dfe - 1 }).snr - .001, `${ffe} + ${dfe}`);
      if (ffe > 1) assert.ok(snr > run({ loss, post, peaking, ffe: ffe - 1, dfe }).snr - .001, `${ffe} + ${dfe}`);
    }
});

test("every chapter starts unfinished and can be finished", () => {
  const goal = (i, o, extra = {}) => chapters[i].goal({ now: ctx.eqRun({ ...chapters[i].start, ...o }), answered: false, ...extra })[0];
  chapters.forEach((c, i) => assert.equal(!!goal(i, {}), false, c.name));
  assert.ok(run({ loss: 4 }).open > .3);
  assert.ok(goal(0, { loss: 12 }, { answered: true }));
  assert.ok(goal(1, { post: -.35 }) && goal(2, { peaking: 10 }) && goal(3, { ffe: 2 }) && goal(4, { dfe: 4 }));
  assert.ok(!goal(1, { post: -.3 }) && !goal(4, { dfe: 3 }));
  assert.ok(goal(5, { post: 0, peaking: 0, ffe: 3, dfe: 3 }));
  assert.deepEqual([PASS, GOAL], [18, 20]);
});

test("no design with fewer taps meets the last goal", () => {
  assert.equal(FEWEST, 6);
  // the settings around the optimum; the full 11 x 16 grid was searched when the goal was set
  for (const post of [0, -.05, -.1, -.15]) for (const peaking of [0, 1, 2, 4])
    for (const [ffe, dfe] of [[1, 5], [2, 3], [3, 2], [4, 1], [5, 0]])
      assert.ok(run({ loss: 20, post, peaking, ffe, dfe }).snr < GOAL);
  // and stacking the filters that worked alone makes the best receiver worse
  const lean = run({ loss: 20, ffe: 3, dfe: 3 }), stacked = run({ loss: 20, ffe: 3, dfe: 3, post: -.35, peaking: 10 });
  assert.ok(stacked.snr < lean.snr - 3 && stacked.noise > lean.noise);
});
