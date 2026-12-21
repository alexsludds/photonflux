const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const study = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../webapp/static/robust.js"), "utf8"), study);

test("one-at-a-time ±σ and reproducible joint optical/electrical variation", () => {
  const knobs = [{ label: "laser", value: 1310, sigma: 0.005 }, { label: "gain", value: 200, sigma: 2 }];
  const plan = study.robustPlan(knobs, 20, 42);
  assert.equal(plan.length, 24);
  assert.deepEqual(Array.from(plan.slice(0, 4), p => p.values), [[1309.995, 200], [1310.005, 200], [1310, 198], [1310, 202]]);
  assert.deepEqual(plan, study.robustPlan(knobs, 20, 42));
  assert.notDeepEqual(plan, study.robustPlan(knobs, 20, 43));
  assert.ok(plan.slice(4).every(p => p.values[0] !== 1310 && p.values[1] !== 200));
});

test("mixed-direction Pareto front respects weak dominance and ties", () => {
  const rows = [{ x: 1, y: 2 }, { x: 1, y: 3 }, { x: 4, y: 3 }, { x: 4, y: 3 }];
  assert.deepEqual(study.robustFront(rows, 1, -1), [rows[0], rows[2], rows[3]]);
  assert.deepEqual(study.robustFront(rows, -1, 1), [rows[1]]);
});

test("finite metrics preserve units and separate BER estimates from counts", () => {
  const m = study.robustMetrics({
    traces: [{ name: "out", values: [-1, 3], unit: "V" }, { name: "bad", values: [null, 1] }],
    link: { counted: { ber: 0 }, qfit: { ber_est: 1e-6 } },
    eyeScore: { name: "tx", unit: "mW", score: { tdecq_db: 1.7, oma: 2.4 } },
    scalars: [{ name: "energy", unit: "pJ", value: 2.2 }],
  });
  assert.equal(m.get("out swing (V)"), 4);
  assert.equal(m.get("out mean (V)"), 1);
  assert.equal(m.get("tx TDECQ (dB)"), 1.7);
  assert.equal(m.get("tx OMA (mW)"), 2.4);
  assert.equal(m.get("fx · energy pJ"), 2.2);
  assert.equal(m.get("Counted BER"), 0);
  assert.equal(m.get("Q-fit BER estimate"), 1e-6);
  assert.ok(!m.has("bad swing"));
});
