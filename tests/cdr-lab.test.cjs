const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open } = require("./board-lab.cjs")("cdr");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);
const locked = get("CD_LOCKED");

test("the simulated clock moves with jitter as the linear loop says", () => {
  const quiet = run({ ...locked, late: 1024, kp: 5e-4, ki: 1e-8 }).sim.rms;
  for (const [sj, sjf] of [[.15, 1.333e6], [.05, 4e6], [.05, 12e6]]) {
    const o = { ...locked, late: 1024, kp: 5e-4, ki: 1e-8, sj, sjf }, { rms } = run(o).sim;
    near(Math.sqrt(rms * rms - quiet * quiet), sj / Math.SQRT2 * get("cdLinear")(o, sjf).E, .006);
  }
});

test("latency makes the loop unstable where the phase margin runs out", () => {
  for (const late of [512, 1024, 2048, 4096]) {
    const r = run({ ...locked, kp: 1e-3, ki: 1e-8, late });
    assert.equal(r.lin.margin > 0, r.sim.rms < .1, `${late}: ${r.lin.margin} degrees, ${r.sim.rms} rms`);
  }
});

test("a design hands its gains to the receiver model", () => {
  const sch = open("cdr", get("cdDesign")(run({ ...locked, kp: 5e-4, ki: 1e-8, late: 1024, ppm: 100 })));
  assert.match(sch.instances.RX1.settings.ami_params, /dfe_ntaps=1 cdr_mode=3 cdr_kp=0.0005 cdr_ki=1e-8$/);
});
