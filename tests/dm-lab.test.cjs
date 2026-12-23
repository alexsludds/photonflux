const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open, example } = require("./board-lab.cjs")("dm");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);
const start = get("DM_START"), best = get("DM_BEST"), even = { ...start, n: 8, zg: 90 };

test("the head resistor moves low frequencies and leaves Nyquist alone", () => {
  const at = get("DM_AT"), wide = run(even), low = run({ ...even, rh: 15 });
  near(low.db[at], wide.db[at], 1);
  near(20 * Math.log10(low.dc / wide.dc), 20 * Math.log10((1 / (1 / 15 + 1 / 45)) / 22.5), 1.5);   // 6 dB on a line without losses
  assert.ok(low.nyq > wide.nyq + 3);
});

test("moving width to the head lifts Nyquist by about 1 + t / 3 at the same swing", () => {
  const at = get("DM_AT"), flat = run({ ...even, rh: 15 }), front = run({ ...even, rh: 15, taper: .5 });
  near(front.dc / flat.dc, 1, .01);
  near(front.db[at] - flat.db[at], 20 * Math.log10(1 + .5 / 3), .6);
  near(front.c.ws.reduce((a, b) => a + b), 200, 1e-9);
});

test("an electrode tapered as the current adds up needs no head resistor", () => {
  // Ideal steps on a line without junctions or loss: every volt of the drain resistor counts at every frequency.
  const c = { ws: [1, 1, 1, 1], rt: 25 };
  assert.deepEqual(Array.from(get("dmIdeal")(c)), [100, 50, 100 / 3, 25]);
  const at = o => run({ ...even, taper: .75, ...o }), flat = at({ rh: 25 }), steered = at({ rh: 25, steer: 3 });
  near(flat.c.rt, 45, 0);
  assert.ok(steered.c.local[0] > 1.8 * steered.c.local.at(-1) && steered.nyq > flat.nyq + 1 && steered.eye.tdecq < flat.eye.tdecq - .4);
});

test("the taps' contributions add up to what the light sees", () => {
  const f = get("DM_NYQ"), { add } = run(even).at(f), sum = add.reduce(([a, b], [c, d]) => [a + c, b + d]);
  near(Math.hypot(...sum) / 10 ** (run(even).db[get("DM_AT")] / 20), 1, .15);      // the rest passes through the gate-drain capacitance
});

test("lighter doping pays off only with a higher electrode impedance", () => {
  const old = { ...best, dope: 4, zd: 75 }, vpi = get("dmVpi"), cj = get("dmCj"), loss = get("twOptLoss"), net = o => run({ ...old, ...o }).eye.net;
  near(cj({ ...old, dope: 1 }) / cj(old), .5, 1e-12);
  near(vpi({ ...old, dope: 1 }) / vpi(old), 2, 1e-12);
  near(loss(old) - loss({ ...old, dope: 1 }), 6, 1e-12);
  assert.ok(net({ dope: 3 }) - net({}) < .15);
  assert.ok(net({ dope: 3, zd: 105 }) - net({}) > .5 && net({ dope: 3, zd: 105 }) - net({ zd: 105 }) > .1);
  assert.ok(net({ dope: 1, zd: 105 }) < net({ dope: 3, zd: 105 }) && net({ dope: 8, zd: 105 }) < net({ dope: 3, zd: 105 }));
});

test("the drain peak is the highest of all taps, and the best design respects it", () => {
  const { eye, o } = run(best);
  assert.ok(eye.at >= 0 && eye.at < o.n && eye.peak <= get("DM.most"));
  near(run({ ...best, taper: .75 }).eye.peak, 1.955, .003);      // at a tap between the middle and the tail
});

test("the light levels are even and the edge settles at the low-frequency gain", () => {
  const r = run(best), [a, b, c, d] = r.levels.light;
  near(b - a, d - c, 1e-12); near(c - b, d - c, 1e-12);
  near(r.edge.at(-1)[1], r.dc, .03 * r.dc);
});

test("the example is the lab's best design", () => {
  const twin = open("dm", get("dmDesign")(run(best))), ours = example("65_distributed_mzm_driver").schematic;
  assert.deepEqual(JSON.parse(JSON.stringify(twin.instances)), ours.instances);
  assert.deepEqual(JSON.parse(JSON.stringify(twin.wires)), ours.wires);
});
