// node --test tests/instrument.test.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const {join} = require("node:path");
const api = {};
vm.runInNewContext(readFileSync(join(__dirname, "../webapp/static/instrument.js"), "utf8"), api);
const sch = require("../webapp/examples/45_mrm_tdec_sky130.json").schematic;

test("driver probe reaches the ring through common nodes, with a grounded return", () => {
  const voltage = {name: "vdrv", unit: "V", value: 1.8};
  const node = api.instrumentNets(sch, {kind: "op", rows: [voltage]});
  assert.equal(node("RING1,vp"), voltage);
  assert.equal(node("RING1,vn").value, 0);
  assert.equal(node("RING1,pout"), undefined);
});

test("zero-bias transfer reproduces the ring linewidth and critical coupling", () => {
  const p = sch.instances.RING1.settings;
  const ring = api.instrumentRing(p);
  const bandwidth = ring.width * 1e-12 * 299792458 / (p.lambda_nm * 1e-9) ** 2;
  assert.ok(Math.abs(bandwidth / 1e9 - 44.5) < 0.1);
  const critical = 2 * Math.PI * p.radius_um * 1e-6 * p.loss_db_m * Math.LN10 / 10;
  const {transmission, width} = api.instrumentRing({...p, kappa2: critical});
  assert.ok(transmission(0) < 1e-20);
  assert.ok(Math.abs(transmission(width/2) - 0.5) < 0.0001);
  const dropped = api.instrumentRing({...p, kappa2: critical + .02, kappa2_drop: .02});
  assert.ok(dropped.transmission(0) < 1e-20 && dropped.width > width);
});

test("eye breaks between periods and rejects flat or undersampled traces", () => {
  const t = Array.from({length: 128}, (_,i) => i / 16);
  const y = t.map(Math.sin);
  const d = api.instrumentEye(t, y, 1);
  assert.equal(d.match(/M/g).length, 5);
  assert.equal(api.instrumentEye(t, t.map(() => 0), 1), "");
  assert.equal(api.instrumentEye(t, y, 0.01), "");
  assert.equal(api.instrumentEye(t, y, 10), "");
});
