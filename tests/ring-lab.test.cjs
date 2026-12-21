const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const zlib = require("node:zlib");

const webapp = path.resolve(__dirname, "../webapp");
const ctx = { structuredClone, atob };
for (const f of ["lab-stage.js", "ring-lab.js", "lab.js"])
  vm.runInNewContext(fs.readFileSync(path.join(webapp, "static", f), "utf8"), ctx);
const saved = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(webapp, "static/ring-lab.gz"))));
const lab = ctx.lab = ctx.rlGrid(ctx.rlUnpack(saved));
vm.runInNewContext("rlData = lab", ctx);
const passes = vm.runInNewContext("rlPasses", ctx), chapters = vm.runInNewContext("RL_CHAPTERS", ctx);
const closed = r => r.open < 0.05;
const wave = (levels) => Float64Array.from(levels.flatMap(v => Array(32).fill(v)));

test("the saved runs match example 45 as the editor opens it", () => {
  const doc = JSON.parse(fs.readFileSync(path.join(webapp, "examples/45_mrm_tdec_sky130.json")));
  const spec = vm.runInNewContext('labCases["45_mrm_tdec_sky130"]', ctx);
  const d = ctx.labDocument(doc, spec, [saved.widths[0], saved.detunings[0]]);
  const { schematic, analysis } = saved.circuit;
  for (const [id, part] of Object.entries(d.schematic.instances)) {
    const { ui, ...settings } = schematic.instances[id].settings;
    assert.deepEqual({ ...settings }, { ...part.settings }, id);
  }
  assert.deepEqual(schematic.wires, d.schematic.wires.map(w => [w.from, w.to]));
  assert.deepEqual(analysis, d.analysis);
  assert.equal(schematic.globals.baud, d.schematic.globals.baud);
});

test("the eye opening is the worst case and goes negative when bits overlap", () => {
  const bits = [false, true, false, true, false, true];
  const open = ctx.rlEye(wave([0, 1, 0.2, 0.9, 0, 1]), bits);
  assert.ok(Math.abs(open.gap - 0.7) < 1e-9);
  assert.ok(Math.abs(open.open - 0.7 / (2.9 / 3 - 0.2 / 3)) < 1e-9);
  assert.equal(open.polarity, 1);
  assert.equal(ctx.rlEye(wave([1, 0, 1, 0, 1, 0]), bits).polarity, -1);
  assert.ok(ctx.rlEye(wave([0, 1, 0.8, 0.3, 0, 1]), bits).open < 0);
  // light that does not depend on the bit is closed, not a clean flat eye
  assert.ok(!(ctx.rlEye(wave([1, 1, 0, 0, 1, 1]), bits).open > 0));
});

test("every driver width decodes to the same transmitted bits", () => {
  const [first, ...rest] = ctx.rlUnpack(saved).vdrv.map(v => ctx.rlBits(v).join());
  assert.ok(rest.every(b => b === first));
});

test("the static ring response reproduces the notch of the ring model", () => {
  const ring = ctx.rlRing({ radius_um: 7.5, n_g: 4, loss_db_m: 7000, kappa2: 0.076, lambda_res_nm: 1310 });
  assert.ok(ring.through(0) < 1e-4);          // example 45: 0.076 is critical coupling
  const half = ring.fwhm_ghz / 2 * 1e9 * 1310e-9 ** 2 / 2.99792458e8 * 1e12;   // [pm]
  assert.ok(Math.abs(ring.through(half) - 0.5) < 1e-3);
});

test("every chapter can be finished, and starts unfinished", () => {
  const visit = (i, found = []) => {
    const now = lab.at(chapters[i].start.width, chapters[i].start.pm);
    return { now, tried: new Set([now, ...found]) };
  };
  assert.ok(lab.at(7.5, -30).drive.open < 0.3);                 // the driver is the bottleneck
  assert.ok(closed(lab.at(7.5, -30)));
  const at = (i, r, found) => chapters[i].goal({ ...visit(i, found), now: r })[0];
  assert.equal(chapters[1].goal(visit(1))[0], false);
  assert.ok(lab.grid.some(r => r.pm === -30 && at(1, r)));
  assert.equal(chapters[2].goal(visit(2))[0], false);
  const w = chapters[2].start.width, sides = [1, -1].map(p => lab.grid.find(r => r.width === w && r.open >= .5 && r.polarity === p));
  assert.ok(sides[0].pm < 0 && sides[1].pm > 40, "one laser position on each side of the notch");
  assert.ok(at(2, sides[1], sides));
  assert.equal(chapters[3].goal(visit(3))[0], false);
  // the last spec needs both knobs: the winner beats the cheapest driver at the default laser position
  const cheapest = rows => Math.min(...rows.filter(passes).map(r => r.energy));
  const best = lab.grid.find(r => passes(r) && r.energy === cheapest(lab.grid));
  assert.ok(at(3, best));
  assert.ok(cheapest(lab.grid) < cheapest(lab.grid.filter(r => r.pm === -30)));
});
