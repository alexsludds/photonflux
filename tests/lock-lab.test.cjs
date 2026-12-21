const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp");
// this context, not a new one: global lookups from a new one are 20 times slower
for (const f of ["lab-stage.js", "lock-lab.js", "lab.js"])
  vm.runInThisContext(fs.readFileSync(path.join(webapp, "static", f), "utf8"));
const get = s => vm.runInThisContext(s), ctx = globalThis;
get("llOptics = llTable()");
const t = get("llOptics"), chapters = get("LL_CHAPTERS"), run = v => ctx.llRun(v);
const doc = () => JSON.parse(fs.readFileSync(path.join(webapp, "examples/58_ring_thermal_wander.json")));

test("the lab's ring and drive are example 58's", () => {
  const { instances: i, globals } = doc().schematic, ring = get("LL_RING"), drive = get("LL_DRIVE");
  for (const [k, v] of Object.entries(i.HOT.settings)) if (k !== "lambda_res_nm") assert.equal(ring[k], v, k);
  for (const k of ["v0", "v1", "tr"]) assert.equal(drive[k], i.PAT1.settings[k], k);
  assert.equal(drive.ui, 1 / globals.baud);
});

test("an undisturbed ring stays at its best eye", () => {
  const r = run(chapters[0].start);
  assert.ok(r.worst > .999 && Math.abs(r.pm.at(-1) - t.best) < .5);
});

test("light makes the sweeps differ, and only at high power", () => {
  const gap = mw => {
    const { monitor: m, bins } = run({ ...chapters[1].start, mw });
    return Math.max(...m.slice(0, bins / 2).map((v, i) => Math.abs(v - m[bins - 1 - i])));
  };
  assert.ok(gap(3) > .7 && gap(.5) < .2);
  assert.ok(run(chapters[1].start).leap > 100);
});

test("every chapter starts unfinished and can be finished", () => {
  const visit = (i, ...tries) => {
    const runs = [chapters[i].start, ...tries.map(v => ({ ...chapters[i].start, ...v }))].map(run);
    return { now: runs.at(-1), tried: new Set(runs), answered: false };
  };
  const met = s => i => chapters[i].goal(s)[0];
  chapters.forEach((c, i) => assert.ok(!met(visit(i))(i), c.name));
  assert.ok(met(visit(0, { drift: 5 }))(0));
  for (const i of [1, 3]) {
    assert.equal(chapters[i].answers.filter(a => a[2]).length, 1);
    assert.ok(met({ ...visit(i), answered: true })(i));
    for (const [, reply] of chapters[i].answers) assert.ok(!/NaN|undefined/.test(reply(visit(i))));
  }
  assert.ok(!met(visit(2, { gain: .2 }))(2));
  assert.ok(met(visit(2, { gain: .2 }, { gain: 10 }))(2));
  assert.ok(met(visit(4, { gain: .2, dither: .1 }))(4));
  assert.ok(met(visit(5, { mode: "both", gain: 1, dither: .05 }))(5));
});

// The lab fixes one noise record. Its lessons must not depend on which.
test("the controllers rank the same whatever the noise", () => {
  const start = chapters[5].start, passes = get("llPasses");
  const rate = v => Array.from({ length: 20 }, (_, k) => passes(run({ ...start, ...v, seed: 7919 * (k + 1) }))).filter(Boolean).length;
  assert.ok(rate({ mode: "both", gain: 1, dither: .05 }) >= 19);
  assert.ok(rate({ mode: "both", gain: 2, dither: .05 }) >= 19);
  for (const gain of [.2, .5, 1, 2, 5]) {
    assert.equal(rate({ mode: "level", gain }), 0);
    for (const dither of [.05, .1, .2, .4]) assert.ok(rate({ mode: "dither", gain, dither }) <= 5, `dither ${gain} ${dither}`);
  }
});

test("the last chapter's hints always help, and reach the spec", () => {
  const start = { ...chapters[5].start, mode: "both" }, miss = r => Math.max(0, .74 - r.worst) + Math.max(0, .95 - r.end);
  const step = { "more gain": ["gain", 1], "less gain": ["gain", -1], "a bigger wiggle": ["dither", 1], "a smaller wiggle": ["dither", -1] };
  const values = { gain: get("LL_GAINS"), dither: get("LL_WIGGLES") };
  let reached = 0, all = 0;
  for (const mode of ["level", "dither", "both"]) for (const gain of values.gain) for (const dither of values.dither) {
    let o = { ...start, mode, gain, dither }, hint;
    while (!get("llPasses")(run(o)) && (hint = ctx.llHint(run(o)))) {
      const [knob, by] = step[hint], next = { ...o, [knob]: values[knob][values[knob].indexOf(o[knob]) + by] };
      assert.ok(miss(run(next)) < miss(run(o)));
      o = next;
    }
    if (mode !== "both") { assert.ok(!get("llPasses")(run(o))); continue; }
    all++;
    if (get("llPasses")(run(o))) reached++;
  }
  assert.ok(reached / all > .7, `${reached} of ${all}`);
});

test("the fixed target settles off the best eye once the laser dims", () => {
  for (const gain of [.05, .2, 1]) assert.ok(Math.abs(run({ ...chapters[3].start, gain }).end - .75) < .02);
});

test("the editor gets the final operating point without the twin", () => {
  const design = ctx.llDesign(run({ ...chapters[5].start, mode: "both", gain: 1, dither: .05 }));
  const { schematic: s } = ctx.labDocument(doc(), get('labCases["58_ring_thermal_wander"]'), design);
  assert.ok(Math.abs(s.instances.LASH.settings.power - .0021) < 1e-9);
  assert.deepEqual([...Object.keys(s.instances)].sort(), ["GNDA", "GNDH", "GNDP", "HOT", "LASH", "PAT1", "TH"]);
  for (const w of s.wires) for (const end of [w.from, w.to]) assert.ok(s.instances[end.split(",")[0]], end);
  assert.equal(s.probes.map(p => p.name).join(), "p_hot,dT");
});
