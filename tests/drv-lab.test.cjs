const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get } = require("./board-lab.cjs")("drv");

const run = o => get("o => { const r = drRun({ ...DR_START, ...o }); return { good: r.good, eye: r.eye, peak: r.peak, joule: r.joule, rest: r.rest && drRestWorst(r) }; }")(o);

test("every corner of the sliders converges", () => {
  for (const vh of [2.4, 3.6]) for (const vc of [-.2, .6]) for (const kc of [.5, 3]) for (const [w, fan] of [[5, 10], [60, 1.5]])
    assert.ok(run({ vh, vc, kc, w, fan }).good, JSON.stringify({ vh, vc, kc, w, fan }));
  for (const vh of [1.5, 3.6]) assert.ok(run({ stack: false, vh }).good);
});

test("the load costs a quarter of C V squared per bit", () => {
  const [more, less] = get(`[34e-15, 24e-15].map(c => { DR_LOAD[0].c = c; const e = drRun({ ...DR_START, w: 60, vc: c }).joule; DR_LOAD[0].c = DR.cl; return e; })`);
  const rises = get("DR_BITS.filter((b, i) => i > DR.skip && b && !DR_BITS[i - 1]).length / (DR.bits - DR.skip)");
  assert.ok(Math.abs((more - less) / (10e-15 * 3.6 ** 2 * rises) - 1) < .1, `${more - less}`);
});

test("resting voltages hide the stress of switching", () => {
  const r = run({ vc: .25 });
  assert.ok(r.rest < 1.95 && r.peak > 2.8);
});

test("DC drain sharing can still put a gate outside the model range", () => {
  const [ds, gs] = get(`(() => {
    const r = drRun({ ...DR_START, vc: .25 });
    return [drRestWorst(r), drDcGate(r, 0).gs[1]];
  })()`);
  assert.ok(ds < 1.95 && Math.abs(gs - 2.05) < .01);
});

test("one open eye does not establish a skew window", () => {
  const c = get("DR_CHAPTERS[5]"), now = get("drGo")(c.start);
  const center = get("drGo")({ ...c.start, late: 0 });
  assert.ok(center.eye >= 3.3);
  assert.equal(c.goal({ now: center, tried: new Set([now, center]) })[0], false);
});

test("the driver opens in the editor with its transient analysis", () => {
  const doc = get("labDocument")({ schematic: {}, analysis: { mode: "ac" } }, get("labCases.drv"), get("DR_START"));
  assert.equal(doc.analysis.mode, "transient");
  assert.equal(doc.analysis.t_stop, get("DR.bits * DR_UI"));
});
