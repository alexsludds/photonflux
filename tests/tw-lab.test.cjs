const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open, example } = require("./board-lab.cjs")("tw");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);
const start = get("TW_START");

test("walk-off on a lossless matched line is a sinc", () => {
  // walk-off alone: |sin(x) / x| with x = w L (n_rf - n_g) / 2c
  const o = { ...start, len: 4, z0: 75, nrf: 1.8, lossless: true }, { z } = run(o), r = run({ ...o, rsrc: z, rterm: z });
  const x = f => Math.PI * f * 4e-3 * (r.index - 4) / 299792458, at = get("TW_FREQ"), i = at.findIndex(f => f >= 30e9);
  near(r.eo[i], 20 * Math.log10(Math.abs(Math.sin(x(at[i])) / x(at[i]))), .05);
});

test("the example is the lab's starting design", () => {
  const twin = open("59_tw_mzm_pam4_106g", get("twDesign")(run({ ...start, len: 1.5 }))), ours = example("59_tw_mzm_pam4_106g").schematic;
  for (const [id, part] of Object.entries(ours.instances))
    for (const [k, v] of Object.entries(part.settings)) typeof v === "number" ? near(twin.instances[id].settings[k], v, 1e-9 * Math.abs(v)) : assert.equal(twin.instances[id].settings[k], v, id + "." + k);
});

test("below quadrature OMA follows the cosine, ER rises, and even levels stay even", () => {
  const at = o => run({ ...start, ...o }), flat = at({}), low = at({ lock: 30 }), even = at({ lock: 30, even: true });
  near(low.oma / flat.oma, Math.cos(Math.PI / 6), 1e-9);
  assert.ok(low.er > flat.er + 3 && low.rlm < .85);
  near(even.rlm, 1, 1e-9);
  near(even.oma, low.oma, 1e-12);
  near(low.omaDbm, get("twAllowed")(low.er) + labMeanOuter(low) - 4, 1e-9);
});
const labMeanOuter = r => 10 * Math.log10((r.levels.light[0] + r.levels.light[3]) / 2 * 1e3);
