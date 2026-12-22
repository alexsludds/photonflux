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
    for (const [k, v] of Object.entries(part.settings)) typeof v === "number" ? near(twin.instances[id].settings[k], v, 1e-9) : assert.equal(twin.instances[id].settings[k], v, id + "." + k);
});
