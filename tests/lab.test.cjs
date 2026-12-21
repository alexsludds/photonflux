const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp");
const ctx = { structuredClone };
vm.runInNewContext(fs.readFileSync(path.join(webapp, "static/lab.js"), "utf8"), ctx);
const open = (id, design) => {
  const doc = JSON.parse(fs.readFileSync(path.join(webapp, "examples", id + ".json"))), before = structuredClone(doc);
  const out = ctx.labDocument(doc, vm.runInNewContext(`labCases["${id}"]`, ctx), design);
  assert.deepEqual(doc, before);                // the example itself is untouched
  return out.schematic;
};

test("a ring design tunes the laser with the ring and keeps the inverter's ratio", () => {
  const { instances: i } = open("45_mrm_tdec_sky130", [20, -50]);
  assert.equal(i.LAS1.settings.wavelength_nm, i.RING1.settings.lambda_nm);
  assert.equal(i.MP1.settings.w_um, 2 * i.MN1.settings.w_um);
});

test("an equalizer design wires only the receiver blocks it uses into the path", () => {
  const base = { loss: 20, post: -0.1, peaking: 3, noise_rms: 0.004 };
  const path_ = sch => {
    const seen = ["EQ1"];
    for (let w; (w = sch.wires.find(q => q.from === seen.at(-1) + ",out"));) seen.push(w.to.split(",")[0]);
    return seen.join(" ");
  };
  const full = open("13_ctle_copper_channel", { ...base, ffe: 3, dfe: 2 });
  assert.equal(path_(full), "EQ1 ADC1 RXFFE1 RXDFE1 RT1");
  assert.equal(full.instances.RXFFE1.settings.n_taps, 3);
  assert.equal(full.instances.RXDFE1.settings.n_taps, 2);
  assert.equal(full.instances.PAT1.settings.mode, "pam4");
  assert.equal(path_(open("13_ctle_copper_channel", { ...base, ffe: 1, dfe: 0 })), "EQ1 ADC1 RT1");
});
