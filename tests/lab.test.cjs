const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp");
const ctx = { structuredClone };
vm.runInNewContext(fs.readFileSync(path.join(webapp, "static/lab.js"), "utf8"), ctx);
const open = (id, design) => {
  const spec = vm.runInNewContext(`labCases["${id}"]`, ctx);
  const doc = JSON.parse(fs.readFileSync(path.join(webapp, "examples", (spec.example || id) + ".json"))), before = structuredClone(doc);
  const out = ctx.labDocument(doc, spec, design);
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

test("a PAM4 ring design sets the ring, the laser and the drive levels", () => {
  const { instances: i } = open("46_mrm_pam4_tdecq",
    { mw: 1.75, detune_pm: -40, kb: .08, kd: .003, radius: 7, loss_db_m: 7100, ffe: [.01, -.05, -.1, .02], shifts: [.05, -.02] });
  assert.equal(i.LAS1.settings.power, .00175);
  assert.equal(i.LAS1.settings.wavelength_nm, i.RING1.settings.lambda_nm);
  assert.ok(Math.abs(i.RING1.settings.lambda_nm - i.RING1.settings.lambda_res_nm + .04) < 1e-9);
  assert.deepEqual([i.RING1.settings.kappa2, i.RING1.settings.kappa2_drop, i.RING1.settings.radius_um], [.08, .003, 7]);
  assert.deepEqual(['level1_shift', 'level2_shift', 'ffe_pre2', 'ffe_pre', 'ffe_post', 'ffe_post2'].map(k => i.PRBS1.settings[k]), [.05, -.02, .01, -.05, -.1, .02]);
});

test("a sequence detection design opens its example at the lab's symbol rate", () => {
  const sch = open("mlsd", { loss: 35, gbd: 80, post: 0, peaking: 0, ffe: 9, dfe: 1, noise_rms: .002, parts: { CH1: { f_nyq: 50e9 } } });
  assert.equal(sch.globals.baud, 80e9);
  assert.ok(Math.abs(sch.instances.PAT1.settings.ui / 12.5e-12 - 1) < 1e-12);
  assert.equal(sch.instances.RXFFE1.settings.n_taps, 9);
  assert.deepEqual([sch.instances.CH1.settings.f_nyq, sch.instances.CH1.settings.loss_db], [50e9, 35]);
});
