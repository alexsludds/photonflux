// The Layout tab's tables (webapp/static/layout.js).
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const file = (name) => fs.readFileSync(path.join(__dirname, "../webapp/static", name), "utf8");
const context = vm.createContext({ console, tabs: [], activeTab: 0,
  icon: () => "", uiEsc: (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`) });
vm.runInContext(file("symbols.js"), context);
const [units] = file("ui.js").match(/const UNIT_GLYPH[\s\S]*?const prettyUnit = .*\n/);
vm.runInContext(units, context);
vm.runInContext(file("layout.js"), context);
const tables = (r) => vm.runInContext("layoutTables", context)({
  problems: [], notes: [], added: {}, waveguides: [], nets: [], devices: [], ...r });

test("lengths, wires and devices are listed with their units", () => {
  const html = tables({
    waveguides: [
      { from: "A.p1", to: "IO$X1.LAS.p1.waveguide", through: [], schematic_um: 0, length_um: 43, bends: 0 },
      { from: "A.p2", to: "B.p1", through: ["WG1"], schematic_um: 1200, length_um: 1200.0014, bends: 6 },
      { from: "B.p2", to: "C.p1", through: ["WG2"], schematic_um: 5 }],
    added: { "IO$X1.LAS.p1": "X1.LAS,p1" },
    nets: [{ pins: ["A.vp"], pads: ["A.vp"], pad_fF: 80, pin_fF: 20, branches: [{ pin: "A.vp", ohm: 0.2, pH: 84 }] },
      { pins: ["B.vp"], pads: [], pad_fF: 0, pin_fF: 0, branches: [{ pin: "B.vp", ohm: null, pH: null }] }],
    devices: [{ name: "R1", measured: { radius_um: 7.5, kappa2: 0.10084 } }, { name: "T1", measured: {} }],
  });
  assert.match(html, /A\.p1 to X1\.LAS\.p1<\/td><td>direct<\/td><td>43 µm/);
  assert.match(html, /<td>1\.2 mm<\/td><td>1\.2 mm<\/td><td>6<\/td>/);
  assert.match(html, /missing/);
  assert.match(html, /200 mΩ.*84 pH.*100 fF/s);
  assert.match(html, /open/);
  assert.match(html, /radius 7\.5 µm, kappa2 0\.1008/);
  assert.ok(!html.includes(">T1<"));
  assert.match(html, /Joined as in the schematic/);
  assert.match(html, /X1\.LAS\.p1: light comes through a grating coupler/);
});

test("problems come first, and names are escaped", () => {
  const html = tables({ problems: ["short: <b> and c"], notes: ["<i>"] });
  assert.match(html, /1 problem/);
  assert.ok(!html.includes("<b>") && !html.includes("<i>") && !html.includes("Joined as"));
});
