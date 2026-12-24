// The built site's simulator, in node:
//   python webapp/browser/build.py site && PHOTONFLUX_SITE=$PWD/site node --test tests/site.test.mjs
// Runs every example the site offers, a flow's gradient search, and what it
// has to refuse.
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test, { before } from "node:test";
import { pathToFileURL } from "node:url";

const folder = process.env.PHOTONFLUX_SITE && resolve(process.env.PHOTONFLUX_SITE);
const skip = folder ? false : "PHOTONFLUX_SITE is not set";
const read = (name) => readFileSync(`${folder}/${name}`);
const examples = folder ? JSON.parse(read("api/examples.json")) : [];
const heard = [];
let app;

const load = (id) => JSON.parse(read(`api/examples/${id}.json`));
const find = (prefix) => examples.find((e) => e.id.startsWith(prefix));
function run(doc) {
  return JSON.parse(app.answer("POST", "/api/run", JSON.stringify(doc))[1]);
}

before(async () => {
  if (skip) return;
  const { loadPyodide } = await import(pathToFileURL(`${folder}/pyodide/pyodide.mjs`));
  const { startPython } = await import(pathToFileURL(`${folder}/runtime.js`));
  app = await startPython({
    loadPyodide, site: `${folder}/`, read: async (name) => new Uint8Array(read(name)),
    onProgress: (json) => heard.push(JSON.parse(json)),
  });
});

for (const { id, group } of examples) {
  const refused = group.startsWith("Desktop app only");
  test(`${id}${refused ? " is refused by name" : ""}`, { skip }, () => {
    const { schematic, analysis } = load(id);
    const answer = run({ schematic, analysis });
    if (refused) assert.match(answer.error, /desktop app|on your computer/);
    else assert.ok(answer.ok, answer.error);
  });
}

const span = (answer, name) => {
  const v = answer.traces.find((t) => t.name === name).values;
  return Math.max(...v) - Math.min(...v);
};
const near = (got, want, off) => assert.ok(Math.abs(got - want) <= off, `${got}, not ${want}`);

test("figures are those of the desktop app", { skip }, () => {
  const ring = load(find("46_").id);
  near(run(ring).link.tdecq.tdecq_db, 2.143, 0.02);
  const arms = load(find("15_").id);
  near(span(run(arms), "pout"), 1.0068, 0.001);
});

test("a resonance is resolved or refused, never damped", { skip }, () => {
  // R, L and C in series: 10 mV at 1.592 GHz make 1 V on the capacitor
  const part = (type, settings = {}) => ({ type, settings });
  const schematic = {
    instances: { V: part("vsin", { V: 0.01, freq: 1.5915494e9 }), R: part("resistor", { R: 1 }),
      L: part("inductor", { L: 1e-8 }), C: part("capacitor", { C: 1e-12 }), G: part("ground") },
    wires: [["V,p1", "R,p1"], ["R,p2", "L,p1"], ["L,p2", "C,p1"], ["C,p2", "G,p1"], ["V,p2", "G,p1"]],
    probes: [{ name: "c", at: "C,p1" }] };
  const answer = (t_stop) => run({ schematic, analysis: { mode: "transient", t_stop, points: 800 } });
  near(span(answer(3e-7), "c") / 2, 1.0, 0.02);
  assert.match(answer(3e-5).error, /still change with time steps/);
});

test("an uploaded S-parameter file is a channel", { skip }, () => {
  // a 50 ohm line that loses 6 dB at 20 GHz
  const rows = Array.from({ length: 81 }, (_, k) => {
    const f = k * 0.5, s21 = -6 * f / 20, turn = ((-360 * f * 0.05 + 180) % 360) - 180;
    return `${f} -60 0 ${s21} ${turn} ${s21} ${turn} -60 0`;
  });
  const [, reply] = app.answer("POST", "/api/upload", JSON.stringify(
    { name: "line.s2p", content: `# GHz S DB R 50\n${rows.join("\n")}\n` }));
  const { id } = JSON.parse(reply);
  const part = (type, settings = {}) => ({ type, settings });
  const answer = run({
    schematic: {
      instances: { V: part("vdc", { V: 1 }), R1: part("resistor", { R: 50 }), R2: part("resistor", { R: 50 }),
        CH: part("s2p_channel", { file: id }), G: part("ground") },
      wires: [["V,p1", "R1,p1"], ["R1,p2", "CH,inp"], ["CH,out", "R2,p1"], ["R2,p2", "G,p1"], ["V,p2", "G,p1"]],
      probes: [{ name: "in_v", at: "V,p1" }, { name: "out_v", at: "CH,out" }] },
    analysis: { mode: "ac", f_start: 1e9, f_stop: 4e10, points: 60 } });
  assert.ok(answer.ok, answer.error);
  // its loss, half of it left by the source's divider, and half by the block's S21/2
  const gain = answer.traces.find((t) => t.name.startsWith("gain"));
  const at = answer.x.findIndex((f) => f >= 2e10);
  assert.ok(Math.abs(gain.values[at] - (-6 * answer.x[at] / 2e10 - 12.04)) < 0.2, `${gain.values[at]} dB`);
});

test("a flow searches by gradient", { skip }, () => {
  const { schematic, flow } = load(find("48_").id);
  const search = flow.steps.find((s) => s.kind === "optimize");
  search.iters = 6;
  flow.steps = flow.steps.slice(0, flow.steps.indexOf(search) + 1);
  heard.length = 0;
  const answer = run({ schematic, analysis: { mode: "flow", flow } });
  assert.ok(answer.ok, answer.error);
  const step = answer.flow.steps.find((s) => s.id === search.id);
  assert.equal(step.method, "gradient");
  const found = step.history.map((e) => e.obj);
  assert.ok(Math.max(...found) > found[0], `${found}`);
  assert.ok(heard.some((h) => /eval \d/.test(h.state.label)));
});
