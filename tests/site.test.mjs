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
