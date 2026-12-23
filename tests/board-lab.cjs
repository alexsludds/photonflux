// Plays a lab built on labBoard with its solution in lab-plays.json. The same file
// drives scripts/check_board_labs.py in a real browser. One test file per lab, so
// that they run side by side.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const zlib = require("node:zlib");

const webapp = path.resolve(__dirname, "../webapp");
const katex = require(path.join(webapp, "static/vendor/katex/katex.min.js"));
// Every formula must be valid TeX, and free of what the browser would read as a tag.
function checkMath(html, where) {
  for (const [all, big, small] of html.matchAll(/\$\$([^$]*)\$\$|\$([^$]*)\$/g)) {
    assert.doesNotMatch(all, /<[a-z\/]/i, `${where}: ${all}`);
    try { katex.renderToString((big ?? small).replace(/&amp;/g, "&").replace(/&lt;/g, "<"), { throwOnError: true, strict: false, displayMode: big !== undefined }); }
    catch (e) { assert.fail(`${where}: ${e.message}`); }
  }
}
const example = id => JSON.parse(fs.readFileSync(path.join(webapp, "examples", id + ".json"), "utf8"));

// The lab's globals, chapters, solver, knobs and statistics.
function load(id) {
  const { card, names, moves, needs = [] } = JSON.parse(fs.readFileSync(path.join(__dirname, "lab-plays.json"), "utf8"))[id];
  const ctx = vm.createContext({ structuredClone });
  for (const f of ["lab-stage", "lab-kit", "eq-lab", "mrm-lab", ...needs.map(k => k + "-lab"), id + "-lab", "lab"])
    vm.runInContext(fs.readFileSync(path.join(webapp, `static/${f}.js`), "utf8"), ctx);
  if (needs.includes("fet")) {           // the browser fetches these tables when the lab opens
    ctx.saved = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(webapp, "static/fet-lab.gz"))));
    vm.runInContext("FET = saved", ctx);
  }
  const get = code => vm.runInContext(code, ctx), [chapters, run, knobs, stats] = get(`[${names}]`);
  return { ctx, get, card, moves, needs, chapters, run, knobs, stats };
}

// Loads the lab, tests its chapters, and returns its globals for further tests.
module.exports = function boardLab(id) {
  const { ctx, get, card, moves, needs, chapters, run, knobs, stats } = load(id);
  test(`${id}: every chapter starts open, can be finished, and reads well`, () => {
    assert.ok(get("Object.values(labCases)").some(c => c.title === card));
    assert.equal(moves.length, chapters.length);
    let values = {};                     // the stage carries settings from one chapter to the next
    chapters.forEach((c, i) => {
      if (needs.includes("fet")) {
        for (const group of [c.predict, c.hints]) {
          assert.equal(group.length, 3, c.name);
          assert.ok(group.every(t => typeof t === "string" && t.trim()), c.name);
        }
        assert.notEqual(c.predict[1], c.predict[2], c.name);
        assert.ok(c.takeaway.trim(), c.name);
      }
      const s = { values, chapter: i, last: i === chapters.length - 1, tried: new Set(), found: new Set(), answered: false, met: false, revealed: false };
      const go = v => { s.values = { ...s.values, ...v }; s.now = run(s.values); s.base ||= s.now; s.found.add(s.now); s.tried.add(s.now); };
      const read = () => {               // everything the chapter writes for these settings
        const t = [c.goal(s)[1], c.math?.(s), ...(c.spec?.(s) || []).flat(), ...stats(s).flat(), ...(c.answers || []).map(a => a[1](s))].filter(x => typeof x === "string").join(" ");
        assert.doesNotMatch(t, /NaN|undefined|(?<!\b(?:[Tt]he|[Tt]his|[Aa]|[Nn]o|[Ff]irst) )\bnull\b|Infinity/, `${c.name} at ${JSON.stringify(s.values)}`);
        assert.equal((t.match(/\$/g) || []).length % 2, 0, c.name + " has an odd number of $");
        checkMath(c.math?.(s) || "", `${c.name} at ${JSON.stringify(s.values)}`);
      };
      go(c.start);
      read();
      checkMath(c.derive || "", c.name + ", derivation");
      assert.equal(((c.derive || "").match(/\$/g) || []).length % 2, 0, c.name + ": odd number of $ in the derivation");
      assert.ok(!c.goal(s)[0], c.name + " starts finished");
      for (const v of moves[i]) {
        for (const [k, x] of Object.entries(v)) assert.ok(c.knobs.includes(k) && knobs[k].values.includes(x), `${c.name}: no ${k} = ${x}`);
        go(v);
        read();
      }
      s.answered = !!c.answers;
      assert.ok(c.goal(s)[0], `${c.name} not finished: ${c.goal(s)[1]}`);
      s.met = s.solved = true;           // some texts appear only now
      read();
      values = s.values;
      for (const k of c.knobs) for (const v of new Set([knobs[k].values[0], knobs[k].values.at(-1)])) { s.values = values; go({ [k]: v }); read(); }
    });
  });
  // The lab's design applied to its example, as the editor would open it.
  const open = (key, design) => get("labDocument")(example(get(`labCases["${key}"]`).example || key), get(`labCases["${key}"]`), design).schematic;
  return { ctx, get, chapters, run, open, example };
};
module.exports.load = load;
