// Walks every slider position of chosen chapters of the dispersion lab, because the replay in
// lab-plays.json walks one path only. One test file per group, so that they run side by side.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { load } = require("./board-lab.cjs");
const { chapters, run, knobs } = load("disp"), plain = x => JSON.parse(JSON.stringify(x));

// Settings that finish chapter `i`, as [value of each of its knobs].
function met(i) {
  const c = chapters[i], out = [];
  const walk = (names, o) => {
    if (!names.length) { const now = run(o); if (c.goal({ now, tried: new Set([now, run(c.start)]), answered: true })[0]) out.push(c.knobs.map(k => o[k])); return; }
    for (const v of knobs[names[0]].values) walk(names.slice(1), { ...o, [names[0]]: v });
  };
  walk(c.knobs, c.start);
  return plain(out);
}
module.exports = { run, knobs, goals: want => { for (const [i, settings] of Object.entries(want)) test(`only the right settings finish "${chapters[i].name}"`, () => assert.deepEqual(met(i), settings)); } };
