const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get } = require("./board-lab.cjs")("gm");

test("sizing with the transistors' own capacitance meets the target, and without it misses", () => {
  const at = get("(gmid, self) => gmAmp({ ...GM_START, view: 'amp', gmid, self })");
  for (const g of [8, 12, 16]) {
    assert.ok(Math.abs(at(g, true).gbw / 5e9 - 1) < .03, `gm/ID ${g}: ${at(g, true).gbw}`);
    assert.ok(at(g, false).gbw < 4.9e9);
  }
});

test("width cancels: gm/ID depends on the current per width alone", () => {
  const f = get("(w, amps) => gmOne({ len: .15, w, amps }).m.gmid");
  assert.ok(Math.abs(f(5, 40e-6) - f(50, 400e-6)) < 1e-6);
});

test("the last chapter needs every one of its settings", () => {
  const n = get(`(() => { const c = GM_CHAPTERS.at(-1), v = c.knobs.map(k => GM_KNOBS[k].values); let n = 0, all = 0;
    for (const gmid of v[0]) for (const len of v[1]) for (const gp of v[2]) for (const lenp of v[3]) { all++; n += +c.goal({ now: gmAmp({ ...c.start, gmid, len, gp, lenp }) })[0]; }
    return [n, all]; })()`);
  assert.ok(n[0] > 20 && n[0] < .02 * n[1], n.join(" of "));
});
