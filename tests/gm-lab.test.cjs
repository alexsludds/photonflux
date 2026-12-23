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
  assert.ok(n[0] >= 10 && n[0] < .02 * n[1], n.join(" of "));
});

test("the equations the lab derives describe the device", () => {
  const off = get(`(() => { const far = (a, b) => Math.abs(Math.log(a / b)), out = { square: 0, id: 0, gmid: 0 };
    for (const vgs of [.8, 1, 1.2]) for (const vds of [.1, .3, .6, 1.8]) out.square = Math.max(out.square, far(gmSquare(vgs, vds), fetAt("n", vgs, vds, 1).id));
    for (const len of [1, .15]) for (let v = .4; v < 1.31; v += .05) {
      const m = fetAt("n", v, GM.vds, len), e = gmEkv(v, len);
      out.id = Math.max(out.id, far(e.id, m.id));
      out.gmid = Math.max(out.gmid, far(e.gmid, m.gmid));
    }
    return out; })()`);
  assert.ok(off.square < .16 && off.id < .16 && off.gmid < .2, JSON.stringify(off));
  const slope = get("(v, len) => (Math.log(gmEkv(v + 1e-5, len).id) - Math.log(gmEkv(v - 1e-5, len).id)) / 2e-5");
  for (const len of [1, .15]) for (const v of [.5, .7, 1.1]) assert.ok(Math.abs(slope(v, len) / get("gmEkv")(v, len).gmid - 1) < 1e-4);
});

test("symmetric output swing is limited by the nearer saturation boundary", () => {
  const r = get("gmAmp({ ...GM_START, view: 'amp', gmid: 17, len: .35, gp: 7, lenp: .7 })");
  assert.ok(Math.abs(r.swing - 2 * (.9 - 2 / 7)) < .001);
});
