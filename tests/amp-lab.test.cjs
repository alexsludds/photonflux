const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get } = require("./board-lab.cjs")("amp");

test("the stages keep the textbook's rules", () => {
  const r = get(`(o => Object.fromEntries(["cs", "cg", "cd", "casc"].map(topo => [topo, amRun({ ...AM_START, topo, ...o })])))`)({});
  assert.ok(Math.abs(r.cs.av + r.cs.gm / (1 / 800 + 1 / r.cs.ro)) < .01 * -r.cs.av);
  assert.ok(Math.abs(r.cg.zin * (r.cg.gm + r.cg.gmb + 1 / r.cg.ro) / (1 + 800 / r.cg.ro) - 1) < .01);   // RD shows through ro
  assert.ok(Math.abs(r.cd.zout * (r.cd.gm + r.cd.gmb + 1 / r.cd.ro) - 1) < .01);
  assert.ok(r.casc.bw > 1.4 * r.cs.bw);
});

test("no goal passes while the transistor is starved", () => {
  const bad = get(`(() => {
    const out = [], c = AM_CHAPTERS;
    c.forEach((ch, i) => {
      const names = ch.knobs, walk = (k, v) => {
        if (k < names.length) { for (const x of AM_KNOBS[names[k]].values) walk(k + 1, { ...v, [names[k]]: x }); return; }
        const now = amGo({ ...c[i].start, ...v }), s = { now, base: amGo(ch.start), tried: new Set([now]), answered: true };
        if (ch.goal(s)[0] && (now.starved || now.dead)) out.push(ch.name + JSON.stringify(v));
      };
      walk(0, {});
    });
    return out; })()`);
  assert.equal(bad.length, 0, bad[0]);
});
