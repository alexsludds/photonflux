const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp"), read = f => fs.readFileSync(path.join(webapp, f), "utf8");
const ctx = vm.createContext({ saved: JSON.parse(read("static/eq-lab.json")) });
for (const f of ["lab-stage.js", "eq-lab.js", "mlsd-lab.js"]) vm.runInContext(read("static/" + f), ctx);
const d = vm.runInContext("eqData = eqUnpack(saved)", ctx);
const [chapters, FEC, REACH] = vm.runInContext("[ML_CHAPTERS, ML_FEC, ML_REACH]", ctx);
const text = s => s.replace(/\s+/g, " ");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);

test("at 10 GBd a symbol is the solver's own response", () => {
  const pulse = ctx.mlPulse(d, 20, 10), { pulses: [low, boost] } = d.at(20);
  for (const i of [0, 20, 40, 64, 100, 400]) near(pulse(i / d.osr - d.lead_ui), low[i] + boost[i], 1e-12);
  // two symbols at 20 GBd make one at 10
  const fast = ctx.mlPulse(d, 20, 20);
  for (const t of [.3, 1, 2.4, 7]) near(fast(2 * t) + fast(2 * t - 1), pulse(t), 1e-4);
});

test("the coloured noise has the autocorrelation it was asked for", () => {
  const R = d.noise(1, 1e-9 / 14), c = ctx.mlColour(R);
  for (const m of [0, 1, 2, 5]) near(c.reduce((s, x, i) => s + x * (c[i + m] || 0), 0) / R[0], R[m] / R[0], 1e-6);
});

test("counted errors match theory where there is a formula", () => {
  // white noise and no ISI: 1.5 Q(.5 / sigma) wrong symbols, one of two bits each
  const sigma = .16, z = { ...ctx.mlSamples({ f: [0, 1], at0: 1, v: [sigma / 3] }) };
  near(z.off, 0, 1e-12);
  const { ber } = ctx.mlCount(ctx.mlFeedback(z, []));
  near(ber / (.75 * ctx.eqTail(.5 / sigma)), 1, .1);
});

test("the sequence detector finds the path that misses by least", () => {
  // against every sequence of a short stretch, with the rest held at the detector's choice
  const g = [.9], x = ctx.mlSamples({ f: [0, 1, .9], at0: 1, v: [.12] }), out = ctx.mlSequence(x, g), fixed = x.off - 1.35;
  const miss = (v, from, to) => { let s = 0; for (let k = from; k < to; k++) s += (x.z[k] - fixed - v[k] - g[0] * v[k - 1]) ** 2; return s; };
  for (const from of [500, 9000, 70001]) {
    const want = miss(out, from, from + 7), v = out.slice();
    for (let c = 0; c < 4 ** 6; c++) {
      for (let i = 0; i < 6; i++) v[from + i] = c >> 2 * i & 3;
      assert.ok(miss(v, from, from + 7) >= want - 1e-9);
    }
  }
  // more memory with nothing in it changes nothing
  assert.deepEqual(ctx.mlSequence(x, [.9, 0]).slice(0, 2000), out.slice(0, 2000));
});

function play(i, tries, answered = false) {
  const c = chapters[i], s = { tried: new Set(), answered };
  let out;
  for (const t of [{}, ...tries]) {
    s.values = { ...c.start, ...s.values, ...t };
    s.now = ctx.mlRun(s.values);
    s.tried.add(s.now);
    out = c.goal(s);
    if (t !== tries.at(-1)) assert.ok(!out[0], `${c.name} finished early, at ${JSON.stringify(t)}`);
  }
  if (process.env.SAY) {
    console.log(text(out[1]));
    for (const [, reply] of c.answers || []) console.log("  -", text(reply(s)));
  }
  assert.ok(!/NaN|undefined|Infinity/.test(out[1]), out[1]);
  return out[0];
}

test("every chapter starts unfinished and can be finished", () => {
  assert.ok(play(0, [{ gbd: 12.5 }, { gbd: 13 }], true));
  assert.ok(!play(0, [{ gbd: 14 }]));
  assert.ok(play(1, [{ keep: .1 }, { keep: .2 }, { keep: .4 }]));
  assert.ok(play(2, [{ keep: .7 }, { keep: 1 }], true));
  assert.ok(play(3, [{ keep: .3 }, { keep: 1 }, { detector: "mlsd" }]));
  assert.ok(play(4, [{ memory: 3 }, { memory: 2 }]));
  assert.ok(play(5, [{ loss: 20, gbd: 14 }, { gbd: 13 }]));
});

test("no post-cursor lets the DFE pass, and error propagation is what stops it", () => {
  for (let k = 0; k <= 10; k++) {
    const r = ctx.mlRun({ ...chapters[3].start, keep: k / 10 });
    assert.ok(r.ber > 1.3 * FEC);
    assert.ok(r.told <= r.ber);
  }
  const all = ctx.mlRun({ ...chapters[3].start, keep: 1 });
  assert.ok(all.run > 3 && all.told < all.ber / 3);
  assert.ok(all.noise < ctx.mlRun({ ...chapters[3].start, keep: 0 }).noise);
});

test("the last message has each receiver's fastest rate", () => {
  for (const [detector, most] of Object.entries(REACH)) for (const gbd of [10, 11, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5])
    assert.equal(ctx.mlRun({ ...chapters[5].start, loss: 20, detector, gbd }).ber <= FEC, gbd <= most, `${detector} at ${gbd}`);
});

test("a longer FFE changes neither the noise nor the lesson about memory", () => {
  const at = (ffe, pre, memory) => {
    const shape = ctx.mlShape(d, { loss: 20, gbd: 15.5, keep: memory, ffe, pre }), main = shape.f[shape.at0];
    const g = Array.from({ length: memory }, (_, i) => shape.f[shape.at0 + 1 + i] / main);
    return ctx.mlCount(ctx.mlSequence(ctx.mlSamples(shape), g)).ber;
  };
  for (const [ffe, pre] of [[17, 3], [21, 4]]) {
    const [one, two, three] = [1, 2, 3].map(memory => at(ffe, pre, memory));
    assert.ok(one > FEC && two < FEC && two < one / 2 && three > two / 1.5);
  }
  const noise = ffe => { const s = ctx.mlShape(d, { loss: 20, gbd: 13, keep: [], ffe, pre: 4 }); return s.sigma / s.f[s.at0]; };
  near(noise(21) / noise(17), 1, .01);
});

test("the picture shows a run of DFE errors that the MLSD avoids", () => {
  const { moment: m, bad, some } = ctx.mlRun({ ...chapters[3].start, detector: "mlsd" });
  assert.deepEqual(m.mlsd, m.sent);
  assert.ok(m.dfe.filter((x, i) => x !== m.sent[i]).length > 1);
  assert.ok(m.miss.mlsd < m.miss.dfe);
  assert.ok(some.length === 4000 && bad.length > 50 && bad.length <= 300);
});

test("the lesson's formulas predict the counted errors", () => {
  const theory = o => { const r = ctx.mlRun({ ...chapters[3].start, ...o }); return [r, ctx.mlTheory(r)]; };
  for (const gbd of [12.5, 13, 14]) { const [r, t] = theory({ gbd, keep: 0, detector: "ffe" }); near(t.one / r.ber, 1, .2); }
  for (const keep of [.6, .8, 1]) {
    const [r, t] = theory({ keep, detector: "dfe" });
    near(t.burst, r.run, .2);
    near(t.dfe / r.ber, 1, .15);
    near(t.one / r.told, 1, .1);
  }
  for (const keep of [.4, .6, .8, 1]) { const [r, t] = theory({ keep, detector: "mlsd" }); near(t.mlsd / r.ber, 1, .25); }
  // the distance formula in the text
  const [{ g: [a] }, { events }] = theory({ keep: .4 });
  for (const { n, d2 } of events) near(d2, 1 + a * a + (n - 1) * (1 - a) ** 2, 1e-9);
  near(.75 * ctx.eqTail(vm.runInContext("mlNeed()", ctx)), FEC, 1e-8);
});

test("every formula typesets", () => {
  const katex = require("../webapp/static/vendor/katex/katex.min.js");
  let count = 0;
  for (const c of chapters) for (const more of c.knobs[0] === "keep" ? [{}, { keep: 1 }] : [{}]) {
    const values = { ...c.start, ...more }, html = c.math({ values, now: ctx.mlRun(values) });
    assert.ok(!/NaN|undefined|Infinity/.test(html), html);
    for (const [, block, inline] of html.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g)) {
      katex.renderToString(block || inline, { displayMode: !!block, throwOnError: true });
      count++;
    }
  }
  assert.ok(count > 60);
});
