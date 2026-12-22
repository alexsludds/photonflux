const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp"), read = f => fs.readFileSync(path.join(webapp, f), "utf8");
const ctx = vm.createContext({});
for (const f of ["lab-stage.js", "eq-lab.js", "mrm-lab.js"]) vm.runInContext(read("static/" + f), ctx);
const [chapters, best, LIMITS, POWERS, LOCKS, PICKS, FIT] =
  vm.runInContext("[MR_CHAPTERS, mrBest, MR_LIMITS, MR_POWERS, MR_LOCKS, MR_PICKS, MR_FIT]", ctx);
const text = s => s.replace(/\s+/g, " ");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);

// Play a chapter: the settings to try, in order. Returns the last [met, message].
function play(i, tries, answered = false) {
  const c = chapters[i], s = { tried: new Set(), answered };
  let out;
  for (const t of [{}, ...tries]) {
    s.values = { ...c.start, ...s.values, ...t };
    s.now = ctx.mrRun(s.values);
    s.tried.add(s.now);
    out = c.goal(s);
    if (t !== tries.at(-1)) assert.ok(!out[0], `${c.name} finished early, at ${JSON.stringify(t)}`);
  }
  if (process.env.SAY) console.log(text(out[1]));
  assert.ok(!/NaN|undefined|Infinity/.test(out[1]), out[1]);
  return out[0];
}

test("the ring and driver are example 46's", () => {
  const { RING1, PRBS1, RD1 } = JSON.parse(read("examples/46_mrm_pam4_tdecq.json")).schematic.instances;
  const [ring, drive] = vm.runInContext("[MR_RING, MR_DRIVE]", ctx);
  assert.equal(ring.dl_dv_pm, RING1.settings.dl_dv_pm);
  assert.equal(ring.n_g, RING1.settings.n_g);
  near(vm.runInContext(`mrLoss(${RING1.settings.radius_um})`, ctx), RING1.settings.loss_db_m, 100);
  assert.equal(drive.volts, PRBS1.settings.v1);
  assert.equal(RD1.settings.R, 50);
});

test("light is conserved, and a drop port widens the notch", () => {
  const plain = ctx.mrRing({ kb: .08, kd: 0, radius: 7 }), drop = ctx.mrRing({ kb: .08, kd: .01, radius: 7 });
  for (const pm of [-100, -20, 0, 40]) near(drop.through(pm) + drop.dropped(pm) + drop.absorbed(pm), 1, 1e-9);
  assert.ok(drop.ghz > plain.ghz && drop.dropped(0) > .05 && plain.dropped(0) === 0);
  const s = ctx.mrScope({ ...FIT, lock: -40 });
  near(s.light.reduce((a, x) => a + x, 0) / s.light.length + s.dropped + s.absorbed, 1, .002);     // over the whole pattern, at speed
});

test("every chapter starts unfinished and can be finished", () => {
  assert.ok(play(0, [{ lock: -20 }, { lock: -30 }, { lock: -160 }]));
  assert.ok(play(1, [{ kb: .08 }, { lock: -40 }]));
  assert.ok(play(2, [{ radius: 7 }, { kd: .003 }]));
  assert.ok(play(3, [{ mw: 2 }, { mw: 1.75 }], true));
  assert.ok(!play(3, [{ mw: 1.75 }]));
  assert.ok(play(4, [{ post: -.14 }, { rx: 5 }, { post: 0 }]));
  assert.ok(play(5, [{ even: true }, { lock: -25 }]));
  assert.ok(play(6, [{ radius: 7 }, { kd: .003 }, { even: true }, { mw: 1.75 }]));
});

test("each score has its own best laser position", () => {
  const at = f => LOCKS.reduce((a, lock) => f(ctx.mrRun({ ...chapters[0].start, lock })) < f(ctx.mrRun({ ...chapters[0].start, lock: a })) ? lock : a);
  assert.deepEqual([at(r => -r.rlm), at(r => r.ber), at(r => r.tdecq)], [-20, -30, -160]);
});

test("OMA minus TDECQ peaks close to the lowest bit error rate, and extinction ratio does not", () => {
  for (const kb of [.06, .08, .1]) {
    const at = f => best({ ...chapters[0].start, kb }, f).lock;
    assert.ok(Math.abs(at(r => -r.net) - at(r => r.ber)) <= 10 && at(r => -r.er) > at(r => r.ber) + 20);
  }
});

test("what the chapters say about the levels, the taps and the power", () => {
  const r = o => ctx.mrRun({ ...chapters[5].start, ...o });
  for (const lock of [-10, -40, -100]) for (const post of [0, -.2]) near(r({ lock, post, even: true }).rlm, 1, 1e-6);
  assert.ok(r({ even: true }).ber > r({}).ber && r({ even: true, lock: -25 }).ber < r({}).ber);
  const t = o => ctx.mrRun({ ...chapters[4].start, ...o });
  assert.ok(t({ post: -.14 }).ber < t({}).ber / 3);
  assert.ok(t({ rx: 5, post: -.14 }).ber > t({ rx: 5 }).ber && t({ post: -.14 }).tdecq < t({}).tdecq);
  assert.equal(t({ mw: 1 }).tdecq, t({ mw: 3 }).tdecq);
});

test("no design passes the last chapter with less laser power", () => {
  const less = POWERS[POWERS.indexOf(LIMITS.mw) - 1];
  // the settings around the optimum; a wider grid was searched when the goal was set
  let best = 1;
  for (const radius of [6.5, 7]) for (const kb of [.06, .07, .08, .09]) for (const kd of [.003, .004])
    for (const even of [false, true]) for (const lock of [-20, -30, -40]) {
      const o = { radius, kb, kd, even, lock, post: 0, rx: 5, mw: less };
      const r = ctx.mrRun(o);
      if (r.rlm >= LIMITS.rlm && r.drop >= LIMITS.drop) best = Math.min(best, r.ber);
    }
  assert.ok(best > LIMITS.ber * 1.3, `${best} at ${less} mW`);
});

test("the table's designs are each the best at their own score", () => {
  const [rlm, tdecq, net, ber] = PICKS.map(p => ctx.mrRun(p[1]));
  for (const kb of [.07, .08, .15, .2]) for (const lock of LOCKS.filter((_, i) => i % 2 || i === 8 || i === 32))
    for (const post of [0, -.3]) for (const even of [false, true]) {
      const r = ctx.mrRun({ ...FIT, kb, lock, post, even });
      assert.ok((even || r.rlm <= rlm.rlm) && r.tdecq >= tdecq.tdecq && r.net <= net.net && r.ber >= ber.ber, JSON.stringify({ kb, lock, post, even }));
    }
});
