const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webapp = path.resolve(__dirname, "../webapp"), read = f => fs.readFileSync(path.join(webapp, f), "utf8");
const ctx = globalThis;                  // a context of its own makes the solver ten times slower
for (const f of ["lab-stage.js", "eq-lab.js", "mrm-lab.js"]) vm.runInThisContext(read("static/" + f));
const [chapters, best, LIMITS, POWERS, LOCKS, PICKS, FIT, mrTx] =
  vm.runInThisContext("[MR_CHAPTERS, mrBest, MR_LIMITS, MR_POWERS, MR_LOCKS, MR_PICKS, MR_FIT, mrTx]");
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
    if (tries.length && t !== tries.at(-1)) assert.ok(!out[0], `${c.name} finished early, at ${JSON.stringify(t)}`);
  }
  if (process.env.SAY) console.log(text(out[1]));
  assert.ok(!/NaN|undefined|Infinity/.test(out[1]), out[1]);
  return out[0];
}

test("the ring and driver are example 46's", () => {
  const { RING1, PRBS1, RD1 } = JSON.parse(read("examples/46_mrm_pam4_tdecq.json")).schematic.instances;
  const [ring, drive] = vm.runInThisContext("[MR_RING, MR_DRIVE]");
  assert.equal(ring.dl_dv_pm, RING1.settings.dl_dv_pm);
  assert.equal(ring.n_g, RING1.settings.n_g);
  near(vm.runInThisContext(`mrLoss(${RING1.settings.radius_um})`), RING1.settings.loss_db_m, 100);
  assert.equal(drive.volts, PRBS1.settings.v1);
  // the lab's driver is slower, and the editor gets the resistance that makes it so
  const ohms = ghz => vm.runInThisContext(`mrDesign(mrRun({ ...MR_OFF, ghz: ${ghz} })).ohms`);
  near(ohms(135), RD1.settings.R, .2);
  near(ohms(27), 250, 1);
});

test("light is conserved, and a drop port widens the notch", () => {
  const plain = ctx.mrRing({ kb: .08, kd: 0, radius: 7 }), drop = ctx.mrRing({ kb: .08, kd: .01, radius: 7 });
  for (const pm of [-100, -20, 0, 40]) near(drop.through(pm) + drop.dropped(pm) + drop.absorbed(pm), 1, 1e-9);
  assert.ok(drop.ghz > plain.ghz && drop.dropped(0) > .05 && plain.dropped(0) === 0);
  const s = ctx.mrScope({ ...FIT, lock: -40 });
  near(s.light.reduce((a, x) => a + x, 0) / s.light.length + s.dropped + s.absorbed, 1, .002);     // over the whole pattern, at speed
});

test("every chapter starts unfinished and can be finished", () => {
  assert.ok(!play(0, []) && play(0, [], true));
  assert.ok(play(1, [{ lock: -20 }, { lock: -25 }, { lock: -160 }, { lock: -60 }]));
  assert.ok(play(2, [{ kb: .08 }, { lock: -35 }]));
  assert.ok(play(3, [{ radius: 7 }, { kd: .003 }]));
  assert.ok(play(4, [{ mw: 2.5 }, { mw: 2.25 }], true));
  assert.ok(!play(4, [{ mw: 2.25 }]));
  assert.ok(play(5, [{ txpre: 1 }, { txpost: 1 }, { txpost: 2 }, { txpre: 2 }, { keep: false }]));
  assert.ok(play(5, [{ keep: false }, { txpost: 2 }, { txpre: 2 }, { keep: true }]));
  assert.ok(!play(5, [{ txpre: 1 }, { txpost: 2 }, { keep: false }]));
  assert.ok(play(6, [{ rxpre: 1 }, { rxpost: 3 }, { keep: false }]));
  assert.ok(play(7, [{ even: true }, { lock: -30 }]));
  assert.ok(play(8, [{ radius: 7 }, { kd: .003 }, { even: true }, { mw: 2.25 }]));
});

test("each score has its own best laser position", () => {
  const at = f => LOCKS.reduce((a, lock) => f(ctx.mrRun({ ...chapters[1].start, lock })) < f(ctx.mrRun({ ...chapters[1].start, lock: a })) ? lock : a);
  assert.deepEqual([at(r => -r.rlm), at(r => r.ber), at(r => r.tdecq)], [-20, -25, -160]);
  assert.equal(best(chapters[1].start, r => r.tdecq).lock, -60);        // the last with enough extinction ratio
});

test("TDECQ's equalizer keeps its main tap, so a dim, spiky eye scores badly", () => {
  // the optimum of an independent SciPy search over taps and instant, 0.05 dB or better
  for (const [lock, want] of [[-40, -.25], [-100, .3], [-160, 1.07]]) {
    const s = ctx.mrScope({ ...FIT, kb: .15, ghz: 135, even: true, lock, tx: mrTx(0, [1, -.3]) }), { w } = s.eq;
    near(s.tdecq, want, .06);
    near(w.reduce((a, x) => a + x, 0), 1, 1e-9);
    assert.ok(Math.max(...w.slice(0, 3)) >= .8 - 1e-9 && Math.max(...w) === Math.max(...w.slice(0, 3)));
  }
});

test("transmit taps score best at the transmitter, and the receiver has no say in them", () => {
  const start = chapters[5].start, r = o => ctx.mrRun({ ...start, ...o });
  for (const keep of [false, true]) for (const tx of [{ txpre: 1 }, { txpost: 1 }, { txpre: 1, txpost: 1 }, { txpre: 2, txpost: 2 }]) {
    const x = r({ ...tx, keep }), score = y => (keep ? 10 * Math.log10(y.oma) : 0) - y.tdecq, bare = r({});
    near(x.tx.taps.reduce((a, c) => a + Math.abs(c), 0), 1, 1e-9);      // the driver's peak is fixed
    assert.ok(x.er >= LIMITS.er && x.tx.pre === (tx.txpre || 0) && x.tx.taps.length === 1 + (tx.txpre || 0) + (tx.txpost || 0));
    assert.ok(keep ? x.net > bare.net + 1 : x.tdecq < bare.tdecq - 3);
    assert.deepEqual(r({ ...tx, keep, rxpre: 1, rxpost: 3, mw: 1 }).tx, x.tx);
    // no single tap change of 0.02 of the main one does better, by more than the quick search can see
    const rel = x.tx.taps.map(c => c / x.tx.taps[x.tx.pre]), best = score(ctx.mrScope({ ...start, tx: x.tx }));
    for (let j = 0; j < rel.length; j++) for (const by of [-.02, .02]) if (j !== x.tx.pre) {
      const s = ctx.mrScope({ ...start, tx: mrTx(x.tx.pre, rel.map((c, i) => c + by * (i === j))) });
      assert.ok(s.er < LIMITS.er || score(s) <= best + .03, `${JSON.stringify({ ...tx, keep, j, by })}: ${score(s)} beats ${best}`);
    }
  }
});

test("on the poor transmitter every transmit tap has work to do", () => {
  const at = o => ctx.mrRun({ ...chapters[5].start, ...o }), nets = [[0, 0], [0, 1], [1, 1], [1, 2], [2, 2]].map(([txpre, txpost]) => at({ txpre, txpost }).net);
  for (let i = 1; i < nets.length; i++) assert.ok(nets[i] > nets[i - 1] + .08, nets.join());
  const { taps, pre } = at({ txpre: 2, txpost: 2 }).tx, rel = taps.map(c => c / taps[pre]);
  assert.ok(rel[0] > .03 && rel[1] < -.1 && rel[3] < -.03 && rel[4] > .05, rel.join());
});

test("a poor transmitter needs balanced taps to pass, and the receiver does best with those", () => {
  const at = o => ctx.mrRun({ ...chapters[6].start, rxpre: 1, rxpost: 3, ...o });
  const bare = at({ txpre: 0, txpost: 0 }), even = at({}), greedy = at({ keep: false });
  assert.ok(bare.tdecq > 6 && even.tdecq < 3.4 && greedy.tdecq < 2);                   // 3.4 dB is 802.3cd's limit
  assert.ok(even.net > greedy.net + .2 && even.net > bare.net + .5 && greedy.oma < even.oma - 1.5);
  assert.ok(even.ber < LIMITS.ber && bare.ber > 2 * even.ber && greedy.ber > 2 * even.ber && greedy.ber > LIMITS.ber);
  // along the way from no taps to too many, the bit error rate and OMA − TDECQ peak together
  const path = ctx.mrPath(even).map(fixed => ctx.mrRun({ ...even, fixed })), spent = r => 1 - r.tx.taps[r.tx.pre];
  const top = f => path.reduce((a, b) => f(b) > f(a) ? b : a);
  assert.ok(path.every((r, i) => !i || spent(r) > spent(path[i - 1])) && path[0].oma === bare.oma);
  near(spent(top(r => r.net)), spent(top(r => -r.ber)), .05);
});

test("the receive FFE's main tap is its largest, where the counts put it", () => {
  for (const rxpre of [0, 1, 2, 3]) for (const rxpost of [0, 2, 4, 8]) {
    const { rx } = ctx.mrRun({ ...chapters[5].start, rxpre, rxpost });
    assert.equal(rx.taps.length, rxpre + 1 + rxpost);
    assert.equal(rx.taps.indexOf(Math.max(...rx.taps)), rxpre);
  }
});

test("OMA minus TDECQ peaks close to the lowest bit error rate, and extinction ratio does not", () => {
  for (const kb of [.06, .08, .1]) {
    const at = f => best({ ...chapters[1].start, kb }, f).lock;
    assert.ok(Math.abs(at(r => -r.net) - at(r => r.ber)) <= 10 && at(r => -r.er) > at(r => r.ber) + 20);
  }
});

test("what the chapters say about the levels, the taps and the power", () => {
  const r = o => ctx.mrRun({ ...chapters[7].start, ...o });
  for (const lock of [-10, -40, -100]) for (const txpost of [0, 1]) near(r({ lock, txpost, rxpre: 0, rxpost: 0, even: true }).rlm, 1, 1e-6);
  assert.ok(r({ even: true }).ber > r({}).ber && r({ even: true, lock: -30 }).ber < r({}).ber);
  const t = o => ctx.mrRun({ ...chapters[5].start, ...o });
  assert.equal(t({ mw: 1 }).tdecq, t({ mw: 3 }).tdecq);
});

test("no design passes the last chapter with less laser power", () => {
  const less = POWERS[POWERS.indexOf(LIMITS.mw) - 1];
  // the settings around the optimum; a wider grid was searched when the goal was set
  let best = 1;
  for (const radius of [6.5, 7]) for (const kb of [.06, .07, .08, .09]) for (const kd of [.003, .004])
    for (const even of [false, true]) for (const lock of [-20, -30, -40]) {
      const o = { radius, kb, kd, even, lock, txpre: 0, txpost: 0, keep: true, rxpre: 1, rxpost: 3, mw: less };
      const r = ctx.mrRun(o);
      if (r.rlm >= LIMITS.rlm && r.drop >= LIMITS.drop) best = Math.min(best, r.ber);
    }
  assert.ok(best > LIMITS.ber * 1.3, `${best} at ${less} mW`);
});

test("each button's design is the best at its own score", () => {
  const [rlm, tdecq, net, ber] = PICKS.map(p => ctx.mrRun(p[1]));
  assert.equal(PICKS.map(p => p[0]).join(), "RLM,TDECQ,OMA − TDECQ,Bit error rate");
  for (const r of [rlm, tdecq, net, ber]) assert.ok(r.er >= LIMITS.er && r.fsr >= LIMITS.fsr && r.drop >= LIMITS.drop && r.mw === LIMITS.mw);
  near(rlm.rlm, 1, 1e-6);
  // a part of the grid that was searched to find them: every knob, 3918 designs that qualify
  const tapped = [.08, .09, .1, .12].flatMap(kb => [-25, -30, -40, -60].flatMap(lock => [true, false].map(keep => ctx.mrRun({ ...FIT, kb, lock, keep, even: true, txpre: 1, txpost: 1 }))));
  for (const r of tapped) if (r.er >= LIMITS.er) assert.ok(r.tdecq >= tdecq.tdecq - .02 && r.net <= net.net + .02 && r.ber >= ber.ber, JSON.stringify(r));
  for (const [radius, kd] of [[7, .003], [5, .004]]) for (const kb of [.07, .08, .1, .15]) for (const lock of [-30, -45, -60])
    for (const even of [false, true]) {
      const r = ctx.mrRun({ ...FIT, radius, kd, kb, lock, even });
      if (r.er < LIMITS.er || r.drop < LIMITS.drop) continue;
      assert.ok(r.tdecq >= tdecq.tdecq - .02 && r.net <= net.net + .02 && r.ber >= ber.ber && (!even || r.ber >= rlm.ber), JSON.stringify({ radius, kb, lock, even }));
    }
});
