const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, chapters, open } = require("./board-lab.cjs")("stack");

test("a clean link gives back the tensor, the frames and the blocks", () => {
  for (const data of ["zeros", "gradients"]) {
    const ok = get(`(() => {
      const tx = skSend({ data: "${data}" }), pairs = skFromLanes(skFromSymbols(tx.symbols)), clear = skDescramble(skMessage(pairs)), blocks = skUntranscode(clear);
      const frames = skDecode(blocks), at = [78, 62, 62, 62];
      return [skDiffer(clear, tx.coded), blocks.every((b, i) => b.data === tx.blocks[i].data && skHex(b.bytes) === skHex(tx.blocks[i].bytes)), frames.length, frames.every(f => skWhole(f.bytes)),
        frames.map((f, k) => skHex(f.bytes.slice(at[k], at[k] + 1024), "")).join("") === skHex(tx.memory, "")];
    })()`);
    assert.deepEqual([...ok], [0, true, 4, true, true], data);
  }
});

test("the decoder repairs any 15 symbols and refuses 16", () => {
  const got = get(`(() => {
    const sent = skSend({ data: "gradients" }).pairs[2][1], rand = labRandom(2);
    return Array.from({ length: 40 }, (_, k) => {
      const n = k < 20 ? 15 : 16, word = sent.slice(), at = new Set();
      while (at.size < n) at.add(Math.floor(rand() * 544));
      for (const i of at) word[i] ^= 1 + Math.floor(rand() * 1023);
      const r = skCorrect(word);
      return r ? skDiffer(r.word, sent) * 1000 + r.fixed : null;
    });
  })()`);
  assert.deepEqual([...got], [...Array(20).fill(15), ...Array(20).fill(null)]);
});

test("gaps between frames average 12 bytes", () => {
  const n = get(`(() => { const f = skSend({ data: "zeros" }).frames[1], blocks = skEncode(Array(80).fill(f), 80 * 160), starts = blocks.flatMap((b, i) => b.type === 0x78 ? [i * 8] : []);
    return (starts.at(-1) - starts[0]) / 79 - f.length; })()`);
  assert.ok(Math.abs(n - 12) < .2, String(n));
});

test("the standard's error rate gives the standard's frame loss", () => {
  assert.ok(Math.abs(get("skFrameLoss(2.4e-4, true)") / 1.7e-12 - 1) < .02);
});

test("a goal is met exactly by the settings that deserve it", () => {
  const knobs = get("SK_KNOBS"), all = (i, f) => {     // every combination of the chapter's knobs
    let sets = [{ ...chapters[i].start }];
    for (const k of chapters[i].knobs) sets = sets.flatMap(o => knobs[k].values.map(v => ({ ...o, [k]: v })));
    for (const o of sets) { const now = run(o); assert.equal(chapters[i].goal({ now, answered: true, tried: new Set([now]) })[0], f(now), JSON.stringify(o)); }
  };
  all(1, r => r.bus.rate >= 50e9);
  all(2, r => r.o.mtu === 4096 && r.o.msg >= 4096);
  all(3, r => r.o.code === "256b257b");
  all(4, r => r.o.scr && r.o.data === "zeros");
  all(5, r => r.o.fec && r.o.ber === 2.4e-4);
  all(6, r => r.o.skew === 180 && r.o.cross && r.o.buffer === 5120);
  all(7, r => r.o.lanes === 4 && r.o.pam4 && r.o.gray);
  all(8, r => r.o.loss === 8.5);
  all(9, r => r.o.fec && r.trip.good.includes(false));
  for (const buffer of knobs.buffer.values) for (const skew of knobs.skew.values) {
    const d = run({ ...chapters[6].start, skew, buffer, cross: true }).desk;
    assert.equal(d.good === d.words, d.need <= buffer, `${skew} ns, ${buffer} bits`);
  }
});

test("the whole trip has more than one answer, and each target matters", () => {
  const goal = chapters[10].goal, base = { ...chapters[10].start, gen: 5, reads: 128, mtu: 4096, msg: 1 << 20, loss: 3 }, met = o => goal({ now: run({ ...base, ...o }) })[0];
  assert.ok(met({}) && met({ metres: 500 }) && met({ msg: 1 << 21, loss: 8 }));
  for (const o of [{ gen: 4 }, { reads: 64 }, { mtu: 2048 }, { msg: 65536 }, { msg: 1 << 22 }, { loss: 9 }]) assert.ok(!met(o), JSON.stringify(o));
});

test("the editor gets one optical lane with the chosen loss", () => {
  const i = open("stack", get("skDesign")(run({ ...chapters[8].start, loss: 6 }))).instances;
  assert.equal(i.FIB1.settings.length_km * i.FIB1.settings.atten_db_km, 6);
  assert.equal(i.LAS1.settings.power, .00125);
});
