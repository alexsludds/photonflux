const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, chapters, run } = require("./board-lab.cjs")("ec");
const knobs = get("EC_KNOBS"), plain = x => JSON.parse(JSON.stringify(x));

test("each tile flips the bit at its displayed position", () => {
  const svg = { clientWidth: 800, clientHeight: 500, setAttribute() {} };
  const o = chapters[0].start;
  const draw = values => {
    get("ecZoom")(svg, { now: run(values) });
    return [...svg.innerHTML.matchAll(/data-go='([^']+)' aria-label="Flip bit .*?now ([01])"/g)];
  };
  const tiles = draw(o);
  assert.equal(tiles.length, 10);
  tiles.forEach(([, json, bit], i) => {
    const move = JSON.parse(json);
    assert.equal(move.in1, 1 << (9 - i));
    assert.notEqual(draw({ ...o, ...move })[i][2], bit);
  });
});

test("the RS codes are those of IEEE 802.3", () => {
  // Table 91-1, from the highest power down. A single 1 at the end of the data leaves the generator itself as parity.
  const parity = n => [...get("ecEncode")([...new Array(513).fill(0), 1], n)].slice(514);
  assert.deepEqual(parity(14), [904, 6, 701, 32, 656, 925, 900, 614, 391, 592, 265, 945, 290, 432]);
  assert.deepEqual(parity(30), [575, 552, 187, 230, 552, 1, 108, 565, 282, 249, 593, 132, 94, 720, 495, 385, 942, 503, 883, 361, 788, 610, 193, 392, 127, 185, 158, 128, 834, 523]);
});

test("the RS decoder fixes t errors anywhere and flags t + 1", () => {
  const trial = get(`(parity, hits, seed) => {
    const n = 514 + parity, rand = labRandom(seed), flips = new Array(n).fill(0);
    for (let k = 0; k < hits;) { const i = rand() * n | 0; if (!flips[i]) { flips[i] = 1 + (rand() * 1023 | 0); k++; } }
    const r = ecTry(parity, flips); return [r.ok, r.left];
  }`);
  for (let seed = 1; seed <= 25; seed++) for (const [parity, t] of [[14, 7], [30, 15]]) {
    assert.deepEqual([...trial(parity, 1 + seed % t, seed)], [true, 0]);
    assert.deepEqual([...trial(parity, t, seed)], [true, 0]);
    assert.deepEqual([...trial(parity, t + 1, seed)], [false, t + 1]);
  }
});

test("the words to repair are valid, and one flip upsets the circles it lies in", () => {
  for (const { sent, wrong } of get("EC_CASES")) assert.deepEqual([get("ecFailed")(sent), get("ecFailed")(sent ^ 1 << wrong - 1)], [0, wrong]);
  assert.equal(get("ecWeight(ecParity(0))") % 2, 0);
});

test("the sets of words have the distance the text gives", () => {
  for (const { words, d, data } of Object.values(get("EC_SETS"))) {
    assert.equal(Math.min(...words.flatMap(a => words.filter(b => b !== a).map(b => get("ecWeight")(a ^ b)))), d);
    assert.equal(words.length, 2 ** data);
  }
});

test("the line survives two wrong points, not three", () => {
  const end = (off, aligned) => { const r = get("ecPoints")(off, aligned); return r.right ? "right" : r.found ? "wrong" : "none"; };
  assert.deepEqual([0, 1, 2, 3, 4].map(n => end(n, false)), ["right", "right", "right", "none", "none"]);
  assert.deepEqual([0, 1, 2, 3, 4].map(n => end(n, true)), ["right", "right", "right", "wrong", "wrong"]);
});

// Settings that finish a chapter, over every slider position. `tried` holds what else the goal wants to have seen.
function met(i, seen = []) {
  const c = chapters[i], out = [];
  const walk = (names, o) => {
    if (names.length) { for (const v of knobs[names[0]].values) walk(names.slice(1), { ...o, [names[0]]: v }); return; }
    const now = run(o);
    if (c.goal({ now, tried: new Set([run(c.start), ...seen.map(v => run({ ...c.start, ...v })), now]), answered: true })[0]) out.push(c.knobs.map(k => o[k]));
  };
  walk(c.knobs, c.start);
  return JSON.parse(JSON.stringify(out));
}
test("only the right settings finish a chapter", () => {
  const flips = i => met(i[0], i[1]).map(([x]) => get("ecWeight")(x));
  assert.ok(!chapters[0].goal({ now: run({ ...chapters[0].start, in1: 5 }), tried: new Set([run({ ...chapters[0].start, in1: 1 }), run({ ...chapters[0].start, in1: 5 })]) })[0], "one symbol is not enough");
  const say = (...steps) => { const all = steps.map(v => run({ ...chapters[0].start, ...v })); return chapters[0].goal({ now: all.at(-1), tried: new Set(all) }); };
  assert.match(say({ in1: 1 }, { in1: 1, in2: 1 }, { in1: 1 })[1], /^One wrong bit/);
  assert.ok(say({ in1: 1 }, { in1: 1, in2: 1 }, { in1: 3, in2: 1 })[0], "either order will do");
  assert.deepEqual(met(1), [[1e-17], [1e-18]]);
  assert.deepEqual(flips([2, [{ trip: 1 }]]), [2, 2, 2, 3]);
  assert.ok(met(2).length === 0 && met(3).length === 0 && met(4).length === 0 && met(5).length === 0, "these take more than one try");
  assert.deepEqual(met(5, [{ word: 1, guess: 13 }, { word: 2, guess: 18 }]), [[31, 3]]);
  assert.deepEqual(met(6), [["two", 1], ["two", 2], ["two", 4]]);
  assert.ok(met(3, [{ copies: 4, miss: 3 }]).every(([n, miss]) => 2 * get("ecWeight")(miss & (1 << n) - 1) > n));
  assert.deepEqual(met(7, [{ off: 3 }]), [[3, true]]);
  assert.deepEqual(met(8, [{ hits: 15 }]), [[16]]);
  assert.deepEqual(met(9, [{ bursts: 1, length: 141 }]), [[16, 1]]);
});
