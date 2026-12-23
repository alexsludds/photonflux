const { test } = require("node:test");
const assert = require("node:assert/strict");
const { get, run, open } = require("./board-lab.cjs")("ft");
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);
const start = get("FT_START");

test("the error rate agrees with counted errors", () => {
  const { eq } = run({ ...start, pad: 250, groups: 0 }), n = 200000, rand = get("labRandom")(3), hiss = get("labNormals")(n, 4);
  const sent = Array.from({ length: n }, () => (2 * Math.floor(rand() * 4) - 3) / 3), seen = eq.rest.map((x, k) => [k - eq.at0, x]).filter(x => Math.abs(x[1]) > 1e-4);
  let wrong = 0, bits = 0;
  for (let k = 300; k < n - 300; k++) {
    let y = sent[k] + eq.sigma * hiss[k];
    for (const [d, x] of seen) y += x * sent[k - d];
    const level = Math.min(3, Math.max(0, Math.round((3 * y + 3) / 2)));
    wrong += level !== Math.round((3 * sent[k] + 3) / 2); // Gray coding: one bit of two for a neighbour
    bits += 2;
  }
  near(wrong / bits / eq.ber, 1, .1);
});

test("a group on the first echo removes every bounce, and one on the second leaves the first", () => {
  const g = .2, N = 20, h = Array.from({ length: 200 }, (_, k) => k >= 5 && (k - 5) % N === 0 ? .1 * g ** ((k - 5) / N) : 0);
  const [first, second] = [N, 2 * N].map(at => get("ftSolve")({ h, at0: 5 }, [...get("ftFixed")(4), at]).rest);
  near(first[5 + N], 0, 4e-3);
  near(first[5 + 2 * N], 0, 2e-3);
  near(second[5 + N], g, 4e-3);
  near(second[5 + 2 * N], 0, 4e-3);
});

test("a design opens as the lab's own channel with a full-length FFE", () => {
  const r = run({ ...get("FT_THREE"), groups: 3, size: 3, g1: 20, g2: 12, g3: 32 }), sch = open("ft", { ...get("ftDesign")(r), file: "x.s2p" });
  assert.equal(sch.instances.CH1.type, "s2p_channel");
  assert.equal(sch.instances.RXFFE1.settings.n_taps, 3 + 1 + 33);
  near(sch.globals.baud, 53.125e9, 1);
});

test("the chapter on spacing needs both bounces gone", () => {
  const at = get("FT_CHAPTERS")[5], met = get("FT_KNOBS").gap.values.filter(gap => at.goal({ now: run({ ...at.start, gap }), tried: new Set([1, 2]) })[0]);
  assert.equal(met.join(), "29,29.2,29.4");
});
