const { test } = require("node:test");
const assert = require("node:assert/strict");
const { run, knobs, goals } = require("./disp-goals.cjs");

goals({ 0: [[1311, 10], [1311, 15], [1311, 20], [1311, 40], [1311, 80]], 1: [[2.5]], 2: [[106.25e9, .6]], 3: [[5]], 4: [[-.75], [-.5]], 5: [[.5], [.75]], 6: [[-1, 5]], 8: [[129, true]] });

test("the reach that the texts quote is the longest on the slider", () => {
  const longest = o => Math.max(...knobs.km.values.filter(km => run({ nm: 1550, baud: 53.125e9, alpha: 0, taps: 1, qam: 0, field: false, complex: false, quiet: false, snr: 22, ...o, km }).ber <= 2.4e-4));
  assert.deepEqual([longest({}), longest({ baud: 106.25e9 }), longest({ baud: 26.5625e9 }), longest({ taps: 129 })], [2.5, .6, 10, 3.5]);
});
