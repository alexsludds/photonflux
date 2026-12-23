"""The line coding lab (webapp/static/lc-lab.js) against the pattern source and the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, solve

import wavesrc

pytestmark = needs_node


@pytest.mark.parametrize("order", [7, 9, 11, 15, 23, 31])
def test_registers_match_the_prbs_source(order):
    n = 3 * order + 200
    key = np.array(js("lc", "Array.from(lcKey(order, n))", order=order, n=n))
    # both follow one recurrence, so the same first bits give the same sequence
    far, near = wavesrc.PRBS_TAPS[order]
    want = wavesrc.prbs_bits(order, n, seed=5)
    for s in (key, want):
        assert np.array_equal(s[order:], s[order - far:n - far] ^ s[order - near:n - near])


@pytest.mark.parametrize("code, order, cap", [("b64", 58, 1e-9), ("raw", 0, 2.2e-10), ("b8", 0, 1e-9), ("man", 0, 1e-9)])
def test_waveform_matches_the_circuit_solver(code, order, cap):
    got = js("lc", """(() => {
      const r = lcRun({ ...LC_START, data: "text", code, scr: !!order, order: order || 7, loss: 4, cap }), w = r.wave;
      return { v: w.v, open: w.open, at: w.at, rate: r.rate, doc: labDocument(doc, labCases.lc, lcDesign(r)) };
    })()""", doc=example("13_ctle_copper_channel"), code=code, order=order, cap=cap)
    out = solve(got["doc"]["schematic"], got["doc"]["analysis"])
    lab = np.array(got["v"])
    bits = out["x"] * got["rate"] - 1                   # the source waits one bit
    # The lab's pattern repeats and the circuit starts empty, so compare the second half.
    late = (bits > 1024) & (bits < 2040)
    lab_at = lambda shift: np.interp((bits[late] + shift) * 32, np.arange(len(lab)), lab)
    # The solver fits the trace up to 3.5 times half the line rate, which costs a small constant delay.
    shifts = np.arange(0, 0.15, 0.005)
    errors = [np.sqrt(np.mean((out["vout"][late] - lab_at(s)) ** 2)) for s in shifts]
    assert min(errors) < 0.02
    assert shifts[int(np.argmin(errors))] < 0.12
