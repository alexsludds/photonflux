"""The Vernier laser lab's mirror (webapp/static/vl-lab.js) against the circuit solver:
two rings of couplers and waveguides."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, solve

pytestmark = needs_node


def test_mirror_matches_the_circuit_solver():
    doc = js("vl", "labDocument(doc, labCases.vl, { r2: 103, kappa: .05 })", doc=example("33_vernier_dual_ring"))
    got = solve(doc["schematic"], {**doc["analysis"], "start": 1307.0, "stop": 1313.0, "points": 6001})
    ghz = 299792458 / got["x"] - 299792458 / 1310.0
    one, both = np.array(js("vl", "[f.map(x => vlRing(VL_R1, .05, x).power), f.map(x => vlRing(VL_R1, .05, x).power * vlRing(103, .05, x).power)]", f=ghz.tolist()))
    laser = 1.0                          # mW
    for mine, probe in ((one, "drop1"), (both, "drop2")):
        db, ref = 10 * np.log10(mine), 10 * np.log10(got[probe] / laser)
        near = np.abs(ghz) < 150         # the circuit's waveguides are dispersive, which shifts far lines
        lit = near & (db > -45)
        print(probe, np.abs(db - ref)[lit].max(), db.max(), ref.max())
        assert np.abs(db - ref)[lit].max() < 0.5
        # every line's height, over the whole sweep
        peaks = [m for m in range(1, len(db) - 1) if db[m] > max(db[m - 1], db[m + 1]) and db[m] > -20]
        for m in peaks:
            assert ref[max(0, m - 60):m + 60].max() == pytest.approx(db[m], abs=0.5)
