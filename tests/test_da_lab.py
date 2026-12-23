"""The distributed amplifier lab (webapp/static/da-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import js, needs_node, solve

pytestmark = needs_node


@pytest.mark.parametrize("design", [{"n": 6, "w": 60, "vgs": 0.9, "pad": 1.25, "lift": 1.4}, {"n": 3, "w": 40, "casc": True}], ids=["plain", "cascode"])
def test_gain_matches_the_circuit_solver(design):
    mine = js("da", """(() => { const r = daGo({ ...DA_START, ...design }), analysis = {}, sch = {};
        daBuild(sch, daDesign(r), analysis); return { f: [...DA_F], db: r.s21, sch, analysis }; })()""", design=design)
    got = solve(mine["sch"], mine["analysis"])
    f = np.asarray(got["x"])
    db = 6.0206 + np.asarray(next(v for k, v in got.items() if k != "x" and len(v) == len(f) and "phase" not in k.lower() and "∠" not in k))
    band = (f > 1e9) & (f < 5e10)
    off = db[band] - np.interp(f[band], mine["f"], mine["db"])
    print(np.round(off, 3))
    assert np.abs(off).max() < 0.4


@pytest.mark.parametrize("cells", [0, 1, 4], ids=["single", "peaked", "lines"])
def test_ring_driver_matches_the_circuit_solver(cells):
    mine = js("da", """(() => { const r = dvRun({ cells, rd: 35, ring: 300 }), analysis = {}, sch = {};
        daBuild(sch, daDesign(r), analysis);
        return { t: [...r.v.keys()].map(i => i * DV_UI / LAB_OSR), v: r.v, skip: DV.skip * DV_UI, sch, analysis }; })()""", cells=cells)
    got = solve(mine["sch"], mine["analysis"])
    t = np.asarray(mine["t"])
    unit = 1e-9 if got["x"][-1] > 1e-3 else 1.0
    late = t > mine["skip"]
    off = (np.interp(t, got["x"] * unit, next(v for k, v in got.items() if k.startswith("ring_v"))) - mine["v"])[late]
    print(np.sqrt(np.mean(off**2)), np.abs(off).max())
    assert np.sqrt(np.mean(off**2)) < 0.03 and np.abs(off).max() < 0.08
