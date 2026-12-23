"""The receiver lab (webapp/static/tia-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import js, needs_node, solve

pytestmark = needs_node


@pytest.mark.parametrize("design", [{"w": 40, "rf": 500}, {"w": 30, "rf": 2000, "lin": 5e-10}], ids=["plain", "coil"])
def test_transimpedance_matches_the_circuit_solver(design):
    mine = js("tia", """(() => { const r = tiRun({ ...TI_START, ...design }), analysis = {}, sch = {};
        tiBuild(sch, tiDesign(r), analysis); return { f: [...TI_HZ], db: r.db.map(x => x + 20 * Math.log10(r.z0)), sch, analysis }; })()""", design=design)
    got = solve(mine["sch"], mine["analysis"])
    f = np.asarray(got["x"])
    db = np.asarray(next(v for k, v in got.items() if k != "x" and len(v) == len(f) and "phase" not in k.lower() and "∠" not in k)) + 100
    band = (f > 1e9) & (f < 3e10)
    off = db[band] - np.interp(f[band], mine["f"], mine["db"])
    print(off)
    assert np.abs(off).max() < 0.4
