"""The stacked driver lab (webapp/static/drv-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np

from lab_js import js, needs_node, solve

pytestmark = needs_node


def test_waveforms_match_the_circuit_solver():
    mine = js("drv", """(() => { const r = drRun({ ...DR_START, vh: 2.8, vc: .2, kc: 1.25, late: .1 }), analysis = {}, sch = {};
        drBuild(sch, drDesign(r), analysis);
        return { t: [...r.v.out.keys()].map(i => i * DR_UI / LAB_OSR), out: [...r.v.out], mid_n: [...r.v.mn], mid_p: [...r.v.mp], skip: DR.skip * DR_UI, sch, analysis }; })()""")
    got = solve(mine["sch"], mine["analysis"])
    t = np.asarray(mine["t"])
    unit = 1e-9 if got["x"][-1] > 1e-3 else 1.0
    late = t > mine["skip"]
    for name in ("out", "mid_n", "mid_p"):
        theirs = np.interp(t, got["x"] * unit, next(v for k, v in got.items() if k.startswith(name)))
        off = (theirs - mine[name])[late]
        print(name, np.sqrt(np.mean(off**2)), np.abs(off).max())
        assert np.sqrt(np.mean(off**2)) < 0.05
        assert abs(np.max(theirs[late]) - np.max(np.asarray(mine[name])[late])) < 0.06
