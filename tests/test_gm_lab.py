"""The gm/ID lab (webapp/static/gm-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import js, needs_node, solve

pytestmark = needs_node


@pytest.mark.parametrize("design", [{"gmid": 16}, {"gmid": 14, "len": 0.25, "lenp": 0.25}, {"gmid": 18, "len": 0.25, "gp": 8, "lenp": 1}, {"gmid": 18, "len": 0.35, "gp": 9, "lenp": 0.35}], ids=str)
def test_amplifier_matches_the_circuit_solver(design):
    mine = js("gm", """(() => { const r = gmAmp({ ...GM_START, view: "amp", ...design }), analysis = {}, sch = {};
        gmBuild(sch, gmDesign(r), analysis); return { db: r.db, gbw: r.gbw, sch, analysis }; })()""", design=design)
    got = solve(mine["sch"], mine["analysis"])
    f = got["x"]
    db = next(v for k, v in got.items() if k != "x" and len(v) == len(f) and "phase" not in k.lower() and "∠" not in k)
    k = int(np.argmax(np.asarray(db) < 0))
    cross = np.exp(np.interp(0, [db[k], db[k - 1]], np.log([f[k], f[k - 1]])))
    print(db[0], mine["db"][0], cross / mine["gbw"])
    assert db[0] == pytest.approx(mine["db"][0], abs=0.5)
    assert cross == pytest.approx(mine["gbw"], rel=0.04)
