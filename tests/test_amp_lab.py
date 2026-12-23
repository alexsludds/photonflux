"""The single-transistor lab (webapp/static/amp-lab.js) against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import js, needs_node, solve

pytestmark = needs_node


@pytest.mark.parametrize("design", [
    {"topo": "cs", "rs": 1e4}, {"topo": "cg", "rs": 50, "w": 100, "amps": 2e-3, "rd": 300}, {"topo": "cg", "rs": 1e4, "cp": 1e-13},
    {"topo": "cd", "rs": 2000, "rl": 300, "cl": 2e-13, "w": 100, "amps": 2e-3}, {"topo": "deg", "re": 100}, {"topo": "casc", "rs": 1e4}],
    ids=lambda d: f"{d['topo']}-{d['rs'] if 'rs' in d else 1000:g}")
def test_gain_matches_the_circuit_solver(design):
    mine = js("amp", """(() => { const r = amRun({ ...AM_START, ...design }), analysis = {}, sch = {};
        amBuild(sch, amDesign(r), analysis); return { db: r.db, sch, analysis }; })()""", design=design)
    got = solve(mine["sch"], mine["analysis"])
    db = next(v for k, v in got.items() if k != "x" and len(v) == len(got["x"]) and "phase" not in k.lower() and "∠" not in k)
    f = got["x"]
    want = np.interp(np.log(f), np.log(np.logspace(6, 11, len(mine["db"]))), mine["db"])
    near = want > want[0] - 15
    print(list(got), db[0], want[0], np.abs(db - want)[near].max())
    assert np.abs(db - want)[near].max() < 0.5
