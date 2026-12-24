"""The distributed modulator driver lab (webapp/static/dm-lab.js) against the circuit solver:
every SKY130 transistor, both arms with their junctions, and the light's own delay."""
from __future__ import annotations

import numpy as np

from lab_js import example, js, needs_node, solve

pytestmark = needs_node
UI = 1 / 53.125e9


def test_light_and_drain_stress_match_the_circuit_solver():
    doc = example("65_distributed_mzm_driver")
    got = solve(doc["schematic"], doc["analysis"])
    n = 4096
    t = got["x"][-1] - 127 * UI * (1 - np.arange(n) / n)          # the last full pattern
    light, emf, tail, peak = (np.interp(t, got["x"], got[k]) for k in ("ptx", "emf", "v_tail", "v_peak"))
    mine = js("dm", """(() => { const { c, o, eye } = dmRun(DM_BEST);
        const [v, tail, peak] = dmPass(emf.map(x => x - DM.vgs), 127 * DM_UI, f => { const h = dmResponse(c, f); c.net.at(f, { g0: 1 / 2 / DM.end }); return [h, dmRead(c, "de"), dmRead(c, "d" + eye.at)]; });
        return { light: v.map(x => 1e3 * twOut(o, x * dmTurn(o))), tail: tail.map(x => DM.vds + x), peak: peak.map(x => DM.vds + x) }; })()""", emf=emf.round(6).tolist())
    a, b = np.fft.rfft(mine["light"]), np.fft.rfft(light)
    f = np.arange(len(a)) / (127 * UI)
    for lo, hi in ((0.1e9, 5e9), (5e9, 15e9), (15e9, 25e9), (25e9, 35e9)):     # each band's size, free of the light's delay
        band = (f > lo) & (f < hi)
        off = 10 * np.log10(np.sum(abs(b[band]) ** 2) / np.sum(abs(a[band]) ** 2))
        print(f"{lo / 1e9:.0f}-{hi / 1e9:.0f} GHz: {off:.2f} dB")
        assert abs(off) < 0.4
    best = min(np.std(np.roll(mine["light"], k) - light) for k in range(-300, 301))      # but for the lock point
    print("shape", best / np.ptp(light), "tail", np.max(mine["tail"]), np.max(tail), "peak", np.max(mine["peak"]), np.max(peak))
    assert best < 0.03 * np.ptp(light)
    for ours, solved in ((mine["tail"], tail), (mine["peak"], peak)):
        # The lab leaves out the bias drop along the metal, so its swing matches and its peak errs on the safe side.
        assert abs(np.ptp(ours) - np.ptp(solved)) < 0.06 and abs((np.max(ours) - np.mean(ours)) - (np.max(solved) - np.mean(solved))) < 0.05
        assert -0.02 < np.max(ours) - np.max(solved) < 0.12
