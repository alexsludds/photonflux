"""The traveling-wave modulator lab (webapp/static/tw-lab.js) against the circuit
solver's pn_phase_shifter_tw and stateye's TDECQ."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, solve

pytestmark = needs_node
UI = 1 / 106.25e9


@pytest.mark.parametrize("design", [{"len": 1.5}, {"len": 1.5, "lock": 30, "even": True}], ids=["quadrature", "below"])
def test_light_matches_the_circuit_solver(design):
    doc = example("59_tw_mzm_pam4_106g")
    sch = js("tw", """labDocument(doc, labCases["59_tw_mzm_pam4_106g"], twDesign(twRun({ ...TW_START, ...design }))).schematic""", doc=doc, design=design)
    a = sch["instances"]["PA"]["settings"]
    sch["probes"].append({"name": "emf", "at": "PA,p1"})
    got = solve(sch, doc["analysis"])
    n = 4096
    t = got["x"][-1] - 127 * UI * (1 - np.arange(n) / n)          # the last full pattern
    light = np.interp(t, got["x"], got["ptx"])
    drive = (np.interp(t, got["x"], got["emf"]) - (a["v0"] + a["v1"]) / 2) / ((a["v1"] - a["v0"]) / 2)
    mine = 1e3 * np.array(js("tw", "twLight({ ...TW_START, ...design }, Float64Array.from(drive), 127 * TW_UI)", design=design, drive=drive.round(6).tolist()))
    # the lab leaves out the light's own delay through the modulator
    best = min(np.sqrt(np.mean((np.roll(mine, k) - light) ** 2)) for k in range(-80, 81))
    assert best < 0.02 * np.ptp(light)


@pytest.mark.parametrize("design", [{"len": 1.5}, {"len": 3, "z0": 75, "nrf": 2.6}, {"z0": 75, "nrf": 2.6, "lock": 30}, {"z0": 75, "nrf": 2.6, "lock": 30, "even": True}])
def test_tdecq_matches_stateye(design):
    from photonflux import signals
    from photonflux.tdec import measure_pam4
    # stateye needs the standard's PRBS13Q; the lab scores a 256-symbol de Bruijn pattern
    sym = np.roll(signals.pam4_gray(np.tile(signals.prbs(13), 2)), 64)
    sym = np.append(sym, sym[0])          # 8192 symbols, for the FFT
    level = np.round((sym - sym.min()) / np.ptp(sym) * 3).astype(int)
    light, tdecq = js("tw", """(() => { const o = { ...TW_START, ...design };
        return [twLight(o, twPattern(level, twLevels(o).drive), 8192 * TW_UI).map(v => +(v * 1e3).toPrecision(7)), twRun(o).eye.tdecq]; })()""", design=design, level=level.tolist())
    m = measure_pam4(np.array(light), UI / 32, 1 / UI, ser=4.56e-4, ffe_taps=15, ffe_pre=3, dfe_taps=0, symbols=level)
    print(design, tdecq, m["tdecq_outer"])
    assert tdecq == pytest.approx(m["tdecq_outer"], abs=0.2)
