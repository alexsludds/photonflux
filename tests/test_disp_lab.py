"""The dispersion lab (webapp/static/disp-lab.js) against the circuit solver: PAM4 light
with chirp behind a fiber, and the coherent link that the editor opens."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, simulate, solve

pytestmark = needs_node
BAUD = 53.125e9


@pytest.mark.parametrize("km, alpha", [(4, 0), (4, -0.5), (4, 1), (10, 0)])
def test_light_matches_the_circuit_solver(km, alpha):
    lab = js("disp", "({ d: dsD(1550), edge: DS_EDGE, angle: DS_LEVELS.map(p => Math.acos(Math.sqrt(p))) })")
    ui, angle = 1 / BAUD, np.array(lab["angle"])
    # an MZM with cos^2(u) of light at drive u [rad], then a phase of alpha (pi/4 - u) from the same drive
    shift = [float((angle[k] - angle[0]) / (angle[3] - angle[0]) - k / 3) for k in (1, 2)]
    inst = {
        "LAS": ("cw_laser", {"power": 1e-3, "wavelength_nm": 1550.0}),
        "V": ("prbs", {"mode": "pam4", "order": 9, "v0": float(angle[0]), "v1": float(angle[3]), "tr": lab["edge"] * ui, "level1_shift": shift[0], "level2_shift": shift[1]}),
        "MZM": ("mzm", {"vpi": np.pi / 2, "vbias": 0.0, "il_db": 0.0, "er_db": 80.0, "cel": 1e-16}),
        "PS": ("phase_shifter", {"vpi": -np.pi / alpha if alpha else 1e9, "vbias": 0.0, "cel": 1e-16}),
        "FIB": ("fiber_cd", {"length_km": float(km), "D_ps": lab["d"], "lambda_nm": 1550.0, "atten_db_km": 0.0, "fit_bw": 80e9 if km < 5 else 60e9, "n_poles": 48}),
        "T": ("opt_term", {}), "G": ("ground", {})}
    wires = [("LAS,p1", "MZM,pin"), ("LAS,p2", "G,p1"), ("V,p1", "MZM,vp"), ("V,p2", "G,p1"), ("MZM,vn", "G,p1"), ("MZM,pout", "PS,pin"), ("V,p1", "PS,vp"), ("PS,vn", "G,p1"),
             ("PS,gnd", "G,p1"), ("PS,pout", "FIB,p1"), ("FIB,p2", "T,p1")]
    sch = {"instances": {k: {"type": t, "x": 0, "y": 0, "rot": 0, "settings": s} for k, (t, s) in inst.items()}, "wires": [{"from": a, "to": b} for a, b in wires],
           "probes": [{"name": "light", "at": "FIB,p2"}, {"name": "drive", "at": "V,p1"}], "globals": {"baud": BAUD}}
    got = solve(sch, {"mode": "transient", "t_stop": 512 * ui, "points": 512 * 32 + 1})
    drive = np.interp((np.arange(512) + 0.5) * ui, got["x"], got["drive"])
    levels = np.argmin(np.abs(drive[:, None] - angle[None, :]), axis=1)
    assert np.abs(drive - angle[levels]).max() < 1e-3
    mine = np.array(js("disp", """(() => { const { re, im } = dsArrive(dsLink({ ...DS_START, km, alpha }), dsModulate(Uint8Array.from({ length: DS_N }, (_, k) => levels[k % 512]), alpha, 0));
        return Array.from({ length: 512 * DS_OSR }, (_, i) => +(re[i] ** 2 + im[i] ** 2).toPrecision(7)); })()""", km=km, alpha=alpha, levels=levels.tolist()))
    # the fiber block delays the light: find that delay, and compare the middle of the record
    at = np.arange(40 * 4, 460 * 4)
    err = min(np.sqrt(np.mean((np.interp((at / 4 + 0.5) * ui + d, got["x"], got["light"]) - mine[at]) ** 2)) for d in np.arange(0, 400e-12, 0.25e-12))
    print(km, alpha, err / np.ptp(mine))
    assert err < 0.03 * np.ptp(mine)


def test_example_recovers_the_constellation():
    doc = example("62_coherent_long_fiber")
    cfg = {"probe_i": "i", "probe_q": "q"}
    res = simulate.run({"schematic": doc["schematic"], "analysis": {**doc["analysis"], "coherent": {**cfg, "eq": "ls", "eq_taps": 65}}})
    assert res["ok"], res.get("error")
    assert res["coherent"]["counted"]["ber"] == 0 and res["coherent"]["snr_db"] > 20
    import coherent
    pattern = {"P": {"mode": "qam", "ui": 1 / BAUD, **doc["schematic"]["instances"]["SI"]["settings"]}}
    plain = coherent.coherent_report(res, {"patterns": pattern}, cfg, [])
    assert plain["counted"]["ber"] > 0.2          # what arrives without the FFE
    short = coherent.coherent_report(res, {"patterns": pattern}, {**cfg, "eq": "ls", "eq_taps": 31}, [])
    assert short["snr_db"] < 8
