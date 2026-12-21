"""Self-heating ring modulator: the native part (webapp/catalog.py), its fast
long-pattern solver (webapp/longrun.py) and the SSPR pattern that drives it.

Steady state is pinned to the analytic Lorentzian and the heat balance, the
long-pattern solver to the circuit solver sample by sample, and example 58 at
1M symbols to the reduced thermal ODE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import circuit_helpers  # noqa: F401  (64-bit JAX)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))

import longrun  # noqa: E402
import simulate  # noqa: E402
import wavesrc  # noqa: E402

C0 = 2.99792458e8
RADIUS, N_G, LOSS, KAPPA2 = 7.5e-6, 4.0, 7000.0, 0.10   # catalog defaults
HEAT, RTH, TAU_TH, PM_K, PM_V = 0.7, 4.0e3, 1e-7, 60.0, 45.0
EXAMPLE = ROOT / "webapp/examples/58_ring_thermal_wander.json"


def through(lam_nm, res_nm):
    """All-pass Lorentzian power transmission."""
    circ, v_g = 2 * np.pi * RADIUS, C0 / N_G
    inv_i = LOSS * np.log(10) / 10 * v_g / 2
    inv_e = KAPPA2 * v_g / (2 * circ)
    tau = 1 / (inv_i + inv_e)
    d = tau * 2 * np.pi * C0 * (1 / lam_nm - 1 / res_nm) * 1e9
    return ((1 - 2 * tau * inv_e) ** 2 + d ** 2) / (1 + d ** 2)


def bench(ring=None, pattern=None, power=2e-3, baud=53.125e9):
    """Laser -> ring -> terminator, driven by one pattern source."""
    return {
        "globals": {"baud": baud},
        "instances": {
            "LAS": {"type": "cw_laser", "settings": {"power": power, "wavelength_nm": 1309.98}},
            "PAT": {"type": "prbs", "settings": {"v0": 0.0, "v1": 2.0, "tr": 8e-12, **(pattern or {})}},
            "RING": {"type": "ring_mod_thermal", "settings": ring or {}},
            "T": {"type": "opt_term", "settings": {}}, "G": {"type": "ground", "settings": {}}},
        "wires": [["LAS,p1", "RING,pin"], ["LAS,p2", "G,p1"], ["PAT,p1", "RING,vp"],
                  ["PAT,p2", "G,p1"], ["RING,vn", "G,p1"], ["RING,pout", "T,p1"]],
        "probes": [{"name": "p", "at": "RING,pout"}, {"name": "dT", "at": "RING,temp"}]}


def solve(sch, **analysis):
    res = simulate.run({"schematic": sch, "analysis": analysis})
    assert res["ok"], res.get("error")
    return res, {t["name"]: np.asarray(t["values"], float) for t in res["traces"]}


@pytest.mark.parametrize("heat_frac", [0.0, HEAT])
def test_dc_is_the_lorentzian_with_balanced_heat(heat_frac):
    sch = bench({"heat_frac": heat_frac})
    sch["instances"]["PAT"] = {"type": "vdc", "settings": {"V": 0.0}}
    res, got = solve(sch, mode="dcsweep", instance="PAT", param="V", start=-1, stop=3, points=9)
    v, out, temp = np.asarray(res["x"]), got["p"] * 1e-3, got["dT"]
    # all light that does not leave is lost in the ring; heat_frac of it is heat
    np.testing.assert_allclose(temp, RTH * heat_frac * (2e-3 - out), atol=2e-5)
    np.testing.assert_allclose(
        out / 2e-3, through(1309.98, 1310 + (PM_V * v + PM_K * temp) * 1e-3), atol=1e-5)
    if heat_frac:       # blue-side laser: a 0 (low drive) runs hotter
        assert temp.min() > 1.0 and np.all(np.diff(temp) < 0)


def test_every_dc_start_is_on_the_locked_branch():
    """A bistable ring: operating point, DC sweep and AC all describe the hot one."""
    sch = bench({"lambda_res_nm": 1309.37}, power=6e-3)
    sch["instances"]["PAT"] = {"type": "vdc", "settings": {"V": 1.0}}
    sch["probes"] += [{"name": "in_t", "at": "PAT,p1"}, {"name": "out_t", "at": "RING,temp"}]
    op = simulate.run({"schematic": sch, "analysis": {"mode": "dc"}})
    temp = {r["name"]: r["value"] for r in op["rows"]}["dT"]
    assert temp > 5.0                                       # the cold branch is below 1 K

    _, got = solve(sch, mode="dcsweep", instance="PAT", param="V", values=[0.99, 1.0, 1.01])
    assert got["dT"][1] == pytest.approx(temp, rel=1e-6)
    slope = (got["dT"][2] - got["dT"][0]) / 0.02
    # the swept value is one of the ring's own settings
    _, tuned = solve(sch, mode="dcsweep", instance="RING", param="lambda_res_nm",
                     values=[1309.36, 1309.37])
    assert tuned["dT"][1] == pytest.approx(temp, rel=1e-6)
    assert tuned["dT"][0] - temp == pytest.approx(slope * -0.01 / (PM_V * 1e-3), rel=0.05)

    # dT answers the drive with one pole, moved from 1/(2 pi tau_th) by how much a
    # warmer ring absorbs: up on the hot branch, down on the cold one
    def absorbed(t):
        return RTH * HEAT * 6e-3 * (1 - through(1309.98, 1309.37 + (PM_V + PM_K * t) * 1e-3))
    pole = (1 - (absorbed(temp + 1e-3) - absorbed(temp - 1e-3)) / 2e-3) / (2 * np.pi * TAU_TH)
    assert pole > 2 / (2 * np.pi * TAU_TH)
    res, _ = solve(sch, mode="ac", f_start=1e3, f_stop=1e8, points=101)
    rel = next(t for t in res["traces"] if t.get("probe") == "out_t")["values"]
    np.testing.assert_allclose(rel, -10 * np.log10(1 + (np.array(res["x"]) / pole) ** 2), atol=0.1)


@pytest.mark.parametrize("pattern,cold,power", [
    ({"sequence": "sspr"}, 1310.0, 2e-3),
    ({"mode": "pam4", "order": 13, "ffe_post": -0.1}, 1310.0, 2e-3),
    ({"sequence": "sspr"}, 1309.37, 6e-3)])       # bistable: both start locked
def test_long_pattern_matches_the_circuit_solver(pattern, cold, power):
    """Same drive, same equations, two solvers: compare every sample. A 5 ns
    thermal time constant puts the whole warm-up inside 1000 symbols."""
    n, ui = 1000, 1 / 53.125e9
    sch = bench({"tau_th_s": 5e-9, "lambda_res_nm": cold}, pattern, power)
    _, slow = solve(sch, mode="transient", t_stop=n * ui, points=8 * n + 1, dtmax=ui / 64)

    rings = longrun._find_rings(simulate.with_global_ui(sch), ValueError)
    ring, laser, pat = rings["RING"]
    cell, table, _ = longrun.drive_table(pat, n)
    trace, temp = longrun.solve_ring(ring, laser["power"], cell, table, ui)
    fast = trace[:, longrun.SPS // 8 - 1::longrun.SPS // 8].ravel()
    assert np.ptp(temp) > 0.15                         # it did warm or cool
    np.testing.assert_allclose(temp, slow["dT"][:-1:8], atol=2e-3)
    # 1% of the swing, on the steepest edge
    # (the last symbol differs: only the circuit's pattern runs on past the end)
    np.testing.assert_allclose(fast[:-8], slow["p"][1:-8], atol=0.01 * np.ptp(fast))


def test_example_58_settles_then_wanders_with_the_pattern():
    doc = json.loads(EXAMPLE.read_text())
    res, got = solve(doc["schematic"], **doc["analysis"])
    n, ui = 1_000_000, 1 / 53.125e9
    assert res["kind"] == "long" and res["eyes"]["p_hot"]["symbols"] == n
    assert np.sum(res["eyes"]["p_hot"]["hist"]) == n * longrun.FOLD     # nothing dropped

    # reduced ODE: optics follow dT instantly, driven by each bin's share of 1s.
    # ISI moves the mean absorption a little, so it agrees to 0.12 K of 10.9.
    ring = doc["schematic"]["instances"]["HOT"]["settings"]
    p_in = doc["schematic"]["instances"]["LASH"]["settings"]["power"]

    def heat(ones, temp):
        off, on = (1 - through(1309.98, ring["lambda_res_nm"] + (PM_V * 2 * bit + PM_K * temp) * 1e-3)
                   for bit in (0, 1))
        return RTH * HEAT * p_in * ((1 - ones) * off + ones * on)

    temp = RTH * HEAT * p_in               # idle at 0, SSPR's first bit, locked
    for _ in range(4000):
        temp += 0.02 * (heat(0, temp) - temp)
    ode, step = [], n * ui / longrun.BINS
    for ones in np.resize(wavesrc.sspr_bits(), n).reshape(longrun.BINS, -1).mean(1):
        start = temp
        for _ in range(20):
            temp += step / 20 / TAU_TH * (heat(ones, temp) - temp)
        ode.append((start + temp) / 2)
    dt = got["dT"]
    np.testing.assert_allclose(dt, ode, atol=0.12)
    late = slice(-300, None)
    assert np.corrcoef(dt[late], ode[late])[0, 1] > 0.95    # the same wander

    # the twin has the same levels without the wander
    level = {k: got[f"p_{k[:-1]} level {k[-1]}"] for k in ("hot0", "hot1", "cold0", "cold1")}
    eye = level["cold1"].mean() - level["cold0"].mean()
    for bit, wander in ("0", 0.195), ("1", 0.16):
        assert np.ptp(level["hot" + bit][late]) / eye == pytest.approx(wander, abs=0.03)
        assert np.ptp(level["cold" + bit]) / eye < 0.002
        assert level["hot" + bit][late].mean() == pytest.approx(level["cold" + bit].mean(), abs=0.02)

    pytest.importorskip("stateye")
    hot, cold = (np.array(res["eyes"][k]["tdec_db"]) for k in ("p_hot", "p_cold"))
    assert np.isnan(hot[0]) and cold[0] == pytest.approx(cold[10], abs=0.05)
    assert hot[10] - cold[10] == pytest.approx(0.58, abs=0.1)


@pytest.mark.parametrize("sequence,family", [("sspr", "8180"), ("prbs", "4140")])
def test_tdec_from_histograms_matches_stateye(sequence, family):
    pytest.importorskip("stateye")
    from photonflux import tdec

    ui, n = 1 / 53.125e9, 40000
    sch = simulate.with_global_ui(bench({}, {"sequence": sequence}, power=6e-3))
    ring, laser, pat = longrun._find_rings(sch, ValueError)["RING"]
    cell, table, symbol = longrun.drive_table(pat, n)
    power, _ = longrun.solve_ring(ring, laser["power"], cell, table, ui)
    got = longrun.tdec_by_skip(power, symbol, ui)
    ref = tdec.measure(power[n // 2:].ravel(), ui / longrun.SPS, 1 / ui, s_noise_mW=0,
                       oma_type=family, strict=False)
    assert got["oma"][10] == pytest.approx(ref[f"oma_{family}"], rel=0.005)
    assert got["tdec_db"][10] == pytest.approx(ref[f"tdec_{family}"], abs=0.03)


def test_sspr_is_the_oif_pattern():
    """The check bits printed in OIF-CEI-03.1 section 2.D.2."""
    bits = wavesrc.sspr_bits()
    text = "".join(map(str, bits))
    starts = np.cumsum([0, 5437, 73, 5437])
    begins = ["0" * 8 + "1" + "0" * 11 + "1" + "0" * 12 + "1", "1" + "0" * 72,
              "1" * 28 + "0" * 25 + "111" + "0" * 22, "1010101001010101010110101010101011011010"]
    assert len(bits) == 32762
    for start, begin in zip(starts, begins):
        assert text[start:].startswith(begin)
    np.testing.assert_array_equal(bits[16381:], 1 - bits[:16381])
    sent = wavesrc._symbols({"sequence": "sspr"}, 40000)
    np.testing.assert_array_equal(sent, np.resize(bits, 40000))


@pytest.mark.parametrize("change,message", [
    (lambda s: s["instances"].update(R={"type": "resistor", "settings": {}}), "no model for R"),
    (lambda s: s["wires"].pop(0), "one CW laser"),
    (lambda s: s["wires"].pop(2), "one pattern source"),
    (lambda s: s["wires"].pop(4), "vn grounded"),
    (lambda s: s["instances"]["PAT"]["settings"].update(rj_ui=0.02), "no jitter model"),
    (lambda s: s["instances"]["PAT"]["settings"].update(sequence="sspr", mode="pam4"), "sspr sequence is NRZ"),
    (lambda s: s["probes"][0].update(at="PAT,p1"), "records pout and temp"),
    (lambda s: s["instances"]["RING"]["settings"].update(tau_th_s=-1e-7), "tau_th_s must be positive"),
    (lambda s: s["instances"]["RING"]["settings"].update(kappa2=0), "kappa2 must be positive"),
    (lambda s: s["instances"]["LAS"]["settings"].update(power=0), "laser power above 0"),
])
def test_long_pattern_rejects_what_it_does_not_model(change, message):
    sch = bench()
    change(sch)
    res = simulate.run({"schematic": sch, "analysis": {"mode": "long", "symbols": 1000}})
    assert not res["ok"] and message in res["error"]


def test_long_pattern_warns_when_temperature_follows_the_symbols():
    for tau, warns in (1e-7, False), (1e-10, True):
        res, _ = solve(bench({"tau_th_s": tau}), mode="long", symbols=1000)
        assert any("tau_th_s" in line for line in res["log"]) == warns
