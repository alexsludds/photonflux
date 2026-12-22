"""Current-driven AC and noise checks against simple small-signal circuits."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
import simulate  # noqa: E402


def run(sch, mode):
    result = simulate.run({"schematic": sch, "analysis": {
        "mode": mode, "probe": "out_z", "f_start": 1e5, "f_stop": 1e10,
        "points": 31}})
    assert result["ok"], result.get("error")
    return result


@pytest.mark.parametrize("signal,ground", [("p1", "p2"), ("p2", "p1")])
def test_transimpedance_rc(signal, ground):
    sch = {"instances": {
        "I": {"type": "idc", "settings": {"I": 0.0}},
        "R": {"type": "resistor", "settings": {"R": 500.0}},
        "C": {"type": "capacitor", "settings": {"C": 1e-12}},
        "G": {"type": "ground"}},
        "wires": [[f"I,{signal}", "R,p1"], [f"I,{ground}", "G,p1"],
                  ["R,p2", "G,p1"], ["C,p1", "R,p1"], ["C,p2", "G,p1"]],
        "probes": [{"name": "in_z", "at": f"I,{signal}"},
                   {"name": "out_z", "at": "R,p1"}]}
    result = run(sch, "ac")
    mag, phase = result["traces"]
    z = 500 / (1 + 2j * np.pi * np.array(result["x"]) * 500e-12)
    assert mag["unit"] == "dBOhm"
    np.testing.assert_allclose(mag["values"], 20 * np.log10(abs(z)), atol=1e-4)
    np.testing.assert_allclose(phase["values"], np.angle(z, deg=True), atol=1e-4)


def test_pin_shot_noise():
    sch = {"instances": {
        "L": {"type": "cw_laser", "settings": {"power": 1e-3}},
        "PD": {"type": "photodiode", "settings": {"R": 0.8, "Idk": 1e-6,
                                                    "f3db": 1e9, "Cj": 0.0}},
        "R": {"type": "resistor", "settings": {"R": 100.0}},
        "G": {"type": "ground"}},
        "wires": [["L,p1", "PD,po_p"], ["L,p2", "G,p1"], ["PD,po_n", "G,p1"],
                  ["PD,cat", "G,p1"], ["PD,an", "R,p1"], ["R,p2", "G,p1"]],
        "probes": [{"name": "out_z", "at": "R,p1"}]}
    result = run(sch, "noise")
    shot = next(t for t in result["traces"] if t["name"] == "PD shot")
    assert shot["values"][0] ** 2 == pytest.approx(
        2 * 1.602176634e-19 * 801e-6 * 100**2, rel=1e-4)
    corner = np.argmin(abs(np.array(result["x"]) - 1e9))
    assert shot["values"][corner] ** 2 == pytest.approx(
        shot["values"][0] ** 2 / 2, rel=1e-3)
    assert result["scalars"][0]["value"] == result["rms"] > 0

    sch["instances"]["I"] = {"type": "idc", "settings": {"I": 0.0}}
    sch["wires"] += [["I,p1", "G,p1"], ["I,p2", "R,p1"]]
    sch["probes"] = [{"name": "in_z", "at": "I,p2"},
                     {"name": "out_z", "at": "PD,po_p"}]
    result = simulate.run({"schematic": sch, "analysis": {"mode": "ac"}})
    assert not result["ok"]
    assert "electrical output" in result["error"]


def test_parallel_fets_scale_resistance_and_noise(sky130_available):
    if not sky130_available:
        pytest.skip("SKY130 PDK / openvaf-ir not installed")
    # Vds = 0 keeps the operating point fixed as m changes. Two channels
    # in parallel halve the resistance and the output voltage noise PSD.
    sch = {"instances": {
        "I": {"type": "idc", "settings": {"I": 0.0}},
        "V": {"type": "vdc", "settings": {"V": 1.2}},
        "M": {"type": "sky130_nfet", "settings": {"w_um": 5, "l_um": 0.15}},
        "G": {"type": "ground"}},
        "wires": [["I,p1", "G,p1"], ["I,p2", "M,d"], ["V,p1", "M,g"],
                  ["V,p2", "G,p1"], ["M,s", "G,p1"], ["M,b", "G,p1"]],
        "probes": [{"name": "in_z", "at": "I,p2"},
                   {"name": "out_z", "at": "M,d"}]}
    z, psd = [], []
    for m in (1, 2):
        sch["instances"]["M"]["settings"]["m"] = m
        z.append(10 ** (run(sch, "ac")["traces"][0]["values"][0] / 20))
        psd.append(run(sch, "noise")["traces"][0]["values"][0] ** 2)
    assert z[0] > 0 and psd[0] > 0
    assert z[0] / z[1] == pytest.approx(2, rel=1e-3)
    assert psd[0] / psd[1] == pytest.approx(2, rel=1e-3)

    # The vectorized DC path updates OSDI parameters under a JAX trace.
    sch["instances"]["I"]["settings"]["I"] = 1e-5
    sweep = simulate.run({"schematic": sch, "analysis": {
        "mode": "dcsweep", "instance": "M", "param": "m", "values": [1, 2]}})
    assert sweep["ok"], sweep.get("error")
    v1, v2 = sweep["traces"][0]["values"]
    assert v1 / v2 == pytest.approx(2, rel=0.01)
