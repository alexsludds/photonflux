"""Baud-rate ADC and schematic-driven link reporting."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webapp"))

import linkpost  # noqa: E402
import simulate  # noqa: E402
import wavesrc  # noqa: E402


def test_adc_range_and_clipping():
    cfg = dict(n_bits=2, vfs=4, noise_rms=0, jitter_rms=0)
    wave = np.array([100, 10, 3, 0, -3, -0.2, 0.2, 3])
    y, info = linkpost._adc(wave, 0, 1, len(wave), 1, cfg, 0)
    assert info["lsb"] == 1
    assert info["clipped"] == 0.5
    np.testing.assert_allclose(y[-4:], [-1.5, -0.5, 0.5, 1.5])
    cfg["vfs"] = 0
    _, info = linkpost._adc(wave, 0, 1, len(wave), 1, cfg, 0)
    assert info["vfs"] == 6  # startup excursion excluded
    assert info["clipped"] == 0


def test_aperture_jitter_on_ramp():
    # Unit slope converts rms timing jitter to the same rms voltage error.
    wave = np.arange(16000) / 16
    cfg = dict(n_bits=16, vfs=2000, noise_rms=0, jitter_rms=0.1)
    y, _ = linkpost._adc(wave, 8, 16, 1000, 1, cfg, 0)
    assert np.std(y - wave[8::16]) == pytest.approx(0.1, abs=0.01)


def test_adc_before_equalization():
    sch = {
        "instances": {"A": {"type": "rx_adc", "settings": {"noise_rms": 0.1}},
                      "F": {"type": "rx_ffe", "settings": {"n_taps": 3}},
                      "D": {"type": "rx_dfe", "settings": {"n_taps": 1}},
                      "V": {"type": "vdc"}, "G": {"type": "ground"},
                      "R": {"type": "resistor"}},
        "wires": [{"from": a, "to": b} for a, b in [
            ("V,p1", "A,inp"), ("A,out", "F,inp"), ("F,out", "D,inp"),
            ("D,out", "R,p1"), ("R,p2", "G,p1"), ("V,p2", "G,p1")]],
        "probes": [{"name": "out", "at": "D,out"}],
    }
    _, meta = simulate.schematic_to_netlist(sch)
    cfg = simulate._link_cfg_with_eq({"probe": "out"}, meta, [])
    pattern = {"mode": "nrz", "order": 9, "seed": 1, "ui": 1e-10}
    meta["patterns"] = {"P": pattern}
    wave = np.repeat(wavesrc._symbols(pattern, 2048), 16)
    result = {"x": np.arange(wave.size) * pattern["ui"] / 16,
              "traces": [{"name": "out", "unit": "V", "values": wave}]}
    report = linkpost.link_report(result, meta, cfg, [])
    assert report["adc"]["n_bits"] == 6
    assert len(report["ffe_taps"]) == 3
    assert len(report["dfe_taps"]) == 1
    # SNR of balanced 0/1 data with 100 mV rms noise.
    assert report["snr_db"] == pytest.approx(20 * np.log10(5), abs=0.7)
    assert linkpost.link_report(result, meta, cfg, [])["snr_db"] == report["snr_db"]


def test_timing_on_the_equalized_eye():
    # A slow one-pole channel: the raw eye is widest at the end of each symbol.
    pattern = {"mode": "pam4", "order": 9, "seed": 1, "ui": 1e-10}
    drive = np.repeat(wavesrc._symbols(pattern, 1024), 16)
    wave, state = np.empty(drive.size), 0.0
    for i, x in enumerate(drive):
        state += (x - state) * (1 - np.exp(-1 / 40))
        wave[i] = state
    result = {"x": np.arange(wave.size) * pattern["ui"] / 16,
              "traces": [{"name": "out", "unit": "V", "values": wave}]}

    def report(timing):
        adc = dict(n_bits=12, vfs=0, noise_rms=5e-3, jitter_rms=0, eq_timing=timing)
        return linkpost.link_report(result, {"patterns": {"P": pattern}},
                                    {"probe": "out", "ffe_taps": 3, "dfe_taps": 1, "adc": adc}, [])

    raw, timed = report(0), report(1)
    assert timed["snr_db"] >= raw["snr_db"]
    assert timed["bathtub"] == raw["bathtub"]       # still drawn about the received eye
    # y_k = p y_(k-1) + (1 - p) x_k, so two taps undo the channel at a symbol's end
    p, main = np.exp(-16 / 40), max(timed["ffe_taps"], key=abs)
    assert main == pytest.approx(1 / (1 - p), rel=0.05)


@pytest.mark.parametrize("bits", [0, 6.5, 17])
def test_adc_resolution_limits(bits):
    cfg = dict(n_bits=bits, vfs=1, noise_rms=0, jitter_rms=0)
    with pytest.raises(ValueError, match="resolution"):
        linkpost._adc(np.zeros(10), 0, 1, 10, 1, cfg, 0)
