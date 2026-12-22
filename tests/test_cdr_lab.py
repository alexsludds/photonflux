"""The clock recovery lab (webapp/static/cdr-lab.js) against pf_rx, photonflux's
compiled receiver model, on the same waveform."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from scipy.signal import fftconvolve

from lab_js import js, needs_node

pytestmark = [needs_node, pytest.mark.skipif(not (shutil.which("cc") or shutil.which("gcc")), reason="needs a C compiler")]
UI = 1 / 53.125e9
OS = 32
N = 120_000


@pytest.fixture(scope="module")
def link():
    """One run of the lab per case, and the waveform its symbols make."""
    lab = js("cdr", """(() => {
        const loop = v => cdLoop({ ...CD_START, start: -.1, n: 262144, ...v });
        const run = v => { const r = loop(v); return [r.mean, r.rms]; };
        const pulse = cdPulse({ trace: 40 });
        return { pulse: labRange(-4, 40, 44 * 32 + 1).map(t => cdAt(pulse, t)), gain: cdTiming(CD_START).gain, lock: cdTiming(CD_START).lock,
          slow: run({ kp: 2e-3, ppm: 100 }), fast: run({ kp: 5e-3, ppm: 100 }), learned: run({ kp: 1e-3, ki: 3e-8, ppm: 100 }) }; })()""")
    rng = np.random.default_rng(1)
    a = (2 * rng.integers(0, 4, N) - 3) / 3
    train = np.zeros(N * OS)
    train[::OS] = a
    wave = fftconvolve(train, np.array(lab["pulse"]))[:N * OS]      # symbol k peaks at (k + 4) UI
    return lab, wave + 0.045 * rng.standard_normal(len(wave))


def pf_rx(link, ppm, **params):
    """Where pf_rx samples, in UI after the peak of the pulse, late in the record."""
    from photonflux import ibisami, serdes
    lab, wave = link
    ts, ui = UI / OS, UI * (1 + ppm * 1e-6)
    pulse = np.array(lab["pulse"])
    impulse = serdes.Channel.from_pulse(pulse, ts, UI).impulse
    with ibisami.load("pf_rx") as rx:
        rx.params.update(ctle_mode=0, ffe_mode=0, dfe_mode=0, agc_mode=0, cdr_mode=2, Modulation="PAM4", **params)
        rx.init(impulse, ts, ui)
        clock = rx.getwave(wave, block_bits=1024).clock_times + ui / 2
    tau = (clock / UI + 0.5) % 1 - 0.5
    return np.mean(tau[-N // 4:-100])


@pytest.mark.parametrize("case, params", [("slow", {"cdr_kp": 2e-3, "cdr_ki": 0.0}), ("fast", {"cdr_kp": 5e-3, "cdr_ki": 0.0}), ("learned", {"cdr_kp": 1e-3, "cdr_ki": 3e-8})])
def test_the_loop_rests_where_pf_rx_does(link, case, params):
    lab = link[0]
    theirs = pf_rx(link, 100, **params)
    assert lab[case][0] == pytest.approx(theirs, abs=0.012)
    static = 0 if case == "learned" else 1e-4 / params["cdr_kp"] / lab["gain"]
    assert lab[case][0] - lab["lock"] == pytest.approx(static, abs=0.012)
