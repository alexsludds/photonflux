"""The carrier recovery lab (webapp/static/coh-lab.js) against the webapp's coherent
receiver, fed with light made here, and its example against the circuit solver."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node, simulate

import coherent
import wavesrc

pytestmark = needs_node
BAUD = 64e9


def recovered_snr(km, tx, lo, snr, seed):
    rng = np.random.default_rng(seed)
    const = wavesrc.qam_constellation(16)
    sent = const[rng.integers(0, 16, 16384)]
    beta = coherent.beta2_of(17.0, 1550.0) * km * 1e3
    light = coherent.upsample_shape(sent, 2, 0.1) * np.exp(1j * coherent.phase_noise(32768, tx, BAUD, 2, rng))
    light = coherent.awgn(coherent.apply_cd(light, 2 * BAUD, beta), snr, 2, rng)
    light = light * np.exp(-1j * coherent.phase_noise(32768, lo, BAUD, 2, rng))
    # the receiver's cd_compensate also undoes third-order dispersion, which this light does not have
    light = coherent.apply_cd(light, 2 * BAUD, -beta)
    got = coherent.receive(light, const, 16, {"sps": 2, "rrc_beta": 0.1, "symbol_rate": BAUD, "cpr": "bps", "cpr_window": 33})["syms"]
    rx, ref, _, _ = coherent.sync(got[1000:-1000], sent[1000:-1000])
    return -20 * np.log10(coherent.evm(rx, ref))


@pytest.mark.parametrize("km, tx, lo", [(0, 1e6, 1e6), (1000, 1e6, 1e4), (1000, 1e4, 1e6), (2000, 1e4, 3e5)])
def test_recovered_snr_matches_the_webapp_receiver(km, tx, lo):
    mine = js("coh", "coPlay({ ...CO_START, km, tx, lo, snr: 20 }).clean.snr", km=km, tx=tx, lo=lo)
    ref = np.mean([recovered_snr(km, tx, lo, 20, s) for s in range(3)])
    print(mine, ref)
    assert mine == pytest.approx(ref, abs=0.6)


def test_example_recovers_the_constellation():
    doc = js("coh", 'labDocument(doc, labCases["61_coherent_two_lasers"], { tx: 3e6, lo: 3e5, baud: 96e9 })', doc=example("61_coherent_two_lasers"))
    res = simulate.run({"schematic": doc["schematic"], "analysis": {**doc["analysis"], "coherent": {"probe_i": "i", "probe_q": "q"}}})
    assert res["ok"], res.get("error")
    assert res["coherent"]["counted"]["ber"] == 0 and res["coherent"]["snr_db"] > 20
