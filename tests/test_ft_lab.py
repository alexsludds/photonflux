"""The floating-tap lab (webapp/static/ft-lab.js) against photonflux.rfnet and the
circuit solver."""
from __future__ import annotations

import numpy as np

from lab_js import example, js, needs_node, solve
from photonflux.rfnet import Net, line_rlgc

pytestmark = needs_node
THREE = {"trace": 100, "pad": 170, "gap": 29.4, "gap2": 17}


def test_channel_matches_rfnet():
    f = np.linspace(0.5e9, 40e9, 80)
    line = line_rlgc(f, z0=50.0, er=3.5, tand=0.004, cond_db_m_rtghz=9.0)
    pad = Net.shunt_c(f, 170e-15)
    want = (Net.line(line, 0.1) @ pad @ Net.line(line, 0.0294) @ pad @ Net.line(line, 0.017) @ pad).transfer(50.0, 50.0)
    got = np.array(js("ft", "f.map(x => ftChannel(ftParts(o), x))", f=f.tolist(), o=THREE)) @ [1, 1j]
    # rfnet's dielectric is dispersive and its skin effect bends the impedance, so the ripples sit a little apart
    assert np.abs(20 * np.log10(np.abs(got) / np.abs(want))).max() < 1.0
    assert np.sqrt(np.mean((np.abs(got) - np.abs(want)) ** 2)) < 0.01


def test_received_waveform_matches_the_circuit_solver(tmp_path, monkeypatch):
    import lti
    import wavesrc
    monkeypatch.setattr(lti, "UPLOADS", tmp_path)
    n, osr = 200, 16
    text, sch, pulse, at = js("ft", """(() => {
        const o = { ...FT_THREE, groups: 3, size: 3, g1: 20, g2: 12, g3: 32 }, r = ftRun(o);
        return [ftTouchstone(o), labDocument(doc, labCases.ft, { ...ftDesign(r), file: "lab.s2p" }).schematic, r.p, r.at]; })()""",
                              doc=example("13_ctle_copper_channel"))
    (tmp_path / "lab.s2p").write_text(text)
    for part in ("ADC1", "RXFFE1"):          # unity buffers
        assert part in sch["instances"]
    ui = sch["instances"]["PAT1"]["settings"]["ui"]
    got = solve(sch, {"mode": "transient", "t_stop": n * ui, "points": n * osr + 1})["vout"][:-1]
    sent = np.array(wavesrc._symbols(sch["instances"]["PAT1"]["settings"], n)) * 2 - 1
    mine = np.zeros(n * osr + len(pulse))
    for k, a in enumerate(sent):
        mine[k * osr:k * osr + len(pulse)] += (a - sent[0]) * np.array(pulse)
    window = slice(100 * osr, 190 * osr)
    want = got[window] - got[window].mean()
    errors = [np.sqrt(np.mean((np.roll(mine, k)[window] - np.roll(mine, k)[window].mean() - want) ** 2)) for k in range(-6 * osr, 2 * osr)]
    assert min(errors) < 0.02 * np.ptp(want)
