"""The ring transmitter lab's solver and scores (webapp/static/mrm-lab.js, run in
Node) against the circuit solver and stateye."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import circuit_helpers  # noqa: F401  (64-bit JAX)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))

import simulate  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")

BASE = {"kb": 0.1, "kd": 0, "radius": 7.5, "lock": -33, "even": False}


def taps(pre, *relative):
    peak = sum(map(abs, relative))
    return {"pre": pre, "taps": [c / peak for c in relative]}


DESIGNS = {
    "example 46": BASE,
    "everything on": {"kb": 0.08, "kd": 0.01, "radius": 6, "lock": -60, "even": True,
                      "tx": taps(2, 0.02, -0.06, 1, -0.12, 0.03)},
    "a broad ring": {**BASE, "kb": 0.2, "lock": -90},
    "a slow driver": {**BASE, "kb": 0.05, "lock": -15, "ohms": 350, "tx": taps(1, -0.1, 1, -0.08)},
}
SKIP = 16                                 # symbols left out while the circuit settles


def lab(expression, **names):
    """Evaluate JavaScript with the lab loaded."""
    code = "".join((ROOT / "webapp/static" / f).read_text() + "\n"
                   for f in ("lab-stage.js", "eq-lab.js", "mrm-lab.js"))
    given = "".join(f"const {k} = {json.dumps(v)};\n" for k, v in names.items())
    out = subprocess.run(["node", "-"], input=f"{code}\n{given}console.log(JSON.stringify({expression}));",
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def transient(design, n_sym=400):
    """Light leaving example 46's ring [mW] with the lab's design applied by lab.js,
    and the symbols sent."""
    code = (ROOT / "webapp/static/lab.js").read_text()
    doc = json.loads((ROOT / "webapp/examples/46_mrm_pam4_tdecq.json").read_text())
    settings = lab("mrDesign({ ...mrRun({ ...MR_OFF, ...design, mw: 1 }), tx: design.tx || MR_PLAIN, levels: mrWave(design).levels })", design=design)
    out = subprocess.run(["node", "-"], input=f"{code}\nconst d = labDocument({json.dumps(doc)}, "
                         f"labCases['46_mrm_pam4_tdecq'], {json.dumps(settings)});\nconsole.log(JSON.stringify(d.schematic));",
                         capture_output=True, text=True, check=True)
    sch = json.loads(out.stdout)
    ui = 1 / sch["globals"]["baud"]
    parts = {k: {"type": i["type"], "settings": i["settings"]} for k, i in sch["instances"].items()}
    parts["PRBS1"]["settings"].update(ui=ui, sequence="prbs")
    res = simulate.run({
        "schematic": {"instances": parts, "wires": [[w["from"], w["to"]] for w in sch["wires"]],
                      "probes": [{"name": p["name"], "at": p["at"]} for p in sch["probes"]]},
        "analysis": {"mode": "transient", "t_stop": n_sym * ui, "points": n_sym * 32 + 1}})
    assert res.get("ok"), res.get("error")
    import wavesrc

    bits = np.rint(wavesrc._symbols(parts["PRBS1"]["settings"], n_sym) * 3).astype(int)
    light = next(t["values"] for t in res["traces"] if t["name"] == "popt")
    return np.array(light)[:-1], bits


@pytest.mark.parametrize("name", DESIGNS)
def test_light_matches_the_circuit_solver(name):
    """The same design, opened in the editor and solved there."""
    design = DESIGNS[name]
    light, bits = transient(design)
    mine = np.array(lab("[...mrWave(design, Uint8Array.from(bits)).light]", design=design, bits=bits.tolist()))
    # the lab samples start at a symbol boundary; the circuit's grid is the same
    error = np.abs(light - np.roll(mine, 1))[SKIP * 32:-32]
    assert error.max() < 0.006 * np.ptp(mine), name


def outer_oma(light, bits, osr=32):
    """OMA_outer as 802.3 defines it: the middle two symbols of runs of seven 3s and six 0s."""
    def level(symbol, run):
        hits = [k for k in range(1, len(bits) - run) if (bits[k:k + run] == symbol).all()
                and bits[k - 1] != symbol != bits[k + run]]
        assert hits
        return np.mean([light[int((k + run / 2 - 1) * osr):int((k + run / 2 + 1) * osr)] for k in hits])
    return level(3, 7) - level(0, 6)


def test_scores_match_stateye():
    """OMA and TDECQ on a PRBS-13Q against stateye with the 802.3cd equalizer,
    its taps searched for the lowest TDECQ as Clause 121 has it."""
    pytest.importorskip("stateye")
    from photonflux import tdec
    from photonflux.signals import pam4_gray, prbs

    bits = np.roll(pam4_gray(np.tile(prbs(13), 2)), 64)
    for name in ("a broad ring", "a slow driver"):         # minutes each
        design = DESIGNS[name]
        light, oma, tdecq, short, main = lab(
            "(() => { const s = mrScope(design, Uint8Array.from(bits));"
            "return [[...s.light], s.oma, s.tdecq, mrScope(design).tdecq, s.eq.main]; })()",
            design=design, bits=bits.tolist())
        run_oma = outer_oma(light, bits)
        m = tdec.measure_pam4(np.array(light), 1 / 53.125e9 / 32, 53.125e9, symbols=bits,
                              ffe_method="optimal", ffe_pre=main, ffe_max_evals=80,
                              # stateye finds the runs by eye, and misjudges them where it is closed
                              oma_reference=dict.fromkeys(("outer", "xp"), run_oma))
        assert m["ffe_taps"][main] >= 0.8 - 1e-9 and not m["eq_violations"], name
        assert oma == pytest.approx(run_oma, rel=0.005), name
        assert tdecq == pytest.approx(m["tdecq_outer"], abs=0.1), name
        assert short == pytest.approx(tdecq, abs=0.1), name         # the lab's own 256 symbols


def test_rlm_is_that_of_the_settled_levels():
    """IEEE 802.3's level mismatch ratio, from the light the solver settles to."""
    levels, rlm = lab("(() => { const s = mrScope(design); return [s.levels, s.rlm]; })()", design=BASE)
    ring = lab("(() => { const r = mrRing(design); return [0, 1, 2, 3].map(l => r.through(design.lock"
               " - MR_RING.dl_dv_pm * MR_DRIVE.volts * l / 3)); })()", design=BASE)
    mid = (ring[0] + ring[3]) / 2
    es = [(ring[1] - mid) / (ring[0] - mid), (ring[2] - mid) / (ring[3] - mid)]
    assert levels == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert rlm == pytest.approx(min(3 * es[0], 3 * es[1], 2 - 3 * es[0], 2 - 3 * es[1]), abs=0.01)
