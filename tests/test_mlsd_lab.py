"""The sequence detection lab's symbol response at rates that were never saved
(webapp/static/mlsd-lab.js, run in Node) against the circuit solver."""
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
import wavesrc  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


@pytest.mark.parametrize("loss, gbd", [(20, 13.5), (16, 20)])
def test_received_waveform_matches_the_circuit_solver(loss, gbd):
    n, osr = 160, 32
    code = "".join((ROOT / "webapp/static" / f).read_text() + "\n"
                   for f in ("lab-stage.js", "eq-lab.js", "mlsd-lab.js", "lab.js"))
    doc = json.loads((ROOT / "webapp/examples/13_ctle_copper_channel.json").read_text())
    script = f"""{code}
        const d = eqUnpack({(ROOT / "webapp/static/eq-lab.json").read_text()}), p = mlPulse(d, {loss}, {gbd});
        const design = {{ loss: {loss}, gbd: {gbd}, post: 0, peaking: 0, ffe: 1, dfe: 0, noise_rms: 0 }};
        console.log(JSON.stringify([Array.from({{ length: {(n + 1) * osr} }}, (_, i) => p(i / {osr} - 1)),
          labDocument({json.dumps(doc)}, labCases.mlsd, design).schematic]));"""
    out = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True)
    pulse, sch = json.loads(out.stdout)
    ui = sch["instances"]["PAT1"]["settings"]["ui"]
    assert ui == pytest.approx(1e-9 / gbd)
    parts = {k: {"type": i["type"], "settings": i["settings"]} for k, i in sch["instances"].items()}
    res = simulate.run({
        "schematic": {"instances": parts, "wires": [[w["from"], w["to"]] for w in sch["wires"]],
                      "probes": [{"name": p["name"], "at": p["at"]} for p in sch["probes"]]},
        "analysis": {"mode": "transient", "t_stop": n * ui, "points": n * osr + 1}})
    assert res.get("ok"), res.get("error")
    vout = np.array(next(t["values"] for t in res["traces"] if t["name"] == "vout"))[:-1]
    sent = wavesrc._symbols(parts["PAT1"]["settings"], n)
    mine = np.zeros((n + 1) * osr)            # from one symbol early, where the edge into a symbol begins
    for k, a in enumerate(sent):
        mine[k * osr:] += (a - sent[0]) * np.array(pulse)[:(n + 1 - k) * osr]
    mine = mine[osr:]
    # the circuit starts settled at its first level
    error = (vout - vout[0] - mine)[8 * osr:-osr]
    assert np.abs(error).max() < 0.003 * np.ptp(mine)
