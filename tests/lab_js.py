"""Runs a guided experiment's JavaScript in Node, and its example in the circuit solver."""
from __future__ import annotations

import gzip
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

PLAYS = json.loads((ROOT / "tests/lab-plays.json").read_text())
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


def js(lab: str, expression: str, **values):
    """The value of ``expression`` with the lab loaded and ``values`` as constants."""
    code = "\n".join((ROOT / "webapp/static" / f"{f}.js").read_text() for f in ("lab-stage", "lab-kit", "eq-lab", "mrm-lab", *(f"{k}-lab" for k in PLAYS[lab].get("needs", [])), f"{lab}-lab", "lab"))
    if "fet" in PLAYS[lab].get("needs", []):
        code += "\nFET = " + gzip.decompress((ROOT / "webapp/static/fet-lab.gz").read_bytes()).decode() + ";"
    given = "".join(f"const {k} = {json.dumps(v)};" for k, v in values.items())
    pack = "(k, v) => ArrayBuffer.isView(v) ? Array.from(v) : v"
    out = subprocess.run(["node", "-"], input=f"{code}\n{given}\nconsole.log(JSON.stringify({expression}, {pack}));", capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


def example(name: str) -> dict:
    return json.loads((ROOT / f"webapp/examples/{name}.json").read_text())


def solve(sch: dict, analysis: dict) -> dict:
    """Solve a schematic; returns ``x`` and every trace by name as arrays."""
    res = simulate.run({"schematic": sch, "analysis": analysis})
    assert res.get("ok"), res.get("error")
    return {"x": np.array(res["x"]), **{t["name"]: np.array(t["values"]) for t in res["traces"]}}
