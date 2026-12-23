"""The ring locking lab's averaged ring (webapp/static/lock-lab.js, run in Node)
against the symbol-by-symbol solver in webapp/longrun.py."""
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

import longrun  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
N = 127 * 80


def lab(expression):
    """Evaluate JavaScript with the lab loaded."""
    code = "".join((ROOT / "webapp/static" / f).read_text() + "\n" for f in ("lab-stage.js", "lock-lab.js"))
    out = subprocess.run(["node", "-"], input=f"{code}\nconst t = llTable();\n"
                         f"console.log(JSON.stringify({expression}));",
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def bench():
    parts = lab("[LL_RING, LL_DRIVE]")
    pattern = {**parts[1], "mode": "nrz", "sequence": "prbs", "order": 7}
    return parts[0], pattern, longrun.drive_table(pattern, N)


def test_light_and_eye_match_the_long_pattern_solver(bench):
    ring, pattern, (cell, table, symbol) = bench
    offsets = [-400, -150, -52, 0, 40, 100, 236, 700]
    saved = lab(f"{offsets}.map(pm => {{ const v = llWave(pm), e = llEye(v); return [labMean(v), e.gap, e.oma]; }})")
    for pm, (mean, gap, oma) in zip(offsets, saved):
        cold = {**ring, "heat_frac": 0.0, "lambda_res_nm": ring["lambda_nm"] + pm / 1000}
        mw, _ = longrun.solve_ring(cold, 1e-3, cell, table, pattern["ui"])
        assert mean == pytest.approx(mw[127:].mean(), abs=1e-3), pm
        # the opening at the best phase; the light may trail the bits by one UI
        flat, best = mw[127:].ravel(), (-1, 0)
        for ph in range(2 * longrun.SPS):
            y = flat[ph::longrun.SPS][:127 * 40]
            one, zero = (y[symbol[127:][:127 * 40] == b] for b in (1, 0))
            up, down = (one, zero) if one.mean() > zero.mean() else (zero, one)
            best = max(best, (up.min() - down.max(), up.mean() - down.mean()))
        assert gap == pytest.approx(best[0], abs=2e-3), pm
        assert oma == pytest.approx(best[1], abs=2e-3), pm


def test_the_table_interpolates_between_its_offsets():
    """Worst at the closed eye near -50 pm, where the bits swap polarity."""
    error = lab("""[-203, -52, -4, 44, 100, 301].map(pm => { const v = llWave(pm);
        return [llAt(t.mean, pm) - labMean(v), llAt(t.gap, pm) - Math.max(0, llEye(v).gap)]; })""")
    assert np.abs(np.array(error)).max() < 0.01


@pytest.mark.parametrize("mw", [1.0, 3.0])
@pytest.mark.parametrize("target", [10, 40, 150])
def test_a_parked_ring_settles_where_the_solver_puts_it(bench, mw, target):
    """The fixed heater that the lab picks for an offset, handed to the solver as a
    colder ring, brings it to that offset by self-heating. At 3 mW the ring is
    bistable and an offset of 10 pm sits near the end of the hot branch."""
    ring, pattern, (cell, table, _) = bench
    heat = lab(f"llSelf(t, {target}, {mw})")
    res = ring["lambda_nm"] + (target - ring["dl_dt_pm"] * heat) / 1000
    _, temp = longrun.solve_ring({**ring, "lambda_res_nm": res}, mw * 1e-3, cell, table, pattern["ui"])
    settled = temp[-127 * 20:].mean()
    assert ring["dl_dt_pm"] * abs(settled - heat) < 3          # [pm] of a 254 pm linewidth


def test_too_many_different_symbols_are_refused_before_they_fill_the_memory(bench):
    """Four side taps of the TX FFE make 4^7 PAM4 drive cells."""
    ring, pattern, _ = bench
    cell, table, _ = longrun.drive_table({**pattern, "mode": "pam4", "order": 15, "ffe_pre2": .02, "ffe_pre": -.1,
                                          "ffe_post": -.15, "ffe_post2": .03}, 200_000)
    assert len(table) > 16_000
    with pytest.raises(ValueError, match="TX FFE"):
        longrun.solve_ring({**ring, "lambda_res_nm": ring["lambda_nm"]}, 3e-3, cell, table, pattern["ui"])
