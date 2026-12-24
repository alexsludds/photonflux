"""The app without JAX (``photonflux.nojax``), as it runs in a browser, against
the app with it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import simulate  # noqa: E402

from photonflux import cx, native  # noqa: E402

pytestmark = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")

# how near: solved at the same steps, at a step that was halved until nothing
# changed, or not in time at all
NEAR = {"02_": 3e-3, "09_": 1e-2, "15_": 1e-6, "41_": 1e-2, "46_": 5e-3, "62_": 1e-6, "61_": 1e-2}

WITHOUT = """
import json, sys
from pathlib import Path
from photonflux import nojax
nojax.install(Path(sys.argv[1]))
sys.path.insert(0, "webapp")
import simulate
json.dump([simulate.run(json.loads(Path(f).read_text())) for f in sys.argv[3:]],
          open(sys.argv[2], "w"))
assert "jax" in sys.modules and not hasattr(sys.modules["jax"], "grad")
"""


def _numbers(result, path=""):
    """(where, array) of every list of numbers in an answer."""
    if isinstance(result, dict):
        for k, v in result.items():
            if k not in ("log", "elapsed_s"):
                yield from _numbers(v, f"{path}.{k}")
    elif isinstance(result, list):
        try:
            yield path, np.asarray(result, float)
        except (TypeError, ValueError):
            for i, v in enumerate(result):
                yield from _numbers(v, f"{path}[{i}]")


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    """{example: (the answer with JAX, the one without)}"""
    import circulax

    folder = tmp_path_factory.mktemp("nojax")
    files = [next((ROOT / "webapp" / "examples").glob(f"{p}*.json")) for p in NEAR]
    with_jax = [json.loads(json.dumps(simulate.run(json.loads(f.read_text())))) for f in files]
    cx.write_lowered(folder / "__jax__")
    components = Path(circulax.__file__).parent / "components"
    done = subprocess.run(
        [sys.executable, "-c", WITHOUT, str(components), str(folder / "out.json"), *map(str, files)],
        cwd=ROOT, env={**os.environ, "PHOTONFLUX_DATA_DIR": str(folder)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return dict(zip(NEAR, zip(with_jax, json.loads((folder / "out.json").read_text()))))


@pytest.mark.parametrize("example", NEAR)
def test_answers_are_the_same(answers, example):
    want, got = answers[example]
    assert want["ok"] and got["ok"], got.get("error")
    mine, compared = dict(_numbers(got)), 0
    for where, a in _numbers(want):
        if where.startswith(".op"):              # tiny currents
            continue
        b = mine[where]
        assert a.shape == b.shape, where
        size = max(np.ptp(a), 1e-6 * np.abs(a).max()) if a.size else 1.0
        np.testing.assert_allclose(b, a, rtol=0, atol=NEAR[example] * size + 1e-15, err_msg=where)
        compared += a.size
    assert compared > 100
