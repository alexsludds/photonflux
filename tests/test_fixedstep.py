"""The fast fixed-step transient (``photonflux.fixedstep``) against circulax's
own BDF2, and the model analysis it rests on."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import simulate  # noqa: E402

from photonflux import fixedstep  # noqa: E402
from photonflux.dependence import dependence  # noqa: E402
from photonflux.repack import evaluate  # noqa: E402

EXAMPLES = ROOT / "webapp" / "examples"


def _rows(affine_other):
    return [tuple(np.flatnonzero(r).tolist() for r in pair)
            for pair in zip(*affine_other)]


def test_dependence_separates_affine_from_nonlinear():
    def fn(v, t, k):
        z = v[0] + 1j * v[1]
        return jnp.stack([
            k * v[0] + 3.0 * v[1],            # affine
            jnp.exp(v[2]) + k * v[1],         # nonlinear in v2 alone
            v[0] * v[1],
            jnp.sin(t) + v[2],                # time is input 3
            jnp.real(z * (2.0 + 1j * k)),
            jnp.where(v[1] > 0, v[0], 0.0),   # the choice moves with v1
            jnp.where(k > 0, v[0], v[1]),     # the choice is fixed
        ])

    (out,) = dependence(lambda v, t, k: (fn(v, t, k),), 3, 2.0)
    assert _rows(out) == [
        ([0, 1], []), ([1], [2]), ([], [0, 1]), ([2], [3]),
        ([0, 1], []), ([], [0, 1]), ([0, 1], [])]


def test_dependence_follows_a_scan_element_by_element():
    def fn(v, t):
        def step(c, x):
            return 2.0 * x - c, x - c
        last, res = jax.lax.scan(step, jnp.exp(v[0]), v[1:])
        return (jnp.append(res, last),)

    (out,) = dependence(fn, 4)
    assert _rows(out) == [([1], [0]), ([1, 2], [0]), ([1, 2, 3], [0]),
                          ([1, 2, 3], [0])]


def test_evaluate_matches_the_packed_function():
    def fn(v, k):
        a = jnp.exp(v[:4]) * k
        z = jnp.stack([a[i] + 0j for i in range(4)] + [1j * v[4]])
        return jnp.concatenate([z.real, z.imag]), jnp.tanh(v)

    v = jnp.asarray(np.random.default_rng(0).normal(size=5))
    rows = [np.array([1, 2, 3, 9, 0]), np.array([], int)]
    got = evaluate(fn, (v, 1.5), rows)
    for g, w, r in zip(got, fn(v, 1.5), rows):
        np.testing.assert_allclose(g, np.asarray(w)[r], rtol=1e-14)


def _payload(name, **analysis):
    p = json.loads((EXAMPLES / f"{name}.json").read_text())
    p["analysis"].update(analysis)
    p["analysis"].pop("link", None)
    return p


@pytest.mark.parametrize("name, t_stop", [
    ("20_rlc_step_ringing", None),          # linear
    ("10_prbs_mzm_eye", 2e-9),              # optical, nonlinear
    ("14_injection_ring_ook", 1e-9),        # stiff Verilog-A
    ("43_wdm_soa_eye", 5e-10),              # noise sources, hard DC
])
def test_matches_circulax_bdf2(name, t_stop, monkeypatch):
    extra = {"solver": "bdf2", "points": 400}
    if t_stop:
        extra["t_stop"] = t_stop
    used = []
    run = fixedstep.transient

    def spy(*a, **k):
        used.append(run(*a, **k))
        return used[-1]

    monkeypatch.setattr(fixedstep, "transient", spy)
    new = simulate.run(_payload(name, **extra))
    assert new["ok"], new.get("error")
    assert used and all(r.ok for r in used)
    monkeypatch.setattr(fixedstep, "supported", lambda c: False)
    n = len(used)
    old = simulate.run(_payload(name, **extra))
    assert old["ok"] and len(used) == n
    for a, b in zip(new["traces"], old["traces"]):
        va, vb = np.asarray(a["values"]), np.asarray(b["values"])
        assert np.abs(va - vb).max() <= 1e-5 * max(np.ptp(vb), 1e-9), a["name"]


def _circuit(name="10_prbs_mzm_eye"):
    p = _payload(name)
    c, meta, _ = simulate._get_circuit(
        simulate.with_global_ui(p["schematic"]), 1e-9, None)
    return c, meta, simulate._dc_solve(c, meta, None)


def test_blocks_saves_and_progress():
    c, meta, y0 = _circuit()
    dt, n, seen = 1e-12, 2 * fixedstep.BLOCK + 7, []
    ts = np.arange(n + 1) * dt
    a = fixedstep.transient(c, t1=n * dt, dt=dt, y0=y0, ts=ts, on_time=seen.append)
    b = fixedstep.transient(c, t1=n * dt, dt=dt, y0=y0, ts=ts[1:] - dt / 2,
                            ports=["popt"])
    assert a.stats["num_steps"] == n and seen == sorted(seen)
    np.testing.assert_allclose(seen[-1], n * dt)
    np.testing.assert_allclose(a.ys[0], np.asarray(y0), atol=1e-12)
    p = a.port("popt")
    np.testing.assert_allclose(b.port("popt"), (p[1:] + p[:-1]) / 2, atol=1e-12)


def test_an_exception_from_on_time_stops_the_run():
    c, meta, y0 = _circuit()

    def stop(t):
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        fixedstep.transient(c, t1=1e-9, dt=1e-12, y0=y0, ts=[0.0], on_time=stop)
