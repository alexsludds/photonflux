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

from photonflux import fixedstep, native  # noqa: E402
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


# --- the generated C loop (photonflux.native) ------------------------------

needs_cc = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")


def _expressions(v, k):
    """One of everything the models use, on real and complex values."""
    z = jax.lax.complex(v[0], v[1])
    w = (z * (k + 1j) + jnp.exp(1j * v[2])) / (2.0 + z)
    m = jnp.stack([v[0], jnp.where(v[1] > 0.1, v[2], -v[0])])

    def step(c, x):
        return 0.5 * c + x, c * x

    last, seen = jax.lax.scan(step, v[0], v)
    return jnp.stack([
        w.real, w.imag, jnp.abs(w), jnp.log(w).imag, jnp.max(v[:2]) ** 3,
        jnp.minimum(v[0], v[1]), jnp.tanh(v[2]) ** -2, jnp.power(2.0, v[0]),
        jnp.sum(m * m), (m @ jnp.array([[1.0, k], [0.0, 2.0]]))[1],
        jnp.sqrt(jnp.abs(v[1])), jnp.sign(v[1]) * jnp.log(k), last, seen[2],
        jnp.where(jnp.isfinite(v[0]) & ~(v[1] == v[2]), v[2], 0.0),
        jnp.arctan2(v[0], v[1]), v[jnp.array([2, 0])][0]])


@needs_cc
def test_generated_c_evaluates_a_model_as_jax_does():
    from types import SimpleNamespace

    n = 3
    split = SimpleNamespace(
        inputs=np.arange(n), rows=np.arange(17), f=np.ones(17, bool),
        q=np.arange(17) % 2 == 0, width=n, osdi=False,
        local=lambda g, v, p, t: (_expressions(v, p) + t, _expressions(v, 2 * p)))
    k = jnp.array([0.7, 1.3])
    group = SimpleNamespace(params=k, var_indices=np.zeros((2, n), int))
    device = native._Device(0, split, group)
    lib = native._build("#include <math.h>\n" + device.source() + f"""
void go(const double *p, const double *u, double t, double *f, double *q) {{
  double c[{len(device.slot) + 1}];
  setup_0(p, c);
  device_0(u, c, t, f, q);
}}""")
    import ctypes

    rng = np.random.default_rng(3)
    for p in np.asarray(k):
        for v in rng.normal(size=(5, n)):
            f, q = np.empty(17), np.empty(17)
            lib.go(native._pointer(np.array([p])), native._pointer(v),
                   ctypes.c_double(0.25), native._pointer(f), native._pointer(q))
            np.testing.assert_allclose(f, _expressions(v, p) + 0.25, rtol=1e-12)
            np.testing.assert_allclose(
                q, np.where(split.q, _expressions(v, 2 * p), 0.0), rtol=1e-12)


def _both(monkeypatch, name, steps, dt):
    """(C, JAX) runs of an example's circuit."""
    c, meta, y0 = _circuit(name)
    ports, ts = list(meta["probe_domains"]), np.linspace(0, steps * dt, 200)

    def run():
        fixedstep._PROGRAMS.clear()
        return fixedstep.transient(c, t1=steps * dt, dt=dt, y0=y0, ts=ts,
                                   ports=ports)

    a = run()
    monkeypatch.setattr(native, "compiler", lambda: None)
    b = run()
    fixedstep._PROGRAMS.clear()
    assert a.ok and b.ok and not b.stats["native"]
    for p in ports:
        u, v = a.port(p), b.port(p)
        # a tenth of the relative tolerance both iterate to
        assert np.abs(u - v).max() <= 1e-6 * max(np.abs(v).max(), 1e-9), p
    return a, b


@needs_cc
@pytest.mark.parametrize("name, dt", [
    ("10_prbs_mzm_eye", 8e-13), ("09_laser_dynamics", 1.25e-12),
    ("49_cmr_flow_106g_tw", 2.35e-13), ("27_nand2_gate", 1e-12),
    ("48_cmr_flow_106g", 2.35e-13)])          # (no linear time-varying source)
def test_c_and_jax_loops_agree(monkeypatch, name, dt):
    a, _ = _both(monkeypatch, name, 1500, dt)
    assert a.stats["native"]


@needs_cc
def test_frequent_rebuilds_move_the_run_to_jax(monkeypatch):
    monkeypatch.setattr(fixedstep, "MAX_REBUILDS", 0)
    monkeypatch.setattr(fixedstep, "MAX_RATE", 1e-9)     # never contracts enough
    a, _ = _both(monkeypatch, "10_prbs_mzm_eye", 300, 8e-13)
    assert not a.stats["native"]


@needs_cc
def test_sparse_solver_reproduces_the_dense_product():
    rng = np.random.default_rng(0)
    n = 200
    M = np.diag(rng.normal(size=n) + 4.0)
    M[np.arange(1, n), np.arange(n - 1)] = 1e-9          # badly scaled
    M[0, rng.integers(0, n, 5)] += 1e3
    into = np.eye(n)[:, ::2] * 1e6
    out, constant = np.eye(n)[::-1], rng.normal(size=n)
    x = rng.normal(size=into.shape[1])
    y = out @ np.linalg.solve(M, constant + into @ x)
    found = native.sparse_solver(M, into, constant, out, (x, y))
    assert found is not None and found[0] == n
    assert native.sparse_solver(M, into, constant, out, (x, y + 1.0)) is None


def test_a_missing_compiler_leaves_the_run_to_jax(monkeypatch):
    monkeypatch.setattr(native, "compiler", lambda: ("/no/such/compiler",))
    c, meta, y0 = _circuit("10_prbs_mzm_eye")
    fixedstep._PROGRAMS.clear()
    run = fixedstep.transient(c, t1=8e-11, dt=8e-13, y0=y0, ts=np.linspace(0, 8e-11, 9),
                              ports=list(meta["probe_domains"]))
    fixedstep._PROGRAMS.clear()
    assert run.ok and not run.stats["native"]


# --- models no catalog circuit has ------------------------------------------

def _rc_with(model, **settings):
    """A driven RC node loaded by one custom device."""
    from circulax import compile_circuit
    from circulax.components.electronic import Capacitor, CurrentSource, Resistor

    parts = {"r1": ("r", {"R": 1e3}), "c1": ("c", {"C": 1e-13}),
             "i1": ("i", {"I": 1e-3}), "x1": ("x", settings)}
    circuit = compile_circuit(
        {"instances": {"GND": {"component": "ground"}, **{
            k: {"component": m, "settings": s} for k, (m, s) in parts.items()}},
         "connections": {"r1,p1": ("c1,p1", "x1,p1", "i1,p2"), "r1,p2": "GND,p1",
                         "c1,p2": "GND,p1", "x1,p2": "GND,p1", "i1,p1": "GND,p1"},
         "ports": {}},
        {"r": Resistor, "c": Capacitor, "i": CurrentSource, "x": model,
         "ground": lambda: 0}, backend="dense")
    return circuit, np.zeros(circuit.sys_size)


def _run(circuit, y0):
    return fixedstep.transient(circuit, t1=1e-9, dt=1e-12, y0=y0,
                               ts=np.linspace(0, 1e-9, 11))


def test_parameter_shapes_are_part_of_the_program():
    from circulax.components.base_component import component

    @component(ports=("p1", "p2"))
    def Poly(signals, s, a: float = 1e-3):
        v = signals.p1 - signals.p2
        i = jnp.sum(a * v ** (1 + 2 * jnp.arange(a.shape[0])))
        return {"p1": i, "p2": -i}, {}

    long = _rc_with(Poly, a=jnp.array([1e-3, 2e-3, 3e-3]))
    fixedstep._PROGRAMS.clear()
    alone = _run(*long)
    fixedstep._PROGRAMS.clear()
    _run(*_rc_with(Poly, a=jnp.array([1e-3, 1e-3])))
    np.testing.assert_array_equal(_run(*long).ys, alone.ys)


def test_integers_that_wrap_are_left_to_jax():
    from circulax.components.base_component import component

    @component(ports=("p1", "p2"))
    def Hash(signals, s, k: float = 3.0):
        h = jnp.uint32(k) * jnp.uint32(2654435761) + jnp.uint32(12345)
        i = 1e-3 * (signals.p1 - signals.p2) ** 3 * (h.astype(float) / 2 ** 32)
        return {"p1": i, "p2": -i}, {}

    run = _run(*_rc_with(Hash))
    assert run.ok and not run.stats["native"]


def test_charges_that_vary_with_time_only_are_unsupported():
    from circulax.components.base_component import source

    @source(ports=("p1", "p2"))
    def Pump(signals, s, t, C: float = 1e-12):
        q = C * (signals.p1 - signals.p2 - jnp.sin(1e9 * t))
        return {}, {"p1": q, "p2": -q}

    with pytest.raises(fixedstep.Unsupported):
        _run(*_rc_with(Pump))
