"""The C engine (``photonflux.engine``) against the app's own solvers, and its
gradients against finite differences."""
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

from photonflux import native, tables  # noqa: E402
from photonflux.engine import Unsupported, from_circulax  # noqa: E402
from photonflux.engine.circuit import Source  # noqa: E402

pytestmark = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")


def _example(prefix, **settings):
    """(circuit, meta, analysis) of an example, with changed settings."""
    path = next((ROOT / "webapp" / "examples").glob(f"{prefix}*.json"))
    doc = json.loads(path.read_text())
    for inst, values in settings.items():
        doc["schematic"]["instances"][inst]["settings"].update(values)
    analysis = doc["analysis"]
    noise = analysis.get("noise")
    noise = noise and {**noise, "seeds": 1, "t_stop": analysis["t_stop"]}
    circuit, meta, _ = simulate._get_circuit(doc["schematic"], noise_cfg=noise)
    return circuit, meta, analysis


# a real circuit; couplers and noise; a laser; rings; a traveling-wave
# modulator; logic gates; an op-amp
@pytest.mark.parametrize("prefix, steps", [
    ("13", 600), ("19", 400), ("09", 600), ("46", 600), ("28", 400), ("62", 400), ("44", 400)])
def test_transient_matches_the_fixed_step_solver(prefix, steps):
    circuit, meta, analysis = _example(prefix)
    dt = simulate.bdf2_step(analysis, meta)
    ports = list(meta["probe_domains"])
    ts = np.linspace(0.0, steps * dt, 301)
    y0 = simulate._dc_solve(circuit, meta, None)
    want = simulate._fast_bdf2(circuit, t1=ts[-1], dt=dt, y0=y0, ts=ts, ports=ports,
                               params=None, on_time=None)
    engine = from_circulax(circuit, tstep=dt, tstop=ts[-1])
    got = engine.transient(t1=ts[-1], dt=dt, ts=ts, ports=ports, y0=np.asarray(y0)[engine.kept])
    assert got.ok
    for name in ports:
        a, b = got.port(name), np.asarray(want.port(name))
        np.testing.assert_allclose(a, b, atol=5e-5 * max(np.abs(b).max(), 1e-6))


@pytest.mark.parametrize("prefix", ["12", "16", "38"])
def test_operating_point_matches(prefix):
    circuit, meta, _ = _example(prefix)
    engine = from_circulax(circuit)
    want = np.asarray(simulate._dc_solve(circuit, meta, None))
    np.testing.assert_allclose(engine.dc(), want[engine.kept], atol=1e-6, rtol=1e-6)
    # what the engine leaves out is zero
    left = np.setdiff1d(np.arange(engine.total), engine.kept)
    assert np.abs(want[left]).max(initial=0.0) < 1e-9


def test_small_signal_solve():
    """The linearised circuit's response against a small DC step."""
    circuit, _, _ = _example("10")
    engine = from_circulax(circuit)
    source = engine.sources[engine.source("PAT1")]
    y = engine.dc(tol=1e-9)
    rhs = np.zeros((1, engine.n))
    rhs[0, source.row] = 1.0
    got = engine.ac(y, [0.0, 1e10], rhs)
    source.k0 += 1e-6
    engine.refresh()
    np.testing.assert_allclose(got[0, 0].real, (engine.dc(y, tol=1e-9) - y) / 1e-6,
                               atol=1e-4 * np.abs(got).max())
    # and the transposed solve is its adjoint
    probe = np.eye(engine.n)[[engine.ports["vout"][0]]]
    back = engine.ac(y, [1e10], probe, transposed=True)
    np.testing.assert_allclose(back[0, 0] @ rhs[0], got[1, 0] @ probe[0], rtol=1e-9)


def test_lookup_is_linear_interpolation():
    bank = np.random.default_rng(0).normal(size=(3, 40))
    t = np.linspace(-1e-12, 50e-12, 97)
    for row in (0, 2):
        np.testing.assert_allclose(
            jax.vmap(lambda x: tables.lookup(x, 1e-12, jnp.asarray(bank), row))(t),
            np.interp(t, np.arange(40) * 1e-12, bank[row]), atol=1e-12)


@pytest.mark.parametrize("prefix", ["10", "41", "19"])
def test_gradients_match_finite_differences(prefix):
    circuit, meta, analysis = _example(prefix)
    h, n = simulate.bdf2_step(analysis, meta), 300
    engine = from_circulax(circuit, tstep=h, tstop=h * n)
    save, _ = engine.saved(list(meta["probe_domains"]))
    weight = np.random.default_rng(1).normal(size=(n + 1, len(save)))

    def run():
        y0 = engine.dc(tol=1e-9)
        engine.start(y0, h)
        return np.vstack([y0, engine.steps(n)])

    grad, by_source = engine.backward(h, run(), save, weight)
    sized = np.abs(grad * np.where(engine.params == 0.0, 1.0, engine.params))
    for i in np.argsort(-sized)[:6]:
        value, off = engine.params[i], []
        for rel in (1e-5, 1e-6, 1e-7):
            step, sides = rel * (abs(value) or 1.0), []
            for sign in (1.0, -1.0):
                engine.params[i] = value + sign * step
                engine.refresh()
                sides.append((weight * run()[:, save]).sum())
            off.append(abs((sides[0] - sides[1]) / (2 * step) - grad[i]) / abs(grad[i]))
        engine.params[i] = value
        engine.refresh()
        assert min(off) < 1e-3, engine.params[i]
    # a waveform's values at the steps: all of them moved together are its offset
    k = next((k for k, s in enumerate(engine.sources) if s.row >= 0), None)
    if k is not None:
        source, sides = engine.sources[k], []
        level = source.k0
        for sign in (1.0, -1.0):
            source.k0 = level + sign * 1e-5
            engine.refresh()
            sides.append((weight * run()[:, save]).sum())
        np.testing.assert_allclose(by_source[:, k].sum(), (sides[0] - sides[1]) / 2e-5,
                                   rtol=1e-4)


def test_parameters_update_in_place():
    circuit, _, _ = _example("10")
    engine = from_circulax(circuit)
    at = engine.where("LAS1.power")
    drop = 1.8 - engine.dc()[engine.ports["vout"][0]]         # across the load
    engine.update({"LAS1.power": 2.0 * engine.params[at]})
    assert 1.8 - engine.dc()[engine.ports["vout"][0]] == pytest.approx(2.0 * drop, rel=1e-3)
    with pytest.raises(KeyError):
        engine.where("LAS1.nothing")


def test_hard_edges_do_not_spoil_later_runs():
    """10 V edges within one step throw a diode bridge's iterates far out; pivots
    chosen there once kept its output at zero for good."""
    doc = json.loads((ROOT / "webapp/examples/21_diode_bridge_rectifier.json").read_text())
    doc["schematic"]["instances"]["VS"].update(type="vpwl", settings={"data": "0 0\n1 0"})
    engine = from_circulax(simulate._get_circuit(doc["schematic"])[0])
    engine = engine.with_sources([Source("VS", engine.sources[0].row, None, None, 0.0, 10.0)])
    high = np.full(40, 0.5)
    level = engine.dc(feed=high)
    assert level[engine.ports["vout"][0]] > 3.0
    for feed in (high, np.tile([-0.5, 0.5], 20), high):
        engine.start(level, 3e-12, feed)
        last = engine.steps(40, feed=feed)
    np.testing.assert_allclose(last, np.tile(level, (40, 1)), atol=1e-6)


def test_pdk_transistors_are_refused(sky130_available):
    if not sky130_available:
        pytest.skip("no SKY130")
    with pytest.raises(Unsupported, match="PDK transistors"):
        from_circulax(_example("22")[0])
