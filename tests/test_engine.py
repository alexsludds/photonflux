"""The C engine (``photonflux.engine``) against the app's own solvers, and its
gradients against finite differences."""
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import catalog  # noqa: E402
import simulate  # noqa: E402

from photonflux import cx, native, tables  # noqa: E402
from photonflux.engine import Unsupported, from_circulax, graph, kinds  # noqa: E402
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


def test_an_updated_engine_equals_a_new_one():
    """Pivots chosen for one set of a ring's values are no good for another."""
    circuit, meta, analysis = _example("32")
    h = simulate.bdf2_step(analysis, meta)

    def last(engine):
        engine.start(engine.dc(), h)
        return engine.steps(80)[-1]

    base = from_circulax(circuit)
    first = {"WG.length_um": 0.1, "WG.center_wavelength_nm": 10.0}
    nominal = {k: float(base.params[base.where(k)]) for k in first}
    low = {"WG.loss_dB_cm": 0.02, "CPL.coupling": 1.5e-4}
    fresh = from_circulax(circuit)
    fresh.update(low)
    engine = base.with_sources(base.sources)
    engine.update({k: x * nominal[k] for k, x in first.items()})
    last(engine)
    engine.update({**nominal, **low})
    want = last(fresh)
    np.testing.assert_allclose(last(engine), want, atol=1e-5 * np.abs(want).max())


def test_frequency_sweep_equals_single_frequencies():
    """One order of pivots does not suit 1 kHz and 10 THz."""
    circuit, meta, _ = _example("54")
    engine = from_circulax(circuit)
    y = np.asarray(simulate._dc_solve(circuit, meta, None))[engine.kept]
    freqs = [1e3, 1e9, 5e11, 1.5e12, 3e12, 1e13]
    rhs = np.random.default_rng(0).normal(size=(1, engine.n))
    for f, got in zip(freqs, engine.ac(y, freqs, rhs)):
        alone = engine.ac(y, [f], rhs)[0]
        np.testing.assert_allclose(got, alone, atol=1e-8 * np.abs(alone).max())


COMPARATOR = """`include "disciplines.vams"
module pfcomparator(inp, out);
  inout inp, out; electrical inp, out;
  parameter real vth = 0.5;
  parameter real rout = 50.0;
  analog begin
    if (V(inp) > vth) I(out) <+ (V(out) - 1.0) / rout;
    else I(out) <+ V(out) / rout;
    I(inp) <+ 1e-9 * V(inp);
  end
endmodule
"""


def test_an_input_that_is_only_compared(tmp_path, monkeypatch):
    """The output of a comparator has no slope to its input, and yet needs it."""
    if not cx.openvaf_ir_path().exists():
        pytest.skip("bin/openvaf-ir not built")
    monkeypatch.setattr(catalog, "USER_VA_DIR", tmp_path)
    (tmp_path / "pfcomparator.va").write_text(COMPARATOR)
    catalog.register_user_va("pfcomparator")
    simulate._MODELS_CACHE.clear()
    try:
        for level, want in ((0.0, 0.0), (1.0, 0.5)):
            circuit, _, _ = simulate._get_circuit({
                "instances": {
                    "V1": {"type": "vdc", "settings": {"V": level}},
                    "X1": {"type": "uva_pfcomparator", "settings": {}},
                    "R1": {"type": "resistor", "settings": {"R": 50.0}},
                    "G": {"type": "ground"}},
                "wires": [["V1,p1", "X1,inp"], ["V1,p2", "G,p1"], ["X1,out", "R1,p1"],
                          ["R1,p2", "G,p1"]],
                "probes": [{"name": "vout", "at": "R1,p1"}]})
            engine = from_circulax(circuit)
            assert engine.dc()[engine.ports["vout"][0]] == pytest.approx(want, abs=1e-6)
    finally:
        del catalog.CATALOG["uva_pfcomparator"]
        simulate._MODELS_CACHE.clear()
        simulate._CIRCUIT_CACHE.clear()


def _kind(fn, unknowns):
    """The device kind of an equation f(y) = 0."""
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass
    class Params:
        g: jnp.ndarray

    model = SimpleNamespace(
        params=Params(jnp.array([2.0])), var_indices=np.zeros((1, unknowns), int),
        physics_func=lambda y, args, t: (fn(y), jnp.zeros(unknowns)))
    return kinds.Kind(kinds.Model.of(model, False), tuple(range(unknowns)), "test")


def test_unknowns_whose_value_matters_and_slope_does_not():
    """A remainder jumps with what it is a remainder of, a rounded value always."""
    for fn in (jnp.floor, lambda x: jnp.fmod(x, 1.0), lambda x: jnp.mod(x, 1.0)):
        kind = _kind(lambda y, fn=fn: jnp.stack([y[0] - fn(3.0 * y[1]), 0.0 * y[1]]), 2)
        assert 1 in kind.z, fn


def test_a_sum_of_any_length():
    def fn(y):
        x = jnp.exp(y[0])
        for i in range(1500):
            x = x + jnp.exp(y[1] * i)
        return jnp.stack([jnp.where(x >= 0.0 * y[1], x, -x), y[1]])

    assert _kind(fn, 2).z


def test_complex_square_root_is_the_principal_one():
    def root(re, im):
        z = jnp.sqrt(jax.lax.complex(re, im))
        return z.real, z.imag

    def traced(fn):
        tracer = kinds._Tracer()
        s, closed = tracer.s, jax.make_jaxpr(fn)(1.0, 1.0)
        u = [s.add(f"u[{i}]", fixed=False) for i in range(2)]
        out = tracer.run(closed.jaxpr, [(np.array(a, np.int64), None) for a in u],
                         closed.consts)
        return s, u, [int(a) for a, _ in out]

    s, u, out = traced(root)
    for z in (-4.0 + 0j, 4.0 + 0j, -3.0 + 4j, -3.0 - 4j, 3.0 - 4j, 0j):
        got = graph.evaluate(s, out, {u[0]: z.real, u[1]: z.imag})
        np.testing.assert_allclose(complex(*map(float, got)), np.sqrt(z), atol=1e-15)
    # only the root of a number that cannot be negative is known to stay real
    assert s.known(graph.rebuild(s, out, {u[1]: 0.0})[1]) is None
    s, u, out = traced(lambda re, im: root(jnp.exp(re), im))
    assert s.known(graph.rebuild(s, out, {u[1]: 0.0})[1]) == 0.0


def test_what_the_caller_hands_over():
    """Columns in any integer type, waveforms fed once, tables changed in place."""
    circuit, meta, analysis = _example("10")
    h = simulate.bdf2_step(analysis, meta)
    engine = from_circulax(circuit)
    y0 = engine.dc()
    save = engine.saved(["vout"])[0]
    runs = []
    for kind in (np.int32, np.int64):
        engine.start(y0, h)
        runs.append(engine.steps(20, save.astype(kind)))
    np.testing.assert_array_equal(*runs)
    room = np.empty((20, 1))
    engine.start(y0, h)
    np.testing.assert_array_equal(engine.steps(20, save, out=room), runs[0])
    np.testing.assert_array_equal(room, runs[0])
    for bad in (np.empty((19, 1)), np.empty((20, 2)), np.empty((20, 1), np.float32),
                np.empty((40, 1))[::2], np.empty(20)):
        with pytest.raises(ValueError):
            engine.steps(20, save, out=bad)

    source = engine.sources[engine.source("PAT1")]
    fed = engine.with_sources([Source("PAT1", source.row, None, None, 0.0, 1.0)])
    level = fed.dc()
    fed.dc(feed=np.array([0.7]))
    np.testing.assert_array_equal(fed.dc(), level)          # that one is gone again

    source.v[:] *= 0.5
    engine.refresh()
    changed = engine.with_sources(engine.sources)
    runs = []
    for one in (engine, changed):
        one.start(y0, h)
        runs.append(one.steps(200, save))
    np.testing.assert_array_equal(*runs)
    points = source.t, source.v
    source.v = source.v[:-1]
    with pytest.raises(ValueError):
        engine.refresh()
    source.t, source.v = points
    pair = engine.with_sources([source, Source("other", -1, points[0][:9], points[1][:9])])
    a, b = pair.sources
    a.t, a.v, b.t, b.v = b.t, b.v, a.t, a.v              # as many points in all
    with pytest.raises(ValueError):
        pair.refresh()


def test_pdk_transistors_are_refused(sky130_available):
    if not sky130_available:
        pytest.skip("no SKY130")
    with pytest.raises(Unsupported, match="PDK transistors"):
        from_circulax(_example("22")[0])
