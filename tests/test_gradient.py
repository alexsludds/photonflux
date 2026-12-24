"""Optimization by gradient: the derivatives (``photonflux.tape``, ``adjoint``,
``smooth``, ``webapp/gradflow.py``) against finite differences and the app's own
figures, and the search (``webapp/gradopt.py``) on problems with a known answer."""
import ast
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import eyemeasure  # noqa: E402
import exprs  # noqa: E402
import flow  # noqa: E402
import gradflow  # noqa: E402
import gradopt  # noqa: E402
import simulate  # noqa: E402
import wavesrc  # noqa: E402

from photonflux import native, smooth  # noqa: E402
from photonflux import tape as T  # noqa: E402
from photonflux.adjoint import Adjoint  # noqa: E402
from photonflux.engine import EngineError, from_circulax  # noqa: E402
from photonflux.tape import Var, gradient, value  # noqa: E402

pytestmark = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")

BAUD = 53.125e9


def _example(prefix):
    path = next((ROOT / "webapp" / "examples").glob(f"{prefix}*.json"))
    return json.loads(path.read_text())


# -- the tape ------------------------------------------------------------------

SOS = np.array([[0.2, 0.4, 0.2, 1.0, -0.6, 0.2], [1.0, 0.5, 0.0, 1.0, -0.3, 0.0]])


@pytest.mark.parametrize("f, shapes", [
    (lambda a, b: a + b * 2 - (3 - a) * b, [(3, 4), (4,)]),
    (lambda a, b: a / b + 1.0 / b, [(3, 1), (4,)]),
    (lambda a, b: a ** 3 + a ** b + 2.0 ** a, [(5,), (5,)]),
    (lambda a: T.exp(-a) + T.log(a * a) + T.log10(a * a) + T.sqrt(a * a), [(4,)]),
    (lambda a: T.sin(a) * T.cos(a) + T.absolute(a) + T.tail(a), [(6,)]),
    (lambda a: T.total(a, 1) * T.mean(a) + T.mean(a, 1), [(3, 4)]),
    (lambda a: T.running(a) * (T.most(a) - T.least(a)), [(7,)]),
    (T.dot, [(3, 4), (4,)]), (T.dot, [(3, 4), (4, 2)]), (T.dot, [(4,), (4,)]),
    (T.dot, [(3,), (3, 4)]),
    (lambda a, b: T.solve(T.dot(a.T, a) + np.eye(4), b), [(6, 4), (4,)]),
    (lambda a, b: T.join([a, b], 1), [(3, 2), (3, 4)]),
    (lambda a: a[np.array([0, 2, 2])] * a[1:4], [(5,)]),
    (lambda a: a.reshape(-1, 2) * np.array([1.0, 2.0]), [(6,)]),
    (lambda a, b: T.lerp(a, b * 0.1 + np.array([0.2, 3.1, 1.5])), [(6,), (3,)]),
    (lambda a: T.filtered(SOS, a), [(50,)]),
    (lambda a: T.soft_most([a[0], a[1], a[2]], 0.3), [(3,)])])
def test_derivatives_of_operations(f, shapes):
    rng = np.random.default_rng(0)
    at = [rng.normal(size=s) + 2.0 for s in shapes]
    xs = [Var(a) for a in at]
    y = f(*xs)
    w = rng.normal(size=y.shape)
    assert not isinstance(f(*at), Var)                       # plain values stay plain
    np.testing.assert_allclose(f(*at), y.v, rtol=1e-14)
    way = [rng.normal(size=s) for s in shapes]

    def moved(h):
        return float(np.sum(w * value(f(*(a + h * d for a, d in zip(at, way))))))

    got = sum(float(np.sum(g * d)) for g, d in zip(gradient(T.total(y * w), xs), way))
    assert got == pytest.approx((moved(1e-6) - moved(-1e-6)) / 2e-6, rel=1e-6)
    # a derivative is linear in what it is weighted with
    twice = gradient(T.total(y * w) * 2.0 + T.total(y * w), xs)
    for a, b in zip(twice, gradient(T.total(y * w), xs)):
        np.testing.assert_allclose(a, 3.0 * b, rtol=1e-12, atol=1e-300)


# -- circuits ------------------------------------------------------------------

@pytest.fixture(scope="module")
def ring():
    """A ring modulator's transient (example 48), as a function of its parameters."""
    circuit, meta, _ = simulate._get_circuit(
        simulate.with_global_ui(_example("48")["schematic"]), 1e-8, None)
    ui, steps = 1 / 106.25e9, 60 * 32
    engine = from_circulax(circuit, tstep=ui / 32, tstop=60 * ui)
    save, _ = engine.saved(["thru"])
    run = Adjoint(engine, workers=4)
    w = np.random.default_rng(0).normal(size=(steps + 1, len(save)))

    def loss(params, **kw):
        return T.total(w * run.transient(params, {}, t1=60 * ui, steps=steps, save=save, **kw))

    return engine, loss


@pytest.mark.parametrize("parts", [{}, {"parts": 3, "warm": 20 * 32}])
def test_transient_derivatives(ring, parts):
    engine, loss = ring
    at = engine.params
    theta = [Var(x) for x in at]
    d = np.array([float(g) for g in gradient(loss(dict(enumerate(theta)), **parts), theta)])
    size = np.abs(d * np.where(at == 0, 1.0, at))
    for i in np.argsort(-size)[:4]:
        h = 1e-6 * abs(at[i] or 1.0)
        up, down = (float(loss({i: at[i] + s * h}, **parts)) for s in (1, -1))
        assert d[i] == pytest.approx((up - down) / (2 * h), rel=1e-3)


def test_threads_may_ask_at_once(ring):
    engine, loss = ring
    x = [Var(v) for v in engine.params[:6]]
    y = loss(dict(enumerate(x)), parts=2, warm=20 * 32)
    ways = [y * float(k + 1) for k in range(6)]
    alone = [gradient(v, x) for v in ways]
    with ThreadPoolExecutor(6) as pool:
        together = list(pool.map(lambda v: gradient(v, x), ways))
    alone = np.array(alone, float)
    np.testing.assert_allclose(np.array(together, float), alone, atol=1e-11 * np.abs(alone).max())


# -- eyes ----------------------------------------------------------------------

def _wave(mode, bw, compression=0.0, symbols=600, upside_down=False, **settings):
    from scipy.signal import bessel, sosfilt

    source = {"mode": mode, "order": 13, "sequence": "prbs+oma", "seed": 1, "ui": 1 / BAUD,
              "tr": 0.3 / BAUD, "v0": 0.0, "v1": 1.0, **settings}
    t = np.arange(symbols * 32) / 32 / BAUD
    x = np.interp(t, *wavesrc.prbs_waveform(source, symbols / BAUD))
    y = sosfilt(bessel(2, bw, fs=32, output="sos", norm="mag"), x - x[0]) + x[0]
    y = 1.0 - y if upside_down else y
    levels = 4 if mode == "pam4" else 2
    sent = np.rint(wavesrc._symbols(source, symbols) * (levels - 1)).astype(int)
    return source, t, 1.0 + y - compression * (y - 0.5) ** 2, sent, levels


def _eye(y, sent, levels, **cfg):
    return smooth.measure(y, sent, 32, levels=levels, ref=smooth.reference(BAUD, levels, cfg),
                          settle=18)


MANUAL = {"method": "manual", "manual": "-0.05 1.1 -0.05", "manual_dfe": "0.1"}


@pytest.mark.parametrize("mode, bw, more, cfg", [
    ("pam4", 0.5, {}, {}), ("pam4", 0.6, {"compression": 0.3}, {}),
    ("pam4", 0.4, {"sequence": "prbs", "compression": 0.2}, {}), ("nrz", 0.5, {}, {}),
    ("nrz", 0.35, {}, {}), ("pam4", 0.3, {}, {}), ("pam4", 0.5, {"upside_down": True}, {}),
    ("pam4", 0.4, {"upside_down": True, "compression": 0.3}, {}), ("nrz", 0.4, {"upside_down": True}, {}),
    ("pam4", 0.5, {}, {"dfe": 1}), ("pam4", 0.5, {}, {"taps": 0, "dfe": 1}), ("pam4", 0.6, {}, {"taps": 0}),
    ("pam4", 0.5, {}, MANUAL)])
def test_eye_figures_are_those_of_the_app(mode, bw, more, cfg):
    source, t, y, sent, levels = _wave(mode, bw, symbols=1500, **more)
    app = eyemeasure.measure({
        "t": list(t), "values": list(y), "unit": "mW", "ui": 1 / BAUD, "levels": levels,
        "skip_s": 16 / BAUD, "pattern": source, "cfg": {"nx": 256, "ny": 1024, **cfg}})
    eye = _eye(y, sent, levels, **cfg)
    assert eye.inverted == ("upside_down" in more)
    assert float(eye.tdecq) == pytest.approx(app["tdecq_db" if levels == 4 else "tdec_db"], abs=0.05)
    assert float(eye.oma) == pytest.approx(app["oma"], rel=2e-4)
    assert float(eye.er) == pytest.approx(app["er_db"], abs=2e-3)
    if levels == 4:
        assert float(eye.rlm) == pytest.approx(flow._rlm(app["levels_raw"]), abs=2e-4)


@pytest.mark.parametrize("cfg, message", [
    ({"method": "lms"}, "adapted by 'lms' has no derivative"), ({"method": "optimal"}, "no derivative"),
    ({"method": "manual"}, "enter FFE taps"), ({"method": "manual", "manual": "1 -1"}, "enter FFE taps")])
def test_equalizers_without_a_derivative_are_refused(cfg, message):
    with pytest.raises(ValueError, match=message):
        smooth.reference(BAUD, 4, cfg)


@pytest.mark.parametrize("mode, bw, cfg", [
    ("pam4", 0.5, {}), ("pam4", 0.12, {}), ("nrz", 0.5, {}), ("pam4", 0.5, {"dfe": 1}), ("pam4", 0.5, MANUAL)])
def test_derivatives_of_eye_figures(mode, bw, cfg):
    """(at the lowest bandwidth the eye is closed: there is a figure all the same)"""
    _, _, y, sent, levels = _wave(mode, bw, compression=0.2)
    rng = np.random.default_rng(3)
    way = 0.02 * np.convolve(rng.normal(size=len(y)), np.hanning(33) / 16, "same") \
        + 0.05 * (y - y.mean()) ** 2
    x = Var(y)
    eye = _eye(x, sent, levels, **cfg)
    assert eye.closed == (bw == 0.12)
    up, down = (_eye(y + s * 1e-3 * way, sent, levels, **cfg) for s in (1, -1))
    for name in ("tdecq", "oma", "er") + (("rlm",) if levels == 4 else ()):
        change = (float(getattr(up, name)) - float(getattr(down, name))) / 2e-3
        got, = gradient(getattr(eye, name), [x])
        assert float(got @ way) == pytest.approx(change, rel=0.02, abs=2e-3), name


# -- the search ----------------------------------------------------------------

class Known:
    """A problem of its own for search(): figures and constraints of numbers."""

    rounded = False

    def __init__(self, low, high, figures, slacks=lambda x: []):
        self.low, self.high = np.array(low, float), np.array(high, float)
        self.figures, self.slacks, self.rough, self.runs = figures, slacks, [], 0

    def fit(self):
        pass

    def run(self, x, level):
        self.runs += 1
        x = x * (self.high - self.low) + self.low
        return self.figures(x), self.slacks(x)

    def solve(self, start, evals, rough=()):
        z = (np.array(start, float) - self.low) / (self.high - self.low)
        best, slope = gradopt.search(self, z, evals, rough=None if rough is None else list(rough))
        return best.score(100.0), self.low + best.z * (self.high - self.low), slope


def _suzuki(x):
    f = (x[0] ** 2 + x[1] ** 2 + 2 * x[2] ** 2 + x[3] ** 2 - 5 * x[0] - 5 * x[1] - 21 * x[2]
         + 7 * x[3])
    return f, [8 - x[0] ** 2 - x[1] ** 2 - x[2] ** 2 - x[3] ** 2 - x[0] + x[1] - x[2] + x[3],
               10 - x[0] ** 2 - 2 * x[1] ** 2 - x[2] ** 2 - 2 * x[3] ** 2 + x[0] + x[3],
               5 - 2 * x[0] ** 2 - x[1] ** 2 - x[2] ** 2 - 2 * x[0] + x[1] + x[3]]


@pytest.mark.parametrize("problem, start, best, evals", [
    # Charalambous and Bandler: corners where two or three figures meet
    (Known([-2] * 2, [3] * 2, lambda x: [x[0] ** 2 + x[1] ** 4, (2 - x[0]) ** 2 + (2 - x[1]) ** 2,
                                         2 * T.exp(x[1] - x[0])]), [1, -0.1], 1.9522245, 20),
    (Known([-3] * 2, [3] * 2, lambda x: [x[0] ** 4 + x[1] ** 2, (2 - x[0]) ** 2 + (2 - x[1]) ** 2,
                                         2 * T.exp(x[1] - x[0])]), [2, 2], 2.0, 20),
    # Rosen and Suzuki, with constraints
    (Known([-3] * 4, [4] * 4, lambda x: [_suzuki(x)[0]], lambda x: _suzuki(x)[1]), [0] * 4,
     -44.0, 40)])
def test_search_finds_known_optima(problem, start, best, evals):
    found, _, slope = problem.solve(start, evals)
    assert found == pytest.approx(best, abs=1e-3)
    assert problem.runs <= evals and np.abs(slope).max() < 1e-2


def test_a_thousand_parameters():
    """Sixteen quadratics of 1,000 parameters: the largest falls a thousandfold."""
    rng = np.random.default_rng(0)
    n, parts = 1000, []
    for _ in range(16):
        a = rng.normal(size=(20, n)) / np.sqrt(n) * 10 ** rng.uniform(-1, 1, n)
        parts.append((a, rng.uniform(0.3, 0.7, n)))
    problem = Known([0] * n, [1] * n, lambda x: [
        T.total(T.dot(a, x - z) ** 2) + 0.1 * (x[k] - 0.5) ** 2 for k, (a, z) in enumerate(parts)])
    start = rng.uniform(0.2, 0.8, n)
    first = max(float(v) for v in problem.figures(start))
    found, _, _ = problem.solve(start, 30)
    assert found < 2e-3 * first


def test_ripples_are_found_and_stepped_over():
    """The bend is much slower than the ripple on it; its slope is no guide."""
    problem = Known([0] * 2, [1] * 2, lambda x: [
        (x[0] - 0.7) ** 2 + 3 * (x[1] - 0.2 * x[0]) ** 2 + 2e-3 * T.sin(2000 * x[0]),
        0.5 * (x[1] + 0.1) ** 2])
    found, x, _ = problem.solve([0.2, 0.9], 100, rough=None)
    assert problem.rough == [0]
    assert found < 0.016 and x[0] == pytest.approx(0.7, abs=0.06)


def test_a_start_at_a_limit_and_a_design_that_fails():
    class Half(Known):
        def run(self, x, level):
            out = super().run(x, level)
            return None if float(value(x)[0]) > 0.6 else out      # no answer there

    problem = Half([0] * 2, [1] * 2, lambda x: [(x[0] - 0.9) ** 2 + (x[1] - 0.5) ** 2])
    found, x, _ = problem.solve([0.0, 1.0], 40)
    assert x[0] == pytest.approx(0.6, abs=0.02) and x[1] == pytest.approx(0.5, abs=0.02)


def test_a_start_without_slopes_is_left():
    """Where a laser is off, say, no parameter seems to do anything."""
    problem = Known([0] * 2, [1] * 2, lambda x: [1.0 - x[0] ** 2 * (1.0 - (x[1] - 0.6) ** 2)])
    found, x, _ = problem.solve([0.0, 0.3], 40, rough=None)
    np.testing.assert_allclose(x, [1.0, 0.6], atol=0.01)


def test_a_point_without_slopes_ends_the_search():
    def back(g):
        raise EngineError("the circuit's matrix is singular")

    def figure(x):
        f = (x[0] - 0.9) ** 2
        return [Var(value(f), [f], back) if float(value(x[0])) > 0.5 else f]

    problem = Known([0], [1], figure)
    found, x, slope = problem.solve([0.1], 40)
    assert x[0] > 0.5 and np.isnan(slope).all() and "singular" in problem.ended


@pytest.mark.parametrize("evals", [1, 2, 5, 8, 11, 17])
def test_the_budget_of_runs_is_kept(evals):
    problem = Known([-3] * 2, [3] * 2, lambda x: [(1 - x[0]) ** 2 + 9 * (x[1] - x[0] ** 2) ** 2])
    first = float(value(problem.figures(np.array([-2.0, 2.0]))[0]))
    found, _, _ = problem.solve([-2, 2], evals, rough=None)
    assert problem.runs <= evals and found <= first


@pytest.mark.parametrize("text, trend", [
    ("r", 1), ("-r", -1), ("2*r - 3", 1), ("1 - r/k", -1), ("k*(a - r)", -1), ("r*-2", -1),
    ("a", 0), ("a*b", 0), ("log10(r) + min(r, a)", 1), ("sqrt(r) - r", None), ("a*r", None),
    ("r*r", None), ("r**2", None), ("abs(r)", None), ("a/r", None), ("max(r, -r)", None)])
def test_where_an_expression_surely_rises(text, trend):
    fixed = {"k": 4.0}

    def sign(node):
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        return None if names - set(fixed) else int(np.sign(flow._num(ast.unparse(node), fixed)))

    assert gradopt._trend(ast.parse(text, mode="eval").body, "r", sign) == trend


# -- flows ---------------------------------------------------------------------

def _link(**step):
    """Example 10, an MZM link, to be optimized from a poor bias."""
    doc = _example("10")
    doc["schematic"]["instances"]["MZM1"]["settings"]["vbias"] = 0.45
    fl = {"name": "link", "vars": {"power_mw": 2.0},
          "set": {"LAS1.power": "power_mw*1e-3"},
          "steps": [{"id": "eye", "kind": "analysis", "title": "eye", "checks": [],
                     "analysis": {**doc["analysis"], "mode": "transient", "t_stop": 80e-10},
                     "outputs": {"swing": "pk2pk(vout)", "ripple": "std(vout)",
                                 "both": "min(swing, 2*ripple)"}},
                    {"id": "opt", "kind": "optimize", "title": "opt", "inner": ["eye"],
                     "method": "gradient", "iters": 24, "maximize": True, "objective": "swing",
                     "params": [{"var": "power_mw", "min": 1.0, "max": 3.0},
                                {"inst": "MZM*", "param": "vbias", "min": "-50%", "max": "150%"}],
                     **step}]}
    return doc["schematic"], fl


def _flow(sch, fl):
    return simulate.run({"schematic": sch, "analysis": {"mode": "flow", "flow": fl}})


def test_flow_optimizes_by_gradient():
    """Variables, wildcards and shares of a value; the app has the last word."""
    sch, fl = _link(constraints=["power_mw <= 2.5"])
    res = _flow(sch, fl)
    assert res["ok"], res.get("error")
    step = res["flow"]["steps"][1]
    assert step["status"] == "ok", step.get("error")
    params = {p["name"]: p for p in step["params"]}
    assert set(params) == {"power_mw", "MZM1.vbias"}
    assert params["MZM1.vbias"]["min"] == pytest.approx(0.225)
    assert params["power_mw"]["value"] == pytest.approx(2.5, rel=5e-3)     # at its limit
    assert params["power_mw"]["value"] <= 2.5
    history = [h["obj"] for h in step["history"] if h.get("obj") is not None]
    assert history[-1] > 1.3 * history[0] and len(history) <= 24
    # what is reported is what the app's own solver finds
    sch["instances"]["MZM1"]["settings"]["vbias"] = params["MZM1.vbias"]["value"]
    fl["vars"]["power_mw"] = params["power_mw"]["value"]
    fl["steps"] = fl["steps"][:1]
    again = _flow(sch, fl)["flow"]["vars"]["swing"]
    assert again == pytest.approx(res["flow"]["vars"]["swing"], rel=1e-6)


def test_derivatives_through_a_flow():
    sch, fl = _link()
    fl["vars"]["load"] = 1000.0
    fl["set"]["RL1.R"] = "load"
    runner = flow._Runner(sch, fl, [])
    at = {k: float(v) for k, v in fl["vars"].items()}
    chain = gradflow.Chain(runner, ["eye"], at, {}, workers=2)
    x = {k: Var(v) for k, v in at.items()}
    out = chain(x, {})
    for name in ("swing", "ripple", "both"):
        assert float(out[name]) > 0
        for k, d in zip(x, gradient(out[name], list(x.values()))):
            h = 1e-4 * at[k]
            up, down = (float(value(chain({**at, k: at[k] + s * h}, {})[name])) for s in (1, -1))
            assert float(d) == pytest.approx((up - down) / (2 * h), rel=1e-3), (name, k)


def _source(**settings):
    """The link's flow, of which only the transient, with a changed source."""
    sch, fl = _link()
    sch["instances"]["PAT1"]["settings"].update(settings)
    fl["steps"] = fl["steps"][:1]
    fl["steps"][0]["analysis"].update(points=4000)
    fl["steps"][0]["outputs"] = {"mean": "mean(vout)", "power": "mean(vout*vout)"}
    return flow._Runner(simulate.with_global_ui(sch), fl, []), {"power_mw": 2.0}


@pytest.mark.parametrize("settings, name, at", [
    ({"ui": 1e-8, "rj_ui": 0.0, "sj_ui": 0.0, "dj_ui": 0.0}, "tr", 2e-9),       # a slow link
    ({"mode": "pam4", "rlm_vpi": 3.0, "v0": -0.4}, "v0", -0.4),            # curved levels
    ({"mode": "pam4", "rlm_vpi": 3.0}, "rlm_vpi", 3.0), ({}, "ffe_post", -0.1)])
def test_derivatives_of_source_settings(settings, name, at):
    runner, vars_ = _source(**settings)
    runner.flow["steps"][0]["analysis"]["t_stop"] = 60 * settings.get("ui", 1e-10)
    chain = gradflow.Chain(runner, ["eye"], vars_, {f"PAT1.{name}": at}, workers=2)
    x = Var(at)
    out = chain(vars_, {f"PAT1.{name}": x})
    for k in ("mean", "power"):
        up, down = (float(chain(vars_, {f"PAT1.{name}": at * (1 + s * 0.01)})[k]) for s in (1, -1))
        assert float(gradient(out[k], [x])[0]) == pytest.approx(
            (up - down) / (0.02 * at), rel=0.02, abs=1e-6 / abs(at))


@pytest.mark.parametrize("name, at, message", [
    ("ui", 1e-10, "fixed when the circuit is built"), ("order", 9.0, "fixed"),
    ("tr", 0.0, "makes a step at 0"), ("rlm_vpi", 0.0, "makes a step at 0")])
def test_source_settings_without_a_derivative(name, at, message):
    runner, vars_ = _source(**{"mode": "pam4", "rj_ui": 0.0, "sj_ui": 0.0, "dj_ui": 0.0,
                               name: at})
    chain = gradflow.Chain(runner, ["eye"], vars_, {}, workers=1)
    with pytest.raises(flow.FlowError, match=message):
        chain(vars_, {f"PAT1.{name}": Var(at)})


def test_only_what_the_objective_needs_is_worked_out():
    """Lines and outputs without a derivative do no harm where nothing uses them."""
    sch, fl = _link(inner=["look", "eye"], iters=8)
    eye = fl["steps"][0]
    eye["analysis"]["expressions"] = "s = spec(vout)\nbad = vout +* 2\nhalf = vout/2"
    eye["outputs"].update(swing="2*pk2pk(half)", good="swing > 0.1")
    fl["steps"].insert(0, {**eye, "id": "look", "outputs": {"twice": "2*power_mw"}})
    step = _flow(sch, fl)["flow"]["steps"][-1]
    assert step["status"] == "ok", step.get("error")
    assert step["best_objective"] > 0.4
    fl["steps"][-1]["objective"] = "swing + good"
    step = _flow(sch, fl)["flow"]["steps"][-1]
    assert step["status"] == "failed" and "comparison" in step["error"]


@pytest.mark.parametrize("objective, best", [
    ("(both - 0.28)**2", 1e-6), ("abs(both - 0.28)", 1e-3), ("both*swing", None)])
def test_a_minimum_inside_an_expression(objective, best):
    """(an output that is a min(), where the objective need not rise with it)"""
    step = _flow(*_link(objective=objective, maximize=best is None))["flow"]["steps"][-1]
    assert step["status"] == "ok", step.get("error")
    assert len(step["history"]) <= 24
    if best:
        assert step["best_objective"] < best


def test_the_eye_opening_is_that_of_the_app():
    runner, vars_ = _source()
    runner.flow["steps"][0]["outputs"] = {"open": "opening(vout)"}
    bias = Var(0.6)
    chain = gradflow.Chain(runner, ["eye"], vars_, {"MZM1.vbias": 0.6}, workers=2)
    got = chain(vars_, {"MZM1.vbias": bias})["open"]
    app = runner.chain(["eye"], vars_, {"MZM1.vbias": 0.6})[0]["open"]
    assert float(got) == pytest.approx(app, rel=0.02)
    up, down = (float(chain(vars_, {"MZM1.vbias": 0.6 + h})["open"]) for h in (1e-3, -1e-3))
    assert float(gradient(got, [bias])[0]) == pytest.approx((up - down) / 2e-3, rel=0.02)


def test_figures_of_sources_with_different_symbol_times_are_refused():
    runner, vars_ = _source()
    runner.flow["steps"][0]["outputs"] = {"open": "opening(vout)"}
    inst = runner.base["instances"]
    inst["CLK"] = {"type": "prbs", "settings": {"ui": 2e-10, "sequence": "square"}}
    inst["RC"] = {"type": "resistor", "settings": {"R": 50.0}}
    ground = next(k for k, i in inst.items() if i["type"] == "ground")
    runner.base["wires"] += [["CLK,p1", "RC,p1"], ["CLK,p2", f"{ground},p1"],
                             ["RC,p2", f"{ground},p1"]]
    with pytest.raises(flow.FlowError, match="different symbol times"):
        gradflow.Chain(runner, ["eye"], vars_, {}, workers=1)


def test_a_ring_that_heats_itself_is_where_the_app_finds_it():
    """Its operating point jumps with the power: each design starts from the app's."""
    doc = _example("58")
    sch = simulate.with_global_ui(doc["schematic"])
    source = sch["instances"]["PAT1"]["settings"]
    source.update(sequence="prbs", order=7)
    ui = float(source["ui"])
    fl = {"vars": {"p_mw": 2.0}, "set": {"LASH.power": "p_mw*1e-3"}, "steps": [
        {"id": "eye", "kind": "analysis", "outputs": {"avg": "mean(p_hot)", "swing": "std(p_hot)"},
         "analysis": {"mode": "transient", "t_stop": 100 * ui, "points": 1600}}]}
    runner = flow._Runner(sch, fl, [])
    chain = gradflow.Chain(runner, ["eye"], {"p_mw": 2.0}, {}, workers=2)
    for power in (2.0, 6.0, 0.5):
        app = runner.chain(["eye"], {"p_mw": power}, {})[0]
        got = chain({"p_mw": power}, {})
        chain.keep()
        assert float(got["avg"]) == pytest.approx(app["avg"], rel=2e-3)
        assert float(got["swing"]) == pytest.approx(app["swing"], rel=0.02)


def test_where_parameters_start():
    sch, _ = _link()
    settings = sch["instances"]["RL1"]["settings"]
    knob = [{"inst": "RL1", "param": "R", "min": 100.0, "max": 5100.0}]
    settings["R"] = 700.0
    assert flow._knobs(knob, {}, sch, "nelder-mead")[3] == [700.0]
    del settings["R"]                        # the default, 1 kohm
    assert flow._knobs(knob, {}, sch, "gradient")[3] == [1000.0]
    assert flow._knobs(knob, {}, sch, "nelder-mead")[3] == [2600.0]
    _, lo, hi, _ = flow._knobs([{**knob[0], "min": "-50%", "max": "50%"}], {}, sch, "bayes")
    assert (lo, hi) == ([500.0], [1500.0])


@pytest.mark.parametrize("change, message", [
    ({"objective": "loudest"}, "loudest"), ({"constraints": ["swing == 1"]}, "constraint")])
def test_mistakes_in_a_gradient_step_are_named(change, message):
    res = _flow(*_link(**change))
    assert message in json.dumps(res["flow"]["steps"][1]) or message in str(res.get("error"))


def test_what_has_no_derivative_is_said():
    sch, fl = _link()
    fl["steps"][0]["analysis"]["noise"] = {"seeds": 1}
    step = _flow(sch, fl)["flow"]["steps"][1]
    assert step["status"] == "failed" and "transient noise" in step["error"]
    assert "Bayesian or Nelder-Mead" in step["error"]


def test_minimum_of_several_outputs():
    """min(a, b) compares values; min(trace) is over time."""
    x = np.linspace(0.0, 1.0, 5)
    funcs = exprs._make_funcs(x)
    assert funcs["min"](x) == 0.0 and funcs["max"](3.0, 1.0, 2.0) == 3.0
    np.testing.assert_array_equal(funcs["min"](x, 1.0 - x), np.minimum(x, 1.0 - x))


def test_optimize_mode_by_gradient():
    """A ring modulator's TDECQ, in the panel that has no flow."""
    doc = _example("46")
    analysis = {**doc["analysis"], "mode": "optimize", "optimize": {
        "params": [{"inst": "RING1", "param": "lambda_res_nm", "min": 1309.98, "max": 1310.06},
                   {"inst": "RING*", "param": "kappa2", "min": "-60%", "max": "120%"}],
        "objective": "tdecq:popt", "maximize": False, "iters": 30, "method": "gradient"}}
    analysis.pop("link", None)
    res = simulate.run({"schematic": doc["schematic"], "analysis": analysis})
    assert res["ok"], res.get("error")
    found = res["optim"]
    assert found["best_obj"] < 0.5 * found["history"][0] and found["evals"] <= 30
    json.dumps(res)
