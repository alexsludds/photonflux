"""A flow's analysis steps on the C engine, with derivatives.

:class:`Chain` runs the steps an Optimize step re-runs (DC operating point, DC
sweep, transient) as :mod:`flow` does, but takes variables and instance settings
that may be :class:`photonflux.tape.Var`, and returns outputs that are. An
optimizer then has the derivative of its objective by every setting for the price
of about one more run (see gradopt.py).

The circuit is built once, for the first design, and its parameters are changed in
place. What is fixed when a circuit is built (PDK geometry, fitted channels, the
number of sections of a traveling-wave device, which symbol a source sends when)
stays as it is: a parameter that would change it is refused.
"""
from __future__ import annotations

import ast
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import exprs
import flow as fl
import simulate
import wavesrc
from flow import FlowError
from photonflux import smooth
from photonflux import tape as T
from photonflux.adjoint import Adjoint
from photonflux.engine import EngineError, Unsupported, from_circulax
from photonflux.native import Unavailable
from photonflux.tape import Var, value

ADVICE = "the gradient method cannot do this; use Bayesian or Nelder-Mead"
MIN_SPLIT_S = 0.25            # a shorter transient is not worth splitting
SPLIT_ERROR = 2e-3            # and split, it may differ this much (rms, of its swing)
WARM_UI = (32, 128)           # what a part runs ahead of its start
NO_EYE_DB = -0.3              # a TDEC or TDECQ below this is that of no eye
# settings of a pattern source: which symbol it sends when, and those that stop at 0
SYMBOLS = ("ui", "order", "seed", "run_ui", "sps")
POSITIVE = ("tr", "rj_ui", "sj_ui", "dj_ui", "dcd_ui", "sj_freq", "rlm_vpi")


# ---------------------------------------------------------------------------
# expressions
# ---------------------------------------------------------------------------

class Rounding:
    """Rounds off min(a, b, ...) and max(...) where two values are close: an
    optimizer sees both. ``level`` is the width, as a part of how far the values
    were apart the first time (after :meth:`fit`, the next time). ``parts`` tells
    what each result was the "min" or "max" of, by its number (Var.at)."""

    def __init__(self) -> None:
        self.level, self.k = 0.0, 0
        self.spreads: dict[int, float] = {}
        self.parts: dict[int, tuple] = {}

    def fit(self) -> None:
        self.spreads.clear()

    def most(self, xs: tuple):
        k, self.k = self.k, self.k + 1
        plain = [float(value(x)) for x in xs]
        if any(math.isnan(x) for x in plain):
            return math.nan
        if k not in self.spreads:
            top = max(map(abs, plain))
            self.spreads[k] = max(max(plain) - min(plain), 0.05 * top, 1e-12)
        out = T.soft_most(xs, self.level * self.spreads[k]) if self.level \
            else xs[int(np.argmax(plain))]
        return self._made("max", out, xs)

    def least(self, xs: tuple):
        return self._made("min", -self.most(tuple(-x for x in xs)), xs)

    def _made(self, kind: str, out, xs: tuple):
        if isinstance(out, Var):
            out = out * 1.0            # (a result of its own, not one of xs)
            self.parts[out.at] = kind, xs
        return out


def _floor(y):
    """|y|, kept from zero (for a logarithm)."""
    a = T.absolute(y)
    low = value(a) < 1e-300
    return a + 1e-300 * low if np.any(low) else a


def functions(x: np.ndarray, rounding: Rounding) -> dict:
    """What an expression may call (exprs' vocabulary and flow's scalar one)."""
    def reduced(one, many):
        def f(*a):
            if len(a) == 1 and np.ndim(value(a[0])):
                return one(a[0])
            if any(np.ndim(value(v)) for v in a):
                raise FlowError(f"min() or max() of several traces: {ADVICE}")
            return many(a)
        return f

    def none(name):
        def f(*_a):
            raise FlowError(f"{name}() has no derivative: {ADVICE}")
        return f

    def std(y):
        return T.sqrt(T.mean((y - T.mean(y)) ** 2))

    def clip(y, low, high):
        v = np.clip(value(y), low, high)
        return y * (v == value(y)) + v * (v != value(y))

    def swing(y):
        return T.most(y) - T.least(y)

    # d/dx and the integral over x (np.gradient's and the trapezoidal rule)
    def slope(y):
        a, b = np.diff(x)[:-1], np.diff(x)[1:]
        inner = (y[2:] * (a / (b * (a + b))) + y[1:-1] * ((b - a) / (a * b))
                 - y[:-2] * (b / (a * (a + b))))
        return T.join([(y[1:2] - y[:1]) * (1 / (x[1] - x[0])), inner,
                       (y[-1:] - y[-2:-1]) * (1 / (x[-1] - x[-2]))])

    def integral(y):
        return T.join([np.zeros(1), T.running((y[1:] + y[:-1]) * (0.5 * np.diff(x)))])

    return {
        "db": lambda y: 20.0 * T.log10(_floor(y)), "dbp": lambda y: 10.0 * T.log10(_floor(y)),
        "abs": T.absolute, "mag": T.absolute, "abs2": lambda y: y * y,
        "sqrt": T.sqrt, "log10": T.log10, "log": T.log, "exp": T.exp,
        "sin": T.sin, "cos": T.cos, "tan": lambda y: T.sin(y) / T.cos(y),
        "min": reduced(T.least, rounding.least), "max": reduced(T.most, rounding.most),
        "mean": T.mean, "std": std, "rms": lambda y: T.sqrt(T.mean(y * y)),
        "pk2pk": swing, "ptp": swing, "clip": clip, "deriv": slope, "integ": integral,
        "round": lambda y: float(round(float(value(y)))),
        "spec": none("spec"), "psd": none("psd"),
    }


def located(x: np.ndarray, y, i: int, order: int):
    """Where the smooth curve through y has its extremum next to x[i] (order 1),
    or is zero between x[i] and x[i + 1] (order 0).

    A straight line or a parabola finds the place well, but how it moves with a
    parameter only to a part of a percent, and an optimizer that keeps a laser
    on a resonance sees the difference of two large such motions. So the
    polynomial through more and more points is taken, while it converges."""
    v, h = value(y), x[i + 1] - x[i]
    u, last, found = 0.0, math.inf, None
    for m in (1, 2, 3, 4):
        k = np.arange(i - m + 1 - order, i + m + 1)
        if k[0] < 0 or k[-1] >= len(v) or not np.isfinite(v[k]).all():
            break
        n = np.arange(len(k))
        W = np.linalg.inv(np.vander((x[k] - x[i]) / h, increasing=True))

        def basis(u, d):                 # of the polynomial's d-th derivative at u
            f = np.array([math.perm(int(j), d) for j in n], float)
            return (f * np.array([u ** max(j - d, 0) for j in n])) @ W

        new = u
        for _ in range(8):
            bend = basis(new, order + 1) @ v[k]
            if not bend:
                break
            new -= (basis(new, order) @ v[k]) / bend
            if not abs(new) <= 1.0:
                break
        if not bend or not abs(new) <= 1.0 or abs(new - u) > last:
            break
        last, u = 0.5 * abs(new - u), new
        found = k, basis(u, order) / -bend
    if found is None:
        return float(x[i])
    k, w = found
    return float(x[i] + h * u) + (T.dot(w, y[k]) - w @ v[k]) * h


def evaluated(expr, ctx: dict, funcs: dict):
    """The value of an expression over numbers, traces and Vars."""
    if re.search(r"[<>=%]|//", str(expr)) and any(
            isinstance(ctx.get(n), Var) for n in names([expr])):
        raise FlowError(f"{expr}: a comparison, % or // has no derivative: {ADVICE}")
    return fl._eval(expr, ctx, funcs)


def number(expr, ctx: dict, funcs: dict, where: str = ""):
    """An expression that comes out as one number: a float, or a Var."""
    v = evaluated(expr, ctx, funcs)
    if np.ndim(value(v)):
        raise FlowError(f"{where or expr} is an array; reduce it to one number "
                        "(min, max, mean, xat_min, ...)")
    return v if isinstance(v, Var) else float(v)


def names(texts) -> set:
    """The variables and traces that expressions use."""
    out = set()
    for text in texts:
        try:
            tree = ast.parse(str(text).strip(), mode="eval")
        except SyntaxError:
            raise FlowError(f"cannot parse {text!r}") from None
        called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        out |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in called}
    return out


# ---------------------------------------------------------------------------
# waveforms
# ---------------------------------------------------------------------------

class Drive:
    """A pattern source: its values at the time steps, for its settings."""

    def __init__(self, name: str, settings: dict, span: float, ami: bool, workers: int) -> None:
        self.name, self.settings, self.span, self.ami = name, settings, span, ami
        self.workers = workers
        self.shapes: dict = {}
        self.lock = threading.Lock()

    def shape(self, settings: dict, t: np.ndarray) -> np.ndarray:
        """Between 0 and 1 (or the values themselves, where the levels are not
        a plain offset and gain); the last few are kept."""
        key = repr(sorted(settings.items())), len(t), t[-1]
        with self.lock:
            if key in self.shapes:
                return self.shapes[key]
        try:
            wt, wv, _ = simulate.pattern_waveform(settings, self.span, ami=self.ami)
        except ValueError as exc:
            raise FlowError(f"{self.name}: {exc}") from None
        out = np.interp(t, wt, wv)
        with self.lock:
            while len(self.shapes) > 8:
                self.shapes.pop(next(iter(self.shapes)))
            self.shapes[key] = out
        return out

    def limits(self, name: str) -> tuple[float, float]:
        """Between which values a setting has a derivative."""
        if name[:4] == "ami:":
            import amilink

            try:
                known = amilink.describe(str(self.settings.get("model") or "pf_tx"))["params"]
            except KeyError:
                known = []
            p = next((p for p in known if p["key"] == name[4:]), {})
            if p.get("choices") or p.get("type") in ("Integer", "Boolean", "String"):
                raise FlowError(f"{self.name}.{name} takes only certain values: {ADVICE}")
            low, high = p.get("min"), p.get("max")
            return -math.inf if low is None else low, math.inf if high is None else high
        if name in SYMBOLS:
            raise FlowError(f"{self.name}.{name} is fixed when the circuit is built: {ADVICE}")
        return 0.0 if name in POSITIVE else -math.inf, math.inf

    def slope(self, name: str, x: float, dt: float, now: np.ndarray, at) -> np.ndarray:
        """How the shape follows a setting, from its values ``at(x)`` next to it.
        (An edge shorter than the time step dt shows only if it grows by about dt.)"""
        low, high = self.limits(name)
        least, h = (dt, dt) if name == "tr" else (1e-2, 1e-4)
        if abs(x) > least:
            h = 1e-4 * abs(x)

        def change(h: float) -> tuple:
            a, b = max(x - h, low), min(x + h, high)
            below, above = at(a), at(b)
            return b - a, above - below, max(np.std(below - now), np.std(above - now))

        width, moved, size = change(h)
        if not width > 0:
            return np.zeros_like(now)
        if np.abs(moved).max() > 0.05 and change(0.1 * h)[2] > 0.5 * size:
            raise FlowError(f"{self.name}.{name} makes a step at {x:g}: start from another "
                            "value, or use Bayesian or Nelder-Mead")
        return moved / width

    def __call__(self, given: dict, t: np.ndarray):
        """``given``: settings to change, some of them Vars."""
        settings = {**self.settings, **{k: v for k, v in given.items() if k[:4] != "ami:"}}
        plain = {k: float(value(v)) if isinstance(v, Var) else v for k, v in settings.items()}
        models = {k[4:]: v for k, v in given.items() if k[:4] == "ami:"}
        fixed = dict(plain)
        levels = wavesrc.level_map(plain)
        if levels:                       # v0 + (v1 - v0) * shape
            fixed.update(v0=0.0, v1=1.0)
        moving = [(k, v) for k, v in settings.items() if isinstance(v, Var)
                  and not (levels and k in ("v0", "v1"))]
        moving += [("ami:" + k, v) for k, v in models.items() if isinstance(v, Var)]

        def at(change: dict) -> np.ndarray:
            s = {**fixed, **{k: v for k, v in change.items() if k[:4] != "ami:"}}
            if models:
                s["ami_params"] = fl.ami_line(s.get("ami_params"), {
                    k: float(change.get("ami:" + k, value(v))) for k, v in models.items()})
            return self.shape(s, t)

        shape = at({})
        if moving:
            with ThreadPoolExecutor(self.workers) as pool:
                slopes = list(pool.map(lambda m: self.slope(
                    m[0], float(m[1]), t[1] - t[0] if len(t) > 1 else 0.0, value(shape),
                    lambda x: at({m[0]: x})), moving))
            shape = Var(shape, [v for _, v in moving], lambda g: [g @ d for d in slopes])
        if not levels:
            return shape
        v0, v1 = settings.get("v0", -0.5), settings.get("v1", 0.5)
        return v0 + (v1 - v0) * shape


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

class Step:
    """One analysis step, built for the design it is first called with."""

    def __init__(self, chain: "Chain", step: dict, outputs: dict, vars_: dict,
                 overrides: dict) -> None:
        self.chain, self.step, self.outputs = chain, step, outputs
        self.title = step.get("title") or step["id"]
        self.analysis = a = dict(step.get("analysis") or {})
        self.mode = a.get("mode", "dc")
        if self.mode not in ("dc", "dcsweep", "transient"):
            raise FlowError(f"a step of kind {self.mode!r} has no gradient "
                            "(DC, DC sweep and transient do): " + ADVICE)
        if self.mode == "dcsweep" and a.get("step_instance") and a.get("step_values"):
            raise FlowError("a second swept parameter: " + ADVICE)
        if int((a.get("noise") or {}).get("seeds", 0) or 0):
            raise FlowError("transient noise: " + ADVICE + ", or switch the noise off")
        flow, base = chain.runner.flow, chain.runner.base
        plain = {k: float(value(v)) for k, v in vars_.items() if v is not None}
        fixed = {k: float(value(v)) for k, v in overrides.items()}
        self.sch = sch = fl._prepare(base, flow, fixed, step.get("set"), plain)
        span = wavesrc.span_bucket(float(a.get("t_stop", 4e-9))) \
            if self.mode == "transient" else simulate.DEFAULT_WAVE_SPAN
        try:
            circuit, meta, _ = simulate._get_circuit(sch, span, None)
            self.meta = meta
            self.t1 = self.steps = None
            if self.mode == "transient":
                self.t1 = float(a.get("t_stop", 4e-9))
                h = simulate.bdf2_step(a, meta)
                self.steps = max(1, math.ceil(self.t1 / h * (1 - 1e-9)))
                engine = from_circulax(circuit, tstep=self.t1 / self.steps, tstop=self.t1)
            else:
                engine = from_circulax(circuit)
        except simulate.NetlistError as exc:
            raise FlowError(str(exc)) from None
        except (Unsupported, Unavailable) as exc:
            raise FlowError(f"{exc}: {ADVICE}") from None
        self.run = Adjoint(engine, workers=chain.workers)
        self.engine, self.circuit = engine, circuit
        # (a laser above threshold and a ring that heats itself have several
        # operating points: every design starts from the one the app finds)
        self.several = bool(meta.get("hard_dc") or meta.get("hot_rings"))
        self.built = self._assigned(plain, fixed)
        self.patterns = {n: {**p, "ui": float(p.get("ui", 100e-12))}
                         for n, p in (meta.get("patterns") or {}).items()}
        self.drives = {n: Drive(n, p, span, meta["types"][n] == "ami_tx", chain.workers)
                       for n, p in self.patterns.items()}
        self.source = {engine.sources[k].name: k for k in self.run.driven}
        self.eyes: list = []            # how each figure of merit was scored last
        self.parts = 1, 0
        self._axis()
        self._probes()

    # -- what goes in ---------------------------------------------------------
    def _assigned(self, vars_: dict, overrides: dict) -> dict:
        """{(instance, param): value}, as flow._assignments applies them."""
        flow, base = self.chain.runner.flow, self.chain.runner.base
        ctx = {k: math.nan if v is None else v for k, v in vars_.items()}
        funcs = self.chain.scalars
        out = {}
        for source in (flow.get("set") or {}), overrides, (self.step.get("set") or {}):
            for key, expr in source.items():
                inst, param = fl._split_key(key)
                v = expr if isinstance(expr, Var) else number(expr, ctx, funcs)
                if not math.isfinite(float(value(v))):
                    raise FlowError(f"set {key} = {expr}: not a finite number")
                for name in fl._expand(base, inst, param):
                    out[name, param] = v
        return out

    def _inputs(self, vars_: dict, overrides: dict) -> tuple[dict, dict]:
        """({position: parameter}, {instance: pattern source settings})"""
        params: dict = {}
        waves: dict = {}
        self.moved: dict = {}            # {circulax path: value}
        for (inst, param), v in self._assigned(vars_, overrides).items():
            moved = isinstance(v, Var) or v != self.built.get((inst, param))
            if inst in self.drives:
                waves.setdefault(inst, {})[param] = v
                if moved:
                    self.drives[inst].limits(param)        # (says so if it may not)
            elif moved:
                path, at, scale = self._place(inst, param)
                params[at] = v * scale
                self.moved[path] = float(value(v)) * scale
        for inst, given in waves.items():
            levels = wavesrc.level_map({**self.patterns[inst], **{
                k: float(value(v)) for k, v in given.items() if k in ("v0", "v1", "rlm_vpi")}})
            if levels:
                self.moved[f"{inst}.offset"], self.moved[f"{inst}.gain"] = levels
        return params, waves

    def _place(self, inst: str, param: str) -> tuple[str, int, float]:
        """(circulax path, position in the engine, scale) of a parameter."""
        try:
            path, scale = simulate._param_path(inst, param, self.meta)
            return path, self.engine.where(path), scale
        except simulate.NetlistError as exc:
            raise FlowError(str(exc)) from None
        except (KeyError, ValueError):
            raise FlowError(f"{inst}.{param} is fixed when the circuit is built: "
                            + ADVICE) from None

    # -- what comes out ---------------------------------------------------------
    def _axis(self) -> None:
        a = self.analysis
        if self.mode == "transient":
            n = simulate.saved_points(a, self.meta)
            self.x = np.linspace(0.0, self.t1, n)
            if self.patterns:
                # an eye is scored with whole samples per UI (as photonflux.tdec does):
                # where they are on x
                ui, rate = next(iter(self.patterns.values()))["ui"], (n - 1) / self.t1
                self.sps = max(16, round(ui * rate))
                self.even = (np.arange(int(self.t1 / ui + 1e-6) * self.sps + 1)
                             * (ui / self.sps * rate))
        elif self.mode == "dcsweep":
            self.x = np.array([float(v) for v in a["values"]]) if a.get("values") else \
                np.linspace(float(a["start"]), float(a["stop"]),
                            max(2, min(int(a.get("points", 101)), 20001)))
            inst, param = a["instance"], a["param"]
            names = fl._expand(self.sch, inst, param)
            if not names:
                raise FlowError(f"nothing on the canvas has a live parameter {param!r}")
            self.swept = [self._place(n, param) for n in names]
        else:
            self.x = np.zeros(1)

    def _probes(self) -> None:
        """The expressions and probes its outputs use, and the unknowns behind them."""
        used = names(self.outputs.values())
        self.lines: list = []
        for line in reversed(str(self.analysis.get("expressions") or "").splitlines()):
            m = exprs._LINE.match(line.split("#", 1)[0])
            if m and m.group(1) in used:
                self.lines.insert(0, (m.group(1), m.group(3)))
                used |= names([m.group(3)])
        self.probes = [p for p in self.meta["probe_domains"] if p in used]
        self.save, self.columns = self.engine.saved(self.probes)

    def _wave(self, saved: list, probe: str):
        """A probe's trace, optical power in mW or volts, from the unknowns saved."""
        re, im = self.columns[probe]
        parts = [saved[k] for k in (re, im) if k is not None and k >= 0]
        if self.meta["probe_domains"][probe] == "optical":
            return sum((p * p for p in parts), np.zeros(len(self.x))) * 1e3
        return parts[0] if re >= 0 else np.zeros(len(self.x))

    def __call__(self, vars_: dict, overrides: dict) -> dict:
        """The step's outputs, for variables and overrides that may be Vars."""
        params, waves = self._inputs(vars_, overrides)
        try:
            saved = getattr(self, "_" + self.mode)(params, waves) if len(self.save) else []
        except EngineError as exc:
            raise FlowError(f"{self.title}: {exc}") from None
        own = {"x": self.x, "t": self.x}
        for p in self.probes:
            wave = self._wave(saved, p)
            own[p] = wave[0] if self.mode == "dc" else wave
        funcs = {**functions(self.x, self.chain.rounding), **self._measures()}
        given = {k: math.nan if v is None else v for k, v in vars_.items()}
        # (as in the app: a line of the expressions sees the traces, an output the
        # variables first, and the first of several things of one name)
        seen = {**given, **own}
        for name, expr in self.lines:
            seen[name] = evaluated(expr, seen, funcs)
            own.setdefault(name, seen[name])
        ctx = {**own, **given, "x": self.x, "t": self.x}
        out = {}
        for name, expr in self.outputs.items():
            missing = {"ami_ber", "ami_ber_counted", "link_q", "link_log_ber",
                       "link_snr_db"} & names([expr]) - set(ctx)
            if missing:
                raise FlowError(f"output {name}: {missing.pop()} has no gradient: {ADVICE}")
            out[name] = ctx[name] = number(expr, ctx, funcs, f"output {name} = {expr}")
        return out

    # -- the analyses -----------------------------------------------------------
    def _feeds(self, waves: dict, t: np.ndarray) -> dict:
        return {self.source[n]: self.drives[n](given, t)
                for n, given in waves.items() if n in self.source}

    # (each returns the traces of the unknowns saved)
    def _columns(self, y) -> list:
        return [y[:, k] for k in range(len(self.save))]

    def _dc(self, params: dict, waves: dict) -> list:
        return self._columns(self.run.points(
            params, self._feeds(waves, np.zeros(1)), count=1, save=self.save,
            starts=self._found({}) if self.several else None))

    def _dcsweep(self, params: dict, waves: dict) -> list:
        params = {**params, **{at: self.x * scale for _, at, scale in self.swept}}
        feeds = {k: d[0] for k, d in self._feeds(waves, np.zeros(2)).items()}
        starts = None
        if self.meta.get("hard_dc"):
            starts = self._found({})
        elif self.several:
            starts = np.stack([self._found({path: x * scale for path, _, scale in self.swept})
                               for x in self.x])
        elif self.analysis.get("warm_start"):
            first = {k: float(np.ravel(value(v))[0]) for k, v in params.items()}
            starts = self.run.points(first, {k: float(value(d)) for k, d in feeds.items()},
                                     count=1, save=np.arange(self.engine.n))[0]
        return self._columns(self.run.points(params, feeds, count=len(self.x), save=self.save,
                                             starts=starts))

    def _found(self, more: dict) -> np.ndarray:
        """The operating point the app finds for this design."""
        return np.asarray(simulate._dc_solve(
            self.circuit, self.meta, None, {**self.moved, **more} or None))[self.engine.kept]

    def _transient(self, params: dict, waves: dict) -> list:
        t = np.arange(self.steps + 1) * (self.t1 / self.steps)
        feeds = self._feeds(waves, t)
        parts, warm = self.parts
        if self.several:
            self.run.start = self._found({})
        y = self.run.transient(params, feeds, t1=self.t1, steps=self.steps, save=self.save,
                               parts=parts, warm=warm)
        at = self.x * (self.steps / self.t1)
        return [T.lerp(c, at) for c in self._columns(y)]

    def split(self, vars_: dict, overrides: dict) -> str | None:
        """Run the transient in parts side by side from now on, if that is faster
        and gives the same waveforms for this design. (Not with a ring that heats
        itself: its temperature follows the whole pattern so far.)"""
        if (self.mode != "transient" or not self.patterns or self.chain.workers < 2
                or not len(self.save) or self.meta.get("hot_rings")):
            return None
        params, waves = self._inputs(vars_, overrides)
        began = time.perf_counter()
        one = np.stack(self._transient(params, waves), 1)
        took = time.perf_counter() - began
        ui = next(iter(self.patterns.values()))["ui"]
        per_ui = self.steps * ui / self.t1
        if took < MIN_SPLIT_S:
            return None
        swing = np.std(one[len(one) // 10:], axis=0)
        for warm in WARM_UI:
            ahead = round(warm * per_ui)
            parts = min(self.chain.workers, self.steps // max(2 * ahead, 1))
            if parts < 2:
                break
            self.parts = parts, ahead
            try:
                off = np.stack(self._transient(params, waves), 1) - one
            except EngineError:
                continue
            if np.all(np.std(off, axis=0) <= SPLIT_ERROR * swing + 1e-12):
                return f"{self.title}: {parts} parts of the pattern side by side"
        self.parts = 1, 0
        return None

    # -- figures of merit -------------------------------------------------------
    def _measures(self) -> dict:
        x = self.x

        def dip(y, sign):
            v = sign * value(y)
            i = int(np.nanargmin(v))
            return located(x, y, i, 1) if 0 < i < len(v) - 1 else float(x[i])

        def cross(y, level):
            y = y - level
            k = np.flatnonzero(np.diff(np.signbit(value(y))))
            if not len(k):
                return math.nan
            return located(x, y, int(k[0]), 0)

        def at(y, x0):
            i = int(np.clip(np.searchsorted(x, float(value(x0))) - 1, 0, len(x) - 2))
            w = (x0 - x[i]) / (x[i + 1] - x[i])
            if not 0.0 <= float(value(w)) <= 1.0:
                w = float(np.clip(value(w), 0.0, 1.0))
            return y[i] + w * (y[i + 1] - y[i])

        scored: dict = {}

        def seen(y) -> tuple:
            """(this trace, what is known of it): by the order they are used in"""
            if id(y) not in scored:
                scored[id(y)] = y, self._known(y, len(scored))
            return scored[id(y)]

        def eye(y) -> smooth.Eye:
            known = seen(y)[1]
            if known["scored"] is not y:
                known["scored"], known["next"] = y, self._score(y, known)
            return known["next"]

        def opening(y):
            known = seen(y)[1]
            gaps, least = smooth.openings(T.lerp(y, self.even), known["symbols"], self.sps,
                                          levels=known["levels"], settle=fl.SETTLE_UI)
            # what rounding them takes off, for the first design: it hardly changes
            off = known.setdefault("off", least - min(float(value(g)) for g in gaps))
            return self.chain.rounding.least(tuple(g + off for g in gaps))

        def bandwidth(*_):
            raise FlowError("bw_3db() has no derivative: " + ADVICE)

        def power(v):
            """Input power, after the settling that scoring drops."""
            if not np.ndim(value(v)) or not self.patterns:
                return v
            ui = next(iter(self.patterns.values()))["ui"]
            return T.mean(v[int(np.searchsorted(x, fl.SETTLE_UI * ui)):])

        def relative(y, pin):
            return eye(y).oma / power(pin)

        def db(v):
            return 10.0 * T.log10(v) if float(value(v)) > 0 else math.nan

        def penalty(y):
            v = eye(y).tdecq
            return v if float(value(v)) > NO_EYE_DB else math.nan

        return {
            "xat_min": lambda y: dip(y, 1.0), "xat_max": lambda y: dip(y, -1.0),
            "cross": cross, "at": at,
            "rlm": lambda y, *_: self.chain.rounding.least(eye(y).spacings or (math.nan,)),
            "er_db": lambda y, *_: eye(y).er,
            "tdecq": lambda y, *_: penalty(y), "tdec": lambda y, *_: penalty(y),
            "oma_mw": lambda y, *_: eye(y).oma, "oma_dbm": lambda y, *_: db(eye(y).oma),
            "rel_oma": relative, "rel_oma_db": lambda y, pin: db(relative(y, pin)),
            "il_db": lambda y, pin: db(power(pin) / eye(y).high),
            "opening": opening, "bw_3db": bandwidth,
        }

    def _known(self, y, k: int) -> dict:
        """What the k-th scored trace carries, and how it was scored last."""
        sources = [p for n, p in self.patterns.items() if self.meta["types"][n] != "qam_source"]
        if not sources or self.mode != "transient":
            raise FlowError("figures of merit need a transient with a PRBS source")
        if len({p["ui"] for p in self.patterns.values()}) > 1:
            raise FlowError(f"figures of merit with sources of different symbol times: {ADVICE}")
        if k == len(self.eyes):
            p = fl.driver(sources, self.x, np.asarray(value(y)))
            levels = 4 if str(p.get("mode")) == "pam4" else 2
            symbols = wavesrc._symbols(p, (len(self.even) - 1) // self.sps + 1)
            cfg = {**fl.STATEYE_DEFAULTS, **(self.chain.runner.flow.get("stateye") or {})}
            try:
                ref = smooth.reference(1.0 / p["ui"], levels, cfg)
            except ValueError as exc:
                raise FlowError(f"{exc}, or use Bayesian or Nelder-Mead") from None
            self.eyes.append({
                "levels": levels, "symbols": np.rint(symbols * (levels - 1)).astype(np.int8),
                "ref": ref,
                "settle": fl.SETTLE_UI + int(cfg.get("settle_ui", 2)), "scored": None})
        return self.eyes[k]

    def _score(self, y, known: dict) -> smooth.Eye:
        try:
            return smooth.measure(T.lerp(y, self.even), known["symbols"], self.sps,
                                  levels=known["levels"],
                                  ref=known["ref"], settle=known["settle"])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise FlowError(f"{self.title}: {exc}") from None

    def keep(self) -> None:
        """Start from the operating points found last next time."""
        if not self.several:
            self.run.keep()
        for known in self.eyes:
            known["scored"] = known["next"] = None       # (and all they hold)


class Chain:
    """The steps ``ids`` of a flow, in order, each one's outputs added to the
    variables: call it with (variables, overrides), get the variables. With
    ``needed``, a set of names, only what these depend on is run and worked out."""

    def __init__(self, runner, ids: list, vars_: dict, overrides: dict, workers: int = 1,
                 needed: set | None = None) -> None:
        self.runner, self.workers = runner, workers
        self.rounding = Rounding()
        self.scalars = functions(np.zeros(1), self.rounding)
        self.steps: list[Step] = []
        vars_ = dict(vars_)
        for sid, outputs in self._used(ids, needed):
            step = runner.by_id[sid]
            try:
                self.steps.append(Step(self, step, outputs, vars_, overrides))
                note = self.steps[-1].split(vars_, overrides)
                if note:
                    runner.say("  " + note)
                vars_.update(self.steps[-1](vars_, overrides))
                self.steps[-1].keep()
            except FlowError as exc:
                title = step.get("title") or sid
                raise FlowError(str(exc) if str(exc).startswith(title)
                                else f"{title}: {exc}") from None
        self.rounding.fit()

    def _used(self, ids: list, needed: set | None) -> list[tuple[str, dict]]:
        """The steps with outputs that are needed, and these."""
        todo: list = []
        for sid in reversed(ids):
            step = self.runner.by_id[sid]
            outputs = dict(step.get("outputs") or {})
            if needed is not None:
                for name in reversed(list(outputs)):
                    if name in needed:
                        needed = needed - {name} | names([outputs[name]])
                    else:
                        del outputs[name]
                if outputs:
                    needed |= names([*(self.runner.flow.get("set") or {}).values(),
                                     *(step.get("set") or {}).values()])
            if outputs:
                todo.insert(0, (sid, outputs))
        return todo

    def __call__(self, vars_: dict, overrides: dict) -> dict:
        self.rounding.k = 0
        self.rounding.parts.clear()
        out = dict(vars_)
        for s in self.steps:
            out.update(s(out, overrides))
        return out

    def keep(self) -> None:
        for s in self.steps:
            s.keep()
