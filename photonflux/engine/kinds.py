"""Device kinds for the C engine, generated from the JAX models.

A :class:`Model` is one component class (at fixed static fields) as a scalar
graph: f and q of all its equations. A :class:`Kind` is that model for given
live unknowns, split into what the engine wants (see ``core.h``): constant
stamps, driven offsets, and a small nonlinear remainder with its slopes, each
an own C function, plus the derivative by the parameters.

Which unknowns are live matters in a complex circuit, where every unknown is a
(real, imaginary) pair although an electrical node has no imaginary part:
:func:`Model.quiet` tells which equations vanish when given unknowns are zero.
"""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..native import _MAX_NODES, Unavailable, _is_complex, _number, _Writer
from .graph import HELD, evaluate, gradient, jacobian, reads, rebuild, switches

__all__ = ["Model", "Kind", "Param", "Unavailable"]


@dataclass(frozen=True)
class Param:
    """One parameter leaf: its name, and where it starts in a device's flat
    parameter vector (a complex one: all real parts, then all imaginary)."""

    name: str
    shape: tuple[int, ...]
    cplx: bool
    at: int

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=int)) * (2 if self.cplx else 1)


def _leaf_name(path: tuple) -> str:
    return ".".join(str(getattr(k, "name", getattr(k, "key", getattr(k, "idx", k))))
                    for k in path)


@dataclass(frozen=True)
class Wave:
    """A waveform a device reads: the row ``row`` of ``bank``, samples ``dt``
    apart (both graph nodes that depend on parameters only)."""

    bank: np.ndarray
    dt: int
    row: int


class _Tracer(_Writer):
    """The writer, with waveforms (:func:`photonflux.tables.lookup`) as inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.calls["pf_lookup"] = self.lookup
        self.t = self.s.add("t[0]", fixed=False)
        self.waves: list[Wave] = []

    def literal(self, x: Any, dtype: Any) -> tuple:
        x = np.asarray(x)
        # (too large for nodes: only a lookup can take it)
        return (x, None, None) if x.size > _MAX_NODES else super().literal(x, dtype)

    def step(self, eqn: Any, args: list) -> list:
        if eqn.primitive.name == "stop_gradient":
            return [tuple(None if a is None else np.vectorize(
                lambda k: self.s.op(HELD, int(k)), otypes=[np.int64])(a)
                for a in args[0])]
        if any(len(a) == 3 for a in args) and eqn.params.get("name") != "pf_lookup":
            raise Unavailable("large constant table")
        return super().step(eqn, args)

    def lookup(self, t: tuple, dt: tuple, bank: tuple, row: tuple) -> list:
        if int(t[0]) != self.t:
            raise Unavailable("a waveform at another time than now")
        values = bank[0] if len(bank) == 3 else self.known(bank, np.float64)
        dt, row = int(dt[0]), int(row[0])
        if values is None or not (self.s.fixed[dt] and self.s.fixed[row]):
            raise Unavailable("a waveform that varies")
        for k, w in enumerate(self.waves):
            if w.bank is values and (w.dt, w.row) == (dt, row):
                break
        else:
            k = len(self.waves)
            self.waves.append(Wave(values, dt, row))
        return [(np.array(self.s.add(f"t[{k + 1}]", fixed=False), np.int64), None)]


class Model:
    """The equations of one device.

    ``leaves`` are its parameters (name, value), ``nodes`` its unknowns (complex
    ones with ``cplx``), and ``trace(w, u, t, leaves)`` gives the nodes of f and
    of q, in the writer ``w``, from those of the unknowns (all real parts, then
    all imaginary), of the time and of each parameter's (real, imaginary) part.
    """

    def __init__(self, leaves: list[tuple[str, np.ndarray]], nodes: int, cplx: bool,
                 trace: Callable) -> None:
        self.cplx, self.nodes = cplx, nodes
        self.width = width = 2 * nodes if cplx else nodes
        w = _Tracer()
        s = self.s = w.s
        self.u = [s.add(f"u[{i}]", fixed=False) for i in range(width)]
        self.params, args, at = [], [], 0
        self.p: list[int] = []
        for name, leaf in leaves:
            p = Param(name, tuple(leaf.shape), _is_complex(leaf.dtype), at)
            own = np.array([s.add(f"p[{at + i}]", fixed=True) for i in range(p.size)],
                           np.int64)
            self.p += own.tolist()
            parts = own.reshape(2 if p.cplx else 1, *leaf.shape)
            args.append((parts[0], parts[1] if p.cplx else None))
            self.params.append(p)
            at += p.size
        f, q = trace(w, np.array(self.u, np.int64), np.array(w.t, np.int64), args)
        self.f, self.q = [int(a) for a in f], [int(a) for a in q]
        self.waves = w.waves
        self._quiet: dict[frozenset, frozenset] = {}
        self._kinds: dict[tuple, Kind] = {}

    @classmethod
    def of(cls, group: Any, cplx: bool) -> "Model":
        """That of a circulax group."""
        import jax
        import jax.numpy as jnp

        one = jax.tree.map(lambda x: x[0], group.params)
        named, tree = jax.tree_util.tree_flatten_with_path(one)
        leaves = [(_leaf_name(path), jnp.asarray(leaf)) for path, leaf in named]
        nodes = group.var_indices.shape[1]

        def device(u, t, *leaves):
            params = jax.tree_util.tree_unflatten(tree, leaves)
            if not cplx:
                return group.physics_func(y=u, args=params, t=t)
            f, q = group.physics_func(y=jax.lax.complex(u[:nodes], u[nodes:]),
                                      args=params, t=t)
            return (jnp.concatenate([f.real, f.imag]),
                    jnp.concatenate([q.real, q.imag]))

        def trace(w, u, t, args):
            closed = jax.make_jaxpr(device)(jnp.zeros(u.shape), 0.0,
                                            *(leaf for _, leaf in leaves))
            (f, _), (q, _) = w.run(closed.jaxpr, [(u, None), (t, None), *args], closed.consts)
            return f, q

        return cls(leaves, nodes, cplx, trace)

    def quiet(self, zero: frozenset) -> frozenset:
        """The equations that are identically zero with the unknowns ``zero``."""
        if zero not in self._quiet:
            f = rebuild(self.s, self.f + self.q, {self.u[i]: 0.0 for i in zero})
            is0 = [self.s.known(a) == 0.0 for a in f]
            self._quiet[zero] = frozenset(
                i for i in range(self.width) if is0[i] and is0[self.width + i])
        return self._quiet[zero]

    def kind(self, live: tuple[int, ...], name: str) -> "Kind":
        if live not in self._kinds:
            self._kinds[live] = Kind(self, live, name)
        return self._kinds[live]


class Kind:
    """A model with the unknowns ``live``, as C source and its tables."""

    def __init__(self, model: Model, live: tuple[int, ...], name: str) -> None:
        self.model, self.live, self.name = model, live, name
        self.params, self.np = model.params, len(model.p)
        self.nw = len(model.waves)
        s = model.s
        dead = {model.u[i]: 0.0 for i in range(model.width) if i not in live}
        both = rebuild(s, [model.f[i] for i in live] + [model.q[i] for i in live], dead)
        n = len(live)
        self.nu, u = n, [model.u[i] for i in live]
        f, q = both[:n], both[n:]
        rows = jacobian(s, both, u)
        df, dq = rows[:n], rows[n:]

        # a derivative that depends on parameters only is a linear stamp (unless
        # the equation also compares that unknown with something)
        fixed, steps = s.fixed, switches(s, both, u)
        sf, sq = ([{j for j, v in d[i].items() if fixed[v] and j not in on[i]}
                   for i in range(n)] for d, on in ((df, steps[:n]), (dq, steps[n:])))
        self.g = [(i, j) for i in range(n) for j in sorted(sf[i])]
        self.c = [(i, j) for i in range(n) for j in sorted(sq[i])]
        bent = {(i, j) for d, on in ((df, sf), (dq, sq)) for i in range(n) for j in d[i]
                if j not in on[i]}
        inputs = sorted({j for _, j in bent}.union(*steps))

        # what is left with the linear unknowns of each equation at zero
        def remainder(target: int, row: dict[int, int], linear: set, step: set) -> int:
            return rebuild(s, [target], {u[j]: 0.0 for j in range(n) if j in linear
                                         or j not in row and j not in step})[0]

        f0 = [remainder(f[i], df[i], sf[i], steps[i]) for i in range(n)]
        q0 = [remainder(q[i], dq[i], sq[i], steps[n + i]) for i in range(n)]
        on_u = [bool(reads(s, [a]) & set(u)) for a in f0]
        varying_q = [not fixed[a] for a in q0]
        self.r = [i for i in range(n) if on_u[i] or varying_q[i]]
        self.z = inputs
        zero = s.zero
        curr = [f0[i] for i in self.r]
        # (a constant charge drops out of the time derivative)
        chrg = [q0[i] if varying_q[i] else zero for i in self.r]
        rest = [i for i in range(n) if i not in self.r]
        self.b = [i for i in rest if fixed[f0[i]] and s.known(f0[i]) != 0.0]
        self.t = [i for i in rest if not fixed[f0[i]]]
        self.s = sorted((self.r.index(i), self.z.index(j)) for i, j in bent)

        def slope(d, linear, a, b):
            i, j = self.r[a], self.z[b]
            return zero if j in linear[i] else d[i].get(j, zero)

        # local unknowns of the nonlinear part are numbered by z
        lf = [s.add(f"lf[{i}]", fixed=False) for i in range(n)]
        lq = [s.add(f"lq[{i}]", fixed=False) for i in range(n)]
        self.graph = s
        self.out = {
            "stamp_g": [df[i][j] for i, j in self.g],
            "stamp_q": [dq[i][j] for i, j in self.c],
            "stamp_b": [f0[i] for i in self.b],
            "drive": [f0[i] for i in self.t],
            "f": curr, "q": chrg,
            "df": [slope(df, sf, a, b) for a, b in self.s],
            "dq": [slope(dq, sq, a, b) for a, b in self.s],
            "grad": gradient(s, both, lf + lq, model.p) if model.p else [],
        }
        self._u = {a: i for i, a in enumerate(u)}
        self._keep()

    # -- C ----------------------------------------------------------------
    @functools.cached_property
    def _body(self) -> str:
        return self._write()

    @functools.cached_property
    def id(self) -> str:
        return "k" + hashlib.sha256(self._body.encode()).hexdigest()[:16]

    @functools.cached_property
    def source(self) -> str:
        return self._body.replace("@", self.id)

    def _keep(self) -> None:
        """Parameter-only values that a varying one uses: computed once."""
        s = self.graph
        kept: set[int] = set()
        for key in ("drive", "f", "q", "df", "dq", "grad"):
            need = reads(s, self.out[key])
            kept |= {a for b in need if not s.fixed[b] for a in s.nodes[b][1:]}
            kept |= set(self.out[key])
        self.slot = {a: i for i, a in enumerate(sorted(
            a for a in kept if s.fixed[a] and s.known(a) is None))}
        self.nc = len(self.slot)

    def _text(self, a: int, setup: bool) -> str:
        k = self.graph.known(a)
        if k is not None:
            return _number(k)
        return f"v{a}" if setup or not self.graph.fixed[a] else f"c[{self.slot[a]}]"

    def _lines(self, targets: list[int], setup: bool, numbering: str) -> list[str]:
        s, out = self.graph, []
        for a in sorted(reads(s, targets)):
            if s.known(a) is not None or s.fixed[a] != setup:
                continue
            head, *x = s.nodes[a]
            if a in self._u:
                i = self._u[a]
                head = f"u[{self.z.index(i) if numbering == 'z' else i}]"
            out.append(f"  const double v{a} = "
                       + head.format(*(self._text(b, setup) for b in x)) + ";")
        return out

    def _function(self, name: str, args: str, parts: dict[str, list[int]],
                  setup: bool = False, numbering: str = "u", add: bool = False) -> str:
        targets = [a for v in parts.values() for a in v]
        lines = self._lines(targets, setup, numbering)
        for to, nodes in parts.items():
            for i, a in enumerate(nodes):
                if add and self.graph.known(a) == 0.0:
                    continue
                lines.append(f"  {to}[{i}] {'+' if add else ''}= {self._text(a, setup)};")
        return f"static void @_{name}({args}) {{\n" + "\n".join(lines) + "\n}\n"

    def _write(self) -> str:
        o = self.out
        at = ("const double *restrict u, const double *restrict c, "
              "const double *restrict t")
        kept = sorted(self.slot, key=self.slot.get)
        code = [self._function("setup", "const double *restrict p, double *restrict c",
                               {"c": kept}, setup=True),
                self._function("stamp", "const double *restrict p, double *restrict g, "
                               "double *restrict q, double *restrict b",
                               {"g": o["stamp_g"], "q": o["stamp_q"], "b": o["stamp_b"]},
                               setup=True)]
        have = {"drive": bool(self.t), "eval": bool(self.r), "slope": bool(self.r),
                "grad": bool(self.np)}
        if have["drive"]:
            code.append(self._function(
                "drive", "const double *restrict c, const double *restrict t, "
                "double *restrict b", {"b": o["drive"]}))
        if have["eval"]:
            code.append(self._function(
                "eval", at + ", double *restrict f, double *restrict q",
                {"f": o["f"], "q": o["q"]}, numbering="z"))
            code.append(self._function(
                "slope", at + ", double *restrict f, double *restrict q, "
                "double *restrict df, double *restrict dq",
                {"f": o["f"], "q": o["q"], "df": o["df"], "dq": o["dq"]},
                numbering="z"))
        if have["grad"]:
            code.append(self._function(
                "grad", at + ", const double *restrict lf, const double *restrict lq, "
                "double *restrict gp", {"gp": o["grad"]}, add=True))
        flat = {"z": self.z, "r": self.r, "g": [x for e in self.g for x in e],
                "q": [x for e in self.c for x in e], "b": self.b, "t": self.t,
                "s": [x for e in self.s for x in e]}
        for key, v in flat.items():
            code.append(f"static const int32_t @_i{key}[] = {{"
                        + ", ".join(map(str, v or [0])) + "};")
        sizes = [self.np, self.nc, self.nu, len(self.z), len(self.r), self.nw,
                 len(self.g),
                 len(self.c), len(self.b), len(self.t), len(self.s)]
        fns = ["@_setup", "@_stamp"] + [f"@_{k}" if v else "0" for k, v in have.items()]
        code.append(f'static const pf_kind @ = {{"{self.name}", '
                    + ", ".join(map(str, sizes)) + ", "
                    + ", ".join(f"@_i{k}" for k in flat) + ", " + ", ".join(fns) + "};\n")
        return "\n".join(code)

    # -- numbers -----------------------------------------------------------
    def stamps(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The linear entries (g, q, b) of devices with the parameters p, a row
        each: for a kind that is all linear, instead of compiling it."""
        s, m = self.graph, self.model
        values = {a: p[:, i] for i, a in enumerate(m.p)}
        out = []
        for key in ("stamp_g", "stamp_q", "stamp_b"):
            got = evaluate(s, self.out[key], values)
            out.append(np.stack([np.broadcast_to(np.asarray(x, float), (len(p),))
                                 for x in got], axis=1) if got
                       else np.zeros((len(p), 0)))
        return tuple(out)

    def waves(self, p: np.ndarray) -> list[tuple[np.ndarray, int, float]]:
        """(bank, row, dt) of each waveform a device with the parameters p reads."""
        s, m = self.graph, self.model
        values = {a: p[i] for i, a in enumerate(m.p)}
        out = []
        for w in m.waves:
            dt, row = evaluate(s, [w.dt, w.row], values)
            out.append((w.bank, int(np.clip(int(row), 0, len(w.bank) - 1)), float(dt)))
        return out

    @functools.cached_property
    def linear(self) -> bool:
        return not self.r and not self.t
