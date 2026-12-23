"""The fixed-step transient's inner loop as generated C.

XLA runs a step of :mod:`photonflux.fixedstep` as a hundred or more separate
small kernels, whose dispatch and copies cost several times the arithmetic.
Here the nonlinear device equations are written out as scalar C from the same
jaxprs, next to a hand-written driver for the iteration, and compiled together
by the system's C compiler into one function that takes a block of steps.

The models stay the single source: nothing is restated in C by hand. A circuit
whose models use a primitive not listed in :class:`_Scalars` (or an OSDI
transistor, or a machine without a compiler) raises :class:`Unavailable`, and
the XLA version of the same loop runs instead.

``PHOTONFLUX_CC`` names the compiler (default: ``cc``, ``clang`` or ``gcc`` on
the PATH, then the ``ziglang`` package); ``PHOTONFLUX_CC=0`` turns this off.
Compiled code is kept next to the JAX cache.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib.util
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .dependence import CALLS, SHAPE_OPS

__all__ = ["Unavailable", "Kernel", "compiler", "pack", "sparse_solver"]

PANEL = 16             # rows of a matrix computed together, in registers
_MAX_NODES = 60_000    # a device larger than this is left to XLA


class Unavailable(RuntimeError):
    """This circuit (or machine) has to use the XLA loop."""


# ---------------------------------------------------------------------------
# a device model as scalar expressions
# ---------------------------------------------------------------------------

_UNARY = {"exp": "exp", "log": "log", "log1p": "log1p", "expm1": "expm1",
          "sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin",
          "acos": "acos", "atan": "atan", "sinh": "sinh", "cosh": "cosh",
          "tanh": "tanh", "asinh": "asinh", "acosh": "acosh",
          "atanh": "atanh", "sqrt": "sqrt", "abs": "fabs", "floor": "floor",
          "ceil": "ceil", "cbrt": "cbrt", "erf": "erf", "erfc": "erfc",
          "is_finite": "isfinite"}
# a NaN operand is passed on, as XLA does
_EXTREME = {"max": "({0} > {1} || {0} != {0}) ? {0} : {1}",
            "min": "({0} < {1} || {0} != {0}) ? {0} : {1}"}
_COMPARE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">",
            "ge": ">=", "lt_to": "<", "le_to": "<=", "eq_to": "=="}
_LOGIC = {"and": "&&", "or": "||", "xor": "!="}
_IDENTITY = {"copy", "copy_p", "device_put", "stop_gradient",
             "optimization_barrier"}


class _Scalars:
    """Hash-consed scalar expressions. A value is an array of node numbers,
    or a pair of them for a complex array; booleans and integers are doubles.
    """

    def __init__(self) -> None:
        self.nodes: list[tuple] = []      # (C template, *operand nodes)
        self.index: dict[tuple, int] = {}
        self.fixed: list[bool] = []       # depends on parameters only
        self.zero, self.one = self.const(0.0), self.const(1.0)

    def add(self, *node: Any, fixed: bool | None = None) -> int:
        if node not in self.index:
            if len(self.nodes) >= _MAX_NODES:
                raise Unavailable("device model too large to write out")
            self.index[node] = len(self.nodes)
            self.nodes.append(node)
            self.fixed.append(all(self.fixed[a] for a in node[1:])
                              if fixed is None else fixed)
        return self.index[node]

    def const(self, x: Any) -> int:
        x = float(x)
        # (the sign is part of the key: 0.0 == -0.0)
        return self.add(("const", x, math.copysign(1.0, x)), fixed=True)

    def known(self, a: int) -> float | None:
        head = self.nodes[a][0]
        return head[1] if isinstance(head, tuple) else None

    def op(self, template: str, *args: int) -> int:
        return self.add(template, *args)

    # Simplifications assume finite operands of a constant zero factor, as
    # photonflux.dependence does.
    def plus(self, a: int, b: int) -> int:
        ka, kb = self.known(a), self.known(b)
        if ka is not None and kb is not None:
            return self.const(ka + kb)
        return b if ka == 0 else a if kb == 0 else self.op("{} + {}", a, b)

    def minus(self, a: int, b: int) -> int:
        ka, kb = self.known(a), self.known(b)
        if ka is not None and kb is not None:
            return self.const(ka - kb)
        return self.neg(b) if ka == 0 else a if kb == 0 else \
            self.op("{} - {}", a, b)

    def neg(self, a: int) -> int:
        k = self.known(a)
        return self.op("-{}", a) if k is None else self.const(-k)

    def times(self, a: int, b: int) -> int:
        ka, kb = self.known(a), self.known(b)
        if ka is not None and kb is not None:
            return self.const(ka * kb)
        if ka == 0 or kb == 0:
            return self.zero
        if ka == 1 or kb == 1:
            return b if ka == 1 else a
        if ka == -1 or kb == -1:
            return self.neg(b if ka == -1 else a)
        if a == b and self.nodes[a][0] == "sqrt({})":     # |E|^2
            return self.nodes[a][1]
        return self.op("{} * {}", a, b)

    def over(self, a: int, b: int) -> int:
        ka, kb = self.known(a), self.known(b)
        if ka == 0 and kb != 0:
            return self.zero
        if kb == 1:
            return a
        if self.fixed[b] and not self.fixed[a]:       # divide once, at setup
            return self.op("{} * {}", a, self.op("{} / {}", self.one, b))
        return self.op("{} / {}", a, b)

    def select(self, c: int, a: int, b: int) -> int:
        k = self.known(c)
        if a == b or k is not None:
            return b if k == 0 else a
        return self.op("{} != 0.0 ? {} : {}", c, a, b)


def _each(fn: Any, *arrays: np.ndarray) -> np.ndarray:
    arrays = np.broadcast_arrays(*arrays)
    out = np.empty(arrays[0].shape, dtype=np.int64)
    for i in np.ndindex(out.shape):
        out[i] = fn(*(int(a[i]) for a in arrays))
    return out


def _is_complex(dtype: Any) -> bool:
    return np.issubdtype(dtype, np.complexfloating)


class _Writer:
    """Interprets a jaxpr over :class:`_Scalars`."""

    def __init__(self) -> None:
        self.s = _Scalars()
        # functions handled as a whole, by name (jnp.linalg.solve: LAPACK)
        self.calls: dict[str, Any] = {"solve": self.solve}

    def literal(self, x: Any, dtype: Any) -> tuple:
        x = np.asarray(x)
        if x.size > _MAX_NODES:
            raise Unavailable("large constant table")
        re = _each_value(self.s.const, x.real)
        return re, (_each_value(self.s.const, x.imag) if _is_complex(dtype)
                    else None)

    def known(self, x: tuple, dtype: Any) -> np.ndarray | None:
        """The array, if every element is a constant."""
        parts = []
        for a in x:
            if a is not None:
                values = [self.s.known(int(k)) for k in a.reshape(-1)]
                if None in values:
                    return None
                parts.append(np.asarray(values).reshape(a.shape))
        return (parts[0] if len(parts) == 1 else
                parts[0] + 1j * parts[1]).astype(dtype)

    def run(self, jaxpr: Any, args: list, consts: Any = ()) -> list:
        env = dict(zip(jaxpr.invars, args))
        for v, c in zip(jaxpr.constvars, consts):
            env[v] = self.literal(c, v.aval.dtype)

        def read(a):
            return self.literal(a.val, a.aval.dtype) if hasattr(a, "val") else env[a]

        for eqn in jaxpr.eqns:
            env.update(zip(eqn.outvars, self.step(eqn, [read(a) for a in eqn.invars])))
        return [read(v) for v in jaxpr.outvars]

    def step(self, eqn: Any, args: list) -> list:
        name, p, s = eqn.primitive.name, eqn.params, self.s
        out = eqn.outvars[0].aval
        if name in CALLS and CALLS[name] in p:
            special = self.calls.get(p.get("name"))
            if special is not None:
                return special(*args)
            inner = p[CALLS[name]]
            return self.run(getattr(inner, "jaxpr", inner), args,
                            getattr(inner, "consts", ()))
        if name == "scan":
            return self.scan(eqn, args)
        if name in _IDENTITY:
            return args
        if name in SHAPE_OPS or name in ("concatenate", "gather", "scatter",
                                         "dynamic_slice", "split"):
            return self.rearrange(eqn, args)
        known = [self.known(a, v.aval.dtype) for a, v in zip(args, eqn.invars)]
        if len(eqn.outvars) == 1 and all(k is not None for k in known):
            import jax

            with jax.ensure_compile_time_eval():
                value = np.asarray(eqn.primitive.bind(*known, **p))
            return [self.literal(value, out.dtype)]
        if np.issubdtype(out.dtype, np.integer) and name not in (
                "select_n", "convert_element_type", "max", "min", "sign",
                "reduce_max", "reduce_min"):
            raise Unavailable(f"integer {name}")      # doubles do not wrap
        re, im = zip(*args) if args else ((), ())
        cplx = any(i is not None for i in im)
        if name == "real":
            return [(re[0], None)]
        if name == "imag":
            return [(im[0], None)]
        if name == "complex":
            return [(re[0], re[1])]
        if name == "conj":
            return [(re[0], _each(s.neg, im[0]) if cplx else
                     np.full(re[0].shape, s.zero))]
        if name == "convert_element_type":
            return [self.convert(args[0], eqn.invars[0].aval.dtype, out.dtype)]
        if name == "select_n":
            if len(args) != 3:
                raise Unavailable("select_n over more than two cases")
            return [tuple(None if a is None else _each(s.select, re[0], b, a)
                          for a, b in ((re[1], re[2]), (im[1], im[2])))]
        if name == "reduce_sum":
            axes = tuple(p["axes"])
            return [tuple(None if a is None else self.total(a, axes)
                          for a in args[0])]
        if name in ("reduce_max", "reduce_min") and not cplx:
            t = _EXTREME[name[-3:]]
            return [(self.total(re[0], tuple(p["axes"]),
                                lambda a, b: s.op(t, a, b)), None)]
        if name == "dot_general":
            return [self.dot(p, *args)]
        if cplx:
            im = [np.full(r.shape, s.zero) if i is None else i
                  for r, i in zip(re, im)]
            return [self.complex_op(name, p, re, im)]
        return [(self.real_op(name, p, re, eqn), None)]

    def real_op(self, name: str, p: dict, re: tuple, eqn: Any) -> np.ndarray:
        s = self.s
        plain = {"add": s.plus, "sub": s.minus, "mul": s.times, "neg": s.neg,
                 "add_any": s.plus}.get(name)
        if plain is not None:
            return _each(plain, *re)
        if name == "div" and np.issubdtype(eqn.outvars[0].aval.dtype, np.floating):
            return _each(s.over, *re)
        if name in _UNARY:
            t = _UNARY[name] + "({})"
        elif name in _COMPARE:
            t = "(double)({} " + _COMPARE[name] + " {})"
        elif name in _LOGIC:
            t = "(double)({} != 0.0 " + _LOGIC[name] + " {} != 0.0)"
        elif name == "integer_pow":
            return _each(lambda a: self.power(a, p["y"]), re[0])
        else:
            t = {"not": "(double)({} == 0.0)", "pow": "pow({}, {})",
                 "atan2": "atan2({}, {})", "rem": "fmod({}, {})",
                 "square": None, "logistic": "1.0 / (1.0 + exp(-{}))",
                 "sign": "(double)(({0} > 0.0) - ({0} < 0.0))",
                 "rsqrt": "1.0 / sqrt({})", **_EXTREME}.get(name)
            if name == "square":
                return _each(lambda a: s.times(a, a), re[0])
            if t is None:
                raise Unavailable(f"primitive {name}")
        if name in (*_LOGIC, "not") and eqn.outvars[0].aval.dtype != bool:
            raise Unavailable(f"bitwise {name}")
        return _each(lambda *a: s.op(t, *a), *re)

    def complex_op(self, name: str, p: dict, re: Any, im: Any) -> tuple:
        s = self.s

        def pair(fn):
            shape = np.broadcast_shapes(*(r.shape for r in re))
            parts = [np.broadcast_to(a, shape) for x in zip(re, im) for a in x]
            out = np.empty((2, *shape), dtype=np.int64)
            for i in np.ndindex(shape):
                out[(0, *i)], out[(1, *i)] = fn(*(int(a[i]) for a in parts))
            return out[0], out[1]

        mul, div = self.cmul, self.cdiv

        def exp(a, b):
            size = s.op("exp({})", a)
            return (s.times(size, s.op("cos({})", b)),
                    s.times(size, s.op("sin({})", b)))

        def power(a, b):
            n = p["y"]
            x, y = s.one, s.zero
            for _ in range(abs(n)):
                x, y = mul(x, y, a, b)
            return (x, y) if n >= 0 else div(s.one, s.zero, x, y)

        def tanh(a, b):
            x, y = s.op("tanh({})", a), s.op("tan({})", b)
            return div(x, y, s.one, s.times(x, y))

        def root(a, b):
            """The principal root; real on the whole real axis (0 below 0)."""
            size = s.op("sqrt({})", s.plus(s.times(a, a), s.times(b, b)))
            big = s.op("sqrt({})", s.times(s.const(0.5),
                                           s.plus(size, s.op("fabs({})", a))))
            small = s.select(s.op("(double)({} > {})", big, s.zero),
                             s.over(s.times(s.const(0.5), b), big), s.zero)
            right = s.op("(double)({} >= {})", a, s.zero)
            sign = s.op("(double)(({0} > 0.0) - ({0} < 0.0))", b)
            return (s.select(right, big, s.times(sign, small)),
                    s.select(right, small, s.times(sign, big)))

        def extreme(a, b, c, d):                   # by real part, then imaginary
            than = _COMPARE["gt" if name == "max" else "lt"]
            more = [s.op(f"(double)({{}} {than} {{}})", *x) for x in ((a, c), (b, d))]
            first = s.select(s.op("(double)({} == {})", a, c), more[1], more[0])
            return s.select(first, a, c), s.select(first, b, d)

        if name == "abs":
            return _each(lambda a, b: s.op("sqrt({})", s.plus(
                s.times(a, a), s.times(b, b))), re[0], im[0]), None
        if name in ("eq", "ne"):
            join = "&&" if name == "eq" else "||"
            t = f"(double)({{}} {_COMPARE[name]} {{}} {join} {{}} {_COMPARE[name]} {{}})"
            return _each(lambda a, b, c, d: s.op(t, a, c, b, d),
                         re[0], im[0], re[1], im[1]), None
        if name == "integer_pow" and abs(p["y"]) > 8:
            raise Unavailable("complex power")
        fn = {"add": lambda a, b, c, d: (s.plus(a, c), s.plus(b, d)),
              "add_any": lambda a, b, c, d: (s.plus(a, c), s.plus(b, d)),
              "sub": lambda a, b, c, d: (s.minus(a, c), s.minus(b, d)),
              "neg": lambda a, b: (s.neg(a), s.neg(b)), "mul": mul, "div": div,
              "exp": exp, "integer_pow": power, "tanh": tanh, "sqrt": root,
              "max": extreme, "min": extreme,
              "sin": lambda a, b: (
                  s.times(s.op("sin({})", a), s.op("cosh({})", b)),
                  s.times(s.op("cos({})", a), s.op("sinh({})", b))),
              "cos": lambda a, b: (
                  s.times(s.op("cos({})", a), s.op("cosh({})", b)),
                  s.neg(s.times(s.op("sin({})", a), s.op("sinh({})", b)))),
              "log": lambda a, b: (
                  s.op("0.5 * log({})", s.plus(s.times(a, a), s.times(b, b))),
                  s.op("atan2({}, {})", b, a))}.get(name)
        if fn is None:
            raise Unavailable(f"complex primitive {name}")
        return pair(fn)

    def cmul(self, a: int, b: int, c: int, d: int) -> tuple[int, int]:
        s = self.s
        return (s.minus(s.times(a, c), s.times(b, d)),
                s.plus(s.times(a, d), s.times(b, c)))

    def cdiv(self, a: int, b: int, c: int, d: int) -> tuple[int, int]:
        s = self.s
        if s.known(d) == 0:
            return s.over(a, c), s.over(b, c)
        norm = s.plus(s.times(c, c), s.times(d, d))
        x, y = self.cmul(a, b, c, s.neg(d))
        return s.over(x, norm), s.over(y, norm)

    def solve(self, a: tuple, b: tuple) -> list:
        """x of a x = b, one matrix: elimination with partial pivoting, whose
        row exchanges are selections."""
        s = self.s
        n = a[0].shape[-1]
        if a[0].ndim != 2:
            raise Unavailable("a batch of linear systems")
        shape, cplx = b[0].shape, a[1] is not None or b[1] is not None
        parts = [[np.full(x[0].shape, s.zero) if i is None else i for i in x]
                 for x in (a, b)]
        rows = [[(int(re[i, j]), int(im[i, j])) for re, im in
                 ((r.reshape(n, -1), i_.reshape(n, -1)) for r, i_ in parts)
                 for j in range(re.shape[1])] for i in range(n)]
        for k in range(n):
            def size(i):
                x, y = rows[i][k]
                return s.plus(s.op("fabs({})", x), s.op("fabs({})", y))

            for i in range(k + 1, n):
                swap = s.op("(double)({} > {})", size(i), size(k))
                rows[k], rows[i] = (
                    [tuple(s.select(swap, u, v) for u, v in zip(x, y))
                     for x, y in zip(*pair)]
                    for pair in ((rows[i], rows[k]), (rows[k], rows[i])))
            for i in range(k + 1, n):
                f = self.cdiv(*rows[i][k], *rows[k][k])
                rows[i] = [x if j <= k else tuple(
                    s.minus(u, v) for u, v in zip(x, self.cmul(*f, *rows[k][j])))
                    for j, x in enumerate(rows[i])]
        out = np.empty((2, n, len(rows[0]) - n), np.int64)
        for j in range(out.shape[2]):
            for i in reversed(range(n)):
                x = rows[i][n + j]
                for k in range(i + 1, n):
                    x = tuple(s.minus(u, v) for u, v in
                              zip(x, self.cmul(*rows[i][k], *map(int, out[:, k, j]))))
                out[:, i, j] = self.cdiv(*x, *rows[i][i])
        return [(out[0].reshape(shape), out[1].reshape(shape) if cplx else None)]

    def power(self, a: int, n: int) -> int:
        s = self.s
        if abs(n) > 64:
            return s.op("pow({}, {})", a, s.const(n))
        out, square, k = s.one, a, abs(n)
        while k:
            if k & 1:
                out = s.times(out, square)
            square, k = s.times(square, square) if k > 1 else square, k >> 1
        return out if n >= 0 else s.over(s.one, out)

    def convert(self, x: tuple, old: Any, new: Any) -> tuple:
        re, im = x
        s = self.s
        if _is_complex(new):
            return re, np.full(re.shape, s.zero) if im is None else im
        if new == bool and old != bool:
            return _each(lambda a: s.op("(double)({} != 0.0)", a), re), None
        if np.issubdtype(new, np.integer) and np.issubdtype(old, np.floating):
            return _each(lambda a: s.const(int(s.known(a)))
                         if s.known(a) is not None and math.isfinite(s.known(a))
                         else s.op("trunc({})", a), re), None
        return re, None

    def total(self, a: np.ndarray, axes: tuple, join: Any = None) -> np.ndarray:
        join = join or self.s.plus
        a = np.moveaxis(a, axes, range(-len(axes), 0))
        keep = a.shape[:a.ndim - len(axes)]
        flat = a.reshape(*keep, -1)
        out = np.empty(keep, dtype=np.int64)
        for i in np.ndindex(keep):
            out[i] = (functools.reduce(join, map(int, flat[i])) if flat.shape[-1]
                      else self.s.zero)
        return out

    def dot(self, p: dict, a: tuple, b: tuple) -> tuple:
        (ca, cb), (ba, bb) = p["dimension_numbers"]
        s = self.s

        def product(x, y):
            fx = [i for i in range(x.ndim) if i not in (*ca, *ba)]
            fy = [i for i in range(y.ndim) if i not in (*cb, *bb)]
            nb = len(ba)
            x = x.transpose(*ba, *fx, *ca)
            y = y.transpose(*bb, *fy, *cb)
            x = x.reshape(*x.shape[:nb + len(fx)], *[1] * len(fy),
                          *x.shape[nb + len(fx):])
            y = y.reshape(*y.shape[:nb], *[1] * len(fx), *y.shape[nb:])
            xy = _each(s.times, x, y)
            return self.total(xy, tuple(range(xy.ndim - len(ca), xy.ndim)))

        (ar, ai), (br, bi) = a, b
        re, im = product(ar, br), None
        if ai is not None and bi is not None:
            re = _each(s.minus, re, product(ai, bi))
            im = _each(s.plus, product(ar, bi), product(ai, br))
        elif ai is not None or bi is not None:
            im = product(ar, bi) if ai is None else product(ai, br)
        return re, im

    def rearrange(self, eqn: Any, args: list) -> list:
        """Apply a primitive that only moves elements to the node numbers."""
        import jax

        name, params = eqn.primitive.name, dict(eqn.params)
        moved = {"gather": (0,), "dynamic_slice": (0,), "scatter": (0, 2)}.get(
            name, range(len(args)))
        fixed = {}
        for i in set(range(len(args))) - set(moved):
            fixed[i] = self.known(args[i], eqn.invars[i].aval.dtype)
            if fixed[i] is None:
                raise Unavailable(f"{name} at a computed position")
        if name == "gather" and params.get("fill_value") is not None:
            raise Unavailable("gather with a fill value")

        def move(part):
            with jax.ensure_compile_time_eval():
                out = eqn.primitive.bind(
                    *(fixed[i] if i in fixed else args[i][part]
                      for i in range(len(args))), **params)
            outs = out if eqn.primitive.multiple_results else [out]
            outs = [np.asarray(o) for o in outs]
            if any((o < 0).any() for o in outs):
                raise Unavailable(f"{name} out of bounds")
            return outs

        re = move(0)
        im = (move(1) if any(args[i][1] is not None for i in moved)
              else [None] * len(re))
        return list(zip(re, im))

    def scan(self, eqn: Any, args: list) -> list:
        p = eqn.params
        nc, nk, length = p["num_consts"], p["num_carry"], p["length"]
        carry, xs, rows = args[nc:nc + nk], args[nc + nk:], [None] * length
        order = range(length)
        for i in reversed(order) if p["reverse"] else order:
            at = [tuple(None if a is None else a[i] for a in x) for x in xs]
            out = self.run(p["jaxpr"].jaxpr, [*args[:nc], *carry, *at],
                           p["jaxpr"].consts)
            carry, rows[i] = out[:nk], out[nk:]
        ys = [tuple(None if rows[0][j][k] is None else
                    np.stack([r[j][k] for r in rows]) for k in (0, 1))
              for j in range(len(eqn.outvars) - nk)]
        return [*carry, *ys]


def _each_value(fn: Any, x: np.ndarray) -> np.ndarray:
    return np.array([fn(v) for v in x.reshape(-1)], np.int64).reshape(x.shape)


def _number(x: float) -> str:
    if math.isnan(x):
        return "NAN"
    return ("-" if x < 0 else "") + "INFINITY" if math.isinf(x) else f"({x!r})"


class _Device:
    """C for one group: ``setup_g(p, c)`` and the body of its loop."""

    def __init__(self, g: int, split: Any, group: Any) -> None:
        import jax
        import jax.numpy as jnp

        one = jax.tree.map(lambda x: x[0], group.params)
        leaves, tree = jax.tree.flatten(one)
        nu = len(split.inputs)
        w = _Writer()
        s = w.s

        def device(u, t, *leaves):
            v = jnp.zeros(split.width).at[split.inputs].set(u)
            return split.local(group, v, jax.tree.unflatten(tree, leaves), t)

        closed = jax.make_jaxpr(device)(jnp.zeros(nu), 0.0, *leaves)
        u = np.array([s.add(f"u[{i}]", fixed=False) for i in range(nu)], np.int64)
        t = np.array(s.add("t", fixed=False), np.int64)
        params, k = [], 0
        for leaf in leaves:
            parts = []
            for _ in range(2 if _is_complex(leaf.dtype) else 1):
                n = int(np.prod(leaf.shape, dtype=int))
                parts.append(np.array([s.add(f"p[{k + i}]", fixed=True)
                                       for i in range(n)], np.int64).reshape(leaf.shape))
                k += n
            params.append((parts[0], parts[1] if len(parts) > 1 else None))
        (f, _), (q, _) = w.run(closed.jaxpr, [(u, None), (t, None), *params],
                               closed.consts)
        self.g, self.inputs, self.rows, self.params = g, nu, len(split.rows), k
        self.out = [
            [int(x[r]) if on else None for r, on in zip(split.rows, have)]
            for x, have in ((f, split.f), (q, split.q))]
        self.nodes, self.fixed, self.known = s.nodes, s.fixed, s.known
        self._order()

    def _order(self) -> None:
        need, stack = set(), [x for o in self.out for x in o if x is not None]
        while stack:
            a = stack.pop()
            if a not in need:
                need.add(a)
                stack.extend(self.nodes[a][1:])
        # parameter-only values that a varying one (or an output) uses are
        # computed once per run and kept
        used = {a for b in need if not self.fixed[b] for a in self.nodes[b][1:]}
        used |= {x for o in self.out for x in o if x is not None}
        kept = sorted(a for a in used if self.fixed[a] and self.known(a) is None)
        self.slot = {a: i for i, a in enumerate(kept)}
        # nodes are numbered after their operands
        self.setup = sorted(a for a in need if self.fixed[a])
        self.body = sorted(a for a in need if not self.fixed[a])

    def _text(self, a: int, inside: bool) -> str:
        k = self.known(a)
        if k is not None:
            return _number(k)
        return f"c[{self.slot[a]}]" if inside and self.fixed[a] else f"v{a}"

    def _line(self, a: int, inside: bool) -> str:
        head, *args = self.nodes[a]
        return (f"const double v{a} = "
                + head.format(*(self._text(b, inside) for b in args)) + ";")

    def source(self) -> str:
        g, out = self.g, []
        out.append(f"static void setup_{g}(const double *p, double *c) {{")
        out += ["  " + self._line(a, False) for a in self.setup
                if self.known(a) is None]
        out += [f"  c[{i}] = v{a};" for a, i in self.slot.items()]
        out.append(f"}}\nstatic inline void device_{g}(const double *restrict u, "
                   "const double *restrict c, double t, double *restrict f, "
                   "double *restrict q) {")
        out += ["  " + self._line(a, True) for a in self.body]
        for name, nodes in zip("fq", self.out):
            out += [f"  {name}[{i}] = "
                    + ("0.0" if a is None else self._text(a, True)) + ";"
                    for i, a in enumerate(nodes)]
        out.append("}")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------

_DRIVER = r"""
#define P %(panel)d
#define NX %(nx)d
#define NZ %(nz)d
#define NN %(nn)d          /* nonlinear equations */
#define NS %(ns)d          /* source entries */
#define MEM %(memory)d
#define PADDED(n) (((n) + P - 1) / P * P)

/* y = A v, A stored in panels of P rows, column after column */
static inline void product(const double *restrict A, int rows, int cols,
                           const double *restrict v, double *restrict y) {
  for (int i = 0; i < rows; i += P) {
    double s[P] = {0};
    for (int j = 0; j < cols; j++, A += P)
      for (int r = 0; r < P; r++) s[r] += A[r] * v[j];
    for (int r = 0; r < P; r++) y[i + r] = s[r];
  }
}

static inline double dot(const double *restrict a, const double *restrict b) {
  double s[4] = {0};
  int i = 0;
  for (; i + 4 <= NZ; i += 4)
    for (int r = 0; r < 4; r++) s[r] += a[i + r] * b[i + r];
  double t = s[0] + s[1] + s[2] + s[3];
  for (; i < NZ; i++) t += a[i] * b[i];
  return t;
}

/* B += U' V B: corrections into the matrix. Both products keep one row of
   the result in registers while summing over the other index. */
static void fold(double *restrict B, const double (*restrict U)[NZ],
                 const double (*restrict V)[NZ]) {
  double v[PADDED(NZ)][MEM], u[MEM][PADDED(NZ)], W[NZ][MEM];
  memset(v, 0, sizeof v);
  memset(u, 0, sizeof u);
  memset(W, 0, sizeof W);
  for (int k = 0; k < MEM; k++)
    for (int i = 0; i < NZ; i++) { v[i][k] = V[k][i]; u[k][i] = U[k][i]; }
  const double *b = B;
  for (int i = 0; i < NZ; i += P)
    for (int j = 0; j < NZ; j++, b += P) {
      double s[MEM];
      for (int k = 0; k < MEM; k++) s[k] = W[j][k];
      for (int r = 0; r < P; r++)
        for (int k = 0; k < MEM; k++) s[k] += b[r] * v[i + r][k];
      for (int k = 0; k < MEM; k++) W[j][k] = s[k];
    }
  for (int i = 0; i < NZ; i += P)
    for (int j = 0; j < NZ; j++, B += P) {
      double s[P];
      for (int r = 0; r < P; r++) s[r] = B[r];
      for (int k = 0; k < MEM; k++)
        for (int r = 0; r < P; r++) s[r] += W[j][k] * u[k][i + r];
      for (int r = 0; r < P; r++) B[r] = s[r];
    }
}

/* The step without the devices' nonlinear terms, by sparse triangular solves:
   lin = O U^-1 L^-1 (w0 + inputs), for the stored charges v and sources s. */
static void sparse_step(int n, const int32_t *restrict Lp,
                        const int32_t *restrict Li, const double *restrict Lx,
                        const int32_t *restrict Up, const int32_t *restrict Ui,
                        const double *restrict Ux, const double *restrict diag,
                        const double *restrict w0, const int32_t *restrict to,
                        const double *restrict scale, const int32_t *restrict Op,
                        const int32_t *restrict Oi, const double *restrict Ox,
                        const double *restrict v, const double *restrict s,
                        int nl, double *restrict lin) {
  double w[n];
  memcpy(w, w0, sizeof w);
  for (int j = 0; j < NX; j++) w[to[j]] += scale[j] * v[j];
  for (int j = 0; j < NS; j++) w[to[NX + j]] += scale[NX + j] * s[j];
  for (int j = 0; j < n; j++) {
    const double t = w[j];
    if (t != 0.0)
      for (int k = Lp[j]; k < Lp[j + 1]; k++) w[Li[k]] -= Lx[k] * t;
  }
  for (int j = n - 1; j >= 0; j--) {
    const double t = w[j] *= diag[j];
    if (t != 0.0)
      for (int k = Up[j]; k < Up[j + 1]; k++) w[Ui[k]] -= Ux[k] * t;
  }
  for (int i = 0; i < nl; i++) {
    double t = 0.0;
    for (int k = Op[i]; k < Op[i + 1]; k++) t += Ox[k] * w[Oi[k]];
    lin[i] = t;
  }
}

/* Up to count steps from step *at of the block. Returns 0 when done, 1 when
   the step at *at needs a new matrix (its last iterate is in z_try). This
   follows fixedstep._Program._block, but takes the linearisation inside the
   eliminated matrix off the devices' currents one device at a time, so port
   and rest have a column per equation only. */
int block(double *restrict x, double *restrict x1, double *restrict z,
          double *restrict z1, double *restrict q, double *restrict q1,
          double *restrict B, double (*restrict U)[NZ], double (*restrict V)[NZ],
          int64_t *restrict m, double *restrict gain,
          const double *restrict from_x, const double *restrict from_src,
          const double *restrict constant, const double *restrict port,
          const double *restrict rest, const double *restrict rest_tol,
          const double *restrict slopes, const int32_t *Lp, const int32_t *Li,
          const double *Lx, const int32_t *Up, const int32_t *Ui,
          const double *Ux, const double *diag, const double *w0,
          const int32_t *to, const double *scale, const int32_t *Op,
          const int32_t *Oi, const double *Ox,
          const int64_t *restrict where, const double *restrict c,
          const double *restrict times, const double *restrict src, double h,
          int64_t count, int64_t rows, int64_t unknowns, double *restrict out,
          int64_t *restrict at, int64_t *restrict iterations,
          double *restrict z_try) {
  const int nr = (int)rows, nl = NX + NZ + (nr - NX);
  double lin[PADDED(nl) + P], s0[PADDED(nl) + P], r[PADDED(nr) + P];
  double xc[NX + 1], n[NN + 1], n1[NN + 1], f[NN + 1], qn[NN + 1];
  double qh[NN + 1], zn[NZ + 1], e[PADDED(NZ) + P], d[PADDED(NZ) + P];
  double sent[NZ + 1], taken[NZ + 1], row[NZ + 1], a[MEM + 1];
  while (*at < count) {
    if (*m >= MEM) { fold(B, U, V); *m = 0; }
    const int64_t i = *at;
    const double t = times[i];
    for (int j = 0; j < NX; j++) xc[j] = 2.0 * x[j] - 0.5 * x1[j];
    if (unknowns) {
      sparse_step((int)unknowns, Lp, Li, Lx, Up, Ui, Ux, diag, w0, to, scale,
                  Op, Oi, Ox, xc, src + i * NS, nl, lin);
    } else {
      product(from_x, nl, NX, xc, lin);
      product(from_src, nl, NS, src + i * NS, s0);
      for (int j = 0; j < nl; j++) lin[j] += s0[j] + constant[j];
    }
    for (int j = 0; j < NN; j++) qh[j] = 0.5 * q1[j] - 2.0 * q[j];
    for (int j = 0; j < NZ; j++) {
      zn[j] = 2.0 * z[j] - z1[j];
      sent[j] = taken[j] = 0.0;
    }
    double prev = INFINITY;
    int done = 0;
    for (int k = 0; k < %(chord_max)d; k++) {
      devices(zn, where, c, t, f, qn);
      if (k == 1) memcpy(n1, n, sizeof n);
      for (int j = 0; j < NN; j++) n[j] = f[j] + (1.5 * qn[j] + qh[j]) / h;
      linearised(zn, where, slopes, n);
      if (k == 1) {
        for (int j = 0; j < NN; j++) n1[j] = n[j] - n1[j];
        product(rest, nr, NN, n1, r);
        double most = 0.0;
        for (int j = 0; j < nr; j++) {
          const double v = fabs(r[j]) / rest_tol[j];
          most = v > most ? v : most;
        }
        most /= prev;
        *gain = most > 0.5 * *gain ? most : 0.5 * *gain;
      }
      product(port, NZ, NN, n, e);
      for (int j = 0; j < NZ; j++) e[j] = lin[NX + j] - e[j] - zn[j];
      product(B, NZ, NZ, e, d);
      const int mm = (int)*m;
      for (int b = 0; b < mm; b++) a[b] = dot(V[b], d);
      for (int b = 0; b < mm; b++)
        for (int j = 0; j < NZ; j++) d[j] += a[b] * U[b][j];
      if (k > 0 && mm < MEM) {
        double along = 0.0, own = 0.0, step = 0.0;
        for (int j = 0; j < NZ; j++) {
          const double w = 1.0 + fabs(zn[j]);
          row[j] = taken[j] / (w * w);
          along += row[j] * (sent[j] - d[j]);
          own += row[j] * taken[j];
          step += row[j] * d[j];
        }
        if (along > 0.1 * own) {
          for (int b = 0; b < mm; b++) a[b] = dot(U[b], row);
          for (int j = 0; j < NZ; j++) {
            U[mm][j] = (taken[j] - (sent[j] - d[j])) / along;
            V[mm][j] = row[j];
          }
          for (int b = 0; b < mm; b++)
            for (int j = 0; j < NZ; j++) V[mm][j] += a[b] * V[b][j];
          for (int j = 0; j < NZ; j++) d[j] += U[mm][j] * step;
          *m = mm + 1;
        }
      }
      double big = 0.0, err = 0.0;
      for (int j = 0; j < NZ; j++) big = fabs(d[j]) > big ? fabs(d[j]) : big;
      const double damp = fmin(1.0, %(damping)s / (big + %(damping_eps)s));
      int finite = 1;
      for (int j = 0; j < NZ; j++) {
        const double new = zn[j] + d[j] * damp;
        const double v = fabs(new - zn[j]) / (%(atol)s + %(rtol)s * fabs(new));
        err = v > err ? v : err;
        finite &= v == v;
        sent[j] = d[j];
        taken[j] = new - zn[j];
        zn[j] = new;
      }
      ++*iterations;
      if (!finite || *gain > %(max_gain)s) break;
      if (err < %(tight)s && err * *gain < %(spill)s) { done = 1; break; }
      if (k > 0 && !(err <= %(max_rate)s * prev)) break;
      prev = err;
    }
    if (!done) { memcpy(z_try, zn, NZ * sizeof *zn); return 1; }
    product(rest, nr, NN, n, r);
    for (int j = 0; j < NX; j++) { x1[j] = x[j]; x[j] = lin[j] - r[j]; }
    for (int j = 0; j < NZ; j++) { z1[j] = z[j]; z[j] = zn[j]; }
    for (int j = 0; j < NN; j++) { q1[j] = q[j]; q[j] = qn[j]; }
    for (int j = NX; j < nr; j++) out[i * (nr - NX) + j - NX] = lin[NZ + j] - r[j];
    ++*at;
  }
  return 0;
}
"""


def pack(A: np.ndarray) -> np.ndarray:
    """A matrix in the driver's panel layout."""
    rows, cols = A.shape
    panels = -(-rows // PANEL)
    full = np.zeros((panels * PANEL, cols))
    full[:rows] = A
    return np.ascontiguousarray(
        full.reshape(panels, PANEL, cols).transpose(0, 2, 1)).reshape(-1)


def sparse_solver(M: np.ndarray, into: np.ndarray, constant: np.ndarray,
                  out: np.ndarray, check: tuple) -> tuple[int, list] | None:
    """(unknowns, arrays) of ``sparse_step`` for ``out @ M^-1 @ (constant +
    into @ inputs)``, each column of ``into`` with a single entry.

    None if the dense product is as cheap, or if the sparse factors do not
    reproduce it on ``check`` = (inputs, result)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    from scipy.sparse.linalg import splu

    n = len(M)
    if out.shape[0] * into.shape[1] < 12 * n:
        return None
    r, c = np.ones(n), np.ones(n)
    for _ in range(12):
        A = np.abs(M * r[:, None] * c)
        r /= np.sqrt(np.maximum(A.max(axis=1), 1e-300))
        c /= np.sqrt(np.maximum(A.max(axis=0), 1e-300))
    A = M * r[:, None] * c
    # large entries on the diagonal: then the factors of a symmetric ordering,
    # which has several times less fill, need almost no pivoting
    weight = np.zeros_like(A)
    weight[A != 0] = 1.0 - np.log(np.abs(A[A != 0]))
    try:
        _, match = min_weight_full_bipartite_matching(sp.csr_matrix(weight))
        lu = splu(sp.csc_matrix(A[:, match]), permc_spec="MMD_AT_PLUS_A",
                  diag_pivot_thresh=0.1, relax=1, panel_size=1,
                  options={"SymmetricMode": True})
    except (ValueError, RuntimeError):         # singular
        return None
    L = sp.csc_matrix(sp.tril(lu.L, -1))
    U = sp.csc_matrix(sp.triu(lu.U, 1))
    if 12 * (L.nnz + U.nnz) > out.shape[0] * into.shape[1]:
        return None
    # row i of A is row perm_r[i] of L U, column j column perm_c[j]
    where = np.empty(n, int)
    where[match] = lu.perm_c                   # unknown -> its place in w
    rows = np.abs(into).argmax(axis=0)
    w0 = np.zeros(n)
    w0[lu.perm_r] = r * constant
    scaled = np.zeros_like(out)
    scaled[:, where] = out * c
    O = sp.csr_matrix(scaled)
    i32, f64 = np.int32, np.float64
    diag = 1.0 / lu.U.diagonal()
    scale = r[rows] * into[rows, np.arange(len(rows))]

    inputs, expected = check
    w = w0.copy()
    np.add.at(w, lu.perm_r[rows], scale * inputs)
    got = O @ sp.linalg.spsolve_triangular(
        sp.csr_matrix(lu.U), sp.linalg.spsolve_triangular(
            sp.csr_matrix(lu.L), w, lower=True), lower=False)
    size = np.abs(expected) + 1e-3 * (np.abs(out) @ np.ones(n))
    if not np.all(np.abs(got - expected) <= 1e-9 * np.maximum(size, 1e-300)):
        return None
    return n, [L.indptr.astype(i32), L.indices.astype(i32), L.data.astype(f64),
               U.indptr.astype(i32), U.indices.astype(i32), U.data.astype(f64),
               diag, w0, lu.perm_r[rows].astype(i32), scale,
               O.indptr.astype(i32), O.indices.astype(i32), O.data.astype(f64)]


# ---------------------------------------------------------------------------
# compiling
# ---------------------------------------------------------------------------

@functools.cache
def compiler() -> tuple[str, ...] | None:
    """The C compiler's command line, or None without one."""
    chosen = os.environ.get("PHOTONFLUX_CC", "").strip()
    if chosen:
        return None if chosen == "0" else tuple(shlex.split(chosen))
    for name in ("cc", "clang", "gcc"):
        path = shutil.which(name)
        # macOS has a /usr/bin/cc that only offers to install one
        try:
            if path and subprocess.run([path, "--version"], capture_output=True,
                                       check=False, timeout=20).returncode == 0:
                return (path,)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return zig()


def zig() -> tuple[str, ...] | None:
    """The ``ziglang`` package's C compiler, which targets any platform."""
    if importlib.util.find_spec("ziglang"):
        return (sys.executable, "-m", "ziglang", "cc")
    return None


def _flags() -> list[str]:
    import platform

    arm = platform.machine() in ("arm64", "aarch64")
    return ["-std=gnu11", "-O3", "-mcpu=native" if arm else "-march=native",
            "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math",
            "-fPIC", "-shared", "-w"]


def _build(source: str) -> ctypes.CDLL:
    from .solvers import _machine_tag, enable_compile_cache

    cc = compiler()
    if cc is None:
        raise Unavailable("no C compiler")
    command = [*cc, *_flags()]
    key = hashlib.sha256("\0".join([source, *command]).encode()).hexdigest()[:24]
    cache = enable_compile_cache()
    kept = Path(cache) / "native" / _machine_tag() if cache else None
    if kept and (kept / f"{key}.so").exists():
        return ctypes.CDLL(str(kept / f"{key}.so"))
    with tempfile.TemporaryDirectory() as tmp:
        src, lib = Path(tmp, "block.c"), Path(tmp, f"{key}.so")
        src.write_text(source)
        try:
            run = subprocess.run([*command, str(src), "-o", str(lib), "-lm"],
                                 capture_output=True, text=True, check=False,
                                 timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Unavailable(str(e)) from e
        if run.returncode:
            raise Unavailable(f"{cc[0]}: {run.stderr[-500:]}")
        if kept:
            try:
                kept.mkdir(parents=True, exist_ok=True)
                part = kept / f"{key}.{os.getpid()}.part"
                shutil.copy(lib, part)
                part.replace(kept / f"{key}.so")      # atomic: runs share it
            except OSError:
                pass
        # (the mapping outlives the file)
        return ctypes.CDLL(str(lib))


class Kernel:
    """The compiled block for one circuit structure.

    ``split`` and ``groups`` are fixedstep's; ``sizes`` the numbers of stored
    charges, iterated unknowns and source entries; ``limits`` its tolerances.
    """

    def __init__(self, names: list[str], split: dict, groups: dict,
                 sizes: dict[str, int], limits: dict[str, Any]) -> None:
        if compiler() is None:
            raise Unavailable("no C compiler")
        if not names or any(split[k].osdi for k in names):
            raise Unavailable("needs nonlinear devices, none of them OSDI")
        self.devices = [_Device(g, split[k], groups[k]) for g, k in enumerate(names)]
        self.names = names
        counts = [len(groups[k].var_indices) for k in names]
        text = ["#include <math.h>\n#include <stdint.h>\n#include <string.h>"]
        text += [d.source() for d in self.devices]
        call, setup = [], []
        for d, n in zip(self.devices, counts):
            nc = len(d.slot)
            setup.append(f"  for (int d = 0; d < {n}; d++, p += {d.params}, "
                         f"c += {nc}) setup_{d.g}(p, c);")
            call.append(f"  for (int d = 0; d < {n}; d++, w += {d.inputs}, c += {nc},"
                        f" f += {d.rows}, q += {d.rows}) {{\n"
                        f"    double u[{d.inputs + 1}];\n"
                        f"    for (int i = 0; i < {d.inputs}; i++) u[i] = z[w[i]];\n"
                        f"    device_{d.g}(u, c, t, f, q);\n  }}")
        text.append("void setup(const double *p, double *c) {\n"
                    + "\n".join(setup) + "\n}")
        text.append("static void devices(const double *restrict z, const int64_t *w,"
                    " const double *c, double t, double *f, double *q) {\n"
                    + "\n".join(call) + "\n}")
        text.append(self._linearised(counts))
        nn = sum(d.rows * n for d, n in zip(self.devices, counts))
        text.append(_DRIVER % {"panel": PANEL, "nn": nn, **sizes, **limits})
        self.kept = sum(len(d.slot) * n for d, n in zip(self.devices, counts))
        self.source = "\n".join(text)
        lib = _build(self.source)
        self._setup, self._block = lib.setup, lib.block
        self._setup.restype, self._block.restype = None, ctypes.c_int

    def _linearised(self, counts: list[int]) -> str:
        """n -= slopes z, with each device's slopes column by column."""
        loops = [f"""  for (int d = 0; d < {n}; d++, w += {d.inputs}, n += {d.rows})
    for (int i = 0; i < {d.inputs}; i++, s += {d.rows})
      for (int r = 0; r < {d.rows}; r++) n[r] -= s[r] * z[w[i]];"""
                 for d, n in zip(self.devices, counts)]
        return ("static void linearised(const double *restrict z, const int64_t *w,"
                " const double *restrict s, double *restrict n) {\n"
                + "\n".join(loops) + "\n}")

    def constants(self, groups: dict) -> np.ndarray:
        """The devices' parameter-only values, for one run's parameters."""
        import jax

        flat = [np.zeros(1)]
        for k in self.names:
            leaves = []
            for leaf in jax.tree.leaves(groups[k].params):
                x = np.asarray(leaf)
                for part in ((x.real, x.imag) if _is_complex(x.dtype) else (x,)):
                    leaves.append(part.reshape(
                        len(x), math.prod(x.shape[1:])).astype(float))
            if leaves:
                flat.append(np.concatenate(leaves, axis=1).reshape(-1))
        p, c = np.concatenate(flat[1:] or flat), np.zeros(self.kept + 1)
        self._setup(_pointer(p), _pointer(c))
        return c

    def run(self, arrays: list[np.ndarray], h: float, count: int, rows: int,
            unknowns: int, out: np.ndarray, at: np.ndarray, iterations: np.ndarray,
            z_try: np.ndarray) -> bool:
        """Steps ``at[0]`` to ``count``; True if they were all taken."""
        return self._block(
            *map(_pointer, arrays), ctypes.c_double(h), ctypes.c_int64(count),
            ctypes.c_int64(rows), ctypes.c_int64(unknowns), _pointer(out), _pointer(at),
            _pointer(iterations), _pointer(z_try)) == 0


def _pointer(x: np.ndarray) -> ctypes.c_void_p:
    if not x.flags.c_contiguous or x.dtype not in (
            np.float64, np.int64, np.int32):
        raise TypeError("the kernel takes contiguous float64 and integer arrays")
    return x.ctypes.data_as(ctypes.c_void_p)        # (keeps x alive)
