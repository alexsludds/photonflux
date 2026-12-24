"""``jax.numpy`` for tracing device models where JAX is not installed.

A traced value is an array of nodes in the graph of a
:class:`photonflux.native._Writer`, and an operation on it adds the nodes that
JAX's own trace of the same call leads to. Of plain numbers, everything here is
numpy. Only what the components use is covered; a missing function raises
AttributeError, an unsupported call :class:`~photonflux.native.Unavailable`.
"""
from __future__ import annotations

import builtins
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from ..native import Unavailable

__all__ = ["Traced"]

pi, inf, nan, newaxis = np.pi, np.inf, np.nan, None
float32, float64, complex64, complex128 = np.float32, np.float64, np.complex64, np.complex128
int32, int64, bool_, complexfloating = np.int32, np.int64, np.bool_, np.complexfloating
floating, integer = np.floating, np.integer
issubdtype = np.issubdtype

_DTYPE = {"b": np.dtype(bool), "i": np.dtype(int), "f": np.dtype(float),
          "c": np.dtype(complex)}


def _kind(dtype: Any) -> str:
    k = np.dtype(dtype).kind
    return k if k in "bfc" else "i"


class Traced:
    """An array of graph nodes; ``im`` is None in a real one."""

    __slots__ = ("w", "re", "im", "kind")
    __array_ufunc__ = None               # numpy leaves mixed operations to us

    def __init__(self, w: Any, re: np.ndarray, im: np.ndarray | None, kind: str) -> None:
        self.w, self.re, self.im, self.kind = w, re, im, kind

    # -- like an array -------------------------------------------------------
    shape = property(lambda self: self.re.shape)
    ndim = property(lambda self: self.re.ndim)
    size = property(lambda self: self.re.size)
    dtype = property(lambda self: _DTYPE[self.kind])
    T = property(lambda self: self._moved(np.transpose))
    real = property(lambda self: real(self))
    imag = property(lambda self: imag(self))
    at = property(lambda self: _At(self))

    def _moved(self, fn: Callable) -> "Traced":
        return Traced(self.w, np.asarray(fn(self.re)),
                      None if self.im is None else np.asarray(fn(self.im)), self.kind)

    def __getitem__(self, i: Any) -> "Traced":
        return self._moved(lambda a: a[i])

    def __len__(self) -> int:
        return len(self.re)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def reshape(self, *shape: Any) -> "Traced":
        return self._moved(lambda a: a.reshape(*shape))

    def ravel(self) -> "Traced":
        return self.reshape(-1)

    flatten = ravel

    def swapaxes(self, a: int, b: int) -> "Traced":
        return self._moved(lambda x: x.swapaxes(a, b))

    def conj(self) -> "Traced":
        return conj(self)

    def sum(self, axis: Any = None) -> "Traced":
        return sum(self, axis)

    def astype(self, dtype: Any) -> "Traced":
        return _convert(self, _kind(dtype))

    def __bool__(self) -> bool:
        raise TypeError("a traced value has no truth value")

    # -- arithmetic ----------------------------------------------------------
    def __neg__(self): return _op("neg", self)
    def __pos__(self): return self
    def __abs__(self): return abs(self)
    def __invert__(self): return logical_not(self)
    def __add__(self, b): return _op("add", self, b)
    def __radd__(self, b): return _op("add", b, self)
    def __sub__(self, b): return _op("sub", self, b)
    def __rsub__(self, b): return _op("sub", b, self)
    def __mul__(self, b): return _op("mul", self, b)
    def __rmul__(self, b): return _op("mul", b, self)
    def __truediv__(self, b): return divide(self, b)
    def __rtruediv__(self, b): return divide(b, self)
    def __pow__(self, b): return power(self, b)
    def __rpow__(self, b): return power(b, self)
    def __mod__(self, b): return mod(self, b)
    def __rmod__(self, b): return mod(b, self)
    def __matmul__(self, b): return dot(self, b)
    def __rmatmul__(self, b): return dot(b, self)
    def __eq__(self, b): return _op("eq", self, b, kind="b")
    def __ne__(self, b): return _op("ne", self, b, kind="b")
    def __lt__(self, b): return _order("lt", self, b)
    def __le__(self, b): return _order("le", self, b)
    def __gt__(self, b): return _order("gt", self, b)
    def __ge__(self, b): return _order("ge", self, b)
    def __and__(self, b): return _op("and", self, b, kind="b")
    def __rand__(self, b): return _op("and", b, self, kind="b")
    def __or__(self, b): return _op("or", self, b, kind="b")
    def __ror__(self, b): return _op("or", b, self, kind="b")
    __hash__ = None


class _At:
    """``x.at[i].set(v)`` and ``.add(v)``."""

    def __init__(self, x: Traced, i: Any = None) -> None:
        self.x, self.i = x, i

    def __getitem__(self, i: Any) -> "_At":
        return _At(self.x, i)

    def set(self, v: Any) -> Traced:
        x, v = _same(self.x, v)
        out = Traced(x.w, x.re.copy(), None if x.im is None else x.im.copy(), x.kind)
        out.re[self.i] = v.re
        if out.im is not None:
            out.im[self.i] = v.im
        return out

    def add(self, v: Any) -> Traced:
        return self.set(self.x[self.i] + v)


# ---------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------
def traced(*args: Any) -> Any:
    """The writer behind any of the arguments, or None if they are all numbers."""
    return next((a.w for a in args if isinstance(a, Traced)), None)


def _lift(w: Any, x: Any) -> Traced:
    if isinstance(x, Traced):
        return x
    x = np.asarray(x)
    return Traced(w, *w.literal(x, x.dtype)[:2], _kind(x.dtype))


def _known(x: Traced) -> np.ndarray | None:
    """The numbers, if all its nodes are constants."""
    return x.w.known((x.re, x.im), x.dtype)


def _convert(x: Traced, kind: str) -> Traced:
    if x.kind == kind:
        return x
    re, im = x.w.convert((x.re, x.im), x.dtype, _DTYPE[kind])
    return Traced(x.w, re, im, kind)


def _same(*args: Any) -> tuple[Traced, ...]:
    """The arguments traced, and of one kind."""
    w = traced(*args)
    args = [_lift(w, a) for a in args]
    kind = builtins.max((a.kind for a in args), key="bifc".index)
    return tuple(_convert(a, kind) for a in args)


def _op(name: str, *args: Any, kind: str | None = None, **params: Any) -> Any:
    """What the primitive ``name`` of JAX makes of the arguments."""
    w = traced(*args)
    args = _same(*args)
    known = [_known(a) for a in args]
    if all(k is not None for k in known):
        with np.errstate(all="ignore"):
            return np.asarray(_NUMPY[name](*known, **params))
    return _step(w, name, args, kind or args[0].kind, params)


def _order(name: str, a: Any, b: Any) -> Any:
    """A comparison; of complex numbers by their real, then imaginary parts."""
    a, b = _same(a, b)
    if a.kind != "c":
        return _op(name, a, b, kind="b")
    return where(a.real == b.real, _order(name, a.imag, b.imag), _order(name, a.real, b.real))


def _step(w: Any, name: str, args: Any, kind: str, params: dict) -> Traced:
    eqn = SimpleNamespace(
        primitive=SimpleNamespace(name=name), params=params,
        invars=[SimpleNamespace(aval=SimpleNamespace(dtype=a.dtype)) for a in args],
        outvars=[SimpleNamespace(aval=SimpleNamespace(dtype=_DTYPE[kind]))])
    re, im = w.step(eqn, [(a.re, a.im) for a in args])[0]
    return Traced(w, np.asarray(re), None if im is None else np.asarray(im), kind)


_NUMPY: dict[str, Callable] = {
    "neg": np.negative, "add": np.add, "sub": np.subtract, "mul": np.multiply,
    "div": np.divide, "pow": np.power, "integer_pow": lambda a, y: np.power(1.0 * a, y),
    "rem": np.fmod, "max": np.maximum, "min": np.minimum, "atan2": np.arctan2,
    "eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
    "gt": np.greater, "ge": np.greater_equal, "and": np.logical_and,
    "or": np.logical_or, "not": np.logical_not, "is_finite": np.isfinite,
    "exp": np.exp, "log": np.log, "log1p": np.log1p, "expm1": np.expm1,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil, "sign": np.sign,
    "logistic": lambda x: 1.0 / (1.0 + np.exp(-x)), "stop_gradient": lambda x: x,
}


def _unary(name: str, numpy: Callable, kind: str | None = None) -> Callable:
    def fn(x: Any) -> Any:
        return _op(name, x, kind=kind) if isinstance(x, Traced) else numpy(x)

    fn.__name__ = numpy.__name__
    return fn


exp, log = _unary("exp", np.exp), _unary("log", np.log)
log1p, expm1 = _unary("log1p", np.log1p), _unary("expm1", np.expm1)
sin, cos, tan = _unary("sin", np.sin), _unary("cos", np.cos), _unary("tan", np.tan)
sinh, cosh, tanh = _unary("sinh", np.sinh), _unary("cosh", np.cosh), _unary("tanh", np.tanh)
arcsin, arccos = _unary("asin", np.arcsin), _unary("acos", np.arccos)
arctan, floor = _unary("atan", np.arctan), _unary("floor", np.floor)
ceil, sign = _unary("ceil", np.ceil), _unary("sign", np.sign)
sqrt = _unary("sqrt", np.sqrt)
logical_not = _unary("not", np.logical_not, "b")


def isfinite(x: Any) -> Any:
    if not isinstance(x, Traced):
        return np.isfinite(x)
    if x.kind == "c":
        return isfinite(x.real) & isfinite(x.imag)
    return _op("is_finite", x, kind="b")


def _binary(name: str, numpy: Callable) -> Callable:
    def fn(a: Any, b: Any) -> Any:
        return numpy(a, b) if traced(a, b) is None else _op(name, a, b)

    fn.__name__ = numpy.__name__
    return fn


maximum, minimum = _binary("max", np.maximum), _binary("min", np.minimum)
add, subtract = _binary("add", np.add), _binary("sub", np.subtract)
multiply, arctan2 = _binary("mul", np.multiply), _binary("atan2", np.arctan2)


def divide(a: Any, b: Any) -> Any:
    w = traced(a, b)
    if w is None:
        with np.errstate(all="ignore"):
            return np.divide(a, b)
    a, b = _same(a, b)
    if a.kind in "bi":
        a, b = _convert(a, "f"), _convert(b, "f")
    return _op("div", a, b)


def power(a: Any, b: Any) -> Any:
    if traced(a, b) is None:
        return np.power(np.asarray(a, np.result_type(a, float)), b)
    if not isinstance(b, Traced) and np.asarray(b).dtype.kind in "iu" and np.ndim(b) == 0:
        return _op("integer_pow", a, y=int(b))
    a, b = _same(a, b)
    if a.kind in "bi":
        a, b = _convert(a, "f"), _convert(b, "f")
    return _op("pow", a, b)


def square(x: Any) -> Any:
    return x * x


def mod(a: Any, b: Any) -> Any:
    if traced(a, b) is None:
        return np.mod(a, b)
    r = _op("rem", a, b)
    wrong = (r != 0) & ((r < 0) != (asarray(b) < 0))
    return where(wrong, r + b, r)


def abs(x: Any) -> Any:                                                  # noqa: A001
    if not isinstance(x, Traced):
        return np.abs(x)
    known = _known(x)
    return np.abs(known) if known is not None else \
        _step(x.w, "abs", [x], "f" if x.kind == "c" else x.kind, {})


absolute = abs


def real(x: Any) -> Any:
    if not isinstance(x, Traced):
        return np.real(x)
    return x if x.kind != "c" else Traced(x.w, x.re, None, "f")


def imag(x: Any) -> Any:
    if not isinstance(x, Traced):
        return np.imag(x)
    return zeros(x.shape) if x.kind != "c" else Traced(x.w, x.im, None, "f")


def conj(x: Any) -> Any:
    if not isinstance(x, Traced):
        return np.conj(x)
    return x if x.kind != "c" else _step(x.w, "conj", [x], "c", {})


def where(c: Any, a: Any, b: Any) -> Any:
    w = traced(c, a, b)
    if w is None:
        return np.where(c, a, b)
    c = _lift(w, c)
    a, b = _same(_lift(w, a), _lift(w, b))
    known = [_known(x) for x in (c, a, b)]
    if all(k is not None for k in known):
        return np.where(*known)
    return _step(w, "select_n", [c, b, a], a.kind, {})


def select(conditions: list, choices: list, default: Any = 0.0) -> Any:
    out = default
    for c, x in reversed(list(zip(conditions, choices))):
        out = where(c, x, out)
    return out


def clip(x: Any, lo: Any = None, hi: Any = None) -> Any:
    if traced(x, lo, hi) is None:
        return np.clip(x, lo, hi)
    x = x if lo is None else maximum(lo, x)
    return x if hi is None else minimum(hi, x)


# ---------------------------------------------------------------------------
# making and joining arrays
# ---------------------------------------------------------------------------
def _within(x: Any) -> Any:
    """The writer behind a nested list."""
    if isinstance(x, (list, tuple)):
        return next((w for w in map(_within, x) if w is not None), None)
    return traced(x)


def asarray(x: Any, dtype: Any = None) -> Any:
    w = _within(x)
    if w is None:
        return np.asarray(x, dtype)

    def build(x: Any) -> Traced:
        if isinstance(x, (list, tuple)):
            return stack([build(e) for e in x])
        return _lift(w, x)

    out = build(x)
    return out if dtype is None else out.astype(dtype)


array = asarray


def _join(fn: Callable, xs: Any, axis: int) -> Any:
    xs = list(xs)
    if traced(*xs) is None:
        return fn([np.asarray(x) for x in xs], axis=axis)
    xs = _same(*xs)
    return Traced(xs[0].w, fn([x.re for x in xs], axis=axis),
                  None if xs[0].im is None else fn([x.im for x in xs], axis=axis), xs[0].kind)


def stack(xs: Any, axis: int = 0) -> Any:
    return _join(np.stack, xs, axis)


def concatenate(xs: Any, axis: int = 0) -> Any:
    return _join(np.concatenate, xs, axis)


zeros, ones, eye, arange, linspace = np.zeros, np.ones, np.eye, np.arange, np.linspace
cumsum, take = np.cumsum, np.take                  # (of numbers only)


def zeros_like(x: Any) -> np.ndarray:
    return np.zeros(x.shape, x.dtype) if isinstance(x, Traced) else np.zeros_like(x)


def ones_like(x: Any) -> np.ndarray:
    return np.ones(x.shape, x.dtype) if isinstance(x, Traced) else np.ones_like(x)


def _reduced(name: str, numpy: Callable) -> Callable:
    def fn(x: Any, axis: Any = None) -> Any:
        if not isinstance(x, Traced):
            return numpy(x, axis=axis)
        axes = range(x.ndim) if axis is None else np.atleast_1d(axis) % x.ndim
        return _step(x.w, name, [x], x.kind, {"axes": tuple(int(a) for a in axes)})

    return fn


sum, max, min = (_reduced("reduce_sum", np.sum), _reduced("reduce_max", np.max),   # noqa: A001
                 _reduced("reduce_min", np.min))


def dot(a: Any, b: Any) -> Any:
    if traced(a, b) is None:
        return np.dot(a, b)
    a, b = _same(a, b)
    if b.ndim > 2 or 0 in (a.ndim, b.ndim):
        raise Unavailable("a product of arrays of these shapes")
    at = ((a.ndim - 1,), (b.ndim - 2 if b.ndim > 1 else 0,)), ((), ())
    return Traced(a.w, *a.w.dot({"dimension_numbers": at}, (a.re, a.im), (b.re, b.im)), a.kind)


matmul = dot


def interp(x: Any, xp: Any, fp: Any) -> Any:
    if traced(x, xp, fp) is None:
        return np.interp(x, xp, fp)
    raise Unavailable("a table read by interpolation")     # (tables.lookup is the way)


def iscomplexobj(x: Any) -> bool:
    return x.kind == "c" if isinstance(x, Traced) else np.iscomplexobj(x)


def result_type(*xs: Any) -> np.dtype:
    return np.result_type(*(x.dtype if isinstance(x, Traced) else x for x in xs))


def any(x: Any) -> Any:                                                  # noqa: A001
    return np.any(x)


ndarray = Traced


def _solve(a: Any, b: Any) -> Any:
    if traced(a, b) is None:
        return np.linalg.solve(a, b)
    a, b = _same(a, b)
    return Traced(a.w, *a.w.solve((a.re, a.im), (b.re, b.im))[0], a.kind)


linalg = SimpleNamespace(solve=_solve)


# ---------------------------------------------------------------------------
# jax, jax.lax, jax.nn
# ---------------------------------------------------------------------------
def scan(f: Callable, init: Any, xs: Any, length: int | None = None,
         reverse: bool = False) -> tuple:
    """``jax.lax.scan`` as the loop it stands for (arrays and tuples of them)."""
    def part(x: Any, i: int) -> Any:
        return tuple(part(e, i) for e in x) if isinstance(x, (tuple, list)) else x[i]

    def joined(rows: list) -> Any:
        if isinstance(rows[0], (tuple, list)):
            return tuple(joined([r[k] for r in rows]) for k in range(len(rows[0])))
        return None if rows[0] is None else stack(rows)

    first = xs[0] if isinstance(xs, (tuple, list)) else xs
    n = length if xs is None else len(first)
    order = range(n - 1, -1, -1) if reverse else range(n)
    carry, rows = init, [None] * n
    for i in order:
        carry, rows[i] = f(carry, None if xs is None else part(xs, i))
    return carry, joined(rows)


def tree_map(fn: Callable, tree: Any, *rest: Any) -> Any:
    """``jax.tree_util.tree_map`` over nested tuples."""
    if isinstance(tree, tuple):
        return tuple(tree_map(fn, *parts) for parts in zip(tree, *rest, strict=True))
    return fn(tree, *rest)


def stop_gradient(x: Any) -> Any:
    return _op("stop_gradient", x) if isinstance(x, Traced) else x


def sigmoid(x: Any) -> Any:
    return _op("logistic", x) if isinstance(x, Traced) else 1.0 / (1.0 + np.exp(-x))


def jit(fn: Callable) -> Callable:
    """The function itself; one the writer knows by name goes to the writer (as
    it does from a jaxpr)."""
    def call(*args: Any) -> Any:
        w = traced(*args)
        own = w and w.calls.get(fn.__name__)
        if not own:
            return fn(*args)
        out = own(*((a.re, a.im) if isinstance(a, Traced) else
                    (np.asarray(a), None, None) if np.ndim(a) else
                    w.literal(np.asarray(a), np.asarray(a).dtype) for a in args))
        re, im = out[0]
        return Traced(w, re, im, "f" if im is None else "c")

    return call

