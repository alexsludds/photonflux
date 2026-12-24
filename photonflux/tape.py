"""Derivatives of numpy code, in reverse mode.

A :class:`Var` is a numpy value that knows what it was computed from. Arithmetic
and the functions here take Vars and plain values alike, and return plain values
when given no Var. :func:`gradient` returns the derivative of a number with
respect to any of them, at the cost of about one more evaluation::

    x = Var(np.linspace(0.0, 1.0, 5))
    y = mean(exp(x) * 2.0)
    dx, = gradient(y, [x])

A step of any other kind (a transient, say) is a Var with its own ``back``. This
is as much as the link metrics (``photonflux/smooth.py``) and flow expressions
need; it has no dependency but scipy, so it also runs where JAX does not.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Sequence

import numpy as np

__all__ = ["Var", "gradient", "value", "exp", "log", "log10", "sqrt", "sin", "cos",
           "absolute", "tail", "total", "running", "mean", "least", "most", "soft_most",
           "dot", "solve", "join", "lerp", "filtered"]

_number = itertools.count()


class Var:
    """``v``, computed from ``parents``; ``back(g)`` turns the derivative with
    respect to v into those with respect to the parents."""

    __slots__ = ("v", "parents", "back", "at")
    __array_ufunc__ = None      # numpy leaves "array * Var" to __rmul__

    def __init__(self, v: Any, parents: Sequence["Var"] = (),
                 back: Callable[[np.ndarray], Sequence] | None = None) -> None:
        self.v = np.asarray(v, float)
        self.parents, self.back = tuple(parents), back
        self.at = next(_number)

    shape = property(lambda self: self.v.shape)
    ndim = property(lambda self: self.v.ndim)
    size = property(lambda self: self.v.size)

    def __len__(self) -> int:
        return len(self.v)

    def __float__(self) -> float:
        return float(self.v)

    def __repr__(self) -> str:
        return f"Var({self.v!r})"

    def __add__(self, o):
        return _node(self.v + value(o), (self, lambda g: g), (o, lambda g: g))

    def __sub__(self, o):
        return _node(self.v - value(o), (self, lambda g: g), (o, lambda g: -g))

    def __rsub__(self, o):
        return _node(value(o) - self.v, (self, lambda g: -g))

    def __mul__(self, o):
        a, b = self.v, value(o)
        return _node(a * b, (self, lambda g: g * b), (o, lambda g: g * a))

    def __truediv__(self, o):
        a, b = self.v, value(o)
        return _node(a / b, (self, lambda g: g / b), (o, lambda g: -g * a / b ** 2))

    def __rtruediv__(self, o):
        a, b = value(o), self.v
        return _node(a / b, (self, lambda g: -g * a / b ** 2))

    def __pow__(self, o):
        if isinstance(o, Var):
            return exp(log(self) * o)
        a, n = self.v, value(o)
        return _node(a ** n, (self, lambda g: g * n * a ** (n - 1)))

    def __rpow__(self, o):
        return exp(self * np.log(value(o)))

    def __neg__(self):
        return _node(-self.v, (self, lambda g: -g))

    def __pos__(self):
        return self

    __radd__, __rmul__ = __add__, __mul__

    def __getitem__(self, i):
        a = self.v
        plain = isinstance(i, (int, slice)) or isinstance(i, tuple) and all(
            isinstance(k, (int, slice)) for k in i)

        def back(g):
            out = np.zeros_like(a)
            if plain:
                out[i] = g
            else:
                np.add.at(out, i, g)
            return out

        return _node(a[i], (self, back))

    def reshape(self, *shape):
        a = self.v
        return _node(a.reshape(*shape), (self, lambda g: g.reshape(a.shape)))

    @property
    def T(self):
        return _node(self.v.T, (self, lambda g: g.T))


def value(x: Any) -> np.ndarray:
    """The plain value of a Var, or x itself as an array."""
    return x.v if isinstance(x, Var) else np.asarray(x, float)


def _node(v: Any, *inputs: tuple[Any, Callable]) -> Any:
    """v computed from ``inputs``, pairs of a value and the function that turns
    the derivative with respect to v into the one with respect to it."""
    inputs = [(x, f) for x, f in inputs if isinstance(x, Var)]
    if not inputs:
        return v
    return Var(v, [x for x, _ in inputs], lambda g: [f(g) for _, f in inputs])


def _fit(g: np.ndarray, shape: tuple) -> np.ndarray:
    """A derivative summed over the axes along which its input was broadcast."""
    if g.shape == shape:
        return g
    if g.ndim < len(shape):
        return np.broadcast_to(g, shape)
    g = g.sum(axis=tuple(range(g.ndim - len(shape))))
    axes = tuple(k for k, n in enumerate(shape) if n == 1 and g.shape[k] != 1)
    return np.broadcast_to(g.sum(axis=axes, keepdims=True) if axes else g, shape)


def gradient(y: Any, xs: Sequence[Var]) -> list[np.ndarray]:
    """d(sum of y)/dx for each x; zero where y does not depend on it."""
    if not isinstance(y, Var):
        return [np.zeros_like(x.v) for x in xs]
    keep = {x.at for x in xs}
    grads: dict[int, np.ndarray] = {y.at: np.ones_like(y.v)}
    todo = [(-y.at, y)]
    while todo:                 # latest first: a value's users all come before it
        _, n = heapq.heappop(todo)
        g = grads[n.at] if n.at in keep else grads.pop(n.at)
        if n.back is None:
            continue
        for p, d in zip(n.parents, n.back(g)):
            if d is None:
                continue
            d = _fit(np.asarray(d, float), p.v.shape)
            if p.at in grads:
                grads[p.at] = grads[p.at] + d
            else:
                grads[p.at] = d
                heapq.heappush(todo, (-p.at, p))
    return [np.array(grads.get(x.at, 0.0) + np.zeros_like(x.v)) for x in xs]


# -- elementwise -------------------------------------------------------------

def exp(x):
    v = np.exp(value(x))
    return _node(v, (x, lambda g: g * v))


def log(x):
    a = value(x)
    return _node(np.log(a), (x, lambda g: g / a))


def log10(x):
    return log(x) * (1.0 / np.log(10.0))


def sqrt(x):
    v = np.sqrt(value(x))
    return _node(v, (x, lambda g: 0.5 * g / v))


def sin(x):
    a = value(x)
    return _node(np.sin(a), (x, lambda g: g * np.cos(a)))


def cos(x):
    a = value(x)
    return _node(np.cos(a), (x, lambda g: -g * np.sin(a)))


def absolute(x):
    a = value(x)
    return _node(np.abs(a), (x, lambda g: g * np.sign(a)))


def tail(x):
    """Q(x): the chance that a normal variable exceeds x."""
    from scipy.special import ndtr

    a = value(x)
    return _node(ndtr(-a), (x, lambda g: -g * np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)))


# -- reductions --------------------------------------------------------------

def total(x, axis=None):
    a = value(x)

    def back(g):
        return np.broadcast_to(g if axis is None else np.expand_dims(g, axis), a.shape)

    return _node(a.sum(axis=axis), (x, back))


def running(x):
    """The sums of a signal's first 1, 2, 3... values."""
    return _node(np.cumsum(value(x)), (x, lambda g: np.cumsum(g[::-1])[::-1]))


def mean(x, axis=None):
    a = value(x)
    return total(x, axis) * (1.0 / (a.size if axis is None else a.shape[axis]))


def least(x):
    a = value(x)
    i = np.unravel_index(int(np.nanargmin(a)), a.shape)
    return x[i] if isinstance(x, Var) else a[i]


def most(x):
    return -least(-x if isinstance(x, Var) else -value(x))


def soft_most(xs: Sequence, width: float):
    """Largest of some numbers, rounded off where two are within ``width``
    (it is between the largest and that plus width * log(count))."""
    top = max(float(value(x)) for x in xs)
    s = 0.0
    for x in xs:
        s = s + exp((x - top) * (1.0 / width))
    return log(s) * width + top


# -- linear algebra ----------------------------------------------------------

def dot(a, b):
    """The matrix product of a matrix and a matrix or vector, or of vectors."""
    p, q = value(a), value(b)

    def left(g):
        return (g * q if p.ndim == 1 and q.ndim == 1 else np.outer(g, q) if q.ndim == 1
                else q @ g if p.ndim == 1 else g @ q.T)

    def right(g):
        return (g * p if p.ndim == 1 and q.ndim == 1 else np.outer(p, g) if p.ndim == 1
                else p.T @ g)

    return _node(p @ q, (a, left), (b, right))


def solve(a, b):
    """x of a x = b, for a matrix a and a vector b."""
    p = value(a)
    x = np.linalg.solve(p, value(b))

    def right(g):
        return np.linalg.solve(p.T, g)

    return _node(x, (a, lambda g: -np.outer(right(g), x)), (b, right))


def join(parts: Sequence, axis: int = 0):
    """Concatenate along an axis."""
    values = [value(p) for p in parts]
    ends = np.cumsum([v.shape[axis] for v in values])

    def piece(k):
        first = ends[k] - values[k].shape[axis]
        return lambda g: np.take(g, np.arange(first, ends[k]), axis=axis)

    return _node(np.concatenate(values, axis=axis),
                 *((p, piece(k)) for k, p in enumerate(parts)))


# -- signals -----------------------------------------------------------------

def lerp(y, at):
    """The signal y at fractional sample positions, by straight lines."""
    v, where = value(y), value(at)
    i = np.clip(np.floor(where).astype(int), 0, len(v) - 2)
    w = where - i

    def back(g):
        n = len(v)
        return (np.bincount(i.ravel(), (g * (1.0 - w)).ravel(), n)
                + np.bincount(i.ravel() + 1, (g * w).ravel(), n))

    rise = v[i + 1] - v[i]
    return _node(v[i] + w * rise, (y, back), (at, lambda g: g * rise))


def filtered(sos: np.ndarray, x):
    """A causal digital filter (second-order sections) applied to x."""
    from scipy.signal import sosfilt

    # its transpose runs the same filter backwards in time
    return _node(sosfilt(sos, value(x)), (x, lambda g: sosfilt(sos, g[::-1])[::-1]))
