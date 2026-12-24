"""Device models as graphs of scalar operations that can be simplified,
differentiated and evaluated.

:class:`photonflux.native._Writer` turns a traced JAX model into such a graph
(hash-consed nodes ``(C template, *operands)``). Everything the engine needs
from a model comes from that one graph: its Jacobian (:func:`jacobian`), the
derivative by its parameters (:func:`gradient`) and, with inputs known to be
zero removed (:func:`rebuild`), the split into linear and nonlinear parts.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np

from ..native import _EXTREME, _Scalars

__all__ = ["Graph", "HELD", "rebuild", "jacobian", "gradient", "evaluate", "reads",
           "switches"]

Graph = _Scalars

_MAX, _MIN = _EXTREME["max"], _EXTREME["min"]
_SELECT = "{} != 0.0 ? {} : {}"
_MORE, _LEAST = "(double)({} > {})", "(double)({} >= {})"
_SIGN = "(double)(({0} > 0.0) - ({0} < 0.0))"
_LOGISTIC = "1.0 / (1.0 + exp(-{}))"
HELD = "({})"                      # lax.stop_gradient


def _truth(fn: Callable) -> Callable:
    return lambda *a: np.asarray(fn(*a), float)


# C template -> the same operation in numpy
_NUMPY: dict[str, Callable] = {
    "{} + {}": np.add, "{} - {}": np.subtract, "-{}": np.negative,
    "{} * {}": np.multiply, "{} / {}": np.divide,
    "exp({})": np.exp, "log({})": np.log, "log1p({})": np.log1p,
    "expm1({})": np.expm1, "sin({})": np.sin, "cos({})": np.cos,
    "tan({})": np.tan, "asin({})": np.arcsin, "acos({})": np.arccos,
    "atan({})": np.arctan, "sinh({})": np.sinh, "cosh({})": np.cosh,
    "tanh({})": np.tanh, "asinh({})": np.arcsinh, "acosh({})": np.arccosh,
    "atanh({})": np.arctanh, "sqrt({})": np.sqrt, "fabs({})": np.abs,
    "floor({})": np.floor, "ceil({})": np.ceil, "cbrt({})": np.cbrt,
    "trunc({})": np.trunc, "isfinite({})": _truth(np.isfinite),
    "erf({})": np.vectorize(math.erf, otypes=[float]),
    "erfc({})": np.vectorize(math.erfc, otypes=[float]),
    "pow({}, {})": np.power, "atan2({}, {})": np.arctan2,
    "fmod({}, {})": np.fmod, _SIGN: np.sign,
    _LOGISTIC: lambda a: 1.0 / (1.0 + np.exp(-a)),
    "1.0 / sqrt({})": lambda a: 1.0 / np.sqrt(a),
    "0.5 * log({})": lambda a: 0.5 * np.log(a),
    _MAX: np.maximum, _MIN: np.minimum,
    _SELECT: lambda c, a, b: np.where(np.asarray(c) != 0.0, a, b),
    HELD: lambda a: a,
    "(double)({} == 0.0)": _truth(lambda a: a == 0.0),
    "(double)({} != 0.0)": _truth(lambda a: a != 0.0),
    "(double)({} != 0.0 && {} != 0.0)": _truth(
        lambda a, b: (a != 0.0) & (b != 0.0)),
    "(double)({} != 0.0 || {} != 0.0)": _truth(
        lambda a, b: (a != 0.0) | (b != 0.0)),
    "(double)({} != 0.0 != {} != 0.0)": _truth(
        lambda a, b: (a != 0.0) ^ (b != 0.0)),
    "(double)({} == {} && {} == {})": _truth(
        lambda a, b, c, d: (a == b) & (c == d)),
    "(double)({} != {} || {} != {})": _truth(
        lambda a, b, c, d: (a != b) | (c != d)),
    **{f"(double)({{}} {op} {{}})": _truth(fn) for op, fn in {
        "==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal,
        ">": np.greater, ">=": np.greater_equal}.items()},
}
# piecewise constant: no derivative
_FLAT = {t for t in _NUMPY if t.startswith("(double)")} | {
    "floor({})", "ceil({})", "trunc({})", "isfinite({})", HELD}


def _partials(s: Graph, a: int) -> list[int | None]:
    """d(node)/d(operand) for each operand; None where it is zero."""
    head, *x = s.nodes[a]
    one, half = s.one, s.const(0.5)

    def inv(y: int) -> int:
        return s.over(one, y)

    def sq(y: int) -> int:
        return s.times(y, y)

    def root(y: int) -> int:
        return s.op("sqrt({})", y)

    if head in _FLAT:
        return [None] * len(x)
    if head in (_MAX, _MIN):
        first = s.op(_MORE if head == _MAX else "(double)({} < {})", *x)
        return [first, s.minus(one, first)]
    if head == "pow({}, {})":
        b = s.known(x[1])
        rise = s.times(x[1], s.op(head, x[0], s.minus(x[1], one)))
        return [rise, None if b is not None else s.times(a, s.op("log({})", x[0]))]
    if head == "atan2({}, {})":
        size = s.plus(sq(x[0]), sq(x[1]))
        return [s.over(x[1], size), s.neg(s.over(x[0], size))]
    if head == "fmod({}, {})":
        return [one, s.neg(s.op("trunc({})", s.over(*x)))]
    rule: dict[str, Callable[[], list]] = {
        "{} + {}": lambda: [one, one],
        "{} - {}": lambda: [one, s.const(-1.0)],
        "-{}": lambda: [s.const(-1.0)],
        "{} * {}": lambda: [x[1], x[0]],
        "{} / {}": lambda: [inv(x[1]), s.neg(s.over(a, x[1]))],
        "exp({})": lambda: [a],
        "log({})": lambda: [inv(x[0])],
        "log1p({})": lambda: [inv(s.plus(one, x[0]))],
        "expm1({})": lambda: [s.plus(a, one)],
        "sin({})": lambda: [s.op("cos({})", x[0])],
        "cos({})": lambda: [s.neg(s.op("sin({})", x[0]))],
        "tan({})": lambda: [s.plus(one, sq(a))],
        "asin({})": lambda: [inv(root(s.minus(one, sq(x[0]))))],
        "acos({})": lambda: [s.neg(inv(root(s.minus(one, sq(x[0])))))],
        "atan({})": lambda: [inv(s.plus(one, sq(x[0])))],
        "sinh({})": lambda: [s.op("cosh({})", x[0])],
        "cosh({})": lambda: [s.op("sinh({})", x[0])],
        "tanh({})": lambda: [s.minus(one, sq(a))],
        "asinh({})": lambda: [inv(root(s.plus(sq(x[0]), one)))],
        "acosh({})": lambda: [inv(root(s.minus(sq(x[0]), one)))],
        "atanh({})": lambda: [inv(s.minus(one, sq(x[0])))],
        # (at zero, that of a magnitude: none, as JAX has it for |E|)
        "sqrt({})": lambda: [s.select(s.op(_MORE, a, s.zero),
                                      s.over(half, a), s.zero)],
        "fabs({})": lambda: [s.op(_SIGN, x[0])],
        "cbrt({})": lambda: [s.over(a, s.times(s.const(3.0), x[0]))],
        "erf({})": lambda: [s.times(s.const(2.0 / math.sqrt(math.pi)),
                                    s.op("exp({})", s.neg(sq(x[0]))))],
        "erfc({})": lambda: [s.times(s.const(-2.0 / math.sqrt(math.pi)),
                                     s.op("exp({})", s.neg(sq(x[0]))))],
        _LOGISTIC: lambda: [s.times(a, s.minus(one, a))],
        "1.0 / sqrt({})": lambda: [s.neg(s.over(s.times(half, a), x[0]))],
        "0.5 * log({})": lambda: [s.over(half, x[0])],
    }
    if head not in rule:
        raise NotImplementedError(f"no derivative of {head!r}")
    return rule[head]()


def reads(s: Graph, targets: Iterable[int]) -> set[int]:
    """Every node the targets are computed from, themselves included."""
    seen: set[int] = set()
    stack = list(targets)
    while stack:
        a = stack.pop()
        if a not in seen:
            seen.add(a)
            stack.extend(s.nodes[a][1:])
    return seen


def switches(s: Graph, targets: list[int], wrt: list[int]) -> list[set[int]]:
    """For each target, the positions in wrt of what it changes with in steps: by
    comparing or rounding it, which the derivatives do not tell."""
    bare: dict[int, set] = {a: {k} for k, a in enumerate(wrt)}
    steps: dict[int, set] = {}
    for a in sorted(reads(s, targets)):
        head, *x = s.nodes[a]
        if not x or a in bare:
            continue
        slow = {k for b in x for k in steps.get(b, ())}
        own = {k for b in x for k in bare.get(b, ())}
        if head in _FLAT:
            slow, own = slow | own, set()
        elif head == _SELECT:
            slow |= bare.get(x[0], set())
        elif head == "fmod({}, {})":
            slow |= own
        if slow:
            steps[a] = slow
        if own:
            bare[a] = own
    return [steps.get(a, set()) for a in targets]


def _positive(s: Graph, a: int, seen: dict[int, bool]) -> bool:
    """Whether a value is zero or more by the way it is written."""
    def above(test: int, b: int, depth: int = 8) -> bool:
        """Does the test only pass when b is larger than something positive?"""
        head, *x = s.nodes[test]
        if head == _SELECT:
            return depth > 0 and all(s.known(y) == 0.0 or above(y, b, depth - 1)
                                     for y in x[1:])
        return head == _MORE and x[0] == b and seen[x[1]]

    def sure(a: int) -> bool:
        head, *x = s.nodes[a]
        if s.known(a) is not None:
            return s.known(a) >= 0.0
        if head == _SELECT:
            return seen[x[2]] and (seen[x[1]] or above(x[0], x[1]))
        if head == _MAX:
            return any(seen[b] for b in x)
        if head in ("{} + {}", "{} * {}", "{} / {}", _MIN):
            return head == "{} * {}" and x[0] == x[1] or all(seen[b] for b in x)
        return head in ("exp({})", "sqrt({})", "fabs({})")

    stack = [a]
    while stack:                                # operands first
        b = stack[-1]
        left = [x for x in s.nodes[b][1:] if x not in seen]
        if left:
            stack += left
        else:
            seen[b] = sure(b)
            stack.pop()
    return seen[a]


def rebuild(s: Graph, targets: list[int], given: dict[int, float]) -> list[int]:
    """The targets with some nodes replaced by numbers, simplified again."""
    def least(a: int, b: int) -> int:
        # (so that the square root of a real number keeps no imaginary part)
        sure = s.known(b) == 0.0 and _positive(s, a, seen)
        return s.one if sure else s.op(_LEAST, a, b)

    new: dict[int, int] = {}
    seen: dict[int, bool] = {}
    simple = {"{} + {}": s.plus, "{} - {}": s.minus, "-{}": s.neg,
              "{} * {}": s.times, "{} / {}": s.over, _SELECT: s.select, _LEAST: least}
    for a in sorted(reads(s, targets)):         # operands come first
        head, *x = s.nodes[a]
        if a in given:
            new[a] = s.const(given[a])
        elif not x:
            new[a] = a
        else:
            y = [new[b] for b in x]
            known = [s.known(b) for b in y]
            if None not in known:
                with np.errstate(all="ignore"):
                    new[a] = s.const(_NUMPY[head](*known))
            elif y == x and head != _LEAST:
                new[a] = a
            else:
                new[a] = simple[head](*y) if head in simple else s.op(head, *y)
    return [new[a] for a in targets]


def jacobian(s: Graph, targets: list[int], wrt: list[int]) -> list[dict[int, int]]:
    """For each target, ``{position in wrt: node of the derivative}``."""
    order = sorted(reads(s, targets))
    rows: dict[int, dict[int, int]] = {a: {} for a in order}
    for k, a in enumerate(wrt):
        rows[a] = {k: s.one}
    for a in order:
        x = s.nodes[a][1:]
        if not any(rows[b] for b in x):
            continue
        if s.nodes[a][0] == _SELECT:              # differentiate each branch
            left, right = rows[x[1]], rows[x[2]]
            row = {k: s.select(x[0], left.get(k, s.zero), right.get(k, s.zero))
                   for k in sorted({*left, *right})}
        else:
            row = {}
            for b, d in zip(x, _partials(s, a)):
                if d is not None:
                    for k, v in rows[b].items():
                        term = s.times(d, v)
                        row[k] = s.plus(row[k], term) if k in row else term
        rows[a] = {k: v for k, v in row.items() if s.known(v) != 0.0}
    return [rows.get(a, {}) for a in targets]


def gradient(s: Graph, targets: list[int], weights: list[int],
             wrt: list[int]) -> list[int]:
    """Nodes of d(sum of weight * target)/d(each of wrt)."""
    total: dict[int, int] = {}

    def add(a: int, v: int) -> None:
        total[a] = s.plus(total[a], v) if a in total else v

    aim = set(wrt)
    order = sorted(reads(s, targets))
    leads: set[int] = set()                       # nodes that depend on wrt
    for a in order:
        if a in aim or any(b in leads for b in s.nodes[a][1:]):
            leads.add(a)
    for a, w in zip(targets, weights):
        add(a, w)
    for a in reversed(order):
        if a not in total or a not in leads or a in aim or s.known(total[a]) == 0.0:
            continue
        x = s.nodes[a][1:]
        if s.nodes[a][0] == _SELECT:
            if x[1] in leads:
                add(x[1], s.select(x[0], total[a], s.zero))
            if x[2] in leads:
                add(x[2], s.select(x[0], s.zero, total[a]))
            continue
        for b, d in zip(x, _partials(s, a)):
            if d is not None and b in leads:
                add(b, s.times(total[a], d))
    return [total.get(a, s.zero) for a in wrt]


def evaluate(s: Graph, targets: list[int], values: dict[int, Any]) -> list[Any]:
    """The targets as numpy values, given those of the input nodes."""
    out: dict[int, Any] = {}
    with np.errstate(all="ignore"):
        for a in sorted(reads(s, targets)):
            head, *x = s.nodes[a]
            if a in values:
                out[a] = values[a]
            elif isinstance(head, tuple):
                out[a] = head[1]
            elif not x:
                raise KeyError(f"no value for {head}")
            else:
                out[a] = _NUMPY[head](*(out[b] for b in x))
    return [out[a] for a in targets]
