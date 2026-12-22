"""Which inputs a JAX function depends on affinely, and which nonlinearly.

:func:`dependence` walks a jaxpr with, for the real and imaginary part of
every array element, two sets of inputs: those that enter it affinely with
constant coefficients (``affine``), and those that enter any other way
(``other``). ``photonflux.fixedstep`` uses the answer to move the linear part
of every device model into one matrix that is solved once.

Function parameters count as constants. The rules only ever err one way: a
primitive that is not recognised puts everything it reads in ``other``, which
costs speed, not correctness. An element is

    constant + sum over affine \\ other of c_j x_j + g(inputs in other)

with every ``c_j`` independent of all inputs.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["CALLS", "SHAPE_OPS", "dependence", "positions"]

_MAX_SCAN = 256        # longer scans are summarised, not walked step by step
_MAX_KNOWN = 4096      # largest constant whose value is followed

CALLS = {"jit": "jaxpr", "pjit": "jaxpr", "custom_jvp_call": "call_jaxpr",
          "custom_vjp_call": "call_jaxpr", "closed_call": "call_jaxpr",
          "remat": "jaxpr", "checkpoint": "jaxpr", "remat2": "jaxpr"}
SHAPE_OPS = {"reshape", "squeeze", "expand_dims", "broadcast_in_dim",
             "transpose", "rev", "slice"}
_ELEMENTWISE = {
    "exp", "log", "log1p", "expm1", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "atan2", "sqrt", "rsqrt",
    "cbrt", "abs", "sign", "floor", "ceil", "round", "is_finite", "logistic",
    "erf", "erfc", "erf_inv", "lgamma", "digamma", "max", "min", "pow",
    "integer_pow", "square", "rem", "nextafter", "clamp",
    "eq", "ne", "lt", "le", "gt", "ge", "eq_to", "lt_to", "le_to",
    "and", "or", "xor", "not",
}


class _Dep:
    """Dependence of every element of one array.

    ``affine`` and ``other``: bool (2, *shape, inputs), for the real and the
    imaginary part; ``nonzero``: bool (2, *shape), False where that part is
    zero whatever the inputs. ``value``: the array, when it is a known
    constant."""

    __slots__ = ("affine", "other", "nonzero", "value")

    def __init__(self, affine, other, nonzero, value=None):
        self.affine, self.other = affine, other
        self.nonzero, self.value = nonzero, value

    @property
    def shape(self):
        return self.nonzero.shape[1:]

    def reads(self):
        """Inputs each part depends on in any way."""
        return self.affine | self.other

    def map(self, fn, value=None):
        """The same, elements rearranged by ``fn`` (array, trailing axes)."""
        return _Dep(fn(self.affine), fn(self.other), fn(self.nonzero), value)


def _constant(shape, n, value=None, real=False):
    nonzero = np.ones((2, *shape), bool)
    if value is not None:
        value = np.asarray(value)
        nonzero = np.stack([np.real(value) != 0, np.imag(value) != 0])
    elif real:
        nonzero[1] = False
    none = np.zeros((2, *shape, n), bool)
    return _Dep(none, none, nonzero, value)


def _const_value(shape, n, value, dtype):
    small = np.size(value) <= _MAX_KNOWN
    return _constant(shape, n, np.asarray(value) if small else None,
                     real=not np.issubdtype(dtype, np.complexfloating))


def _is_real(var) -> bool:
    return not np.issubdtype(var.aval.dtype, np.complexfloating)


def _plus(x, y):
    return x[0] | y[0], x[1] | y[1], x[2] | y[2]


def _times(x, y):
    """Product of two parts (affine, other, nonzero)."""
    live = (x[2] & y[2])[..., None]
    read_x, read_y = x[0] | x[1], y[0] | y[1]
    const_x = ~read_x.any(-1, keepdims=True)
    const_y = ~read_y.any(-1, keepdims=True)
    linear = const_x | const_y
    affine = live & linear & (x[0] | y[0])
    other = live & np.where(linear, x[1] | y[1], read_x | read_y)
    return affine, other, live[..., 0]


def _part(d, k):
    return d.affine[k], d.other[k], d.nonzero[k]


def _join(re, im, value=None):
    return _Dep(*(np.stack([a, b]) for a, b in zip(re, im)), value)


def _union(deps, n, shape, *, affine=False):
    """Every element may read everything in ``deps``."""
    a, o = np.zeros(n, bool), np.zeros(n, bool)
    for d in deps:
        a |= d.affine.reshape(-1, n).any(0)
        o |= d.other.reshape(-1, n).any(0)
    if not affine:
        a, o = np.zeros(n, bool), a | o
    full = (2, *shape, n)
    return _Dep(np.broadcast_to(a, full), np.broadcast_to(o, full),
                np.ones((2, *shape), bool))


def _expand(d, shape):
    """The operand broadcast to ``shape``: a scalar, or with unit axes."""
    if d.shape == tuple(shape):
        return d
    unit = d.shape or (1,) * len(shape)
    n = d.affine.shape[-1]
    return _Dep(np.broadcast_to(d.affine.reshape(2, *unit, n), (2, *shape, n)),
                np.broadcast_to(d.other.reshape(2, *unit, n), (2, *shape, n)),
                np.broadcast_to(d.nonzero.reshape(2, *unit), (2, *shape)),
                None if d.value is None else np.broadcast_to(d.value, shape))


def _rearrange(d, index):
    """Elements of d picked by an integer array of flat positions."""
    n = d.affine.shape[-1]

    def pick(a):
        tail = a.shape[1 + len(d.shape):]
        return a.reshape(2, -1, *tail)[:, index]

    value = None if d.value is None else np.asarray(d.value).reshape(-1)[index]
    out = _Dep(pick(d.affine), pick(d.other), pick(d.nonzero), value)
    assert out.affine.shape[-1] == n
    return out


def positions(name: str, params: dict, shape: tuple, out: tuple):
    """Flat operand position of every element of a shape-only primitive's
    output (operand ``shape``, output ``out``), or None if it is not one."""
    at = np.arange(int(np.prod(shape, dtype=int))).reshape(shape)
    if name in ("reshape", "squeeze", "expand_dims"):
        return at.reshape(out) if params.get("dimensions") is None \
            or name != "reshape" else None
    if name == "broadcast_in_dim":
        lift = [1] * len(out)
        for i, dim in enumerate(params["broadcast_dimensions"]):
            lift[dim] = shape[i]
        return np.broadcast_to(at.reshape(lift), out)
    if name == "transpose":
        return at.transpose(params["permutation"])
    if name == "rev":
        return np.flip(at, params["dimensions"])
    if name == "slice":
        steps = params["strides"] or [1] * at.ndim
        return at[tuple(slice(a, b, s) for a, b, s in zip(
            params["start_indices"], params["limit_indices"], steps))]
    return None


def _step(eqn, args, n):
    """Dependence of each output of one equation."""
    name, p = eqn.primitive.name, eqn.params
    out = eqn.outvars[0]
    shape = getattr(out.aval, "shape", ())

    if name in CALLS and CALLS[name] in p:
        inner = p[CALLS[name]]
        return _walk(getattr(inner, "jaxpr", inner), args, n,
                     getattr(inner, "consts", ()))
    if name == "scan":
        return _scan(eqn, args, n)
    if name == "iota":
        value = np.arange(shape[p["dimension"]]).reshape(
            [-1 if i == p["dimension"] else 1 for i in range(len(shape))])
        return [_constant(shape, n, np.broadcast_to(value, shape))]
    if not any(d.reads().any() for d in args):
        return _of_constants(eqn, args, n)

    if name in SHAPE_OPS:
        at = positions(name, p, args[0].shape, shape)
        if at is not None:
            return [_rearrange(args[0], at)]
    elif name in ("copy", "copy_p", "device_put", "neg", "conj"):
        return [d.map(lambda a: a) for d in args[:len(eqn.outvars)]]
    elif name == "convert_element_type":
        if np.issubdtype(out.aval.dtype, np.inexact):
            d = args[0].map(lambda a: a)
            if _is_real(out):
                d = _join(_part(d, 0), _zero(d))
            return [d]
    elif name == "real":
        return [_join(_part(args[0], 0), _zero(args[0]))]
    elif name == "imag":
        return [_join(_part(args[0], 1), _zero(args[0]))]
    elif name == "complex":
        a, b = (_expand(d, shape) for d in args)
        return [_join(_part(a, 0), _part(b, 0))]
    elif name in ("add", "sub", "add_any"):
        a, b = (_expand(d, shape) for d in args)
        return [_join(*(_plus(_part(a, k), _part(b, k)) for k in (0, 1)))]
    elif name == "mul":
        a, b = (_expand(d, shape) for d in args)
        return [_product(a, b)]
    elif name == "div":
        a, b = (_expand(d, shape) for d in args)
        if not b.reads().any():
            real = not b.nonzero[1].any()
            inverse = _constant(shape, n, real=real)
            return [_product(a, inverse)]
    elif name == "select_n":
        pick, *cases = (_expand(d, shape) for d in args)
        parts = [(np.zeros((*shape, n), bool), np.zeros((*shape, n), bool),
                  np.zeros(shape, bool))] * 2
        for d in cases:
            parts = [_plus(q, _part(d, k)) for k, q in enumerate(parts)]
        d = _join(*parts)
        reads = pick.reads().any(0)
        moving = reads.any(-1, keepdims=True)   # the choice itself varies
        return [_Dep(d.affine & ~moving, np.where(
            moving, d.reads() | reads, d.other) & d.nonzero[..., None], d.nonzero)]
    elif name == "concatenate":
        axis = p["dimension"] + 1
        return [_Dep(*(np.concatenate([getattr(d, k) for d in args], axis=axis)
                       for k in ("affine", "other", "nonzero")))]
    elif name == "reduce_sum":
        axes = tuple(a + 1 for a in p["axes"])
        d = args[0]
        return [_Dep(d.affine.any(axes), d.other.any(axes), d.nonzero.any(axes))]
    elif name == "dot_general":
        return [_dot(eqn, args, n)]
    elif name == "dynamic_slice":
        starts = [d.value for d in args[1:]]
        if all(v is not None for v in starts):
            at = np.arange(int(np.prod(args[0].shape))).reshape(args[0].shape)
            for ax, (v, size) in enumerate(zip(starts, p["slice_sizes"])):
                i = int(np.clip(int(v), 0, at.shape[ax] - size))
                at = np.take(at, range(i, i + size), axis=ax)
            return [_rearrange(args[0], at)]
        if not any(d.reads().any() for d in args[1:]):
            return [_union(args[:1], n, shape, affine=True)]
    elif name == "gather" and not args[1].reads().any():
        return [_union(args[:1], n, shape, affine=True)]
    elif name in ("scatter", "scatter-add") and not args[1].reads().any():
        return [_union([args[0], args[2]], n, shape, affine=True)]
    elif name in _ELEMENTWISE:
        reads = np.zeros((*shape, n), bool)
        for d in args:
            reads = reads | _expand(d, shape).reads().any(0)
        nonzero = np.ones((2, *shape), bool)
        nonzero[1] = not _is_real(out)
        other = np.stack([reads, reads & nonzero[1][..., None]])
        return [_Dep(np.zeros_like(other), other, nonzero)]
    elif name == "stop_gradient":
        return [args[0]]
    return [_union(args, n, getattr(v.aval, "shape", ())) for v in eqn.outvars]


def _zero(d):
    a, o, z = _part(d, 1)
    return np.zeros_like(a), np.zeros_like(o), np.zeros_like(z)


def _product(a, b):
    (ar, ai), (br, bi) = ((_part(d, 0), _part(d, 1)) for d in (a, b))
    return _join(_plus(_times(ar, br), _times(ai, bi)),
                 _plus(_times(ar, bi), _times(ai, br)))


def _dot(eqn, args, n):
    """Contraction, element by element over the free and batch axes."""
    a, b = args
    (ca, cb), (ba, bb) = eqn.params["dimension_numbers"]
    fa = [i for i in range(len(a.shape)) if i not in (*ca, *ba)]
    fb = [i for i in range(len(b.shape)) if i not in (*cb, *bb)]

    def lay(d, batch, free, contract, before, after):
        order = [*batch, *free, *contract]
        at = np.arange(int(np.prod(d.shape, dtype=int))).reshape(d.shape)
        at = at.transpose(order)
        nb, nf = len(batch), len(free)
        at = at.reshape(*at.shape[:nb], *[1] * before, *at.shape[nb:nb + nf],
                        *[1] * after, *at.shape[nb + nf:])
        return at

    ia = lay(a, ba, fa, ca, 0, len(fb))
    ib = lay(b, bb, fb, cb, len(fa), 0)
    ia, ib = np.broadcast_arrays(ia, ib)
    if ia.size * n > 50_000_000:
        shape = eqn.outvars[0].aval.shape
        linear = not (a.reads().any() and b.reads().any())
        return _union(args, n, shape, affine=linear)
    d = _product(_rearrange(a, ia), _rearrange(b, ib))
    axes = tuple(range(1 + ia.ndim - len(ca), 1 + ia.ndim))
    return _Dep(d.affine.any(axes), d.other.any(axes), d.nonzero.any(axes))


_NUMPY = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "neg": np.negative,
    "conj": np.conj, "real": np.real, "imag": np.imag, "copy": np.asarray,
    "copy_p": np.asarray,
}


def _of_constants(eqn, args, n):
    """Outputs that depend on no input, with their value where it is easy."""
    name = eqn.primitive.name
    values = [d.value for d in args]
    known = all(v is not None for v in values)
    outs = []
    for v in eqn.outvars:
        value, shape = None, getattr(v.aval, "shape", ())
        if known and len(eqn.outvars) == 1 and np.prod(shape) <= _MAX_KNOWN:
            if name in _NUMPY:
                with np.errstate(all="ignore"):
                    value = _NUMPY[name](*values)
            elif name == "convert_element_type":
                value = np.asarray(values[0]).astype(v.aval.dtype)
            elif name == "concatenate":
                value = np.concatenate(values, axis=eqn.params["dimension"])
            elif len(args) == 1:
                at = positions(name, eqn.params, args[0].shape, shape)
                value = None if at is None else values[0].reshape(-1)[at]
        outs.append(_constant(shape, n, value,
                              real=not np.issubdtype(getattr(
                                  v.aval, "dtype", float), np.complexfloating)))
    return outs


def _scan(eqn, args, n):
    p = eqn.params
    body, length = p["jaxpr"], p["length"]
    nc, nk = p["num_consts"], p["num_carry"]
    consts, carry, xs = args[:nc], args[nc:nc + nk], args[nc + nk:]
    if length > _MAX_SCAN:
        return [_union(args, n, v.aval.shape) for v in eqn.outvars]
    order = range(length - 1, -1, -1) if p["reverse"] else range(length)
    rows: list = [None] * length
    for i in order:
        at = [d.map(lambda a: a[:, i], None if d.value is None else d.value[i])
              for d in xs]
        out = _walk(body.jaxpr, [*consts, *carry, *at], n, body.consts)
        carry, rows[i] = out[:nk], out[nk:]
    ys = [_Dep(*(np.stack([getattr(r[j], k) for r in rows], axis=1)
                 for k in ("affine", "other", "nonzero")))
          for j in range(len(eqn.outvars) - nk)]
    return [*carry, *ys]


def _walk(jaxpr: Any, args: list, n: int, consts=()) -> list:
    env = dict(zip(jaxpr.invars, args))
    for var, val in zip(jaxpr.constvars, consts):
        env[var] = _const_value(var.aval.shape, n, val, var.aval.dtype)

    def read(atom):
        if hasattr(atom, "val"):
            return _const_value(np.shape(atom.val), n, atom.val, atom.aval.dtype)
        return env[atom]

    for eqn in jaxpr.eqns:
        env.update(zip(eqn.outvars, _step(eqn, [read(a) for a in eqn.invars], n)))
    return [read(v) for v in jaxpr.outvars]


def dependence(fn, inputs: int, *params: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(affine, other)`` for each output of ``fn(v, t, *params)``.

    v is a real vector of ``inputs`` entries and t a scalar (the last input);
    each output is a real vector, and its two arrays are bool of shape
    ``(len(output), inputs + 1)``.
    """
    import jax
    import jax.numpy as jnp

    closed = jax.make_jaxpr(fn)(jnp.zeros(inputs), 0.0, *params)
    n = inputs + 1
    own = np.eye(n, dtype=bool)
    blank = np.zeros((2, inputs, n), bool)
    v = _Dep(np.stack([own[:inputs], blank[0]]), blank,
             np.stack([np.ones(inputs, bool), np.zeros(inputs, bool)]))
    t = _Dep(np.stack([own[inputs], ~own[inputs] & False]), np.zeros((2, n), bool),
             np.array([True, False]))
    rest = [_constant(a.aval.shape, n, real=_is_real(a))
            for a in closed.jaxpr.invars[2:]]
    out = _walk(closed.jaxpr, [v, t, *rest], n, closed.consts)
    return [(d.affine[0], d.other[0]) for d in out]
