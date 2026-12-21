"""Evaluate a device model without taking its arrays apart.

Device models receive and return named scalars. One written with array
operations (a ladder of sections) therefore has each array split into scalars
and stacked again, on the way in and on the way out, and XLA runs one small
kernel per scalar: for a 16-section line that costs ten times the physics.
:func:`evaluate` interprets the model's jaxpr and builds every packed array
from slices of the arrays its elements come from.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .dependence import CALLS, SHAPE_OPS, positions

__all__ = ["evaluate"]

_MAX_PACKED = 4096     # larger arrays are not followed element by element


class _Array:
    """A traced array and, if it is only packing, where its elements are:
    element i is element ``at[i]`` of ``args[which[i]]``, after ``op``."""

    __slots__ = ("value", "op", "args", "which", "at")

    def __init__(self, value, op=None, args=(), which=None, at=None):
        self.value, self.op, self.args = value, op, args
        self.which, self.at = which, at

    def origin(self, i: int) -> tuple:
        """(array, position, conversions to apply, innermost first)."""
        x, ops = self, []
        while x.op is not None:
            if x.op == "complex":
                if not ops or ops[0] not in ("real", "imag"):
                    break
                x = x.args[ops.pop(0) == "imag"]
                continue
            source = x.args[x.which[i]]
            if x.op != "move":
                if ops and ops[0] == "real" and not _is_complex(source.value):
                    ops.pop(0)                  # real(complex(x)) is x
                else:
                    ops.insert(0, x.op)
            x, i = source, int(x.at[i])
        return x, i, tuple(ops)


def _is_complex(x: Any) -> bool:
    return np.issubdtype(x.dtype, np.complexfloating)


def _apply(ops: tuple, x: Any) -> Any:
    import jax
    import jax.numpy as jnp

    for op in ops:
        x = (jnp.real(x) if op == "real" else jnp.imag(x) if op == "imag"
             else jax.lax.convert_element_type(x, np.dtype(op)))
    return x


def _pack(elements: list, shape: tuple) -> Any:
    """An array of these (array, position) elements, from as few slices of
    their origins as possible."""
    import jax.numpy as jnp

    runs: list = []                # [array, conversions, start, stop]
    for x, i in elements:
        x, i, ops = x.origin(i)
        if runs and runs[-1][0] is x and runs[-1][1] == ops and runs[-1][3] == i:
            runs[-1][3] += 1
        else:
            runs.append([x, ops, i, i + 1])
    parts = [_apply(ops, x.value.reshape(-1)[a:b]) for x, ops, a, b in runs]
    return jnp.concatenate(parts).reshape(shape)


def _packing(name: str, params: dict, args: list, value: Any) -> _Array:
    """The result of one equation, with its element map if it only packs."""
    n = value.size
    if name == "complex":
        return (_Array(value, "complex", args)
                if all(a.value.shape == value.shape for a in args)
                else _Array(value))
    if name in SHAPE_OPS:
        at = positions(name, params, args[0].value.shape, value.shape)
        return (_Array(value) if at is None else
                _Array(value, "move", args, np.zeros(n, int), at.reshape(-1)))
    if name == "concatenate":
        shapes, axis = [a.value.shape for a in args], params["dimension"]
        which = np.concatenate([np.full(s, k) for k, s in enumerate(shapes)], axis)
        at = np.concatenate([np.arange(np.prod(s, dtype=int)).reshape(s)
                             for s in shapes], axis)
        return _Array(value, "move", args, which.reshape(-1), at.reshape(-1))
    op = {"real": "real", "imag": "imag",
          "convert_element_type": value.dtype.name}.get(name)
    if op is None:
        return _Array(value)
    return _Array(value, op, args, np.zeros(n, int), np.arange(n))


def _run(jaxpr: Any, args: list, consts: Any) -> list:
    """The outputs of ``jaxpr`` (as _Array) for ``args``."""
    import jax.numpy as jnp

    env = dict(zip(jaxpr.invars, args))
    env.update((v, _Array(jnp.asarray(c))) for v, c in zip(jaxpr.constvars, consts))

    def read(atom):
        return _Array(jnp.asarray(atom.val, atom.aval.dtype)) if hasattr(
            atom, "val") else env[atom]

    for eqn in jaxpr.eqns:
        name, ins = eqn.primitive.name, [read(a) for a in eqn.invars]
        if name in ("jit", "pjit", "closed_call"):
            inner = eqn.params[CALLS[name]]
            out = _run(getattr(inner, "jaxpr", inner), ins,
                       getattr(inner, "consts", ()))
            env.update(zip(eqn.outvars, out))
            continue
        funs, params = eqn.primitive.get_bind_params(eqn.params)
        out = eqn.primitive.bind(*funs, *(a.value for a in ins), **params)
        if not eqn.primitive.multiple_results:
            out = [out]
        if len(out) == 1 and out[0].size <= _MAX_PACKED:
            x = _packing(name, eqn.params, ins, out[0])
            if x.op is not None and x.op != "complex" and out[0].size > 1:
                x.value = _pack([(x, i) for i in range(out[0].size)],
                                out[0].shape)
            out = [x]
        else:
            out = [_Array(o) for o in out]
        env.update(zip(eqn.outvars, out))
    return [read(v) for v in jaxpr.outvars]


def evaluate(fn: Any, args: tuple, rows: list) -> list:
    """``[out[r] for out, r in zip(fn(*args), rows)]`` for flat outputs and
    integer arrays r, never packing what is not asked for."""
    import jax
    import jax.numpy as jnp

    closed = jax.make_jaxpr(fn)(*args)
    out = _run(closed.jaxpr, [_Array(jnp.asarray(a)) for a in
                              jax.tree.leaves(args)], closed.consts)
    return [_pack([(o, int(i)) for i in r], (len(r),)) if len(r)
            else o.value[:0] for o, r in zip(out, rows)]
