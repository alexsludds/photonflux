"""circulax's component decorators for traced arrays (see :mod:`.arrays`).

A component here is a class with the attributes of circulax's that photonflux
uses: ``ports``, ``states``, its parameters as fields, and ``_fast_physics(y,
params, t)`` with the current and charge vectors of all its equations.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np

from . import arrays as jnp

__all__ = ["CircuitComponent", "PhysicsReturn", "Signals", "States", "component",
           "source", "va_component", "fdomain_component", "s_to_y"]

PhysicsReturn = tuple


class Signals:
    """The values of a component's ports and states, by name."""

    def __init__(self, values: Any, names: tuple[str, ...]) -> None:
        self._values, self._at = values, {n: i for i, n in enumerate(names)}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in self._at:
            raise AttributeError(name)
        return self._values[self._at[name]]

    def at_delay(self, delay: Any) -> "Signals":
        raise NotImplementedError("components with an exact delay need JAX")


class States(Signals):
    pass


class CircuitComponent:
    """One device: its parameters by name, numbers as arrays."""

    ports: tuple[str, ...] = ()
    states: tuple[str, ...] = ()
    fields: dict[str, Any] = {}              # defaults, in the order declared
    static: frozenset[str] = frozenset()     # what is not a number
    _setup: Callable | None = None

    def __init__(self, **settings: Any) -> None:
        for name in settings:
            if name not in self.fields:
                raise TypeError(f"{type(self).__name__} has no parameter {name!r}")
        for name, default in self.fields.items():
            value = settings.get(name, default)
            setattr(self, name, value if name in self.static else np.asarray(value))

    @classmethod
    def setup(cls, fn: Callable) -> type:
        """Register what computes the ``init`` argument from the parameters."""
        cls._setup = staticmethod(fn)
        return cls


def _build(fn: Callable, ports: Any, states: Any, uses_time: bool,
           setup: Callable | None = None) -> type:
    ports, states = tuple(ports), tuple(states)
    takes = list(inspect.signature(fn).parameters.values())
    both = len(takes) > 1 and takes[1].name == "s"
    first = 1 + both + uses_time
    init = len(takes) > first and takes[first].name == "init"
    fields = {p.name: p.default for p in takes[first + init:]}
    for name, default in fields.items():
        if default is inspect.Parameter.empty:
            raise TypeError(f"{fn.__name__}: {name} needs a default")
    keys = ports + states

    def initial(params: dict) -> Any:
        takes = inspect.signature(cls._setup).parameters.values()
        every = any(p.kind is p.VAR_KEYWORD for p in takes)
        names = {p.name for p in takes}
        return cls._setup(**{k: v for k, v in params.items() if every or k in names})

    def physics(y: Any, params: dict, t: Any) -> tuple:
        args: list[Any] = ([Signals(y[:len(ports)], ports), States(y[len(ports):], states)]
                           if both else [Signals(y, keys)])
        args += [t] * uses_time
        if init:
            args.append(initial(params))
        return tuple(jnp.asarray([part.get(k, 0.0) for k in keys])
                     for part in fn(*args, **params))

    cls = type(fn.__name__, (CircuitComponent,), {
        "ports": ports, "states": states, "fields": fields, "__doc__": fn.__doc__,
        "static": frozenset(n for n, v in fields.items()
                            if v is None or isinstance(v, (str, bool))),
        "_fast_physics": staticmethod(physics),
        **({"_setup": staticmethod(setup)} if setup else {})})
    return cls


def component(ports: Any = (), states: Any = (), **_: Any) -> Callable:
    return lambda fn: _build(fn, ports, states, False)


def source(ports: Any = (), states: Any = (), **_: Any) -> Callable:
    return lambda fn: _build(fn, ports, states, True)


def va_component(ports: Any = (), states: Any = (), setup_fn: Any = None, **_: Any) -> Callable:
    """bosdi's decorator (the engine derives the slopes itself)."""
    return lambda fn: _build(fn, ports, states, False, setup_fn)


def fdomain_component(**_: Any) -> Callable:
    return lambda fn: fn


def s_to_y(S: Any, z0: complex = 1.0 + 1e-12j) -> Any:
    """circulax's S to Y: ``(I - S) (z0 S + z0* I)^-1``."""
    n = S.shape[-1]
    S = S.astype(complex)
    z0, back = complex(z0), complex(z0).conjugate()
    if n != 2:
        M = z0 * S + back * np.eye(n)
        return jnp.linalg.solve(M.swapaxes(-1, -2),
                                (np.eye(n) - S).swapaxes(-1, -2)).swapaxes(-1, -2)
    a, b = z0 * S[0, 0] + back, z0 * S[0, 1]
    c, d = z0 * S[1, 0], z0 * S[1, 1] + back
    det = a * d - b * c
    n00, n01, n10, n11 = 1 - S[0, 0], -S[0, 1], -S[1, 0], 1 - S[1, 1]
    return jnp.asarray([[(n00 * d - n01 * c) / det, (n01 * a - n00 * b) / det],
                        [(n10 * d - n11 * c) / det, (n11 * a - n10 * b) / det]])
