"""``circulax.compile_circuit`` without JAX: the same nets, states and groups (in
another order), solved by the engine (:mod:`photonflux.engine`)."""
from __future__ import annotations

import functools
import itertools
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from ..native import Unavailable
from .arrays import Traced, _kind, _lift
from .components import CircuitComponent

__all__ = ["Circuit", "Group", "compile_circuit"]


class Group:
    """Devices of one component, at the same static parameters."""

    is_fdomain = has_delay = False

    def __init__(self, name: str, devices: dict[str, tuple[CircuitComponent, list[int]]]) -> None:
        made = [d for d, _ in devices.values()]
        self.name, self.cls = name, type(made[0])
        self.index_map = {n: i for i, n in enumerate(devices)}
        self.var_indices = np.array([at for _, at in devices.values()], int)
        self.static = {n: getattr(made[0], n) for n in self.cls.fields if n in self.cls.static}
        self.leaves = [(n, np.stack([getattr(d, n) for d in made]))
                       for n in self.cls.fields if n not in self.cls.static]
        self.params = SimpleNamespace(**self.static, **dict(self.leaves))

    def trace(self, w: Any, u: np.ndarray, t: np.ndarray, leaves: list, cplx: bool) -> list:
        """The nodes of f and of q for one device, given those of its unknowns
        (real, then imaginary parts), the time, and each parameter's (re, im)."""
        n = len(u) // 2 if cplx else len(u)
        y = Traced(w, u[:n], u[n:], "c") if cplx else Traced(w, u, None, "f")
        params = {name: Traced(w, *parts, _kind(x.dtype))
                  for (name, x), parts in zip(self.leaves, leaves)}
        out = []
        for part in self.cls._fast_physics(y, {**self.static, **params}, Traced(w, t, None, "f")):
            part = _lift(w, part).astype(complex if cplx else float)
            out.append(np.concatenate([part.re, part.im]) if cplx else part.re)
        return out


def _model(g: Group, leaves: list, cplx: bool) -> Any:
    from ..engine.kinds import Model

    try:
        return Model([(n, x[0]) for n, x in leaves], g.var_indices.shape[1], cplx,
                     functools.partial(g.trace, cplx=cplx))
    except Unavailable as exc:           # (with JAX, XLA would compile it)
        names = ", ".join(dict.fromkeys(n.partition("__")[0] for n in g.index_map))
        raise ValueError(f"{names}: {exc}. The browser version has no room for it; use fewer "
                         "segments or the desktop app") from None


class Circuit:
    """A compiled netlist, with what photonflux uses of circulax's."""

    def __init__(self, groups: dict[str, Group], sys_size: int, port_map: dict[str, int],
                 is_complex: bool, max_steps: int = 300) -> None:
        self.groups, self.sys_size, self.port_map = groups, sys_size, port_map
        self.solver = SimpleNamespace(is_complex=is_complex, g_leak=1e-9)
        self.max_steps = max_steps
        self.size = sys_size * (2 if is_complex else 1)
        self._made: dict[tuple, Any] = {}

    def _zero_guess(self) -> np.ndarray:
        return np.zeros(self.size)

    def _resolve_port_node(self, name: str) -> int:
        return self.port_map[name]

    def port(self, y: Any, name: str) -> np.ndarray:
        y, k = np.asarray(y), self.port_map[name]
        return y[..., k] + 1j * y[..., k + self.sys_size] if self.solver.is_complex else y[..., k]

    # -- solving -------------------------------------------------------------
    def devices(self, params: dict[str, Any]) -> list[Any]:
        """The groups for the engine, some parameters (``"R1.R"``) changed."""
        from ..engine.circuit import Devices

        changed: dict[str, dict] = {}
        for path, value in params.items():
            name, _, leaf = path.rpartition(".")
            changed.setdefault(name, {})[leaf] = value
        out, cplx = [], self.solver.is_complex
        for key, g in self.groups.items():
            values = dict(g.leaves)
            for name in changed.keys() & g.index_map.keys():
                for leaf, value in changed.pop(name).items():
                    if leaf not in values:
                        raise KeyError(f"{name} has no parameter {leaf!r}")
                    x = values[leaf].astype(np.result_type(values[leaf], np.asarray(value)))
                    x[g.index_map[name]] = value
                    values[leaf] = x
            leaves = list(values.items())
            out.append(Devices(
                key, g.cls, tuple(g.static.items()), list(g.index_map), g.var_indices, leaves,
                functools.partial(_model, g, leaves, cplx),
                SimpleNamespace(**g.static, **values)))
        if changed:
            raise KeyError(f"no instance {next(iter(changed))!r}")
        return out

    def engine(self, params: dict[str, Any] | None = None) -> Any:
        """The engine's circuit at these parameters. (One of its transients at a
        time, so do not solve one circuit from several threads.)"""
        from ..engine import from_circulax

        key = tuple(sorted((k, float(v)) for k, v in (params or {}).items()))
        if key not in self._made:
            self._made[key] = from_circulax(self, params)
            if len(self._made) > 4:
                self._made.pop(next(iter(self._made)))
        return self._made[key]

    def _full(self, c: Any, y: np.ndarray) -> np.ndarray:
        out = np.zeros((*y.shape[:-1], self.size))
        out[..., c.kept] = y
        return out

    def dc(self, y_guess: Any = None, *, params: dict[str, Any] | None = None) -> np.ndarray:
        """The operating point, or one for each value where parameters are arrays."""
        params = {k: np.asarray(v, float) for k, v in (params or {}).items()}
        y0 = self._zero_guess() if y_guess is None else np.asarray(y_guess, float)
        sizes = {len(v) for v in params.values() if v.ndim}
        if not sizes:
            c = self.engine(params)
            return self._full(c, c.dc(y0[c.kept], max_steps=self.max_steps))
        if len(sizes) > 1:
            raise ValueError("swept parameters of different lengths")
        rows, c = [], None
        for i in range(sizes.pop()):
            at = {k: float(v[i] if v.ndim else v) for k, v in params.items()}
            if c is None:
                from ..engine import from_circulax

                c = from_circulax(self, at)       # (its own: the values change)
            else:
                c.update(at)
            rows.append(c.dc(y0[c.kept], max_steps=self.max_steps))
        return self._full(c, np.stack(rows))

    def transient(self, *, t1: float, dt: float, y0: Any, ts: Any,
                  ports: list[str] | None = None, params: dict[str, Any] | None = None,
                  on_time: Callable[[float], None] | None = None) -> Any:
        """:func:`photonflux.fixedstep.transient` of this circuit."""
        c = self.engine(params)
        run = c.transient(t1=t1, dt=dt, ts=ts, ports=list(c.ports) if ports is None else ports,
                          y0=np.asarray(y0, float)[c.kept], on_time=on_time)
        run.result = "" if run.ok else "a time step did not converge"
        if ports is None:
            run.ys = self._every(run)
        return run

    def _every(self, run: Any) -> np.ndarray:
        """Every unknown of a run that saved all ports."""
        out = np.zeros((len(run.ts), self.size))
        for name, k in self.port_map.items():
            v = run.port(name)
            out[:, k] = v.real
            if self.solver.is_complex:
                out[:, k + self.sys_size] = v.imag
        return out

    def linearized(self, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """The small-signal matrices G and C at ``y`` (1 on G's diagonal for what
        the engine leaves out: ground, and imaginary parts that stay zero)."""
        c = self.engine()
        Ap, Ai, g, q = c.linearized(np.asarray(y, float)[c.kept])
        G, C = np.zeros((2, self.size, self.size))
        cols = c.kept[np.repeat(np.arange(c.n), np.diff(Ap))]
        np.add.at(G, (c.kept[Ai], cols), g)
        np.add.at(C, (c.kept[Ai], cols), q)
        rest = np.setdiff1d(np.arange(self.size), c.kept)
        G[rest, rest] = 1.0
        return G, C


def _nets(net: dict) -> tuple[dict, dict[str, int], int]:
    """The instances that anything connects to a port, the net of each
    ``"instance,pin"`` and port, and how many nets there are (0 is ground)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pins, joined = {}, dict.fromkeys(net.get("ports", {}).values())
    pairs = [(a, b) for a, to in net.get("connections", {}).items()
             for b in ([to] if isinstance(to, str) else to)]
    # which instances hang together
    for a, b in pairs:
        parent[find(a.split(",")[0])] = find(b.split(",")[0])
    live = {find(a.split(",")[0]) for a in joined}
    instances = {k: v for k, v in net["instances"].items() if not live or find(k) in live}
    pairs = [(a, b) for a, b in pairs if a.split(",")[0] in instances]
    # and which pins
    parent.clear()
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for a in joined:
        find(a)
    members: dict[str, list[str]] = {}
    for a in list(parent):
        members.setdefault(find(a), []).append(a)
    names: dict[str, list[str]] = {}
    for port, a in net.get("ports", {}).items():
        names.setdefault(find(a), []).append(port)
    count = itertools.count(1)
    for root, on in members.items():
        ground = any(a.startswith("GND,") or instances[a.split(",")[0]]["component"] == "ground"
                     for a in on)
        k = 0 if ground else next(count)
        for a in (*on, *names.get(root, ())):
            pins[a] = k
    return instances, pins, next(count)


def compile_circuit(net: dict, models: dict[str, Any], *, is_complex: bool = False,
                    max_steps: int = 300, **_: Any) -> Circuit:
    instances, at, size = _nets(net)
    batches: dict[tuple, dict] = {}
    for name, inst in instances.items():
        kind = inst["component"]
        if kind == "ground" or name == "GND":
            continue
        if kind not in models:
            raise ValueError(f"Model '{kind}' not found for '{name}'")
        cls = models[kind]
        device = cls(**{k: v for k, v in (inst.get("settings") or {}).items()
                        if v is not None and k in cls.fields})
        for port in cls.ports:
            if f"{name},{port}" not in at:
                raise ValueError(f"Port '{port}' on '{name}' is unconnected.")
        static = tuple(getattr(device, n) for n in cls.fields if n in cls.static)
        batches.setdefault((kind, static), {})[name] = device
    kinds = [kind for kind, _ in batches]
    groups, seen = {}, dict.fromkeys(kinds, 0)
    for (kind, _), devices in batches.items():
        key = f"{kind}_{seen[kind]}" if kinds.count(kind) > 1 else kind
        seen[kind] += 1
        placed = {}
        for name, device in devices.items():
            for state in device.states:
                at[f"{name},{state}"] = size
                size += 1
            placed[name] = device, [at[f"{name},{p}"] for p in (*device.ports, *device.states)]
        groups[key] = Group(key, placed)
    return Circuit(groups, size, at, is_complex, max_steps)
