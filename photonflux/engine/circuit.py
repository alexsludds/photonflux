"""A circuit in the C engine.

:func:`from_circulax` reads a compiled circulax circuit: the same devices,
wiring and parameters, solved by the engine instead of JAX. Results match
circulax's (its BDF2 at the same step) to the Newton tolerance.
"""
from __future__ import annotations

import functools
import math
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .kinds import Kind, Model, Param
from .library import Library, library

__all__ = ["Circuit", "Group", "Source", "Run", "EngineError", "Unsupported",
           "from_circulax"]


class EngineError(RuntimeError):
    """The engine found no solution."""


class Unsupported(ValueError):
    """The circuit has a component the engine cannot take."""


@dataclass
class Group:
    """Devices of one kind: names, unknowns (devices, nu; -1 is ground) and
    parameters (devices, np)."""

    kind: Any
    names: list[str]
    at: np.ndarray
    p: np.ndarray
    waves: np.ndarray | None = None    # (devices, nw): the tables each one reads


@dataclass
class Source:
    """A waveform w(t) by its points, or fed from outside where t is None. It
    gives the equation ``row`` the offset -(k0 + k1 w(t)); with row -1, only
    devices read it."""

    name: str
    row: int
    t: np.ndarray | None
    v: np.ndarray | None
    k0: float = 0.0
    k1: float = 1.0
    period: float = 0.0      # repeats after this time (0: holds its last value)


@dataclass
class Run:
    """Saved unknowns of a transient: ``ts``, ``ys`` (times, saved ports),
    ``port(name)``; ``stats``. ``ok`` is False when a step did not converge."""

    ts: np.ndarray
    ys: np.ndarray
    columns: dict[str, tuple[int, int | None]]
    ok: bool
    stats: dict = field(default_factory=dict)

    def port(self, name: str) -> np.ndarray:
        re, im = self.columns[name]

        def column(k):
            return self.ys[:, k] if k >= 0 else np.zeros(len(self.ys))

        return column(re) if im is None else column(re) + 1j * column(im)


class Circuit:
    """Groups, extra linear entries and sources over ``n`` unknowns.

    ``ports`` maps a name to its (real, imaginary) unknowns: -1 where that part
    is always zero, and None for the imaginary part in a real circuit.
    """

    # of a circuit from circulax: which of its unknowns these are, of how many
    kept: np.ndarray | None = None
    total: int = 0

    def __init__(self, n: int, groups: list[Group], linear: tuple, offsets: np.ndarray,
                 sources: list[Source], ports: dict[str, tuple[int, int | None]],
                 lib: Library | None = None) -> None:
        self.n, self.groups, self.sources, self.ports = n, groups, sources, ports
        self.linear = tuple(np.asarray(a) for a in linear)
        self.offsets = np.asarray(offsets, float)
        self.lib = lib or library([g.kind for g in groups])
        self.params = (np.concatenate([g.p.reshape(-1) for g in groups])
                       if groups else np.zeros(0))
        self._where: dict[str, tuple[int, Param]] = {}
        at = 0
        for g in groups:
            for name in g.names:
                for p in g.kind.params:
                    self._where[f"{name}.{p.name}"] = at + p.at, p
                at += g.kind.np
        self._sources = {s.name: i for i, s in enumerate(sources)}
        reals = self.reals()
        self._points = self._lengths()
        self._handle = self.lib.call("pf_new", self.ints(), reals)
        self._close = weakref.finalize(self, self.lib.call, "pf_free", self._handle)

    # -- the image the C side reads ------------------------------------------
    def ints(self) -> np.ndarray:
        rows, cols, _, _ = self.linear
        head = [0, self.n, len(self.groups), len(rows), len(self.sources)]
        for g in self.groups:
            head += [self.lib.position(g.kind), len(g.names)]
        return np.concatenate(
            [np.array(head)] + [g.at.reshape(-1) for g in self.groups] + [rows, cols]
            + [np.array([s.row, 0 if s.t is None else len(s.t)]) for s in self.sources]
            + [g.waves.reshape(-1) for g in self.groups if g.waves is not None]
        ).astype(np.int32)

    def reals(self, params: np.ndarray | None = None) -> np.ndarray:
        _, _, g, c = self.linear
        out = [self.params if params is None else params, g, c, self.offsets]
        for s in self.sources:
            out += [np.array([s.k0, s.k1, s.period])]
            out += [] if s.t is None else [s.t, s.v]
        return np.ascontiguousarray(np.concatenate([*out, np.zeros(1)]), dtype=float)

    # -- parameters ----------------------------------------------------------
    def where(self, path: str) -> int:
        """Position in :attr:`params` of a scalar parameter ``"R1.R"``."""
        if path not in self._where:
            raise KeyError(f"no parameter {path!r}")
        at, p = self._where[path]
        if p.size != 1:
            raise ValueError(f"{path} is an array")
        return at

    def source(self, name: str) -> int:
        """Position in :attr:`sources` of the source ``name``."""
        if name not in self._sources:
            raise KeyError(f"no waveform source {name!r}")
        return self._sources[name]

    def place(self, path: str) -> int:
        """Position in :meth:`reals` of a parameter, or of a source's offset
        or gain (``"PAT1.offset"``)."""
        name, _, leaf = path.rpartition(".")
        if name in self._sources and leaf in ("offset", "gain"):
            at = len(self.params) + 2 * len(self.linear[0]) + self.n
            for s in self.sources[:self._sources[name]]:
                at += 3 + (0 if s.t is None else 2 * len(s.t))
            return at + (leaf == "gain")
        return self.where(path)

    def with_sources(self, sources: list[Source]) -> "Circuit":
        """The same circuit with its waveform sources (in the same order)
        exchanged."""
        out = Circuit(self.n, self.groups, self.linear, self.offsets, sources,
                      self.ports, self.lib)
        out.params[:] = self.params
        out.refresh()
        return out

    def update(self, values: dict[str, float]) -> None:
        """Change parameters in place (``"R1.R"``; a source's ``offset`` and
        ``gain`` too)."""
        for path, value in values.items():
            name, _, leaf = path.rpartition(".")
            if name in self._sources and leaf in ("offset", "gain", "scale"):
                self._level(self.sources[self._sources[name]], leaf, float(value))
            else:
                self.params[self.where(path)] = float(value)
        self.refresh()

    @staticmethod
    def _level(s: Source, leaf: str, value: float) -> None:
        if leaf == "offset":
            s.k0 = value
        elif leaf == "gain":
            s.k1 = value
        elif value != 1.0:
            raise ValueError("a source's scale is part of its offset and gain")

    def _lengths(self) -> list[tuple]:
        return [np.shape(a) for s in self.sources for a in (s.t, s.v)]

    def refresh(self) -> None:
        """Take up what was changed in :attr:`params` or :attr:`sources` (their
        values; a waveform must keep its number of points)."""
        if self._lengths() != self._points:
            raise ValueError("a waveform has another number of points: use with_sources()")
        self.lib.call("pf_params", self._handle, self.reals())

    # -- analyses ------------------------------------------------------------
    def _fed(self, feed: np.ndarray | None, name: str, *args: Any) -> Any:
        """Call the engine with the values of the fed waveforms (it reads them
        where they are, so only during the call)."""
        if feed is not None:
            feed = np.ascontiguousarray(feed, dtype=float)
        self.lib.call("pf_feed", self._handle, feed)
        try:
            return self.lib.call(name, self._handle, *args)
        finally:
            self.lib.call("pf_feed", self._handle, None)

    def dc(self, y0: np.ndarray | None = None, *, t: float = 0.0,
           feed: np.ndarray | None = None, max_steps: int = 300,
           tol: float = 1e-6) -> np.ndarray:
        """The operating point, by damped Newton from ``y0`` (zero); gmin
        stepping where that does not converge."""
        y = np.zeros(self.n + 1)
        if y0 is not None:
            y[:self.n] = y0
        if not self._fed(feed, "pf_dc", y, t, max_steps, tol):
            raise EngineError("no DC operating point found")
        return y[:self.n]

    def start(self, y0: np.ndarray, h: float, feed: np.ndarray | None = None,
              t0: float = 0.0) -> None:
        if not self._fed(feed, "pf_start", np.ascontiguousarray(y0, dtype=float), t0, h):
            raise EngineError("the circuit's matrix is singular")

    def steps(self, count: int, save: np.ndarray | None = None,
              feed: np.ndarray | None = None, out: np.ndarray | None = None) -> np.ndarray:
        """Take steps; the unknowns ``save`` (None: all) after each one taken,
        in ``out`` if given (rows of that many float64, one after the other)."""
        if save is not None:
            save = np.ascontiguousarray(save, dtype=np.int32)
        width = self.n if save is None else len(save)
        if out is None:
            out = np.empty((count, width))
        elif not (out.dtype == np.float64 and out.flags.c_contiguous and out.flags.writeable
                  and out.ndim == 2 and out.shape[0] >= count and out.shape[1] == width):
            raise ValueError(f"out must be {count} rows of {width} float64")
        return out[:self._fed(feed, "pf_run", count, save, width, out)]

    def state(self) -> np.ndarray:
        """Every unknown after the last step taken."""
        y = np.zeros(self.n + 1)
        self.lib.call("pf_state", self._handle, y, np.zeros(8, np.int64))
        return y[:self.n]

    def stats(self) -> dict[str, int]:
        y, counts = np.zeros(self.n + 1), np.zeros(8, np.int64)
        self.lib.call("pf_state", self._handle, y, counts)
        names = ("num_steps", "num_iterations", "num_factored", "num_orderings",
                 "num_tail", "num_fill")
        return {"num_unknowns": self.n, **dict(zip(names, map(int, counts)))}

    def saved(self, ports: list[str]) -> tuple[np.ndarray, dict]:
        """(unknowns to save, port -> its columns) for port names."""
        save: list[int] = []
        columns: dict[str, tuple[int, int | None]] = {}
        for name in ports:
            parts = []
            for k in self.ports[name]:
                if k is None or k < 0:
                    parts.append(k)
                else:
                    parts.append(len(save))
                    save.append(k)
            columns[name] = tuple(parts)
        return np.asarray(save, np.int32), columns

    def transient(self, *, t1: float, dt: float, ts: Any, ports: list[str],
                  y0: np.ndarray | None = None, block: int = 1024,
                  on_time: Callable[[float], None] | None = None) -> Run:
        """BDF2 from 0 to t1 at a uniform step <= dt, sampled at ``ts``.
        ``on_time(t)`` is called between blocks and may raise to stop."""
        n_steps = max(1, math.ceil(t1 / dt * (1 - 1e-9)))
        h = t1 / n_steps
        y0 = self.dc() if y0 is None else np.asarray(y0, float)
        save, columns = self.saved(ports)
        self.start(y0, h)
        ts = np.asarray(ts, float)
        k, w = sample(ts, h, n_steps)
        values = np.full((len(ts), len(save)), np.nan)
        last, done, ok = y0[save][None], 0, True
        while done < n_steps and ok:
            count = min(block, n_steps - done)
            got = self.steps(count, save)
            ok = len(got) == count
            rows = np.concatenate([last, got])
            a, b = np.searchsorted(k, [done + 1, done + len(got) + 1])
            j = k[a:b] - done
            values[a:b] = rows[j - 1] + w[a:b, None] * (rows[j] - rows[j - 1])
            last, done = rows[-1:], done + len(got)
            if on_time is not None:
                on_time(t1 if done == n_steps else done * h)
        ok = ok and bool(np.isfinite(last).all())
        return Run(ts, values, columns, ok, {**self.stats(), "dt": h})

    def backward(self, h: float, ys: np.ndarray, save: np.ndarray, g: np.ndarray,
                 t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Gradient of a function L of a transient's unknowns, by the adjoint.

        ``ys`` holds every unknown at the start ``t0`` (which must be the
        operating point) and after each step of length ``h``; ``g`` is dL/dy of
        the unknowns ``save`` at the same times. Returns dL/d(:attr:`params`),
        and dL/d(each source's value) at each of those times: of what it drives
        its equation with, k0 + k1 w(t). A transient cannot go on after it:
        start() again.
        """
        gp, gw = np.zeros(len(self.params) + 1), np.zeros((len(ys), len(self.sources)))
        self.lib.call("pf_back", self._handle, t0, h)
        if not self.lib.call("pf_backward", self._handle, len(ys) - 1, len(ys),
                             np.ascontiguousarray(ys, dtype=float),
                             np.asarray(save, np.int32), len(save),
                             np.ascontiguousarray(g, dtype=float), gp, gw):
            raise EngineError("the circuit's matrix is singular")
        return gp[:-1], gw

    def linearized(self, y: np.ndarray) -> tuple[np.ndarray, ...]:
        """(Ap, Ai, G, C): the small-signal matrices at y, by columns."""
        nnz = self.lib.call("pf_linear", self._handle, y, None, None, None, None)
        Ap, Ai = np.zeros(self.n + 1, np.int32), np.zeros(nnz, np.int32)
        G, C = np.zeros(nnz), np.zeros(nnz)
        self.lib.call("pf_linear", self._handle, np.ascontiguousarray(y, dtype=float),
                      Ap, Ai, G, C)
        return Ap, Ai, G, C

    def ac(self, y: np.ndarray, freqs: Any, rhs: np.ndarray,
           transposed: bool = False) -> np.ndarray:
        """x of (G + 2j pi f C) x = b, (freqs, right-hand sides, unknowns)."""
        freqs = np.ascontiguousarray(np.atleast_1d(freqs), dtype=float)
        rhs = np.ascontiguousarray(np.atleast_2d(rhs).astype(complex))
        out = np.empty((len(freqs), len(rhs), self.n), complex)
        done = self.lib.call("pf_ac", self.n, *self.linearized(y), len(freqs), freqs,
                             len(rhs), rhs.view(float), int(transposed), out.view(float))
        if done != len(freqs):
            raise EngineError(f"the circuit's matrix is singular at {freqs[done]:g} Hz")
        return out


def sample(ts: np.ndarray, h: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Each time's step (1-based, the one it lies in) and fraction along it."""
    x = ts / h
    k = np.clip(np.ceil(x - 1e-6), 1, n_steps).astype(int)
    return k, np.clip(x - (k - 1), 0.0, 1.0)


# ---------------------------------------------------------------------------
# from circulax
# ---------------------------------------------------------------------------

_MODELS: "weakref.WeakKeyDictionary[type, dict]" = weakref.WeakKeyDictionary()


@dataclass
class Devices:
    """The devices of one component as a compiled circuit holds them."""

    key: str
    component: type
    static: Any                      # (hashable) what else its equations depend on
    names: list[str]
    at: np.ndarray                   # their nets and states, (devices, nodes)
    leaves: list[tuple[str, Any]]    # parameters, each (devices, ...)
    model: Callable[[], Model]
    params: Any                      # the same by attribute


def _model(g: Devices, cplx: bool) -> Model:
    kept = _MODELS.setdefault(g.component, {})
    key = (cplx, g.static, tuple(np.shape(x)[1:] for _, x in g.leaves), g.at.shape[1])
    if key not in kept:
        kept[key] = g.model()
    return kept[key]


def _flat(leaves: list[tuple[str, Any]]) -> np.ndarray | None:
    """(devices, parameters): each device's leaves, complex ones re then im."""
    out = []
    for _, leaf in leaves:
        x = np.asarray(leaf)
        x = x.reshape(len(x), -1)
        out += [x.real, x.imag] if np.iscomplexobj(x) else [x]
    return np.concatenate(out, axis=1).astype(float) if out else None


def _devices(circuit: Any, params: dict[str, Any], tstep: float | None,
             tstop: float | None) -> list[Devices]:
    """The groups of a circulax circuit."""
    import jax
    import jax.numpy as jnp
    from circulax.solvers.assembly import _is_osdi
    from circulax.solvers.source_settings import waveform_groups

    arrays = {k: jnp.asarray(v) for k, v in params.items()}
    groups = circuit._for_analysis("tran")._with_param_values(arrays)
    if tstop is not None:
        groups = waveform_groups(groups, tstep=tstep, tstop=tstop)
    cplx, out = bool(circuit.solver.is_complex), []
    for key, g in groups.items():
        if _is_osdi(g):
            raise Unsupported("PDK transistors")
        if g.is_fdomain or g.has_delay:
            raise Unsupported("frequency-domain and delay components")
        leaves, tree = jax.tree.flatten(g.params)
        out.append(Devices(key, type(g.params), tree, sorted(g.index_map, key=g.index_map.get),
                           np.asarray(g.var_indices), [("", x) for x in leaves],
                           functools.partial(Model.of, g, cplx), g.params))
    return out


def from_circulax(circuit: Any, params: dict[str, Any] | None = None, *,
                  tstep: float | None = None, tstop: float | None = None) -> Circuit:
    """The engine's version of a compiled circulax circuit (or of one compiled
    without JAX, by :mod:`photonflux.nojax`).

    With ``tstep`` and ``tstop``, the version for a transient of that step and
    length (circulax's SPICE sources behave differently at DC); it has the same
    unknowns, in the same order, as the one without.
    """
    half, cplx = circuit.sys_size, bool(circuit.solver.is_complex)
    total = 2 * half if cplx else half
    own = getattr(circuit, "devices", None)
    groups = (own(params or {}) if own else
              _devices(circuit, params or {}, tstep, tstop))

    plain, tables = {}, []
    for g in groups:
        table = getattr(g.component, "_pf_table", None)
        if table is not None:
            tables.append((g.names, g.at, g.params, table))
        else:
            plain[g.key] = (_model(g, cplx), g.names,
                            np.concatenate([g.at, g.at + half], 1) if cplx else g.at,
                            _flat(g.leaves))

    # unknowns that are zero throughout: ground, and the imaginary part of
    # whatever nothing drives (an equation is numbered as its unknown)
    zero = np.zeros(total, bool)
    zero[half:] = True
    zero[[0, half] if cplx else [0]] = True
    ground = np.zeros(total, bool)
    ground[[0, half] if cplx else [0]] = True
    changed = cplx
    while changed:
        changed = False
        for model, _names, at, _p in plain.values():
            for row in at:
                off = frozenset(np.flatnonzero(zero[row]).tolist())
                quiet = model.quiet(off)
                for i in off:
                    if i not in quiet and not ground[row[i]]:
                        zero[row[i]] = False
                        changed = True
    used = np.zeros(total, bool)
    for _m, _names, at, _p in plain.values():
        used[at.reshape(-1)] = True
    for _names, at, _p, _t in tables:
        used[at.reshape(-1)] = True
    keep = used & ~zero
    new = np.full(total, -1)
    new[keep] = np.arange(keep.sum())
    n = int(keep.sum())

    out: list[Group] = []
    rows, cols, gs, cs = ([] for _ in range(4))
    offsets = np.zeros(n)
    sources: list[Source] = []
    known: dict[tuple, int] = {}
    for key, (model, names, at, p) in plain.items():
        masks: dict[tuple, list[int]] = {}
        for d, row in enumerate(at):
            # (a grounded unknown stays: its equation is dropped by number)
            live = tuple(i for i, a in enumerate(row) if keep[a] or ground[a] and a < half)
            masks.setdefault(live, []).append(d)
        for live, which in masks.items():
            kind: Kind = model.kind(live, key.split(":")[0][:40])
            own = new[at[np.ix_(which, live)]]
            if kind.linear and p is None:
                g, c, b = kind.stamps(np.zeros((len(which), 0)))
                for (i, j), v in zip(kind.g, g.T):
                    _entries(rows, cols, gs, cs, own[:, i], own[:, j], v, 0.0 * v)
                for (i, j), v in zip(kind.c, c.T):
                    _entries(rows, cols, gs, cs, own[:, i], own[:, j], 0.0 * v, v)
                for i, v in zip(kind.b, b.T):
                    on = own[:, i] >= 0
                    np.add.at(offsets, own[on, i], v[on])
                continue
            p = np.zeros((len(at), 0)) if p is None else p
            waves = None
            if kind.nw:
                waves = np.empty((len(which), kind.nw), int)
                for i, d in enumerate(which):
                    for j, (bank, row, dt) in enumerate(kind.waves(p[d])):
                        waves[i, j] = known.setdefault((id(bank), row, dt), len(known))
                        if waves[i, j] == len(sources):
                            v = np.asarray(bank[row], float)
                            sources.append(Source(f"{names[d]}~{j}", -1,
                                                  np.arange(len(v)) * dt, v))
            out.append(Group(kind, [names[d] for d in which], own, p[which], waves))
    for names, at, p, (t, v) in tables:
        scale, offset, gain = (np.broadcast_to(np.asarray(x, float), (len(names),))
                               for x in (p.scale, p.offset, p.gain))
        for d, name in enumerate(names):
            a, b, i = new[at[d]]
            one = np.ones(1)
            for r, c, x in ((a, i, 1), (b, i, -1), (i, a, 1), (i, b, -1)):
                _entries(rows, cols, gs, cs, np.array([r]), np.array([c]), x * one, 0 * one)
            sources.append(Source(name, int(i), np.asarray(t, float), np.asarray(v, float),
                                  float(scale[d] * offset[d]), float(scale[d] * gain[d])))
    linear = tuple(np.concatenate(a) if a else np.zeros(0, k)
                   for a, k in ((rows, int), (cols, int), (gs, float), (cs, float)))
    ports = {name: (int(new[k]), int(new[k + half]) if cplx else None)
             for name, k in circuit.port_map.items()}
    c = Circuit(n, out, linear, offsets, sources, ports)
    c.kept, c.total = np.flatnonzero(keep), total
    return c


def _entries(rows, cols, gs, cs, i, j, g, c) -> None:
    on = (i >= 0) & (j >= 0)
    rows.append(i[on])
    cols.append(j[on])
    gs.append(g[on])
    cs.append(c[on])
