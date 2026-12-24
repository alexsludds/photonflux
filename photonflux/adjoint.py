"""Operating points and transients of an engine circuit, with derivatives.

An :class:`Adjoint` solves an engine circuit whose parameters and waveforms may
be :class:`photonflux.tape.Var`. Its result is then one too, and
:func:`photonflux.tape.gradient` goes back through the solve: one pass backwards
in time gives the derivative by every parameter, however many there are::

    run = Adjoint(from_circulax(circuit, tstep=h, tstop=t1))
    save, columns = run.engine.saved(["thru"])
    kappa = Var(0.2)
    y = run.transient({run.engine.where("RM1.kappa1"): kappa}, {}, t1=t1, steps=n, save=save)
    d, = gradient(mean(y[:, 0] ** 2), [kappa])

The derivatives are those of the discrete solution, not of the differential
equation: they match finite differences at any time step. Several threads may ask
for gradients of one result at once.
"""
from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np

from .engine.circuit import Circuit, EngineError, Source
from .tape import Var, value

__all__ = ["Adjoint"]

IN_MEMORY = 1 << 30        # bytes of solution kept in memory; beyond, in a file


class Adjoint:
    """Solves ``engine`` for given parameters: {position in its ``params``:
    value}, the others stay as they are. Waveforms are {position in its
    ``sources``: its value at every step}, instead of the circuit's own.

    ``start`` is where Newton looks for the operating point; after
    :meth:`keep`, it looks near the last one found."""

    def __init__(self, engine: Circuit, *, start: np.ndarray | None = None,
                 workers: int = 1) -> None:
        self.engine, self.start, self.workers = engine, start, workers
        self.base = engine.params.copy()
        self.driven = [k for k, s in enumerate(engine.sources) if s.row >= 0]
        self._sources = [s if s.row < 0 else Source(s.name, s.row, None, None)
                         for s in engine.sources]
        self._idle: list[Circuit] = []           # copies of the circuit no thread uses now
        self._pool = ThreadPoolExecutor(workers) if workers > 1 else None
        self._kept: dict[Any, np.ndarray] = {}
        self._last: dict[Any, np.ndarray] = {}

    def keep(self) -> None:
        """Start the next runs from the operating points of the last one."""
        self._kept.update(self._last)

    def waveform(self, k: int, t: np.ndarray) -> np.ndarray:
        """What source ``k`` of the circuit drives its equation with at times t."""
        s = self.engine.sources[k]
        if s.period > 0.0:
            t = t - s.period * np.floor(t / s.period)
        return s.k0 + s.k1 * np.interp(t, s.t, s.v)

    @contextmanager
    def _circuit(self, params: np.ndarray) -> Iterator[Circuit]:
        """A copy of the circuit with these parameters, for this thread alone
        (dropped if anything goes wrong with it)."""
        try:
            c = self._idle.pop()
        except IndexError:
            c = self.engine.with_sources(self._sources)
        c.params[:] = params
        c.refresh()
        yield c
        self._idle.append(c)

    def _params(self, params: dict[int, Any]) -> np.ndarray:
        out = self.base.copy()
        for at, v in params.items():
            out[at] = float(value(v))
        return out

    def _run(self, work: Callable, count: int) -> list:
        """work(0), work(1)...: in threads (the engine's C lets others run)."""
        if count == 1 or self._pool is None:
            return [work(k) for k in range(count)]
        return list(self._pool.map(work, range(count)))

    # -- transient -----------------------------------------------------------
    def transient(self, params: dict[int, Any], drives: dict[int, Any], *, t1: float,
                  steps: int, save: np.ndarray, parts: int = 1, warm: int = 0) -> Any:
        """The unknowns ``save`` at 0, h, 2h ... t1, a row each (h = t1 / steps;
        the engine's BDF2, from the operating point at 0).

        With ``parts``, as many runs side by side, each from the operating point
        ``warm`` steps ahead of its part: the same for a circuit that forgets its
        past in that time, and faster on a machine with several cores."""
        h, n = t1 / steps, self.engine.n
        now = self._params(params)
        t = np.arange(steps + 1) * h
        feed = np.stack([value(drives[k]) if k in drives else self.waveform(k, t)
                         for k in self.driven], 1) if self.driven else np.zeros((steps + 1, 0))
        ends = np.round(np.linspace(0, steps, parts + 1)).astype(int)
        spans = [(max(0, a - warm) if k else 0, a, b)
                 for k, (a, b) in enumerate(zip(ends[:-1], ends[1:]))]
        room = _room([(b - a + 1, n) for a, _, b in spans])
        out = np.empty((steps + 1, len(save)))

        def forward(k: int) -> None:
            first, a, b = spans[k]
            ys, w = room[k], feed[first:b + 1]
            guess = self._kept.get(k, self._kept.get(0, self.start))
            with self._circuit(now) as c:
                ys[0] = c.dc(guess, t=first * h, feed=w[:1], tol=1e-9)
                c.start(ys[0], h, w[:1], t0=first * h)
                if len(c.steps(b - first, None, w[1:], ys[1:])) < b - first:
                    raise EngineError("a time step did not converge")
            self._last[k] = np.array(ys[0])
            own = a + (k > 0)                    # (step a is the part before's)
            out[own:b + 1] = ys[own - first:, save]

        self._run(forward, parts)
        wanted = [(k, v, True) for k, v in params.items() if isinstance(v, Var)] \
            + [(k, v, False) for k, v in drives.items() if isinstance(v, Var)]
        if not wanted:
            return out

        def back(g: np.ndarray) -> list:
            def backward(k: int) -> tuple:
                first, a, b = spans[k]
                own = a + (k > 0)
                part = np.zeros((b - first + 1, len(save)))
                part[own - first:] = g[own:b + 1]
                with self._circuit(now) as c:
                    return c.backward(h, room[k], save, part, first * h)

            by_param, by_drive = np.zeros(len(now)), np.zeros((steps + 1, len(self._sources)))
            for (first, _, b), (gp, gw) in zip(spans, self._run(backward, parts)):
                by_param += gp
                by_drive[first:b + 1] += gw
            return [by_param[k] if is_p else by_drive[:, k] for k, _, is_p in wanted]

        return Var(out, [v for _, v, _ in wanted], back)

    # -- operating points ----------------------------------------------------
    def points(self, params: dict[int, Any], drives: dict[int, Any], *, count: int,
               save: np.ndarray, starts: np.ndarray | None = None) -> Any:
        """The unknowns ``save`` at ``count`` operating points, a row each. A
        parameter or drive is one value for all of them, or an array of one each;
        so is ``starts``, where Newton starts (or, after :meth:`keep`, None: at
        the points kept)."""
        now = self.base.copy()
        given = [(k, np.broadcast_to(value(v), (count,))) for k, v in params.items()]
        feed = np.ascontiguousarray(np.stack(
            [np.broadcast_to(value(drives[k]) if k in drives else
                             self.waveform(k, np.zeros(1)), (count,)) for k in self.driven],
            1)) if self.driven else np.zeros((count, 0))
        if starts is None:
            starts = self._kept.get("points", self.start)
        ys = np.empty((count, self.engine.n))

        def at(i: int) -> np.ndarray:
            p = now.copy()
            for k, v in given:
                p[k] = v[i]
            return p

        for i in range(count):
            guess = starts if starts is None or starts.ndim == 1 else starts[i]
            with self._circuit(at(i)) as c:
                ys[i] = c.dc(guess, feed=feed[i:i + 1], tol=1e-9)
        self._last["points"] = ys
        wanted = [(k, v, True) for k, v in params.items() if isinstance(v, Var)] \
            + [(k, v, False) for k, v in drives.items() if isinstance(v, Var)]
        if not wanted:
            return ys[:, save]

        def back(g: np.ndarray) -> list:
            grads = [np.zeros(count) for _ in wanted]    # (summed for single values)
            for i in np.flatnonzero(np.any(g != 0.0, axis=1)):
                with self._circuit(at(i)) as c:
                    gp, gw = c.backward(1.0, ys[i:i + 1], save, g[i:i + 1])
                for d, (k, _, is_p) in zip(grads, wanted):
                    d[i] = gp[k] if is_p else gw[0, k]
            return grads

        return Var(ys[:, save], [v for _, v, _ in wanted], back)


def _room(shapes: list[tuple[int, int]]) -> list[np.ndarray]:
    """Uninitialised arrays; in a temporary file when they are large."""
    sizes = [a * b for a, b in shapes]
    if 8 * sum(sizes) <= IN_MEMORY:
        return [np.empty(s) for s in shapes]
    whole = np.memmap(tempfile.TemporaryFile(), float, "w+", shape=(sum(sizes),))
    ends = np.cumsum([0, *sizes])
    return [np.asarray(whole[a:b]).reshape(s) for a, b, s in zip(ends, ends[1:], shapes)]
