"""Fast fixed-step BDF2 for circulax circuits.

:func:`photonflux.solvers.bdf2_reuse_solver` runs inside circulax's general
time loop: every Newton iteration re-evaluates every device (a fiber's 27
linear states, each resistor) and solves for every unknown. This module
integrates the same equations with the same formula, using what a fixed step
makes constant.

:func:`photonflux.dependence.dependence` finds, for each device equation, the
unknowns it is nonlinear in. The affine rest is one linear system ``G y +
C dy/dt + b(t)``; what remains are currents ``f(z)`` and charges ``q(z)`` of a
few unknowns ``z``. A BDF2 step then reads

    M y = C (2 y_n - y_{n-1} / 2) / h - b(t) - [f(z) + (3/2 q(z) - ...) / h]

with ``M = G + 3/2 C / h`` the same at every step. Its inverse (taken with the
devices linearised at the operating point added in, so it exists) is applied
on paper once, which leaves

* a linear recursion for the charges ``x = C y`` (only rows that store any),
* the values ``z0`` the unknowns z would have without the devices' nonlinear
  terms, from the same product,
* a small system ``z = z0 - P n(z)``, the only thing iterated on.

That system is solved by a chord iteration whose matrix is corrected by a
Broyden update per iteration and rebuilt (full Newton) when it stops
contracting well. Convergence is held 1000 times tighter than circulax's
transient Newton.

The unknowns that are not iterated on follow from z, with an error the
linearisation inside M amplifies once the devices have moved far from it (a
diode that turns on, a square root leaving zero). That gain is measured at
every step; when it gets large the elimination is redone around the present
state, between two calls of the block.

Source waveforms are tabulated a block of steps at a time, vectorised. The
compiled unit is one block, called from Python, so run length, step size and
save count are plain numbers: changing them compiles nothing, and progress and
Stop are handled between blocks. The block exists twice: as generated C
(:mod:`photonflux.native`, several times faster) where a compiler is available
and the devices allow it, and in JAX (``_Program._block``) everywhere else.
"""
from __future__ import annotations

import functools
import math
import threading
import warnings
from collections import OrderedDict
from typing import Any, Callable

import numpy as np

from . import native
from .dependence import dependence
from .repack import evaluate
from .solvers import enable_compile_cache

__all__ = ["FixedStepResult", "Unsupported", "supported", "transient"]

BLOCK = 1024           # steps per compiled call
MAX_RATE = 0.5         # slowest contraction before the matrix is rebuilt
TIGHT = 1e-3           # convergence, in units of circulax's scaled norm
CHORD_MAX = 12
MEMORY = 16            # Broyden corrections held before they are folded in
ATOL = RTOL = 1e-5     # circulax's transient Newton tolerances
MAX_REBUILDS = 50      # in one block of C, which leaves them to Python
SPILL = 1e-2           # allowed error of the other unknowns, same units
MAX_GAIN = 1e3         # their error per error of z before re-eliminating


RUNNING, STALE, FAILED = range(3)      # status of a block


class Unsupported(ValueError):
    """The circuit needs the general solver (see :func:`supported`)."""


def _is_osdi(group: Any) -> bool:
    from circulax.solvers.assembly import _is_osdi as is_osdi

    return is_osdi(group)


@functools.cache
def _loop_options() -> dict:
    """XLA options for the block. It runs thousands of tiny kernels in nested
    loops, where copying loop state and scheduling for thread-level
    concurrency cost as much as the arithmetic (30-40 % of a step)."""
    import jax

    options = {"xla_cpu_copy_insertion_use_region_analysis": True,
               "xla_cpu_enable_concurrency_optimized_scheduler": False}
    try:
        jax.jit(lambda x: x + 1.0, compiler_options=options)(0.0)
    except Exception:              # an XLA without them: only slower
        return {}
    return options


def supported(circuit: Any) -> bool:
    """Whether :func:`transient` can integrate this circuit (dense solver, no
    frequency-domain or history-delay components)."""
    if hasattr(circuit, "engine"):           # one compiled by photonflux.nojax
        return True
    from circulax.solvers.linear import DenseSolver

    return isinstance(circuit.solver, DenseSolver) and not any(
        getattr(g, "is_fdomain", False) or getattr(g, "has_delay", False)
        for g in circuit.groups.values())


class _Split:
    """One component group, split into linear and nonlinear equations.

    A device's unknowns and equations are real vectors of ``width`` entries
    (real parts, then imaginary parts in a complex circuit). ``rows`` are the
    equations with a nonlinear current or charge, ``f`` and ``q`` which of
    those have which, ``inputs`` the unknowns they are nonlinear in, and
    ``timed`` the linear equations with a time-varying offset.
    """

    def __init__(self, group: Any, cplx: bool) -> None:
        import jax

        self.cplx, self.osdi = cplx, _is_osdi(group)
        self.width = group.var_indices.shape[1] * (
            2 if cplx and not self.osdi else 1)
        if self.osdi:
            self.rows = self.inputs = np.arange(self.width)
            self.f = self.q = np.ones(self.width, bool)
            self.timed = np.zeros(0, int)
            return
        one = jax.tree.map(lambda x: x[0], group.params)
        (fa, fo), (qa, qo) = dependence(
            lambda v, t, p: self.local(group, v, p, t), self.width, one)
        f = fo[:, :-1].any(1)
        q = qo[:, :-1].any(1) | (qa | qo)[:, -1]
        self.rows = np.flatnonzero(f | q)
        self.f, self.q = f[self.rows], q[self.rows]
        self.inputs = np.flatnonzero(fo[f, :-1].any(0) | qo[q, :-1].any(0))
        self.timed = np.flatnonzero(~f & (fa | fo)[:, -1])

    def local(self, group, v, p, t):
        """One device's (f, q)."""
        import jax
        import jax.numpy as jnp

        if not self.cplx:
            return group.physics_func(y=v, args=p, t=t)
        w = v.shape[0] // 2
        f, q = group.physics_func(y=jax.lax.complex(v[:w], v[w:]), args=p, t=t)
        return (jnp.concatenate([f.real, f.imag]),
                jnp.concatenate([q.real, q.imag]))

    def stamps(self, group):
        """(dF/dv, dQ/dv, F(0)) of every device's linear part, from unit
        evaluations (exact, whatever the model's own derivative rules)."""
        import jax
        import jax.numpy as jnp

        w = self.width
        keep = np.ones((2, w, w))
        keep[0][np.ix_(self.rows[self.f], self.inputs)] = 0.0
        keep[1][np.ix_(self.rows[self.q], self.inputs)] = 0.0
        offset = np.ones(w)
        offset[self.rows[self.f]] = offset[self.timed] = 0.0

        def device(p):
            f0, q0 = self.local(group, jnp.zeros(w), p, 0.0)
            f, q = jax.vmap(lambda e: self.local(group, e, p, 0.0))(jnp.eye(w))
            return ((f - f0).T * keep[0], (q - q0).T * keep[1], f0 * offset)

        return jax.vmap(device, axis_size=len(group.var_indices))(group.params)

    def offsets(self, group, t):
        """Offsets of the ``timed`` equations, flat."""
        import jax
        import jax.numpy as jnp

        return jax.vmap(
            lambda p: self.local(group, jnp.zeros(self.width), p, t)[0][self.timed],
            axis_size=len(group.var_indices))(group.params).reshape(-1)

    def _reduced(self, group, u, p, t):
        """(f, q) of ``rows`` given ``inputs``, zero where linear."""
        import jax.numpy as jnp

        def device(u, p, t):
            # the other unknowns are zero: this is the nonlinear part alone
            at = np.full(self.width, len(self.inputs))
            at[self.inputs] = np.arange(len(self.inputs))
            padded = jnp.concatenate([u, jnp.zeros(1)])
            v = jnp.concatenate([padded[i:i + 1] for i in at])
            return self.local(group, v, p, t)

        parts = evaluate(device, (u, p, t),
                         [self.rows[self.f], self.rows[self.q]])
        return tuple(x if on.all() else
                     jnp.zeros(len(self.rows)).at[np.flatnonzero(on)].set(x)
                     for x, on in zip(parts, (self.f, self.q)))

    def nonlinear(self, group, z, where, y, t):
        """Flat (f, q) of every device: ``where`` are their inputs in z (or,
        for OSDI models, y is the whole vector of node voltages)."""
        import jax

        if self.osdi:
            from circulax.solvers.assembly import _assemble_osdi_group

            f, q, _ = _assemble_osdi_group(y, group, alpha=1.0, dt=1.0,
                                           residual_only=True)
        else:
            f, q = jax.vmap(lambda u, p: self._reduced(group, u, p, t))(
                z[where], group.params)
        return f.reshape(-1), q.reshape(-1)

    def slope(self, group, z, where, y, t, h):
        """df/du + 3/2 dq/du / h, (devices, rows, inputs)."""
        import jax

        if self.osdi:
            return self._osdi_slope(group, y, h)

        def total(u, p):
            f, q = self._reduced(group, u, p, t)
            return f + 1.5 / h * q

        return jax.vmap(jax.jacfwd(total))(z[where], group.params)

    def _osdi_slope(self, group, y, h):
        import jax.numpy as jnp
        from circulax.osdi_topology import ReducedOsdiGroup
        from circulax.solvers.assembly import _assemble_osdi_group

        J = _assemble_osdi_group(y, group, alpha=1.5, dt=h)[2]
        n, w = group.var_indices.shape
        if isinstance(group, ReducedOsdiGroup):
            J = jnp.zeros(n * w * w).at[group.jac_take].set(J)
        return J.reshape(n, w, w)


# ---------------------------------------------------------------------------
# compiled programs, one set per circuit structure
# ---------------------------------------------------------------------------

class _Program:
    """The jitted pieces for one circuit structure (its static pytree)."""

    def __init__(self, groups: dict, cplx: bool) -> None:
        import equinox as eqx
        import jax

        self.cplx = cplx
        self.split = {k: _Split(groups[k], cplx) for k in sorted(groups)}
        self.linear = [k for k, s in self.split.items() if not s.osdi]
        self.timed = [k for k, s in self.split.items() if len(s.timed)]
        self.other = [k for k, s in self.split.items() if len(s.rows)]
        self.osdi = any(s.osdi for s in self.split.values())
        _, static = eqx.partition(groups, eqx.is_array)

        def bind(fn, **options):
            return jax.jit(lambda dyn, *a: fn(eqx.combine(dyn, static), *a),
                           compiler_options=options or None)

        self.stamps = bind(lambda groups: {
            k: self.split[k].stamps(groups[k]) for k in self.linear})
        self.table = bind(self._table)
        self.devices = bind(self._devices)
        self.slopes = bind(self._slopes)
        self.block = bind(self._block, **_loop_options())
        self.kernels: dict[tuple, native.Kernel | None] = {}

    def kernel(self, groups: dict, nx: int, nz: int) -> native.Kernel | None:
        """The block in C, or None where only the JAX one will do."""
        from circulax.solvers.linear import DAMPING_EPS, DAMPING_FACTOR

        ns = sum(len(self.split[k].timed) * len(groups[k].var_indices)
                 for k in self.timed)
        # (the C has the number of devices written into it)
        key = nx, nz, ns, *(len(groups[k].var_indices) for k in self.other)
        with _LOCK:
            if key not in self.kernels:
                try:
                    self.kernels[key] = native.Kernel(
                        self.other, self.split, groups,
                        {"nx": nx, "nz": nz, "ns": ns, "memory": MEMORY},
                        {"tight": TIGHT, "spill": SPILL, "max_gain": MAX_GAIN,
                         "max_rate": MAX_RATE, "chord_max": CHORD_MAX,
                         "atol": ATOL, "rtol": RTOL, "damping": DAMPING_FACTOR,
                         "damping_eps": DAMPING_EPS})
                except native.Unavailable:
                    self.kernels[key] = None
                except Exception as e:     # a model the translation trips over
                    warnings.warn(f"no C version of this circuit: {e!r}",
                                  stacklevel=2)
                    self.kernels[key] = None
            return self.kernels[key]

    def _table(self, groups, times):
        """Offsets of the time-varying linear equations: (steps, entries)."""
        import jax
        import jax.numpy as jnp

        return jax.vmap(lambda t: jnp.concatenate(
            [self.split[k].offsets(groups[k], t) for k in self.timed]
            or [jnp.zeros(0)]))(times)

    def _nodes(self, z, spread):
        """Every node's voltage, for OSDI models (0 where they do not look)."""
        import jax.numpy as jnp

        return jnp.append(z, 0.0)[spread] if self.osdi else None

    def _devices(self, groups, z, t, ix):
        """Flat f and q of the nonlinear equations."""
        import jax.numpy as jnp

        y = self._nodes(z, ix["spread"])
        out = [self.split[k].nonlinear(groups[k], z, ix["where"][k], y, t)
               for k in self.other] or [(jnp.zeros(0), jnp.zeros(0))]
        return tuple(jnp.concatenate(part) for part in zip(*out))

    def _slopes(self, groups, z, t, h, ix):
        """Their derivative d(f + 3/2 q / h)/dz: (entries, z)."""
        import jax.numpy as jnp

        y, nz = self._nodes(z, ix["spread"]), z.shape[0]
        out = [jnp.zeros((0, nz))]
        for k in self.other:
            where = ix["where"][k]
            J = self.split[k].slope(groups[k], z, where, y, t, h)
            n, r, _ = J.shape
            out.append(jnp.zeros((n, r, nz)).at[
                jnp.arange(n)[:, None, None], jnp.arange(r)[:, None],
                where[:, None, :]].add(J).reshape(n * r, nz))
        return jnp.concatenate(out)

    def _block(self, groups, carry, times, h, src, count, newton_max, ix):
        """Up to BLOCK steps: (steps taken, carry, status, saved unknowns,
        counters, z at which to eliminate anew if the status is STALE)."""
        import jax
        import jax.numpy as jnp
        from circulax.solvers.linear import DAMPING_EPS, DAMPING_FACTOR

        nx, nz = ix["nx"].shape[0], ix["port"].shape[0]
        ns = ix["from_x"].shape[0] - nx - nz
        steps = src @ ix["from_src"].T + ix["constant"]   # (steps, x|z|save)
        out0 = jnp.zeros((times.shape[0], ns))

        if not self.other:
            def linear(c, step):
                (x, x1), (i, b) = c, step
                new = ix["from_x"] @ (2.0 * x - 0.5 * x1) + b
                on = i < count
                return (jnp.where(on, new[:nx], x), jnp.where(on, x, x1)), new[nx:]

            state = carry[0]
            xs, out = jax.lax.scan(linear, state[:2],
                                   (jnp.arange(times.shape[0]), steps))
            return (count, ((*xs, *state[2:]), *carry[1:]), jnp.asarray(RUNNING),
                    out, jnp.zeros(2, int), state[2])

        def currents(z, qh, t):
            """[n; z] and the charges q."""
            f, q = self._devices(groups, z, t, ix)
            return jnp.concatenate([f + (1.5 * q + qh) / h, z]), q

        def update(z, delta):
            """circulax's damped Newton update and scaled convergence norm."""
            big = jnp.max(jnp.abs(delta))
            new = z + delta * jnp.minimum(1.0, DAMPING_FACTOR / (big + DAMPING_EPS))
            return new, jnp.max(jnp.abs(new - z) / (ATOL + RTOL * jnp.abs(new)))

        zero, no = jnp.zeros(nz), jnp.asarray(False)
        blank = jnp.zeros((MEMORY + 1, nz))

        def chord(z, B, mem, gain, z0, qh, t):
            """Broyden's iteration with the matrix (I + U'V) B, until an
            update is too small to matter: (iterations, z, [n; z], q,
            corrections, gain, converged), n and q taken where that update
            starts."""
            def body(c):
                k, z, prev, sent, taken, (U, V, m), n1, _q, gain, *_ = c
                n, q = currents(z, qh, t)
                # one measurement a step, at its second iteration
                gain = jax.lax.cond(
                    k == 1, lambda: jnp.maximum(
                        spill(n - n1, prev), 0.5 * gain), lambda: gain)
                d = B @ (z0 - ix["port"] @ n)
                d = d + (V @ d) @ U
                # the last update, ``taken``, changed the mismatch by what the
                # matrix maps to ``moved``: correct it to map to ``taken``
                moved = sent - d
                row = taken / (1.0 + jnp.abs(z)) ** 2       # scaled product
                along = row @ moved
                good = (along > 0.1 * (row @ taken)) & (m < MEMORY)
                u = jnp.where(good, (taken - moved) / jnp.where(good, along, 1.0),
                              0.0)
                # (written in place; a zero u, or the spare last row once the
                # memory is full, changes nothing)
                v = row + (U @ row) @ V
                mem = U.at[m].set(u), V.at[m].set(v), m + good
                d = d + u * (row @ d)
                new, err = update(z, d)
                done = (err < TIGHT) & (err * gain < SPILL)
                bad = ~done & ((k > 0) & ~(err <= MAX_RATE * prev)
                               | (k + 1 >= CHORD_MAX)) | (gain > MAX_GAIN)
                return (k + 1, new, err, d, new - z, mem, n, q, gain,
                        done & ~bad, bad)

            q = jnp.zeros(ix["port"].shape[1] - nz)
            k, z, _, _, _, mem, n, q, gain, done, _ = jax.lax.while_loop(
                lambda c: ~c[9] & ~c[10], body,
                (0, z, jnp.asarray(jnp.inf), zero, zero, mem,
                 jnp.zeros(ix["port"].shape[1]), q, gain, no, no))
            return k, z, n, q, mem, gain, done

        def newton(z, z0, qh, t):
            """Full Newton: (z, [n; z], q, inverse of its matrix, gain,
            converged)."""
            def body(c):
                k, z, *_ = c
                n, q = currents(z, qh, t)
                S = self._slopes(groups, z, t, h, ix)
                J = ix["port"][:, -nz:] + ix["port"][:, :-nz] @ S
                new, err = update(z, jnp.linalg.solve(J, z0 - ix["port"] @ n))
                # the most any change of z within tolerance does to the rest
                rest = ix["rest"][:, -nz:] + ix["rest"][:, :-nz] @ S
                gain = jnp.max(jnp.abs(rest) @ (ATOL + RTOL * jnp.abs(new))
                               / ix["rest_tol"])
                return k + 1, new, err, J, n, q, gain

            n0, q0 = currents(z, qh, t)
            _, z, err, J, n, q, gain = jax.lax.while_loop(
                lambda c: ~(c[2] < TIGHT) & (c[0] < newton_max), body,
                (0, z, jnp.asarray(jnp.inf), jnp.eye(nz), n0, q0,
                 jnp.asarray(0.0)))
            # out of iterations: accept on circulax's own criterion
            return z, n, q, jnp.linalg.inv(J), gain, err < 1.0

        def spill(dn, moved):
            """Change of the other unknowns (scaled) with [n; z] changing by
            dn, per scaled change ``moved`` of z."""
            return jnp.max(jnp.abs(ix["rest"] @ dn) / ix["rest_tol"]) / moved

        def linear_part(i, x, x1, q, q1):
            lin = ix["from_x"] @ (2.0 * x - 0.5 * x1) + steps[i]
            return lin, lin[nx:nx + nz], 0.5 * q1 - 2.0 * q, times[i]

        def finish(lin, n):
            """(x, saved unknowns) of the step with nonlinear terms n."""
            rest = ix["rest"] @ n
            return lin[:nx] - rest[:nx], lin[nx + nz:] - rest[nx:]

        def run(i, state, B, mem, gain, out, its):
            """Steps with one matrix, until one does not converge or the
            corrections fill up. (The matrix stays out of the loop state,
            which is copied every step.)"""
            def step(c):
                i, (x, x1, z, z1, q, q1), mem, gain, out, _bad, _z, its = c
                lin, z0, qh, t = linear_part(i, x, x1, q, q1)
                k, zn, n, qn, mem, gain, done = chord(
                    2.0 * z - z1, B, mem, gain, z0, qh, t)
                xn, row = finish(lin, n)
                state = jax.tree.map(lambda a, b: jnp.where(done, a, b),
                                     (xn, x, zn, z, qn, q), (x, x1, z, z1, q, q1))
                return (i + done, state, mem, gain, out.at[i].set(row), ~done,
                        zn, its + k)

            return jax.lax.while_loop(
                lambda c: (c[0] < count) & ~c[5] & (c[2][2] < MEMORY), step,
                (i, state, mem, gain, out, no, state[2], its))

        def outer(c):
            i, (state, B, mem, gain), out, _status, counts = c
            i, state, mem, gain, out, bad, z_try, its = run(
                i, state, B, mem, gain, out, counts[0])
            counts = counts.at[0].set(its)

            def rebuild():
                x, x1, z, z1, q, q1 = state
                lin, z0, qh, t = linear_part(i, x, x1, q, q1)
                start = jnp.where(jnp.all(jnp.isfinite(z_try)), z_try, 2.0 * z - z1)
                zn, n, qn, Bn, gain, ok = newton(start, z0, qh, t)
                xn, row = finish(lin, n)
                # a step whose other unknowns cannot be trusted is not taken:
                # its z is where to eliminate anew
                stale = ok & (gain > MAX_GAIN)
                status = jnp.where(stale, STALE, jnp.where(ok, RUNNING, FAILED))
                new = jax.tree.map(lambda a, b: jnp.where(stale, b, a),
                                   (xn, x, zn, z, qn, q), state)
                return (i + ~stale, (new, Bn, (blank, blank, 0), gain),
                        out.at[i].set(row), status, counts.at[1].add(1), zn)

            def fold():
                U, V, m = mem
                full = m >= MEMORY
                Bn = jnp.where(full, B + U.T @ (V @ B), B)
                return (i, (state, Bn, jax.tree.map(
                    lambda a: jnp.where(full, 0, a), mem), gain), out,
                    jnp.asarray(RUNNING), counts, z_try)

            i, carry, out, status, counts, at = jax.lax.cond(bad, rebuild, fold)
            return i, carry, out, status, counts, at

        i, carry, out, status, counts, at = jax.lax.while_loop(
            lambda c: (c[0] < count) & (c[3] == RUNNING),
            lambda c: outer(c[:5]),
            (0, carry, out0, jnp.asarray(RUNNING), jnp.zeros(2, int), zero))
        return i, carry, status, out, counts, at


_PROGRAMS: OrderedDict[Any, _Program] = OrderedDict()
_LOCK = threading.Lock()     # noise seeds run in parallel threads
_MAX_PROGRAMS = 12


def _program(groups: dict, cplx: bool) -> _Program:
    import equinox as eqx
    import jax

    arrays, static = eqx.partition(groups, eqx.is_array)
    leaves, tree = jax.tree.flatten(static)
    # the number of devices may differ, but not the shape of one's parameters
    shapes = tuple((a.shape[1:], str(a.dtype)) for a in jax.tree.leaves(arrays))
    key = (cplx, tree, tuple(leaves), shapes)
    with _LOCK:
        prog = _PROGRAMS.pop(key, None) or _Program(groups, cplx)
        _PROGRAMS[key] = prog
        while len(_PROGRAMS) > _MAX_PROGRAMS:
            _PROGRAMS.popitem(last=False)
    return prog


def _inverse(M: np.ndarray) -> np.ndarray:
    """Inverse of a circuit matrix, or its pseudo-inverse when parts of the
    circuit float: collapsed internal transistor nodes tied only to each other
    have no defined potential, and nothing depends on it. (circulax adds a
    leak conductance to its Newton matrix for the same reason.)"""
    # equilibrate: states can be scaled 1e12 apart from voltages
    r, c = np.ones(len(M)), np.ones(len(M))
    for _ in range(12):
        A = np.abs(M * r[:, None] * c)
        r /= np.sqrt(np.maximum(A.max(axis=1), 1e-300))
        c /= np.sqrt(np.maximum(A.max(axis=0), 1e-300))
    A = M * r[:, None] * c
    defect = np.inf
    for invert in (np.linalg.inv, lambda A: np.linalg.pinv(A, rcond=1e-13)):
        try:
            H = invert(A)
        except np.linalg.LinAlgError:
            continue
        defect = np.abs(A @ H @ A - A).max()
        if defect < 1e-7 and np.abs(H).max() < 1e12:
            return H * c[:, None] * r
    raise Unsupported(f"the linearised circuit is singular (defect {defect:.1e})")


class _System:
    """The assembled linear part of one run, and its elimination."""

    def __init__(self, prog: _Program, groups: dict, dyn: Any, circuit: Any,
                 save: np.ndarray) -> None:
        from circulax.solvers.linear import GROUND_STIFFNESS

        self.prog, self.dyn, self.save = prog, dyn, save
        half, cplx = circuit.sys_size, prog.cplx
        n = 2 * half if cplx else half

        def whole(k, ix):
            """Every device's own unknowns or equations, as global indices."""
            ix = np.asarray(ix)
            return (np.concatenate([ix, ix + half], axis=1)
                    if cplx and not prog.split[k].osdi else ix)

        self.G, self.C = G, C = np.zeros((2, n, n))
        self.b = np.zeros(n)
        for k, (df, dq, f0) in prog.stamps(dyn).items():
            rows, cols = (whole(k, groups[k].eq_indices),
                          whole(k, groups[k].var_indices))
            at = (rows[:, :, None], cols[:, None, :])
            np.add.at(G, at, np.asarray(df))
            np.add.at(C, at, np.asarray(dq))
            np.add.at(self.b, rows, np.asarray(f0))
        ground = np.array([0, half] if cplx else [0])
        G[ground, ground] += GROUND_STIFFNESS

        none = [np.zeros(0, int)]
        self.eq = np.concatenate(none + [
            whole(k, groups[k].eq_indices)[:, prog.split[k].rows].reshape(-1)
            for k in prog.other])
        self.eq_src = np.concatenate(none + [
            whole(k, groups[k].eq_indices)[:, prog.split[k].timed].reshape(-1)
            for k in prog.timed])
        inputs = {k: whole(k, groups[k].var_indices)[:, prog.split[k].inputs]
                  for k in prog.other}
        self.z_ix = z_ix = np.unique(np.concatenate(
            none + [v.reshape(-1) for v in inputs.values()]))
        self.x_ix = np.flatnonzero(C.any(axis=1))
        spread = np.full(half, len(z_ix))
        real = z_ix < half
        spread[z_ix[real]] = np.flatnonzero(real)
        self.ix = {"where": {k: np.searchsorted(z_ix, v)
                             for k, v in inputs.items()}, "spread": spread}

    def at_rest(self, y0: np.ndarray) -> tuple:
        """The state (x, x1, z, z1, q, q1) of a circuit at rest at y0."""
        x, z = self.C[self.x_ix] @ y0, y0[self.z_ix]
        q = np.asarray(self.prog.devices(self.dyn, z, 0.0, self.ix)[1])
        return x, x, z, z, q, q

    def eliminate(self, z: np.ndarray, t: float, h: float) -> tuple[dict, tuple]:
        """The block's constant arrays for steps of h with the devices
        linearised at z, and the part of its carry that goes with them."""
        n, nx, nz = len(self.G), len(self.x_ix), len(self.z_ix)
        K, slopes = np.zeros((n, nz)), np.zeros((0, nz))
        if nz:
            slopes = np.asarray(self.prog.slopes(self.dyn, z, t, h, self.ix))
            np.add.at(K, self.eq, slopes)
        M = self.G + 1.5 / h * self.C
        M[:, self.z_ix] += K
        # unknowns nothing refers to (the imaginary part of an electrical
        # node, a collapsed transistor node) stay where they are, at zero
        idle = ~M.any(axis=0) & ~M.any(axis=1)
        M[idle, idle] = 1.0
        H = _inverse(M)

        # rows: the stored charges x, the devices' inputs z, the saved unknowns
        C_x = self.C[self.x_ix]
        rows = np.concatenate([C_x @ H, H[self.z_ix], H[self.save]])
        # M holds the linearised devices, which [n; z] subtracts again
        from_n = np.concatenate([rows[:, self.eq], -rows @ K], axis=1)
        port = from_n[nx:nx + nz].copy()
        port[:, len(self.eq):] += np.eye(nz)
        ix = self.ix | {
            "nx": np.zeros(nx), "from_x": rows[:, self.x_ix] / h,
            "from_src": -rows[:, self.eq_src], "constant": -rows @ self.b,
            "M": M, "h": h, "slopes": slopes, "port": port,
            "rest": np.delete(from_n, np.s_[nx:nx + nz], axis=0),
            # what circulax's tolerance on the unknowns means for these rows
            "rest_tol": ATOL * np.concatenate(
                [np.abs(C_x).sum(axis=1), np.ones(len(self.save))])}
        blank = np.zeros((MEMORY + 1, nz))
        return ix, (np.eye(nz), (blank, blank, 0), 0.0)


class _JaxBlock:
    """Takes blocks of steps with ``_Program._block``."""

    def __init__(self, system: _System, newton_max: int) -> None:
        self.system, self.newton_max = system, newton_max

    def eliminated(self, ix: dict, matrix: tuple) -> None:
        import jax
        import jax.numpy as jnp

        # (without what only the C version uses)
        ix = {k: v for k, v in ix.items() if k not in ("M", "h", "slopes")}
        self.ix, self.matrix = jax.tree.map(jnp.asarray, (ix, matrix))

    def __call__(self, state: tuple, times: np.ndarray, h: float,
                 count: int) -> tuple:
        """(steps taken, state, status, saved unknowns, counters, z)"""
        prog, dyn = self.system.prog, self.system.dyn
        taken, (state, *matrix), status, out, counts, z = prog.block(
            dyn, (state, *self.matrix), times, h, prog.table(dyn, times), count,
            self.newton_max, self.ix)
        self.matrix = tuple(matrix)
        return (int(taken), state, int(status), np.asarray(out),
                np.asarray(counts), np.asarray(z))


class _NativeBlock:
    """Takes blocks of steps in C; the odd full Newton solve stays here."""

    def __init__(self, system: _System, newton_max: int, kernel: native.Kernel,
                 groups: dict) -> None:
        self.system, self.newton_max, self.kernel = system, newton_max, kernel
        self.constants = kernel.constants(groups)
        self.where = np.concatenate(
            [system.ix["where"][k].reshape(-1) for k in system.prog.other]
        ).astype(np.int64)

    def eliminated(self, ix: dict, matrix: tuple) -> None:
        self.ix, nz = ix, len(ix["port"])
        self.unknowns, sparse = self._sparse(ix)
        self.packed = [native.pack(ix["from_x"]), native.pack(ix["from_src"]),
                       np.ascontiguousarray(ix["constant"]),
                       native.pack(ix["port"][:, :-nz]),
                       native.pack(ix["rest"][:, :-nz]), ix["rest_tol"],
                       self._by_device(ix["slopes"]), *sparse, self.where,
                       self.constants]
        self._restart(matrix[0], 0.0)

    def _sparse(self, ix: dict) -> tuple[int, list]:
        """The first half of a step by sparse factors, or zero and fillers."""
        system = self.system
        n, nx, h = len(system.G), len(system.x_ix), ix["h"]
        into = np.zeros((n, nx + len(system.eq_src)))
        into[system.x_ix, np.arange(nx)] = 1.0 / h
        into[system.eq_src, np.arange(nx, into.shape[1])] = -1.0
        eye = np.eye(n)
        out = np.concatenate([system.C[system.x_ix], eye[system.z_ix],
                              eye[system.save]])
        # try it on charges of the size the circuit has at unit unknowns
        inputs = np.concatenate([np.abs(system.C[system.x_ix]).sum(axis=1),
                                 np.ones(len(system.eq_src))])
        expected = (ix["from_x"] @ inputs[:nx] + ix["from_src"] @ inputs[nx:]
                    + ix["constant"])
        found = native.sparse_solver(ix["M"], into, -system.b, out,
                                     (inputs, expected))
        return found or (0, [np.zeros(1)] * 13)

    def _by_device(self, slopes: np.ndarray) -> np.ndarray:
        """The (equations, z) slopes as each device's own, input by input."""
        parts, first = [], 0
        for k in self.system.prog.other:
            where = self.system.ix["where"][k]
            rows = len(self.system.prog.split[k].rows)
            for w in where:
                own = slopes[first:first + rows, w].T
                # an unknown that is two of a device's inputs counts once
                again = np.ones(len(w), bool)
                again[np.unique(w, return_index=True)[1]] = False
                own[again] = 0.0
                parts.append(own.reshape(-1))
                first += rows
        return np.concatenate(parts)

    def _restart(self, B: np.ndarray, gain: float) -> None:
        nz = len(B)
        self.matrix = [native.pack(B), np.zeros((MEMORY + 1, nz)),
                       np.zeros((MEMORY + 1, nz)), np.zeros(1, np.int64),
                       np.array([gain])]

    def __call__(self, state: tuple, times: np.ndarray, h: float,
                 count: int) -> tuple:
        prog, dyn, rest_tol = self.system.prog, self.system.dyn, self.ix["rest_tol"]
        nx = len(self.system.x_ix)
        src = np.ascontiguousarray(np.asarray(prog.table(dyn, times)), float)
        # the C code updates the state in place
        state = tuple(np.array(a, dtype=float) for a in state)
        out = np.zeros((len(times), len(rest_tol) - nx))
        at, its = np.zeros(1, np.int64), np.zeros(1, np.int64)
        z_try, rebuilds, status = np.zeros(len(self.system.z_ix)), 0, RUNNING
        while not self.kernel.run(
                [*state, *self.matrix, *self.packed, times, src], h, count,
                len(rest_tol), self.unknowns, out, at, its, z_try):
            i, rebuilds = int(at[0]), rebuilds + 1
            status, z_try = self._newton(state, z_try, times[i], h, src[i], out[i])
            if status != RUNNING:
                break
            at[0] += 1
            if rebuilds > MAX_REBUILDS:       # hand the block back early
                break
        return (int(at[0]), state, status, out, np.array([its[0], rebuilds]),
                z_try)

    def _newton(self, state: tuple, start: np.ndarray, t: float, h: float,
                src: np.ndarray, row: np.ndarray) -> tuple[int, np.ndarray]:
        """One step by full Newton: (status, z). See ``_Program._block``."""
        from circulax.solvers.linear import DAMPING_EPS, DAMPING_FACTOR

        prog, dyn, ix = self.system.prog, self.system.dyn, self.ix
        where, port, rest = self.system.ix, ix["port"], ix["rest"]
        x, x1, z, z1, q, q1 = state
        nx, nz = len(x), len(z)
        lin = ix["from_x"] @ (2.0 * x - 0.5 * x1) + ix["from_src"] @ src \
            + ix["constant"]
        zn = start if np.isfinite(start).all() else 2.0 * z - z1
        for _ in range(self.newton_max):
            f, qn = (np.asarray(a) for a in prog.devices(dyn, zn, t, where))
            n = np.concatenate([f + (1.5 * qn + 0.5 * q1 - 2.0 * q) / h, zn])
            S = np.asarray(prog.slopes(dyn, zn, t, h, where))
            J = port[:, -nz:] + port[:, :-nz] @ S
            try:
                d = np.linalg.solve(J, lin[nx:nx + nz] - port @ n)
            except np.linalg.LinAlgError:
                return FAILED, zn
            new = zn + d * min(1.0, DAMPING_FACTOR / (np.abs(d).max() + DAMPING_EPS))
            tol = ATOL + RTOL * np.abs(new)
            err, zn = np.max(np.abs(new - zn) / tol), new
            if err < TIGHT or not np.isfinite(err):
                break
        if not err < 1.0:
            return FAILED, zn
        gain = np.max(np.abs(rest[:, -nz:] + rest[:, :-nz] @ S) @ tol
                      / ix["rest_tol"])
        if gain > MAX_GAIN:
            return STALE, zn
        r = rest @ n
        x1[:], x[:] = x, lin[:nx] - r[:nx]
        z1[:], z[:] = z, zn
        q1[:], q[:] = q, qn
        row[:] = lin[nx + nz:] - r[nx:]
        self._restart(np.linalg.inv(J), gain)
        return RUNNING, zn


class FixedStepResult:
    """Saved unknowns of a run: ``ts``, ``ys``, ``port(name)``, ``stats``.

    ``ok`` is False when a step's Newton iteration did not converge."""

    def __init__(self, ts, values, columns, ok, stats):
        self.ts, self.ok, self.stats = ts, ok, stats
        self.ys, self._columns = values, columns

    def port(self, name: str) -> np.ndarray:
        re, im = self._columns[name]
        v = self.ys[:, re]
        return v if im is None else v + 1j * self.ys[:, im]


def transient(circuit: Any, *, t1: float, dt: float, y0: Any, ts: Any,
              ports: list[str] | None = None, params: dict[str, Any] | None = None,
              newton_max_steps: int = 40,
              on_time: Callable[[float], None] | None = None) -> FixedStepResult:
    """Integrate from t = 0 to ``t1`` with BDF2 at a uniform step <= ``dt``.

    ``ports`` (None: every unknown, as ``ys``) are sampled at ``ts``
    (ascending, within [0, t1]) by linear interpolation between steps, as
    circulax's own BDF2 does. ``on_time(t)``
    is called with the simulated time after every block of steps; an exception
    it raises stops the run. See :func:`supported`.
    """
    if hasattr(circuit, "engine"):
        return circuit.transient(t1=t1, dt=dt, y0=y0, ts=ts, ports=ports, params=params,
                                 on_time=on_time)
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from circulax.solvers.source_settings import waveform_groups

    enable_compile_cache()
    n_steps = max(1, math.ceil(t1 / dt * (1 - 1e-9)))
    h = t1 / n_steps
    arrays = circuit._require_scalar_params(dict(params or {}), "transient")
    groups = circuit._for_analysis("tran")._with_param_values(arrays)
    groups = waveform_groups(groups, tstep=h, tstop=t1)
    cplx = bool(circuit.solver.is_complex)
    prog = _program(groups, cplx)
    dyn, _ = eqx.partition(groups, eqx.is_array)

    y0 = np.asarray(y0, dtype=float)
    save, columns = [], {}
    if ports is None:
        save = np.arange(len(y0))
        columns = {name: (node, node + circuit.sys_size if cplx else None)
                   for name, node in circuit.port_map.items()}
    for name in ports or ():
        node = circuit.port_map[name]
        columns[name] = (len(save), len(save) + 1 if cplx else None)
        save += [node, node + circuit.sys_size] if cplx else [node]
    save = np.asarray(save, int)

    system = _System(prog, groups, dyn, circuit, save)
    state = system.at_rest(y0)

    if prog.other and not len(system.z_ix):
        raise Unsupported("charges that vary with time only")
    kernel = prog.kernel(groups, len(system.x_ix), len(system.z_ix))
    block = (_JaxBlock(system, newton_max_steps) if kernel is None else
             _NativeBlock(system, newton_max_steps, kernel, groups))

    # The first step is a backward Euler one, (q - q0) / h: what the BDF2
    # formula gives, started at rest, for a step 1.5 times as long.
    block.eliminated(*system.eliminate(state[2], 0.0, 1.5 * h))

    # each saved time lies in step ``k`` (1-based), a fraction ``w`` along it
    ts = np.asarray(ts, float)
    x = ts / h
    k = np.clip(np.ceil(x - 1e-6), 1, n_steps).astype(int)
    w = np.clip(x - (k - 1), 0.0, 1.0)[:, None]
    values = np.empty((len(ts), len(save)))

    last = y0[save][None]
    native_run = kernel is not None
    counts, ok, done, renewed = np.zeros(2, int), True, 0, 0
    while done < n_steps and ok:
        count = min(BLOCK, n_steps - done) if done else 1
        times = np.minimum(np.arange(done + 1, done + BLOCK + 1), n_steps) * h
        step = h if done else 1.5 * h
        taken, state, status, out, c, z = block(state, times, step, count)
        counts = counts + c
        if c[1] > MAX_REBUILDS and isinstance(block, _NativeBlock):
            # a full Newton solve every few steps: compiled whole, it is faster
            block, native_run = _JaxBlock(system, newton_max_steps), False
            at = z if status == STALE else np.asarray(state[2])
            block.eliminated(*system.eliminate(at, (done + taken + 1) * h, h))
        rows = np.concatenate([last, out[:taken]])
        a, b = np.searchsorted(k, [done + 1, done + taken + 1])
        j = k[a:b] - done
        values[a:b] = rows[j - 1] + w[a:b] * (rows[j] - rows[j - 1])
        last, first = rows[-1:], not done
        done += taken
        ok = status != FAILED
        if status == STALE:
            renewed += 1
            # every other step: circulax's solver is the better one
            ok = renewed <= 20 + 0.02 * n_steps
        if ok and (status == STALE or first):
            at = z if status == STALE else np.asarray(state[2])
            block.eliminated(*system.eliminate(at, (done + 1) * h,
                                               h if done else step))
        if on_time is not None:
            on_time(t1 if done == n_steps else done * h)
    ok = ok and bool(np.all(np.isfinite(last)))
    return FixedStepResult(ts, values, columns, ok, {
        "num_steps": done, "num_iterations": int(counts[0]),
        "num_rebuilds": int(counts[1]), "num_eliminations": renewed,
        "native": native_run, "num_unknowns": len(y0),
        "num_states": len(system.x_ix), "num_ports": len(system.z_ix),
        "num_nonlinear": len(system.eq)})
