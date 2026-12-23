"""Gradient search: the method "gradient" of the Optimize step.

:func:`search` minimizes the largest of several figures (the worst margin of a
design, say) under constraints, from the derivative of each. Every step linearizes
the figures that are close to the largest one, and the constraints, and moves to
the best point of that model with a curvature learnt from the steps before
(limited-memory BFGS), within a box that grows and shrinks with its success. So it
follows the corners where two figures trade off against each other, where a plain
descent gets stuck.

:func:`optimize` runs it on a flow's steps, solved by the C engine
(:class:`gradflow.Chain`): each derivative costs about half a run, however many
parameters there are. The app's own solver has the last word: it runs the start and
the best design, and where it finds a constraint violated that the engine met, the
search goes on with that constraint tightened.

Some parameters make the figures ripple on a scale far below their range: a micron
more of ring moves the resonance by several of its spacings, which changes them a
little each time. The derivative then tells of the ripple alone. These parameters
(found by a few runs next to the first) stay where they are while the others are
optimized. In between they are moved one by one, by a good part of their range,
with the others following by what is known of the curvature.

The search is local: it improves the design it starts from. With few parameters
and no good start, use Bayesian optimization first.
"""
from __future__ import annotations

import ast
import functools
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

import flow as fl
from flow import FlowError
from photonflux.engine import EngineError
from photonflux.tape import Var, gradient, value

LEVELS = (1 / 16, 1 / 256)     # how much a min() or max() inside a figure is rounded off
MEMORY = 12                    # moves the curvature is learnt from
FIRST, REACH = 0.1, 0.35       # the first step at most, and any, of each range
STALL = 1e-3                   # a step that gains less (of all gained so far) is one of the last
MARGIN = 2e-3                  # how far constraints are met, relative to their limits
ROUNDS = 2                     # how often a constraint may be tightened after a check
BACK = 3                       # how often to halve the way where the app's solver disagrees
NEAR = 1e-3                    # of the range: the move that finds ripples
RIPPLE = 0.3                   # a derivative that changes by more over it is one
POLL, FINE = 0.1, 0.01         # of the range: the first move of such a parameter, the least
EVEN = 0.05                    # slopes below this share of the steepest count as this much
PROBES = 3                     # runs next to the first that look for ripples
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))


class NoSlope(Exception):
    """The figures of a point have no derivatives (a singular matrix, say)."""


class Point:
    """A design the engine has run: ``z`` its place in the unit box, ``f`` the
    figures (the largest is to be small) and ``h`` the constraints, met below 0."""

    def __init__(self, x: Var, figures: list, limits: list) -> None:
        self.x, self.z = x, value(x)
        self.vars = [*figures, *limits]
        self.f = np.array([float(value(v)) for v in figures])
        self.h = np.array([float(value(v)) for v in limits])
        self.all = np.concatenate([self.f, self.h])
        self._rows: dict[int, np.ndarray] = {}

    def score(self, penalty: float) -> float:
        return float(self.f.max() + penalty * np.maximum(self.h, 0.0).sum())

    def rows(self, which: Any) -> np.ndarray:
        """The derivatives of figures (and constraints), a row each."""
        new = [i for i in which if i not in self._rows]

        def row(i: int) -> np.ndarray:
            try:
                out = gradient(self.vars[i], [self.x])[0]
            except (EngineError, np.linalg.LinAlgError) as exc:
                raise NoSlope(str(exc)) from None
            if not np.isfinite(out).all():
                raise NoSlope("a slope is not finite")
            return out

        if len(new) > 1 and WORKERS > 1:       # (each goes back through the run)
            with ThreadPoolExecutor(min(len(new), WORKERS)) as pool:
                self._rows.update(zip(new, pool.map(row, new)))
        else:
            self._rows.update((i, row(i)) for i in new)
        return np.array([self._rows[i] for i in which])


class Model:
    """What is known around a point: its figures' slopes, and the curvature B of
    their weighted sum, a diagonal and what the last moves tell (BFGS)."""

    def __init__(self, penalty: float, held: np.ndarray) -> None:
        self.penalty, self.held = penalty, held
        self.moves: deque = deque(maxlen=MEMORY)
        self.scale = np.ones(len(held))

    def fit(self, p: Point, near: list) -> None:
        """How far each parameter goes for a slope of one: as slopes differ, so do
        the curvatures, and all are about as far from their best values."""
        size = np.abs(p.rows(near)).max(0)
        self.scale = 1.0 / np.maximum(size, max(EVEN * float(size.max(initial=0.0)), 1e-300))

    def curvature(self, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(d, U, K) of B = diag(d) - U K^-1 U'."""
        if not self.moves:                 # (a slope of one: as far as the radius)
            return 1.0 / (self.scale * radius), np.zeros((len(self.held), 0)), np.zeros((0, 0))
        S, Y = (np.array(m).T for m in zip(*self.moves))
        sy = S.T @ Y
        d = (Y[:, -1] @ (self.scale * Y[:, -1])) / sy[-1, -1] / self.scale
        low = np.tril(sy, -1)
        K = np.block([[S.T @ (d[:, None] * S), low], [low.T, -np.diag(np.diag(sy))]])
        return d, np.hstack([d[:, None] * S, Y]), K

    def step(self, p: Point, near: list, level: np.ndarray, radius: float, measured: bool = False
             ) -> tuple[np.ndarray, float, np.ndarray]:
        """(step, what the score becomes by the model, weight of each near figure)
        for figures and constraints that are ``level`` at p, with no parameter
        moving further than ``radius``. ``measured``: level has the curvature in."""
        first = np.array([i < len(p.f) for i in near])
        J, b = p.rows(near), level[near]
        d, U, K = self.curvature(radius)
        low, high = np.maximum(-p.z, -radius), np.minimum(1.0 - p.z, radius)
        s, free, again = np.zeros(len(p.z)), ~self.held, ~self.held

        def ahead(v: np.ndarray) -> np.ndarray:         # B v
            return d * v - U @ np.linalg.solve(K, U.T @ v)

        def inverse(v: np.ndarray) -> np.ndarray:       # of B in the free ones
            V = U[free] / d[free, None]
            return v / d[free] + (V @ np.linalg.solve(K - U[free].T @ V, V.T @ v.T)).T

        for _ in range(30):
            there = np.where(free, 0.0, s)              # (the others are at their limits)
            pull = ahead(there)[free]
            bent = inverse(J[:, free])
            weight = _weights(bent @ J[:, free].T, b + J @ there - bent @ pull, first,
                              self.penalty)
            s = there
            s[free] = -weight @ bent - inverse(pull[None])[0]
            over = free & ((s < low - 1e-15) | (s > high + 1e-15))
            if over.any():
                s = np.clip(s, low, high)
                free = free & ~over
                continue
            slope = weight @ J + ahead(s)               # one that would rather come back
            back = ~free & again & ((s >= high) & (slope > 0.0) | (s <= low) & (slope < 0.0))
            if not back.any():
                break
            again &= ~back
            free = free | back
        after = b + J @ s
        best = float(after[first].max()) + self.penalty * float(
            np.maximum(after[~first], 0.0).sum())
        return s, best + (0.0 if measured else 0.5 * float(s @ ahead(s))), weight

    def learn(self, p: Point, q: Point, near: list, weight: np.ndarray) -> None:
        """The curvature between two points, of the figures by their weights."""
        s = (q.z - p.z) * ~self.held
        used = weight > 1e-3 * weight.max()
        which = np.asarray(near)[used].tolist()
        y = weight[used] @ (q.rows(which) - p.rows(which)) * ~self.held
        d, U, K = self.curvature(float(np.abs(s).max()))
        now = d * s - U @ np.linalg.solve(K, U.T @ s)
        if s @ y < 0.1 * (s @ now):        # not convex there: some of what it was
            part = 0.9 * (s @ now) / (s @ now - s @ y)
            y = part * y + (1.0 - part) * now
        self.moves.append((s, y))


def _weights(G: np.ndarray, b: np.ndarray, first: np.ndarray, most: float) -> np.ndarray:
    """The x that maximizes b x - x G x / 2: weights of the figures (``first``),
    1 in total, and of the constraints, up to ``most`` each. An interior point
    method: few, small systems of equations."""
    n = len(b)
    e, cap = first.astype(float), np.where(first, 2.0, most)
    b = b - e * b[first].max()
    unit = max(float(np.abs(b).max()), float(np.diag(G).max()), 1e-300)
    G, b = G / unit + 1e-12 * np.eye(n), b / unit
    x = np.where(first, 1.0 / e.sum(), np.minimum(1.0, 0.5 * most))
    z, w = np.ones(n), np.ones(n)             # multipliers of x > 0 and x < cap
    for _ in range(60):
        gap = float(x @ z + (cap - x) @ w) / (2 * n)
        if gap < 1e-13:
            break
        mu = 0.1 * gap
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = G + np.diag(z / x + w / (cap - x))
        A[:n, n], A[n, :n] = -e, e
        r = np.append(b - G @ x + mu / x - mu / (cap - x), 1.0 - e @ x)
        dx = np.linalg.solve(A, r)[:n]
        dz = mu / x - z - z / x * dx
        dw = mu / (cap - x) - w + w / (cap - x) * dx
        t = 1.0
        for v, d in ((x, dx), (cap - x, -dx), (z, dz), (w, dw)):
            down = d < 0.0
            if down.any():
                t = min(t, 0.99 * float((-v[down] / d[down]).min()))
        x, z, w = x + t * dx, z + t * dz, w + t * dw
    return x


def search(problem: Any, start: np.ndarray, evals: int, *, penalty: float = 100.0,
           levels: tuple = LEVELS, margins: Callable = lambda: 0.0,
           rough: list | None = None
           ) -> tuple[Point, np.ndarray] | None:
    """(best point found from ``start`` in at most ``evals`` runs, the slope of the
    score there), in the unit box. (NaN slopes: it ended where there are none.)

    ``problem.run(x, level)`` returns (figures, constraints) at x, or None where
    there are none: the largest figure is to be small and every constraint at
    least 0 (``margins()`` more; a violation of 1 counts like ``penalty`` in a
    figure). A min() or max() inside a figure is rounded off at ``level``, of the
    spread of its values at the point problem.fit() was called at last, if
    ``problem.rounded``. ``rough`` are the parameters that make the figures ripple
    (None: find out)."""
    left = evals
    level = levels[0]
    gained = 0.0                           # since the constraints are met
    best: Point | None = None

    def run(z: np.ndarray) -> Point | None:
        nonlocal left, best
        left -= 1
        x = Var(z)
        got = problem.run(x, level)
        if got is None:
            return None
        p = Point(x, got[0], [m - c for c, m in zip(got[1], np.broadcast_to(
            margins(), len(got[1])))])
        if not np.isfinite(p.all).all():
            return None
        if best is None or score(p) < score(best):
            best = p
        return p

    def score(p: Point) -> float:
        return p.score(penalty)

    def close(p: Point, width: float, *others: Point) -> list:
        """The figures and constraints that decide the score near p."""
        near = np.zeros(len(p.all), bool)
        for q in (p, *others):
            near[:len(p.f)] |= q.f >= q.f.max() - width
            near[len(p.f):] |= q.h > -width
        return np.flatnonzero(near).tolist()

    def descend(p: Point) -> Point:
        """Down the smooth parameters until it hardly gains."""
        nonlocal gained
        small, radius, width = 0, FIRST, math.inf
        while left > 0 and small < 3 and not model.held.all():
            near = close(p, width)
            if not model.moves:
                model.fit(p, near)
            q, off, size, promise = None, np.zeros(len(p.all)), radius, 0.0
            for attempt in range(6):
                # after a failure, by how much each figure was off: a part a of
                # that step is off by a^2 of it
                s, hope, weight = min((
                    model.step(p, near, p.all + a * a * off, a * size, bool(off.any()))
                    for a in ((1.0, 0.5, 0.25, 0.1) if off.any() else (1.0,))),
                    key=lambda x: x[1])
                size = float(np.abs(s).max())
                promise = promise or score(p) - hope
                if left <= 0 or size < 1e-6 or not score(p) - hope > 1e-9 * abs(score(p)):
                    break
                q = run(np.clip(p.z + s, 0.0, 1.0))
                if q is not None and score(q) < score(p) - 1e-3 * (score(p) - hope):
                    break
                if q is None:
                    size, off = 0.25 * size, np.zeros(len(p.all))
                else:
                    more = close(p, width, q)
                    near = sorted({*near, *more})
                    off = np.zeros(len(p.all))
                    off[near] = q.all[near] - p.all[near] - p.rows(near) @ s
                q = None
            if q is None:                  # start afresh, by the slopes alone, less far
                if not model.moves and promise < STALL * max(gained, 0.01 * abs(score(p))):
                    break
                model.moves.clear()
                radius *= 0.25
                continue
            model.learn(p, q, near, weight)
            gain = score(p) - score(q)
            gained = 0.0 if (p.h > 0.0).any() else gained + gain
            little = STALL * max(gained, 0.01 * abs(score(q)))
            small = 0 if gain > little else small + (
                0.4 if score(p) - hope > 10.0 * little else 1)
            width = 2.0 * float(np.abs(q.all - p.all).max())
            radius = min(max(radius, 2.0 * size), REACH) if attempt == 0 else size
            p = q
        return p

    def poll(p: Point) -> tuple[Point, bool]:
        """Move the rough parameters one by one, as far as it helps."""
        moved = False
        for k in np.flatnonzero(held):
            for sign in (way[k], -way[k]):
                if reach[k] < FINE or left <= 0:
                    break
                z = p.z.copy()
                z[k] = min(max(z[k] + sign * reach[k], 0.0), 1.0)
                if abs(z[k] - p.z[k]) < FINE:
                    continue
                q = run(z)
                if q is None:
                    continue
                if left > 0 and not held.all():    # the others may do better there
                    s, hope, _ = model.step(q, close(q, math.inf), q.all, 0.5 * FIRST)
                    if hope < score(q) and hope < score(p):
                        q = min((o for o in (q, run(q.z + s)) if o), key=score)
                if score(q) < score(p):
                    p, moved, way[k] = q, True, sign
                    reach[k] = min(2.0 * reach[k], REACH)
                    break
            else:
                reach[k] *= 0.4
        return p, moved

    p = run(np.clip(start, 0.0, 1.0))
    if p is None:
        return None
    problem.fit()
    try:
        if rough is None and left > 2 * PROBES:
            rough, p = _surveyed(p, run, score)
            problem.rough = rough
        held = np.zeros(len(p.z), bool)
        held[rough or []] = True
        way, reach = np.ones(len(p.z)), np.full(len(p.z), POLL)
        model = Model(penalty, held)
        if not problem.rounded:
            levels = levels[-1:]
        for stage, level in enumerate(levels):
            if stage and left > 0:             # (scores differ between levels)
                p = min((p, best), key=score)
                problem.fit()
                p = best = run(p.z) or p
            while left > 0:
                p = descend(p)
                if not held.any() or stage < len(levels) - 1:
                    break
                p, moved = poll(p)
                if not moved and (reach[held] < FINE).all():
                    break
        p = best
        near = close(p, 1e-3 * (1.0 + abs(p.f.max())))
        _, _, weight = model.step(p, near, p.all, FINE)
        return p, weight @ p.rows(near)
    except (NoSlope, np.linalg.LinAlgError) as exc:
        problem.ended = str(exc)
        return best, np.full(len(best.z), math.nan)


def _surveyed(p: Point, run: Callable, score: Callable) -> tuple[list, Point]:
    """The parameters whose derivatives change much within tiny moves, and where to
    go on from: p, or next to it if some parameter has no slope at p itself (a
    laser that is off, say), which would stay there."""
    rng = np.random.default_rng(0)
    inward = np.where(p.z > 0.5, -1.0, 1.0)
    # (next to p, not at it: a value of zero may be a corner, which is no ripple)
    near = [q for q in (run(p.z + NEAR * rng.uniform(0.5, 1.5, len(p.z)) * inward)
                        for _ in range(PROBES)) if q is not None]
    if not near:
        return [], p
    every = range(len(p.all))
    slopes = np.array([q.rows(every) for q in near])
    change, most = np.ptp(slopes, axis=0), np.abs(slopes).max(0)
    rough = (change > RIPPLE * most) & (change > 0.05 * most.max(1, keepdims=True))
    if (~p.rows(every).any(0) & most.any(0)).any():
        p = min(near, key=score)
    return np.flatnonzero(rough.any(0)).tolist(), p


# ---------------------------------------------------------------------------
# on a flow
# ---------------------------------------------------------------------------

class Problem:
    """A flow's inner steps as a function of the parameters, for search()."""

    def __init__(self, runner, ids: list, vars_: dict, overrides: dict, keys: list,
                 lo: np.ndarray, hi: np.ndarray, start: np.ndarray, objective: str,
                 constraints: list, maximize: bool, report: Callable,
                 announce: Callable = lambda: None) -> None:
        self.say, self._rough = runner.say, None
        import gradflow

        self.vars, self.overrides, self.keys = vars_, overrides, keys
        self.lo, self.hi = lo, hi
        self.objective, self.maximize = objective, maximize
        self.report, self.announce = report, announce
        self.texts, self.constraints = constraints, [self._parsed(c) for c in constraints]
        self.number, self.names = gradflow.number, gradflow.names
        self.runs, self.failed, self.ended, self.rounded = 0, "", "", False
        self.way: list = []                 # the designs that improved on all before, in order
        self.least = math.inf
        first = {k: float(v) for k, v in zip(keys, start)}
        self.chain = gradflow.Chain(
            runner, ids, *self._design(first), workers=WORKERS,
            needed=self.names([objective, *(side for c in self.constraints for side in c[::2])]))
        # the variables that no run changes
        changed = {name for kind, name in keys if kind == "var"}.union(
            *(s.outputs for s in self.chain.steps))
        self.fixed = {k: v for k, v in vars_.items() if k not in changed and v is not None}

    @staticmethod
    def _parsed(text: str) -> tuple:
        c = fl._comparison(text)
        if c is None or c[1] in (ast.Eq, ast.NotEq):
            raise FlowError(f"constraint {text!r}: write it as 'name >= value' "
                            "or 'name <= value'")
        return c[0], c[1] in (ast.Gt, ast.GtE), c[2]

    def _design(self, values: dict) -> tuple[dict, dict]:
        """(variables, overrides) with the parameters' values in."""
        vars_, overrides = dict(self.vars), dict(self.overrides)
        for (kind, name), v in values.items():
            (vars_ if kind == "var" else overrides)[name] = v
        return vars_, overrides

    @property
    def rough(self) -> list | None:
        """The parameters that search() found to make the objective ripple."""
        return self._rough

    @rough.setter
    def rough(self, rough: list) -> None:
        self._rough = rough
        if rough:
            self.say("  the objective ripples with " + ", ".join(self.keys[k][1] for k in rough)
                     + ": moved in larger steps, between descents along the others")

    def fit(self) -> None:
        self.chain.rounding.fit()

    def run(self, x: Var, level: float) -> tuple[list, list] | None:
        from progress import PROGRESS, RunCancelled

        if PROGRESS.cancelled:
            raise RunCancelled("run stopped by user")
        self.announce()
        self.runs += 1
        self.chain.rounding.level = level
        real = x * (self.hi - self.lo) + self.lo
        given = {k: real[i] for i, k in enumerate(self.keys)}
        try:
            out = self.chain(*self._design(given))
            figures, slacks = self.figures(out)
        except FlowError as exc:
            self.failed = str(exc)
            self.report(value(real), None, [], self.failed)
            return None
        self.chain.keep()
        worst = max(float(value(v)) for v in figures)
        self.report(value(real), -worst if self.maximize else worst,
                    [min(float(value(v)) for v in group) for group in slacks], None)
        self.owner = [k for k, group in enumerate(slacks) for _ in group]
        slacks = [v for group in slacks for v in group]
        score = worst + fl._slack_penalty([float(value(v)) for v in slacks])
        if score < self.least:
            self.least = score
            self.way.append(value(real))
        self.rounded = _computed_from([*figures, *slacks], self.chain.rounding.parts)
        return figures, slacks

    def figures(self, out: dict) -> tuple[list, list]:
        """(the figures whose largest is to be small, the slacks of each
        constraint)."""
        made, scalars = self.chain.rounding.parts, self.chain.scalars

        def apart(text: str, kind: str, ctx: dict) -> list:
            """The values whose "min" (or "max") the expression is: an own one is
            taken apart, and that of an output it always rises with."""
            terms, own = fl.objective_terms(text)
            if own == kind:
                return [v for t in terms for v in apart(t, kind, ctx)]
            for name in sorted(self.names([text])):
                x = ctx.get(name)
                if not isinstance(x, Var) or x.at not in made:
                    continue
                of, parts = made[x.at]
                rises = _trend(ast.parse(text.strip(), mode="eval").body, name, self._sign)
                if rises and (of == kind) == (rises > 0):
                    return [u for p in parts for u in apart(text, kind, {**ctx, name: p})]
            return [self.number(text, ctx, scalars)]

        ctx = {k: math.nan if v is None else v for k, v in out.items()}
        slacks = []
        for left, above, right in self.constraints:
            high, low = (left, right) if above else (right, left)
            size = max(abs(float(value(self.number(right, ctx, scalars)))), 0.1)
            slacks.append([(x - y) / size for x in apart(high, "min", ctx)
                           for y in apart(low, "max", ctx)])
        figures = apart(self.objective, "min" if self.maximize else "max", ctx)
        return [-v for v in figures] if self.maximize else figures, slacks


    def _sign(self, node: ast.AST) -> int | None:
        """Of a factor that stays the same in every run, else None."""
        text = ast.unparse(node)
        if self.names([text]) - set(self.fixed):
            return None
        v = float(self.number(text, self.fixed, self.chain.scalars))
        return None if math.isnan(v) else int(np.sign(v))


def _trend(node: ast.AST, name: str, sign: Callable) -> int | None:
    """1 if an expression rises with a variable whatever the values, -1 if it falls,
    0 if it does not have it in; None if its form does not tell."""
    def both(a: int | None, b: int | None) -> int | None:
        return None if a is None or b is None or a * b < 0 else a or b

    if isinstance(node, (ast.Name, ast.Constant)):
        return int(isinstance(node, ast.Name) and node.id == name)
    if isinstance(node, ast.UnaryOp):
        a = _trend(node.operand, name, sign)
        return a if a is None or isinstance(node.op, ast.UAdd) else -a
    if isinstance(node, ast.BinOp):
        a, b = (_trend(n, name, sign) for n in (node.left, node.right))
        if a == b == 0:
            return 0
        if isinstance(node.op, ast.Add):
            return both(a, b)
        if isinstance(node.op, ast.Sub):
            return both(a, None if b is None else -b)
        if isinstance(node.op, ast.Mult) and a == 0:
            a, b, factor = b, a, node.left
        else:
            factor = node.right
        by = sign(factor) if b == 0 and isinstance(node.op, (ast.Mult, ast.Div)) else None
        return None if a is None or by is None else a * by
    if isinstance(node, ast.Call):
        parts = [_trend(n, name, sign) for n in node.args]
        if not any(p != 0 for p in parts):
            return 0
        if node.func.id in ("min", "max") and len(parts) > 1:
            return functools.reduce(both, parts)
        if node.func.id in ("sqrt", "log", "log10", "exp"):
            return parts[0]
    return None


def _computed_from(values: list, numbers: dict) -> bool:
    """Whether one of ``values`` comes from a Var with one of ``numbers``."""
    seen, todo = set(), [v for v in values if isinstance(v, Var)]
    while todo:
        v = todo.pop()
        if v.at in numbers:
            return True
        if v.at not in seen:
            seen.add(v.at)
            todo += v.parents
    return False


def optimize(problem: Problem, start: np.ndarray, evals: int, *, check: Callable,
             penalty: float, say: Callable) -> np.ndarray:
    """Search from ``start`` (in the parameters' own units) with at most ``evals``
    runs, checks among them; returns what the objective gains per unit of each
    parameter at the best design, the others following: about 0, but for those at a
    limit (NaN where it ripples, or if the search had to go back).

    ``check(x)`` runs the app's own solver at a design and returns (score, slack
    of each constraint): the lower the score the better, infinite if that failed.
    The caller keeps the best of these."""
    lo, wide = problem.lo, problem.hi - problem.lo
    count = len(problem.constraints)
    margins = np.full(count, MARGIN)
    z, levels = (start - lo) / wide, LEVELS
    first, _ = check(start)
    left = evals - 1
    spare = min(BACK, evals // 10)              # checks that going back may take
    for turn in range(ROUNDS + 1):
        before = problem.runs
        found = search(problem, z, max(left - 1 - (0 if turn else spare), 1), penalty=penalty,
                       levels=levels, margins=lambda: margins[problem.owner],
                       rough=problem.rough)
        if found is None:
            raise FlowError("optimize: the design it starts from cannot be scored"
                            + (f" — {problem.failed}" if problem.failed else "")
                            + ". Start from one that works")
        best, slope = found
        if problem.ended:
            say(f"  the search ends early: no slopes at a design ({problem.ended})")
        now, real = check(lo + wide * best.z)
        left -= problem.runs - before + 1
        real = np.asarray(real, float)
        if not count or not np.isfinite(real).all() or problem.ended:
            break
        short = real < 0
        if not short.any() or turn == ROUNDS or left < 3:
            break
        own = np.full(count, math.inf)
        for k, h in zip(problem.owner, best.h):
            own[k] = min(own[k], margins[k] - h)
        margins = np.where(short, own - real + MARGIN, margins)
        say("  the app's solver finds "
            + ", ".join(problem.texts[k] for k in np.flatnonzero(short))
            + " missed: searching on with a margin")
        z, levels = best.z, LEVELS[-1:]
    slope[problem.rough or []] = math.nan
    way = problem.way
    for _ in range(min(BACK, left)):
        if now < first or len(way) < 4:         # (the first two are about the start)
            break
        say("  the app's solver finds this no better than the start: going back")
        way, slope[:] = way[:len(way) // 2], math.nan
        now, _ = check(way[-1])
    return (-slope if problem.maximize else slope) / wide
