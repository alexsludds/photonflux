"""Finds ways for waveguides and wires around what is already placed.

Both searches run on a grid of lines through the ports and along the obstacles. A
waveguide turns with a radius and may cross another at a right angle, far enough
from both their bends for a crossing cell. A wire has two metals and changes
between them by vias. Lengths in um.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

EAST, NORTH, WEST, SOUTH = range(4)
STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
FINE = 1e-6


class NoWay(ValueError):
    """Nothing found: too little room."""


def _lines(exact, others, least=1.0) -> np.ndarray:
    """Sorted grid lines: every exact one, and the others not too close to them."""
    out = sorted({round(v, 3) for v in exact})
    kept = np.array(out)
    for v in sorted({round(v, 3) for v in others}):
        if not len(kept) or np.abs(kept - v).min() >= least:
            kept = np.append(kept, v)
    return np.sort(kept)


def _meets_itself(way: list, clear: float) -> bool:
    """Whether a way comes back to one of its earlier stretches."""
    boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
             for a, b in zip(way, way[1:])]
    return any(p[0] < q[2] + clear and p[2] > q[0] - clear and p[1] < q[3] + clear
               and p[3] > q[1] - clear for k, p in enumerate(boxes) for q in boxes[k + 2:])


# ---------------------------------------------------------------------------
# waveguides
# ---------------------------------------------------------------------------

class Guides:
    """The waveguides of a chip: ``boxes`` they go around, ``paths`` so far."""

    BEND, CROSSING = 10.0, 80.0          # what each costs, in um of length

    def __init__(self, radius: float, clear: float = 3.0, half_crossing: float = 4.0) -> None:
        self.radius, self.clear, self.half_crossing = radius, clear, half_crossing
        self.apart = 2 * half_crossing + 2.0     # of two crossings' middles
        self.reach = radius + half_crossing      # what is kept free ahead of others' ports
        self.boxes: list[tuple] = []
        self.ports: list[tuple] = []     # (x, y, side) of all
        self.paths: dict = {}            # {(name, stretch): corner points}
        self._own = None
        self._solid: list[tuple] = []    # the boxes, crossings and ways out of others' ports

    def cost(self) -> tuple[float, float]:
        """(what all paths cost, the longest detour of one), in um."""
        size = [(sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(p, p[1:])),
                 abs(p[-1][0] - p[0][0]) + abs(p[-1][1] - p[0][1])) for p in self.paths.values()]
        bends = sum(len(p) - 2 for p in self.paths.values())
        return (sum(s for s, _ in size) + self.BEND * bends + self.CROSSING * len(self.cross()),
                max((s - least for s, least in size), default=0.0))

    def cross(self) -> list[tuple]:
        """Where paths cross: (x, y, name of the horizontal one, of the vertical one)."""
        flat, up = [], []
        for name, p in self.paths.items():
            for a, b in zip(p, p[1:]):
                if abs(a[1] - b[1]) < FINE:
                    flat.append((name, a[1], *sorted((a[0], b[0]))))
                elif abs(a[0] - b[0]) < FINE:
                    up.append((name, a[0], *sorted((a[1], b[1]))))
        return [(x, y, h, v) for h, y, x0, x1 in flat for v, x, y0, y1 in up
                if x0 + FINE < x < x1 - FINE and y0 + FINE < y < y1 - FINE]

    def find(self, a: tuple, b: tuple, own: tuple | None = None) -> list[tuple]:
        """Corner points from port ``a`` = (x, y, side it faces) to port ``b``. ``own``
        is the waveguide's own segment that ends just behind ``a`` or ``b``: a way may leave
        along its line, but not cross it."""
        self._own, reach, c = own, self.reach, self.clear - FINE
        h = self.apart - self.clear
        self._solid = [*self.boxes, *((x - h, y - h, x + h, y + h) for x, y, *_ in self.cross())]
        for p in self.ports:
            if p not in (a, b):
                x, y = p[0] + STEPS[p[2]][0] * reach, p[1] + STEPS[p[2]][1] * reach
                w = 0.0 if p[2] % 2 == 0 else c
                h = c - w
                self._solid.append((min(p[0], x) - w, min(p[1], y) - h,
                                    max(p[0], x) + w, max(p[1], y) + h, True))
        (xa, ya, da), (xb, yb, db) = a, b
        facing = (da + 2) % 4 == db
        along, across = (0, 1) if da % 2 == 0 else (1, 0)
        ahead = (b[along] - a[along]) * STEPS[da][along]
        aside = b[across] - a[across]
        r = self.radius
        if facing and ahead >= -FINE and abs(aside) < FINE \
                and not self._blocked_line((xa, ya), (xb, yb)):
            return [(xa, ya), (xb, yb)]
        if facing and FINE < abs(aside) < 2 * r:
            turn = 2.0 * math.asin(math.sqrt(abs(aside) / (4.0 * r)))
            if ahead >= 2 * r * math.sin(turn) + 1.0 and self._free(a, b):
                run, lead = r * math.tan(turn / 2), (ahead - 2 * r * math.sin(turn)) / 2
                first = [a[0], a[1]]
                first[along] += STEPS[da][along] * (lead + run)
                last = [b[0], b[1]]
                last[along] -= STEPS[da][along] * (lead + run)
                return [(xa, ya), tuple(first), tuple(last), (xb, yb)]
        for grid in ((100.0, 1), (math.inf, 1), (math.inf, 3)):
            found = self._search(a, b, *grid)
            if found is not None and not _meets_itself(found, self.clear):
                return found
        raise NoWay(f"no room for a waveguide from ({xa:.0f}, {ya:.0f}) to ({xb:.0f}, {yb:.0f})")

    def _segments(self):
        return (s for p in self.paths.values() for s in zip(p, p[1:]))

    def _free(self, a, b) -> bool:
        """Whether nothing is between two ports."""
        c = self.clear
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        hit = any(u0 < x1 - FINE and u1 > x0 + FINE and v0 - c < y1 and v1 + c > y0
                  for u0, v0, u1, v1, *_ in self._solid)
        return not hit and not any(
            min(p[0], q[0]) < x1 and max(p[0], q[0]) > x0
            and min(p[1], q[1]) < y1 + c and max(p[1], q[1]) > y0 - c
            for p, q in self._segments())

    def _blocked_line(self, a, b) -> bool:
        flat = abs(a[1] - b[1]) < FINE
        u, v = (0, 1) if flat else (1, 0)
        lo, hi = sorted((a[u], b[u]))
        for box in self._solid:
            clear = 0.0 if len(box) > 4 else self.clear
            if box[u] < hi - FINE and box[u + 2] > lo + FINE \
                    and box[v] - clear < a[v] < box[v + 2] + clear:
                return True
        keep, crossed = self.half_crossing + self.radius, []
        for p, q in self._segments():
            if abs(p[v] - q[v]) < FINE:                         # the same way
                if abs(p[v] - a[v]) < self.clear + FINE and min(p[u], q[u]) < hi and max(p[u], q[u]) > lo:
                    return True
            elif min(p[v], q[v]) - self.clear < a[v] < max(p[v], q[v]) + self.clear and lo < p[u] < hi:
                square = abs(p[u] - q[u]) < FINE
                if not square or min(abs(p[v] - a[v]), abs(q[v] - a[v])) < keep \
                        or min(p[u] - lo, hi - p[u]) < keep:
                    return True
                crossed.append(p[u])
        crossed.sort()
        return any(q - p < self.apart - FINE for p, q in zip(crossed, crossed[1:]))

    def _grid(self, a, b, margin: float, tracks: int) -> list[np.ndarray]:
        """Lines on which a way may run, no farther than ``margin`` from both ports: at the
        ports, and beside everything that it may have to go around."""
        exact, near = [[a[0], b[0]], [a[1], b[1]]], [[(a[0] + b[0]) / 2], [(a[1] + b[1]) / 2]]
        for x, y, side in (*self.ports, a, b):
            u = side % 2
            near[u] += [(x, y)[u] + STEPS[side][u] * (self.reach + 1.0 + k * self.apart)
                        for k in range(tracks)]
            near[1 - u] += [(x, y)[1 - u]] * (tracks > 1)
        for x, y, side in (a, b):
            near[side % 2].append((x, y)[side % 2] + STEPS[side][side % 2] * self.radius)
        for box in self.boxes:
            for u in (0, 1):
                for k in range(tracks):
                    away = self.clear + k * self.apart
                    near[u] += [box[u] - away, box[u + 2] + away]
        keep = self.radius + self.half_crossing + 1.0
        for p, q in self._segments():
            for v in (0, 1):
                if abs(p[v] - q[v]) < FINE:
                    # beside it, far enough to cross both at once, or across near its ends
                    near[v] += [p[v] - self.apart, p[v] + self.apart]
                    near[1 - v] += [min(p[1 - v], q[1 - v]) + keep, max(p[1 - v], q[1 - v]) - keep]
        for v in (0, 1) if self._own else ():                     # and around its own other half
            ends = [end[v] for end in self._own]
            near[v] += [min(ends) - self.apart, max(ends) + self.apart]
        return [_lines(exact[u], [v for v in near[u] if min(exact[u]) - margin <= v
                                  <= max(exact[u]) + margin]) for u in (0, 1)]

    def _steps(self, lines, flat: bool):
        """For each step along a line, whether it is blocked; and the first and the last
        crossing on it and their number. Arrays [line across, step along]."""
        u, v = (0, 1) if flat else (1, 0)
        at, over = lines[u], lines[v]
        lo, hi = at[:-1], at[1:]
        blocked = np.zeros((len(over), len(lo)), bool)
        first = np.full(blocked.shape, np.inf)
        last = np.full(blocked.shape, -np.inf)
        count = np.zeros(blocked.shape, int)
        c = self.clear - FINE
        for box in self._solid:
            d = 0.0 if len(box) > 4 else c          # (a port's way out has its room already)
            blocked |= ((over > box[v] - d) & (over < box[v + 2] + d))[:, None] \
                & ((lo < box[u + 2] - FINE) & (hi > box[u] + FINE))
        keep = self.half_crossing + self.radius
        for segment in sorted(self._segments(), key=lambda s: s[0][u]):
            own, (p, q) = segment == self._own, map(np.array, segment)
            if abs(p[v] - q[v]) < FINE:
                row, least, most = np.abs(over - p[v]), min(p[u], q[u]), max(p[u], q[u])
                blocked |= (row < 2 * c)[:, None] & (lo < most + c) & (hi > least - c) \
                    & (~((row < FINE)[:, None] & own) | (lo < most - FINE) & (hi > least + FINE))
                continue
            a, b = sorted((p[v], q[v]))
            on = (lo < max(p[u], q[u]) + c) & (hi > min(p[u], q[u]) - c)
            touch = (over > a - c) & (over < b + c)
            if own or abs(p[u] - q[u]) > FINE:                   # (or a slanting one)
                blocked |= touch[:, None] & on
                continue
            fine = (over > a + keep) & (over < b - keep)
            blocked |= (touch & ~fine)[:, None] & on
            step = (lo < p[u]) & (hi >= p[u])
            hits = fine[:, None] & step
            blocked |= hits & (p[u] - last < self.apart - FINE)
            first[hits] = np.minimum(first[hits], p[u])
            last[hits] = p[u]
            count += hits
        # two crossings that are too close, in steps after each other
        before = np.maximum.accumulate(last, 1)[:, :-1]
        blocked[:, 1:] |= (count[:, 1:] > 0) & (first[:, 1:] - before < self.apart - FINE)
        return blocked, first, last, count

    def _runs(self, lines, flat: bool) -> np.ndarray:
        """What a straight run costs between two places of a line, [line, from, to]:
        infinite where something is in the way."""
        at = lines[0 if flat else 1]
        blocked, first, last, count = self._steps(lines, flat)
        side = ((0, 0), (1, 0))
        walls, crossed = (np.pad(np.cumsum(f, 1), side) for f in (blocked, count))
        # from each place, the next crossing and the one before it
        ahead = np.pad(np.minimum.accumulate(first[:, ::-1], 1)[:, ::-1], ((0, 0), (0, 1)),
                       constant_values=np.inf)
        behind = np.pad(np.maximum.accumulate(last, 1), side, constant_values=-np.inf)
        keep = self.half_crossing + self.radius - FINE
        room = (ahead - at >= keep)[:, :, None] & (at - behind >= keep)[:, None, :]
        over = crossed[:, None, :] - crossed[:, :, None]
        free = (walls[:, None, :] == walls[:, :, None]) & ((over == 0) | room)
        far = at - at[:, None]
        cost = np.where(free & (far >= 0), far + self.CROSSING * over, np.inf)
        return np.minimum(cost, cost.transpose(0, 2, 1))

    def _search(self, a, b, margin: float, tracks: int):
        """The cheapest way from corner to corner of the grid."""
        lines = self._grid(a, b, margin, tracks)
        (i0, j0), (i1, j1) = (tuple(int(np.abs(lines[u] - p[u]).argmin()) for u in (0, 1))
                              for p in (a, b))
        runs = [self._runs(lines, flat) for flat in (True, False)]
        between = [np.where(np.abs(at - at[:, None]) >= 2 * self.radius - FINE, run, np.inf)
                   for at, run in zip(lines, runs)]
        # a bend, by the axis of the run before it: [line, place on it]. Of equal ways the one
        # that turns in the middle, where it leaves others room to cross it
        off = [0.01 * np.abs(at - (a[u] + b[u]) / 2) for u, at in enumerate(lines)]
        bend = [self.BEND + off[1 - u][:, None] + off[u] for u in (0, 1)]

        def straight(i, j, side):
            """(axis, line, cost of the run) from a port to a bend at each place ahead of it"""
            u = side % 2
            line, k = (j, i) if u == 0 else (i, j)
            ahead = (lines[u] - lines[u][k]) * STEPS[side][u]
            return u, line, np.where(ahead >= self.radius - FINE, runs[u][line, k], np.inf) + bend[u][line]

        (u0, line0, out), (u1, line1, into) = straight(i0, j0, a[2]), straight(i1, j1, b[2])
        # what it costs to a bend, by the axis of the run that follows: [line, place on it]
        cost = [np.full((len(lines[1 - u]), len(lines[u])), np.inf) for u in (0, 1)]
        cost[1 - u0][:, line0] = out
        better = True
        while better:
            better = False
            for u in (0, 1):
                new = ((cost[u][:, :, None] + between[u]).min(1) + bend[u]).T
                if (new < cost[1 - u] - FINE).any():
                    cost[1 - u], better = np.minimum(cost[1 - u], new), True
        last = cost[u1][line1] + into
        k = int(last.argmin())
        if not np.isfinite(last[k]):
            return None
        way, u, line = [b[:2]], u1, line1
        while True:
            way.append(tuple(float(lines[w][k if w == u else line]) for w in (0, 1)))
            if u != u0 and k == line0 and out[line] <= cost[u][line, k] + FINE:
                return [*way, a[:2]][::-1]
            u, line, k = 1 - u, k, int((cost[1 - u][k] + between[1 - u][k, :, line]).argmin())


# ---------------------------------------------------------------------------
# wires
# ---------------------------------------------------------------------------

def _outside(s: tuple, r: tuple) -> list[tuple]:
    """The parts of a rectangle outside of another one."""
    x0, y0, x1, y1 = max(s[0], r[0]), max(s[1], r[1]), min(s[2], r[2]), min(s[3], r[3])
    if x0 >= x1 or y0 >= y1:
        return [s]
    parts = [(s[0], s[1], x0, s[3]), (x1, s[1], s[2], s[3]), (x0, s[1], x1, y0), (x0, y1, x1, s[3])]
    return [p for p in parts if p[2] - p[0] > 1e-3 and p[3] - p[1] > 1e-3]


class Wires:
    """Metal wires of one ``width`` on two layers (0: M3, 1: M2)."""

    VIA, TURN = 60.0, 20.0               # what a change of layer and a corner cost, in um

    def __init__(self, width: float, space: float) -> None:
        self.width, self.space = width, space
        self.metal: list[tuple] = []     # (net, layer or None for both, rectangle)
        self.runs: dict = {}             # {net: [(layer, (x, y), (x, y))]}
        self.vias: list[tuple] = []

    def _lines(self, targets, pitch):
        exact, near = ([], []), ([], [])
        for _, _, r in targets:
            for u in (0, 1):
                exact[u].append((r[u] + r[u + 2]) / 2)
        away = self.width / 2 + self.space
        for _, _, r in self.metal:
            for u in (0, 1):
                near[u].extend((r[u] - away, r[u + 2] + away, r[u] - away - pitch,
                                r[u + 2] + away + pitch))
        return [_lines(exact[u], near[u], 2.0) for u in (0, 1)]

    def connect(self, net: str, start: tuple, ends: list) -> None:
        """Join rectangle ``start`` = (net, layer, rectangle) to each of ``ends``."""
        tree = [start]
        for end in ends:
            run, vias = self._search(net, tree, end, [start, *ends])
            self.runs.setdefault(net, []).extend(run)
            self.vias.extend(vias)
            tree.append(end)
            h = self.width / 2
            for layer, p, q in run:
                x0, x1 = sorted((p[0], q[0]))
                y0, y1 = sorted((p[1], q[1]))
                piece = (net, layer, (x0 - h, y0 - h, x1 + h, y1 + h))
                self.metal.append(piece)
                tree.append(piece)
            self.metal.extend((net, None, (x - h, y - h, x + h, y + h)) for x, y in vias)

    def _search(self, net, tree, end, targets):
        lines = self._lines([*targets, *tree], self.width + self.space)
        xs, ys = lines
        nx, ny = len(xs), len(ys)
        away = self.width / 2 + self.space - FINE
        # nodes and steps that others' metal is too close to
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        others: tuple = [], []
        shut = np.zeros((2, nx, ny), bool)
        flat, up = np.zeros((2, nx - 1, ny), bool), np.zeros((2, nx, ny - 1), bool)
        for other, layer, (x0, y0, x1, y1) in self.metal:
            if other == net:
                continue
            for k in (0, 1) if layer is None else (layer,):
                others[k].append((x0, y0, x1, y1))
                inx, iny = (xs > x0 - away) & (xs < x1 + away), (ys > y0 - away) & (ys < y1 + away)
                shut[k] |= inx[:, None] & iny
                flat[k] |= ((xs[:-1] < x1 + away) & (xs[1:] > x0 - away))[:, None] & iny
                up[k] |= inx[:, None] & ((ys[:-1] < y1 + away) & (ys[1:] > y0 - away))

        def inside(r, more=FINE):
            return (X >= r[0] - more) & (X <= r[2] + more) & (Y >= r[1] - more) & (Y <= r[3] + more)

        # a device's pins may be nearer to its other metal than a wire: there it is only
        # what sticks out of the pin that has to keep clear
        pins = [r for _, _, r in targets]
        at_pin = np.any([inside(r, away) for r in pins], axis=0)

        def near(o, s, d):
            return (o[:, 0] < s[2] + d) & (o[:, 2] > s[0] - d) & (o[:, 1] < s[3] + d) & (o[:, 3] > s[1] - d)

        others = [np.array(o, float).reshape(-1, 4) for o in others]
        # (of an electrode that the pin is one end of, only the metal itself)
        space = [np.where(np.any([near(o, r, -1e-3) for r in pins], axis=0), -1e-3, self.space - 1e-3)
                 for o in others]

        def clear(k, i, j, m, n):
            (x0, x1), (y0, y1), h = sorted((xs[i], xs[m])), sorted((ys[j], ys[n])), self.width / 2
            rest = [(x0 - h, y0 - h, x1 + h, y1 + h)]
            for r in pins:
                rest = [part for s in rest for part in _outside(s, r)]
            return not any(near(others[k], s, space[k]).any() for s in rest)
        # a state is (layer, 0 to run flat or 1 upright, i, j)
        cost = np.full((2, 2, nx, ny), np.inf)
        came: dict = {}
        heap = []
        for _, layer, r in tree:
            for k in (0, 1) if layer is None else (layer,):
                for i, j in zip(*np.nonzero(inside(r))):
                    for way in (0, 1):
                        if cost[k, way, i, j] > 0:
                            cost[k, way, i, j] = 0.0
                            heap.append((0.0, 0.0, k, way, int(i), int(j)))
        heapq.heapify(heap)
        _, goal, r = end
        cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        there = inside(r)
        while heap:
            _, price, k, way, i, j = heapq.heappop(heap)
            if price > cost[k, way, i, j]:
                continue
            if there[i, j] and (goal is None or goal == k):
                return self._run(came, lines, (k, way, i, j))
            steps = [(k, 1 - way, i, j, self.TURN)]
            if not shut[1 - k, i, j] and not shut[k, i, j]:
                steps.append((1 - k, way, i, j, self.VIA))
            for sign in (-1, 1):
                m, n = (i, j + sign) if way else (i + sign, j)
                if not (0 <= m < nx and 0 <= n < ny):
                    continue
                wall = up[k, i, min(j, n)] if way else flat[k, min(i, m), j]
                if wall and not ((at_pin[i, j] or at_pin[m, n]) and clear(k, i, j, m, n)):
                    continue
                steps.append((k, way, m, n, abs(xs[m] - xs[i]) + abs(ys[n] - ys[j])))
            for q, w, m, n, size in steps:
                if price + size < cost[q, w, m, n] - FINE:
                    cost[q, w, m, n] = price + size
                    came[q, w, m, n] = k, way, i, j
                    bound = max(abs(xs[m] - cx) - (r[2] - r[0]) / 2, 0) \
                        + max(abs(ys[n] - cy) - (r[3] - r[1]) / 2, 0)
                    heapq.heappush(heap, (price + size + bound, price + size, q, w, m, n))
        raise NoWay(f"no room for the wire of {net}")

    @staticmethod
    def _run(came, lines, node):
        """(the straight pieces of a found way, where it changes the layer)"""
        nodes = [node]
        while node in came:
            node = came[node]
            nodes.append(node)
        nodes.reverse()
        at = [(k, float(lines[0][i]), float(lines[1][j])) for k, _, i, j in nodes]
        out, vias = [], []
        for p, q in zip(at, at[1:]):
            if p[0] != q[0]:
                vias.append(p[1:])
            if p[1:] == q[1:]:
                continue
            if out and out[-1][0] == p[0] and out[-1][2] == p[1:] and (
                    out[-1][1][0] == q[1] or out[-1][1][1] == q[2]):
                out[-1] = (p[0], out[-1][1], q[1:])
            else:
                out.append((p[0], p[1:], q[1:]))
        return out, vias
