"""Finds ways for waveguides and wires around what is already placed.

Both searches run on a grid of lines through the ports and along the obstacles. A
waveguide turns with a radius and may cross another at a right angle, far enough
from both their bends for a crossing cell. A wire has two metals and changes
between them by vias. Lengths in um.
"""
from __future__ import annotations

import heapq
import itertools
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
        self.boxes: list[tuple] = []
        self.ports: list[tuple] = []     # (x, y, side) of all
        self.paths: dict = {}            # {(name, stretch): corner points}
        self._own = None
        self._solid: list[tuple] = []    # the boxes, and the ways out of others' ports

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
        is a segment not to keep clear of: the waveguide's own, on the other side."""
        self._own, reach, c = own, self.radius + self.half_crossing, self.clear - FINE
        self._solid = list(self.boxes)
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
        for tracks in (2, 5):
            found = self._search(a, b, tracks)
            if found is not None and not _meets_itself(found, self.clear):
                return found
        raise NoWay(f"no room for a waveguide from ({xa:.0f}, {ya:.0f}) to ({xb:.0f}, {yb:.0f})")

    def _segments(self):
        for p in self.paths.values():
            for s in zip(p, p[1:]):
                if s != self._own:
                    yield s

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
        keep = self.half_crossing + self.radius
        for p, q in self._segments():
            if abs(p[v] - q[v]) < FINE:                         # the same way
                if abs(p[v] - a[v]) < self.clear + FINE and min(p[u], q[u]) < hi and max(p[u], q[u]) > lo:
                    return True
            elif min(p[v], q[v]) - self.clear < a[v] < max(p[v], q[v]) + self.clear and lo < p[u] < hi:
                square = abs(p[u] - q[u]) < FINE
                if not square or min(abs(p[v] - a[v]), abs(q[v] - a[v])) < keep \
                        or min(p[u] - lo, hi - p[u]) < keep:
                    return True
        return False

    def _grid(self, a, b, tracks: int):
        r, c = self.radius, self.clear
        exact, near = ([], []), ([], [])
        for x, y, side in (*self.ports, a, b):
            u, v = (0, 1) if side % 2 == 0 else (1, 0)
            exact[v].append((x, y)[v])
            for k in range(tracks):
                near[u].append((x, y)[u] + STEPS[side][u] * (r + k * (2 * c)))
        for box in self.boxes:
            for u in (0, 1):
                for k in range(tracks):
                    near[u].extend((box[u] - c - k * 2 * c, box[u + 2] + c + k * 2 * c))
        for p in (a, b):
            exact[0].append(p[0])
            exact[1].append(p[1])
        return [_lines(exact[u], near[u]) for u in (0, 1)]

    def _steps(self, lines, flat: bool):
        """For each step along a line, whether it is blocked; and the crossings on it as
        [first, last] positions. Arrays [line across, step along]."""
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
        for p, q in self._segments():
            p, q = np.array(p), np.array(q)
            if abs(p[v] - q[v]) < FINE:
                row = np.abs(over - p[v]) < 2 * c
                blocked |= row[:, None] & ((lo < max(p[u], q[u]) + c) & (hi > min(p[u], q[u]) - c))
                continue
            a, b = sorted((p[v], q[v]))
            on = (lo < max(p[u], q[u]) + c) & (hi > min(p[u], q[u]) - c)
            touch = (over > a - c) & (over < b + c)
            if abs(p[u] - q[u]) > FINE:                          # a slanting one
                blocked |= touch[:, None] & on
                continue
            fine = (over > a + keep) & (over < b - keep)
            blocked |= (touch & ~fine)[:, None] & on
            step = (lo < p[u]) & (hi >= p[u])
            hits = fine[:, None] & step
            first[hits] = np.minimum(first[hits], p[u])
            last[hits] = np.maximum(last[hits], p[u])
            count += hits
        return blocked, first, last, count

    def _search(self, a, b, tracks: int):
        lines = self._grid(a, b, tracks)
        fields = self._steps(lines, True), self._steps(lines, False)
        place = [{round(v, 3): k for k, v in enumerate(line)} for line in lines]

        def node(x, y):
            return place[0].get(round(x, 3)), place[1].get(round(y, 3))

        r, keep = self.radius, self.half_crossing + self.radius
        goal, into = node(b[0], b[1]), (b[2] + 2) % 4
        flat = a[2] % 2 == 0
        line = place[1].get(round(a[1], 3)) if flat else place[0].get(round(a[0], 3))
        if line is None or (goal[1] if into % 2 == 0 else goal[0]) is None:
            return None
        order = itertools.count()
        # a state: (cost + bound, _, cost, position, line across, way, first?)
        heap = [(0.0, next(order), 0.0, (a[0], a[1]), line, a[2], True, None)]
        done, came = set(), {}
        while heap:
            _, _, cost, at, line, way, start, parent = heapq.heappop(heap)
            key = (round(at[0], 3), round(at[1], 3), way)
            if key in done:
                continue
            done.add(key)
            came[key] = parent
            u, v = (0, 1) if way % 2 == 0 else (1, 0)
            sign = STEPS[way][u]
            blocked, first, last, count = fields[0 if u == 0 else 1]
            along = lines[u]
            # the nodes ahead, nearest first
            k = int(np.searchsorted(along, at[u] + (FINE if sign > 0 else -FINE)))
            k = k if sign > 0 else k - 1
            step = k - 1 if sign > 0 else k
            behind, crossed = -np.inf, 0
            least = r if start else 2 * r
            # (the first step may begin between two lines)
            while 0 <= k < len(along):
                if 0 <= step < len(along) - 1:
                    if blocked[line, step]:
                        break
                    if count[line, step]:
                        near = first[line, step] if sign > 0 else last[line, step]
                        far = last[line, step] if sign > 0 else first[line, step]
                        if (near - at[u]) * sign < keep and (far - at[u]) * sign > 0:
                            break
                        behind = (far - at[u]) * sign
                        crossed += int(count[line, step])
                run = (along[k] - at[u]) * sign
                price = cost + run + crossed * self.CROSSING
                here = (float(along[k]), float(lines[v][line])) if u == 0 \
                    else (float(lines[v][line]), float(along[k]))
                if way == into and run >= (0 if start else r) - FINE \
                        and abs(here[0] - b[0]) < 2e-3 and abs(here[1] - b[1]) < 2e-3:
                    path = [(b[0], b[1])]
                    while key is not None:
                        path.append(key[:2])
                        key = came[key]
                    return [(a[0], a[1]), *path[::-1][1:]]
                if run >= least - FINE and run - behind >= keep - FINE:
                    for turn in (1, 3):
                        d = (way + turn) % 4
                        new = (round(here[0], 3), round(here[1], 3), d)
                        if new not in done:
                            bound = abs(b[0] - here[0]) + abs(b[1] - here[1])
                            heapq.heappush(heap, (price + self.BEND + bound, next(order),
                                                  price + self.BEND, here, k, d, False, key))
                k += sign
                step += sign
        return None


# ---------------------------------------------------------------------------
# wires
# ---------------------------------------------------------------------------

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
        shut = np.zeros((2, nx, ny), bool)
        flat, up = np.zeros((2, nx - 1, ny), bool), np.zeros((2, nx, ny - 1), bool)
        for other, layer, (x0, y0, x1, y1) in self.metal:
            if other == net:
                continue
            for k in (0, 1) if layer is None else (layer,):
                inx, iny = (xs > x0 - away) & (xs < x1 + away), (ys > y0 - away) & (ys < y1 + away)
                shut[k] |= inx[:, None] & iny
                flat[k] |= ((xs[:-1] < x1 + away) & (xs[1:] > x0 - away))[:, None] & iny
                up[k] |= inx[:, None] & ((ys[:-1] < y1 + away) & (ys[1:] > y0 - away))

        def inside(r):
            return (X >= r[0] - FINE) & (X <= r[2] + FINE) & (Y >= r[1] - FINE) & (Y <= r[3] + FINE)

        own = np.zeros((nx, ny), bool)             # within the pins themselves: anywhere
        for _, _, r in (tree[0], end):
            own |= inside(r)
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
                # within its own pins a wire may be as near to others as those are
                if wall and not (own[i, j] and (own[m, n] or not shut[k, m, n])):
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
