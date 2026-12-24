"""Places a chip's devices and gives each waveguide its way and its length.

Devices keep the arrangement of the schematic: what is drawn in one line there is in
one line on the chip. A waveguide drawn in the schematic becomes a folded line whose
folds are as deep as its length asks for.

A schematic's couplers are points; on the chip light takes some way through them and
between them, so its waveguides cannot simply be as long as drawn. What interferes is
kept instead: the difference between any two ways from one coupler to another, and the
round trip of every ring, also where parts off the chip close it. Moving a device along
the light by some length, longer before it and shorter after it, changes neither, which
leaves the freedom that :func:`match` uses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import cells, tech
from .circuit import Chip, LayoutError
from .route import EAST, NORTH, SOUTH, STEPS, WEST, Guides, NoWay

ALIGNED = 30.0                  # px: drawn in one line in the schematic
ROOM = 16.0                     # um around a device with metal, for a wire
APART = 8.0                     # um between other devices
DEEPEST = 160.0                 # um, of a fold
LONGEST = 1e5                   # um, that folds may add
HIGHEST = 40.0                  # um, that a waveguide is moved to make its way longer
ATTEMPTS, TRIES = 16, 8


@dataclass
class Part:
    """A device or a waveguide, somewhere on the chip. ``turn`` is how it is turned:
    (quarter turns, mirrored left to right first)."""

    name: str
    x: float                    # in the schematic (px, y up), then on the chip (um)
    y: float
    turn: tuple = (0, False)
    cell: cells.Cell | None = None
    path: object = None         # of a waveguide
    folds: int = 0
    deep: float = 0.0           # how deep its folds may get
    lift: float = 0.0           # how far it is off its line, which makes it longer
    out: int = 1                # to which side of its line its folds go
    ports: dict = field(default_factory=dict)       # (x, y, side) around its origin
    box: tuple = (0.0, 0.0, 0.0, 0.0)

    def port(self, name: str) -> tuple:
        x, y, side = self.ports[name]
        return round(float(self.x + x), 3), round(float(self.y + y), 3), side


def turned(x: float, y: float, turn: tuple) -> tuple[float, float]:
    quarter, mirror = turn
    x = -x if mirror else x
    for _ in range(quarter % 4):
        x, y = -y, x
    return x, y


def _side(side: int, turn: tuple) -> int:
    x, y = turned(*STEPS[side], turn)
    return STEPS.index((round(x), round(y)))


def _turn_like(drawn: dict, ports: dict) -> tuple:
    """How to turn a cell so that its ports lie as they are ``drawn``: {port: (x, y)}
    around the symbol's middle, y up."""
    middle = np.mean([p[:2] for p in ports.values()], axis=0) if len(ports) > 1 else np.zeros(2)
    best = (-math.inf, (0, False))
    for mirror in (False, True):
        for quarter in range(4):
            score = 0.0
            for name, (x, y, side) in ports.items():
                if name in drawn:
                    u = np.array(turned(x - middle[0], y - middle[1], (quarter, mirror)))
                    v = np.array(drawn[name], float)
                    s = np.array(turned(*STEPS[side], (quarter, mirror)))
                    if np.hypot(*v) > 0:
                        v = v / np.hypot(*v)
                        score += s @ v + 0.3 * u @ v / max(np.hypot(*u), 1e-9)
            if score > best[0] + 1e-6:
                best = score, (quarter, mirror)
    return best[1]


def parts(chip: Chip, positions: dict) -> dict[str, Part]:
    """Every device and folded waveguide at its place in the schematic. ``positions``
    gives the middle of each instance and of each pin there, y down."""
    out = {}

    def at(key, fallback=(0.0, 0.0)):
        x, y = positions.get(key, fallback)
        return np.array([x, -y], float)

    for name, (kind, settings) in chip.devices.items():
        if name in chip.added:
            continue
        cell = cells.draw(name, kind, settings, chip.band)
        middle = at(name)
        drawn = {p: at(f"{name},{p}", middle) - middle for p in cell.ports
                 if f"{name},{p}" in positions}
        part = Part(name, *middle, turn=_turn_like(drawn, cell.ports), cell=cell)
        if drawn:                       # its line is that of its ports
            part.x, part.y = middle + np.mean(list(drawn.values()), axis=0)
            if len(cell.ports) > 1:
                part.x = middle[0]
        out[name] = part
    for path in chip.paths:             # a path with waveguides leads past the middle one
        if path.through:
            name, _ = path.through[len(path.through) // 2]
            p1, p2 = (at(f"{name},{p}", positions.get(name, (0.0, 0.0))) for p in ("p1", "p2"))
            flat = abs(p2 - p1)[0] >= abs(p2 - p1)[1]
            x, y = (p1 + p2) / 2
            out[name] = Part(name, x, y, turn=(0 if flat else 1, False), path=path)
    for name, pin in chip.added.items():
        path = next(p for p in chip.paths if f"{name}.waveguide" in (p.a, p.b))
        other = path.b if path.a == f"{name}.waveguide" else path.a
        near = _nearest(path, other, out)
        x, y = at(pin, (near.x, -near.y) if near else (0, 0))
        left = near is None or bool(x <= near.x)
        cell = cells.draw(name, *chip.devices[name], chip.band)
        # its waveguide port faces west: turn it round on the left edge
        out[name] = Part(name, -math.inf if left else math.inf, near.y if near else y,
                         turn=(0, left), cell=cell)
    return out


def _nearest(path, end, found) -> Part | None:
    for n, _ in path.through:
        if n in found:
            return found[n]
    return found.get(end.rpartition(".")[0]) if end else None


def _ranks(values: list[float]) -> list[int]:
    """Which line each value is in: values a little apart are one line."""
    order = sorted(range(len(values)), key=lambda k: values[k])
    out, line = [0] * len(values), 0
    for before, k in zip([None, *order], order):
        if before is not None and not (values[k] == values[before]
                                       or values[k] - values[before] < ALIGNED):
            line += 1
        out[k] = line
    return out


class Floor:
    """The chip while it is planned."""

    def __init__(self, chip: Chip, found: dict[str, Part]) -> None:
        self.chip, self.parts, self.band = chip, found, chip.band
        self.radius = chip.band.radius
        self.loose = 0.0                # um more between parts than ways need at least
        import gdsfactory as gf

        # what a corner saves against its two legs
        self.corner = 2 * self.radius - gf.path.euler(
            radius=self.radius, angle=90, p=0.5, use_eff=True).length()
        every = list(found.values())
        for p in every:
            if p.path is None:
                p.ports = {n: (*turned(x, y, p.turn), _side(side, p.turn))
                           for n, (x, y, side) in p.cell.ports.items()}
        self.columns, self.rows = _ranks([p.x for p in every]), _ranks([p.y for p in every])
        self._separate(every)

    def _separate(self, every: list) -> None:
        """Two parts in one place: the later one gets a line of its own."""
        taken = {}
        for k in range(len(every)):
            while (self.columns[k], self.rows[k]) in taken:
                row = self.rows[k]
                self.rows = [r + 1 if r > row or j == k else r for j, r in enumerate(self.rows)]
                taken = {(self.columns[j], self.rows[j]): j for j in range(k)}
            taken[self.columns[k], self.rows[k]] = k

    # -- where things are -------------------------------------------------------
    def _shape(self, p: Part) -> None:
        """The box and ports of a part around its origin, which lies on its line."""
        r = self.radius
        if p.path is not None:
            w, u = max(4 * r * p.folds, 2.0) / 2, p.lift
            far = u + (p.out * p.deep if p.folds else 0.0)
            lo, hi = min(u, far) - APART / 2, max(u, far) + APART / 2
            p.box = (-w, lo, w, hi)
            p.ports = {"w": (-w, u, WEST), "e": (w, u, EAST)}
            if p.turn[0]:
                p.box = (lo, -w, hi, w)
                p.ports = {"w": (u, -w, SOUTH), "e": (u, w, NORTH)}
            return
        b = p.cell.component.dbbox()
        u = [turned(x, y, p.turn) for x in (b.left, b.right) for y in (b.bottom, b.top)]
        box = (*np.min(u, axis=0), *np.max(u, axis=0))
        level = [q[1] for q in p.ports.values() if q[2] in (EAST, WEST)] or [0.0]
        dx, dy = (box[0] + box[2]) / 2, float(np.mean(level))
        # (a middle on the grid)
        dx, dy = round(dx, 3), round(dy, 3)
        p.ports = {n: (round(x - dx, 3), round(y - dy, 3), s) for n, (x, y, s) in p.ports.items()}
        p.box = tuple(round(float(v), 3) for v in
                      (box[0] - dx, box[1] - dy, box[2] - dx, box[3] - dy))
        p.shift = (dx, dy)

    def place(self) -> None:
        every = list(self.parts.values())
        for p in every:
            if p.path is not None or not hasattr(p, "shift"):
                self._shape(p)
        r = self.radius
        x, slim = 0.0, False
        for c in sorted(set(self.columns)):
            line = [p for p, k in zip(every, self.columns) if k == c]
            before, slim = slim, all(p.path is not None and p.turn[0] for p in line)
            # (its line stays where it is when a part moves off it)
            left, right = -min(0.0, *(p.box[0] for p in line)), max(0.0, *(p.box[2] for p in line))
            # (beside upright waveguides there is one bend, elsewhere two)
            x += left + (r if slim != before else 2 * r + APART) + self.loose
            for p in line:
                p.x = round(x, 3)
            x += right
        offset = self._level(every)
        y, top = 0.0, 0.0
        for c in sorted(set(self.rows)):
            line = [p for p, k in zip(every, self.rows) if k == c]
            below = -min(0.0, *(p.box[1] + offset[p.name] for p in line))
            above = max(0.0, *(p.box[3] + offset[p.name] for p in line))
            metal = any(p.cell is not None and p.cell.pins for p in line)
            # room for a bend at every port that faces sideways
            ports = [(q[1] + offset[p.name], r if q[2] in (EAST, WEST) else 0.0)
                     for p in line for q in p.ports.values()]
            y = max(y + below + (ROOM if metal else APART),
                    top - min(0.0, *(v - bend for v, bend in ports)) + 1.0) + self.loose
            for p in line:
                p.y = round(y + offset[p.name], 3)
            top = y + max(0.0, *(v + bend for v, bend in ports))
            y += above + (ROOM if metal else 0.0)

    def _level(self, every: list) -> dict:
        """How far to move parts up in their rows so that joined ports are level."""
        row = {p.name: k for p, k in zip(every, self.rows)}
        out, fixed = dict.fromkeys(row, 0.0), set()
        for hop in sorted(self._hops(), key=lambda h: min(h[0].x, h[2].x)):
            p, a, q, b = hop
            if row[p.name] != row[q.name] or p is q:
                continue
            if p.x > q.x:
                p, a, q, b = q, b, p, a
            u, v = p.ports[a], q.ports[b]
            if u[2] == EAST and v[2] == WEST and q.name not in fixed:
                out[q.name] = round(out[p.name] + u[1] - v[1], 3)
                fixed.add(q.name)
            fixed.add(p.name)
        return out

    def _hops(self):
        """(part, port, part, port) of every stretch between two parts."""
        for path in self.chip.paths:
            if path.b is None:
                continue
            (an, _, ap), (bn, _, bp) = path.a.rpartition("."), path.b.rpartition(".")
            a, b = self.parts[an], self.parts[bn]
            fold = next((self.parts[n] for n, _ in path.through if n in self.parts), None)
            if fold is None:
                yield a, ap, b, bp
                continue
            first, second = self._way(a.port(ap), fold, b.port(bp))
            yield a, ap, fold, first
            yield fold, second, b, bp

    def _way(self, a, fold: Part, b) -> tuple[str, str]:
        """Through which end of a folded waveguide the light goes in."""
        def far(p, q):
            (x, y, s), (u, v, t) = p, q
            size = abs(u - x) + abs(v - y)
            # against the way a port faces is a detour
            for (i, j), (dx, dy) in (((x, y), STEPS[s]), ((u, v), STEPS[t])):
                ox, oy = (u, v) if (i, j) == (x, y) else (x, y)
                if (ox - i) * dx + (oy - j) * dy < 0:
                    size += 4 * self.radius
            return size

        w, e = fold.port("w"), fold.port("e")
        return ("w", "e") if far(a, w) + far(e, b) <= far(a, e) + far(w, b) else ("e", "w")

    # -- the ways ------------------------------------------------------------------
    def route(self) -> dict:
        """{path name: [corner points of its stretches]}"""
        guides = Guides(self.radius)
        for p in self.parts.values():
            guides.boxes.append((p.x + p.box[0], p.y + p.box[1], p.x + p.box[2], p.y + p.box[3]))
            guides.ports += [p.port(n) for n in p.ports]
        stretches = []
        hops = iter(self._hops())
        for path in self.chip.paths:
            if path.b is None:
                continue
            fold = any(n in self.parts for n, _ in path.through)
            for k in range(2 if fold else 1):
                p, a, q, b = next(hops)
                stretches.append(((path.name, k), p.port(a), q.port(b)))
        # near ones first; then each again, knowing the others
        stretches.sort(key=lambda s: abs(s[1][0] - s[2][0]) + abs(s[1][1] - s[2][1]))
        self.guides, least = guides, guides.reach
        for attempt in range(TRIES):
            guides.paths.clear()
            # ahead of ports there should be room to cross what passes by, if there is any
            guides.reach = least if attempt % 2 else 2 * least + 2.0
            try:
                for key, a, b in stretches * 2:
                    guides.paths.pop(key, None)
                    name, k = key
                    other = guides.paths.get((name, 1 - k))
                    own = other and (tuple(other[-2:]) if k else tuple(other[:2]))
                    guides.paths[key] = guides.find(a, b, own)
                return guides.paths
            except NoWay:
                if attempt == TRIES - 1:
                    raise
                # the one that found no way goes first
                last = next(s for s in stretches if s[0] == key)
                stretches = [last, *(s for s in stretches if s is not last)]


def length(points: list, corner: float, radius: float) -> float:
    """Of a way with rounded corners; ``corner`` is what a square one saves."""
    p = np.array(points, float)
    d = np.diff(p, axis=0)
    size = np.hypot(*d.T)
    out = float(size.sum())
    for (a, b), (la, lb) in zip(zip(d, d[1:]), zip(size, size[1:])):
        turn = abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
        if turn > 1e-6:
            out -= corner if abs(turn - math.pi / 2) < 1e-6 else _saves(turn, radius)
    return out


def _saves(turn: float, radius: float) -> float:
    import gdsfactory as gf

    bend = gf.path.euler(radius=radius, angle=math.degrees(turn), p=0.5, use_eff=True)
    return 2 * radius * math.tan(turn / 2) - bend.length()


@dataclass
class Match:
    """A path's lengths in um: ``wanted`` in the schematic, ``meant`` on the chip,
    what to add by ``moving`` its waveguide and by ``folding`` it, and ``off`` by how
    much it misses what keeps its interference."""

    wanted: float
    meant: float
    moving: float = 0.0
    folding: float = 0.0
    off: float = 0.0


def interfering(chip: Chip) -> list:
    """The paths that light can take besides others, or again: whose lengths matter."""
    import networkx as nx

    paths = [p for p in chip.paths if p.b is not None]
    graph = nx.MultiGraph()
    for p in paths:
        graph.add_edge(chip.meets(p.a), chip.meets(p.b))
    simple = nx.Graph(graph)
    alone = {frozenset(e) for e in nx.bridges(simple)} if simple.number_of_edges() else set()
    ends = [(chip.meets(p.a), chip.meets(p.b)) for p in paths]
    return [p for p, e in zip(paths, ends)
            if e[0] == e[1] or frozenset(e) not in alone or graph.number_of_edges(*e) > 1]


def match(chip: Chip, fixed: dict, least: dict, give: dict) -> dict[str, Match]:
    """How long to make each path. ``fixed`` is the length that is there already,
    devices included. A path can grow by the range ``give``, moving its waveguide, or by
    ``least`` and more, folding it."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    out, loops = {}, interfering(chip)
    for p in chip.paths:
        if p.b is None or p in loops:
            continue
        # nothing interferes with it: as long as drawn, or a little longer
        add, (low, high) = p.length - fixed[p.name], give.get(p.name, (0.0, 0.0))
        moving = min(max(add, low), high)
        folding = add if p.through and add - moving > 1.0 \
            and add >= least.get(p.name, math.inf) else 0.0
        moving = 0.0 if folding else moving
        out[p.name] = Match(p.length, fixed[p.name] + moving + folding, moving, folding)
    if not loops:
        return out
    # (what is off the chip stays as it is)
    devices = sorted({chip.meets(e) for p in loops for e in (p.a, p.b)} & set(chip.devices))
    n, m = len(devices), len(loops)
    # unknown: how far devices move with the light and against it; then for each path
    # what moving and folding add, how much it is too long and too short, if it is folded
    onwards, back = slice(0, n), slice(n, 2 * n)
    moving, folding, over, under, folded = (slice(2 * n + k * m, 2 * n + (k + 1) * m)
                                            for k in range(5))
    A, b, size = np.zeros((m, 2 * n + 5 * m)), np.zeros(m), 2 * n + 5 * m
    fold = np.zeros((2 * m, size))
    low, high = np.zeros(size), np.full(size, np.inf)
    one = np.eye(m)
    A[:, moving], A[:, folding], A[:, over], A[:, under] = one, one, -one, one
    for k, p in enumerate(loops):
        for end in (p.a, p.b):
            name, _, port = end.rpartition(".")
            if name not in devices:
                continue
            sign = _way_of(chip.devices[name][0], port)
            A[k, onwards.start + devices.index(name)] -= sign
            A[k, back.start + devices.index(name)] += sign
        b[k] = p.length - fixed[p.name]
        low[moving.start + k], high[moving.start + k] = give.get(p.name, (0.0, 0.0))
        high[folded.start + k] = float(p.name in least)
        # a fold adds nothing, or at least its bends
        fold[k, folding.start + k], fold[k, folded.start + k] = 1.0, -least.get(p.name, 0.0)
        fold[m + k, folding.start + k], fold[m + k, folded.start + k] = -1.0, LONGEST
    # a ring drawn too short can only be drawn longer: where it closes. Nothing else may
    # get out of step for that.
    back_again = closing(chip)
    price = np.full(size, 1e-3)
    price[onwards] = price[back] = 1e-2
    price[over] = price[under] = [1.0 if p.name in back_again else 100.0 for p in loops]
    price[folded] = [0.5 if p.name in give else 1e-3 for p in loops]
    whole = np.zeros(size)
    whole[folded] = 1
    found = milp(price, integrality=whole, bounds=Bounds(low, high),
                 constraints=[LinearConstraint(A, b, b), LinearConstraint(fold, 0.0)])
    if found.x is None:
        raise LayoutError(f"cannot match the waveguides' lengths: {found.message}")
    x = np.where(np.abs(found.x) > 1e-6, found.x, 0.0)
    for p, u, v, o in zip(loops, x[moving], x[folding], x[over] - x[under]):
        out[p.name] = Match(p.length, float(fixed[p.name] + u + v), float(u), float(v), float(o))
    return out


def _way_of(kind: str, port: str) -> int:
    """+1 for the ports on one side of a device, -1 for those on the other."""
    before = ("p1", "p2") if kind == "dir_coupler" else ("p1", "pin", "po_p", "waveguide")
    return 1 if port in before else -1


def closing(chip: Chip) -> set:
    """The paths by which light comes back to where it went in already."""
    at: dict = {}
    for p in chip.paths:
        for end, other in ((p.a, p.b), (p.b, p.a)) if p.b is not None else ():
            name, _, port = end.rpartition(".")
            to, _, into = other.rpartition(".")
            at.setdefault((name, _way_of(chip.devices[name][0], port)), []).append(
                (p.name, to, _way_of(chip.devices[to][0], into)))
    out, done = set(), set()

    def beyond(name):
        """light that left the chip here comes back at every other place it can"""
        return [n for n, place in chip.beyond.items() if n != name and place == chip.beyond[name]]

    def follow(name, side, behind):
        """light that went into a device on one side leaves it on the other"""
        for path, to, into in at.get((name, -side), ()):
            for state in [(n, -1) for n in beyond(to)] if to in chip.beyond else [(to, into)]:
                if state in behind:
                    out.add(path)
                elif state not in done:
                    follow(*state, {*behind, state})
        done.add((name, side))

    kinds = {n: k for n, (k, _) in chip.devices.items()}
    for name in sorted(kinds, key=lambda n: kinds[n] != "grating"):
        for side in (-1, 1):
            if (name, side) not in done and (kinds[name] == "grating" or (name, -side) not in done):
                follow(name, side, {(name, side)})
    return out


def folds(p: Part, first: str, add: float, corner: float, radius: float) -> list[tuple]:
    """Corner points of a folded waveguide that goes in at its end ``first``: what its
    folds add to the straight way is ``add``, on a grid of 1 nm."""
    a, b = p.port("w"), p.port("e")
    if not p.folds or add <= 0:
        way = [a[:2], b[:2]]
        return way if first == "w" else way[::-1]
    deep = (add + 4 * p.folds * corner) / (2 * p.folds)
    total = round(deep * p.folds * 1e3)             # nm, shared out in whole ones
    out = [np.array(a[:2])]
    along, up = (np.array(v, float) for v in (((1, 0), (0, 1)) if not p.turn[0] else ((0, 1), (1, 0))))
    for k in range(p.folds):
        h = (total * (k + 1) // p.folds - total * k // p.folds) * 1e-3
        base = np.array(a[:2]) + along * radius * 4 * k
        out += [base + along * radius, base + along * radius + up * p.out * h,
                base + along * 3 * radius + up * p.out * h, base + along * 3 * radius]
    out.append(np.array(b[:2]))
    way = [(round(float(x), 3), round(float(y), 3)) for x, y in out]
    return way if first == "w" else way[::-1]


def _bulge(way: list, p: Part) -> int:
    """+1 or -1 if a way comes to the waveguide ``p`` from one side and leaves to the
    same: moving it that way makes the way longer. 0 if it goes through."""
    v = 0 if p.turn[0] else 1
    level = p.port("w")[v]
    off = [q[v] - level for q in way]
    line = [k for k, d in enumerate(off) if abs(d) < 1e-6]
    if not line or line[0] == 0 or line[-1] == len(way) - 1:
        return 0
    before, after = off[line[0] - 1], off[line[-1] + 1]
    return 0 if before * after <= 0 else (1 if before < 0 else -1)


@dataclass
class Plan:
    chip: Chip
    parts: dict
    ways: dict                  # {path name: corner points}
    lengths: dict               # {path name: Match}
    drawn: dict                 # {path name: um, with the devices' share}
    crossings: list             # (x, y)


def plan(chip: Chip, positions: dict, loose: float = 0.0) -> Plan:
    """Place and join everything. ``loose`` is more room between parts [um]."""
    floor = Floor(chip, parts(chip, positions))
    floor.loose = loose
    inside = {f"{n}.{port}": v for n, p in floor.parts.items() if p.cell is not None
              for port, v in p.cell.measured.inside.items()}
    r, corner = floor.radius, floor.corner
    guide = {path.name: p for path in chip.paths if path.b is not None and path.through
             for n, _ in path.through if (p := floor.parts.get(n)) is not None}
    # where there is little room waveguides go a long way round: try with more
    tried = []
    for more in (0.0, 15.0, 30.0, 45.0):
        floor.loose = loose + more
        floor.place()
        try:
            floor.route()
        except NoWay:
            continue
        cost, detour = floor.guides.cost()
        tried.append((cost, floor.loose))
        if detour < 10 * r:
            break
    floor.loose = min(tried)[1] if tried else loose + 45.0
    for attempt in range(ATTEMPTS):
        floor.place()
        try:
            ways = floor.route()
        except NoWay as exc:
            if floor.loose >= 100.0:
                raise LayoutError(f"{exc}. Draw the devices farther apart") from None
            floor.loose += 15.0
            continue
        fixed, least, give, side = {}, {}, {}, {}
        for path in chip.paths:
            if path.b is None:
                continue
            name, p = path.name, guide.get(path.name)
            pieces = [ways[name, k] for k in (0, 1) if (name, k) in ways]
            fixed[name] = sum(length(w, corner, r) for w in pieces) \
                + inside.get(path.a, 0.0) + inside.get(path.b, 0.0)
            if p is None:
                continue
            fixed[name] += 4 * r * p.folds or 2.0
            least[name] = max(p.folds, 1) * 4 * (r - corner)
            if not p.folds:
                side[name] = _bulge(_plain([*pieces[0], *pieces[1]]), p)
                # moving it makes the way longer by twice that
                give[name] = (-2 * abs(p.lift), 2 * (HIGHEST - abs(p.lift))) \
                    if side[name] else (0.0, 0.0)
        lengths = match(chip, fixed, least, give)
        settled = True
        for name, p in guide.items():
            m = lengths[name]
            if not p.folds and not m.folding:
                if abs(m.moving) > 1.5e-3:
                    p.lift, settled = round(p.lift + side[name] * m.moving / 2, 3), False
                continue
            if p.folds and not m.folding:
                if attempt < ATTEMPTS // 2:              # it is long enough without
                    p.folds, p.deep, settled = 0, 0.0, False
                continue
            if not p.folds:
                p.lift, p.folds, p.out, settled = 0.0, 1, side[name] or 1, False
            deep = (m.folding + 4 * p.folds * corner) / (2 * p.folds)
            if deep > DEEPEST:
                p.folds, p.deep, settled = math.ceil(p.folds * deep / DEEPEST), DEEPEST, False
            elif not p.deep - 25.0 <= deep <= p.deep + 1e-6:
                p.deep, settled = deep + 1.0, False
        if settled:
            break
    else:
        raise LayoutError("the waveguides' lengths do not settle. Draw the devices farther apart")
    out, drawn = {}, {}
    for path in chip.paths:
        if path.b is None:
            continue
        way = list(ways[path.name, 0])
        if path.name in guide:
            p = guide[path.name]
            first = "w" if way[-1] == p.port("w")[:2] else "e"
            way += folds(p, first, lengths[path.name].folding, corner, r)[1:]
            way += ways[path.name, 1][1:]
        out[path.name] = _plain(way)
        drawn[path.name] = length(out[path.name], corner, r) + inside.get(path.a, 0.0) \
            + inside.get(path.b, 0.0)
    crossings = [(x, y) for x, y, _, _ in floor.guides.cross()]
    return Plan(chip, floor.parts, out, lengths, drawn, crossings)


def _plain(way: list) -> list:
    """Without points on a straight line."""
    out = [way[0]]
    for p, q in zip(way[1:], [*way[2:], None]):
        if q is not None:
            a, b = np.subtract(p, out[-1]), np.subtract(q, p)
            if abs(a[0] * b[1] - a[1] * b[0]) < 1e-6 and a @ b >= 0:
                continue
        if p != out[-1]:
            out.append(p)
    return out
