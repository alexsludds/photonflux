"""Reads devices and waveguides off their polygons.

The generator sizes devices with these functions and the extraction measures them
with the same ones, so a layout that nobody edited comes back as it was meant.
Lengths in um; regions are klayout's, in database units of 1 nm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import tech

NM = 1e-3
NEAR = 1.0                      # um: two waveguides farther apart do not couple
COARSE = 0.5                    # um, the steps in which close places are looked for
STRETCH = 1.5                   # um of outline over which a bend is measured


def points(polygon, hole: int | None = None) -> np.ndarray:
    """The outline of a polygon (or of its ``hole``-th hole) in um, closed."""
    ring = polygon.each_point_hull() if hole is None else polygon.each_point_hole(hole)
    p = np.array([(q.x, q.y) for q in ring], float) * NM
    return np.vstack([p, p[:1]])


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def strip(polygon, ends: float) -> tuple[float, float]:
    """(length, mean width) of a waveguide whose cut ends are ``ends`` um in all:
    half of its two sides."""
    length = (_length(points(polygon)) - ends) / 2.0
    return length, polygon.area() * NM * NM / length if length > 0 else 0.0


def turning(polygon, width: float) -> tuple[float, float]:
    """(how far a bent waveguide turns in all, in turns of 90 degrees; the tightest
    radius of its middle). Corners sharper than 20 degrees are its ends."""
    d = np.diff(points(polygon), axis=0)
    turn = np.arctan2(d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1),
                      (d * np.roll(d, -1, axis=0)).sum(1))
    turn = np.where(np.abs(turn) < math.radians(20), turn, 0.0)
    # over stretches long enough that the grid's 1 nm steps do not matter
    along = np.cumsum(np.hypot(*d.T))
    at = np.linspace(0.0, along[-1], max(int(along[-1] / STRETCH), 1) + 1)
    turned = np.abs(np.diff(np.interp(at, along, np.cumsum(turn), left=0.0)))
    bent = turned > 0.02
    # (each side of the waveguide turns as much, the inner one half a width tighter)
    total = float(turned[bent].sum()) / 2.0 / (math.pi / 2)
    return total, (at[1] - at[0]) / float(turned.max()) + width / 2 if bent.any() else math.inf


def _dense(p: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points along an outline at most ``step`` apart, the length each stands for
    and the direction out of the polygon there (klayout's outlines run clockwise)."""
    a, b = p[:-1], p[1:]
    size = np.hypot(*(b - a).T)
    n = np.maximum(np.ceil(size / step).astype(int), 1)
    line = np.repeat(np.arange(len(n)), n)
    k = np.arange(len(line)) - np.repeat(np.cumsum(n) - n, n)
    at = (k + 0.5) / n[line]
    d = (b - a)[line]
    return a[line] + at[:, None] * d, (size / n)[line], np.stack([-d[:, 1], d[:, 0]], 1)


def _apart(p: np.ndarray, outline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far each point is from an outline, and the way to the nearest point of it."""
    a, d = outline[:-1], np.diff(outline, axis=0)
    far, to = np.zeros(len(p)), np.zeros((len(p), 2))
    for i in range(0, len(p), 512):
        r = p[i:i + 512, None] - a[None]
        s = np.clip((r * d).sum(2) / (d ** 2).sum(1), 0.0, 1.0)
        apart = s[..., None] * d - r                     # to each edge's nearest point
        size = (apart ** 2).sum(2)
        k = np.arange(len(size)), size.argmin(1)
        far[i:i + 512], to[i:i + 512] = np.sqrt(size[k]), apart[k]
    return far, to


@dataclass
class Exchange:
    """Where two waveguides pass each other: the ``angle`` [rad] through which light
    turns from one into the other (sin^2 of it is the power that changes over), and
    the ``middle`` and direction ``along`` of the stretch where it does."""

    angle: float
    middle: np.ndarray
    along: np.ndarray

    @property
    def power(self) -> float:
        return math.sin(self.angle) ** 2


def exchange(one, other, band: tech.Band) -> Exchange:
    """Adds up the coupling along the edge of ``one`` that faces ``other``."""
    outline = points(other)
    p, ds, out = _dense(points(one), COARSE)
    near = ((p >= outline.min(0) - NEAR) & (p <= outline.max(0) + NEAR)).all(1)
    p, ds, out = p[near], ds[near], out[near]
    # finely where they are close
    close = _apart(p, outline)[0] < NEAR + COARSE
    p, ds, out = p[close], ds[close], out[close]
    n = math.ceil(COARSE / 0.02)
    t = np.stack([out[:, 1], -out[:, 0]], 1) / np.maximum(np.hypot(*out.T), 1e-12)[:, None]
    steps = (np.arange(n) + 0.5) / n - 0.5
    p = (p[:, None] + steps[None, :, None] * (ds[:, None, None] * t[:, None])).reshape(-1, 2)
    ds, out = np.repeat(ds / n, n), np.repeat(out, n, axis=0)
    gap, to = _apart(p, outline)
    faces = (to * out).sum(1) > 0
    share = np.where(faces & (gap < NEAR), band.kappa(gap) * ds, 0.0)
    total = float(share.sum())
    if not total:
        return Exchange(0.0, np.zeros(2), np.array([1.0, 0.0]))
    # (the direction of the edge there, whichever way the outline runs)
    turned = (share * np.exp(2j * np.arctan2(out[:, 0], -out[:, 1]))).sum()
    way = 0.5 * np.angle(turned)
    return Exchange(total, share @ p / total, np.array([math.cos(way), math.sin(way)]))


def _from_port(polygon, at, crossing: Exchange, width: float) -> float:
    """The length of a waveguide from the port ``at`` to the middle of a coupler."""
    import klayout.db as kdb

    m, t = crossing.middle, crossing.along
    t = t if (np.asarray(at) - m) @ t > 0 else -t
    n, far = np.array([-t[1], t[0]]), 1e4
    half = kdb.Polygon([kdb.Point(*(round(v / NM) for v in q)) for q in
                        (m + far * n, m + far * n + far * t, m - far * n + far * t, m - far * n)])
    piece = _touching((kdb.Region(polygon) & kdb.Region(half)).each(), at)
    return strip(piece, 2 * width)[0]


@dataclass
class Device:
    """What a device's polygons say: ``inside`` is the waveguide between each port
    and the point where its model has it, ``params`` what sets its behaviour."""

    inside: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def _touching(polygons, at, tolerance=0.02):
    """The polygon that has the point ``at`` on its outline or inside."""
    import klayout.db as kdb

    x, y, r = (round(v / NM) for v in (*at, tolerance))
    probe = kdb.Region(kdb.Box(x - r, y - r, x + r, y + r))
    for p in polygons:
        if not kdb.Region(p).interacting(probe).is_empty():
            return p
    return None


def _whole(ports: dict) -> tuple:
    """The pairs of a device's ports that one waveguide joins inside of it."""
    if "pin" in ports:
        return (("pin", "thru" if "thru" in ports else "pout"),)
    if "p4" in ports:
        return ("p1", "p3"), ("p2", "p4")
    return (("p1", "p2"),) if "p2" in ports else ()


def _extent(region) -> float:
    """How far a region goes along its longer side [um], without the gaps in it."""
    box, total, end = region.bbox(), 0, -math.inf
    flat = box.width() >= box.height()
    for a, b in sorted((b.left, b.right) if flat else (b.bottom, b.top)
                       for b in (p.bbox() for p in region.each())):
        total += max(b - max(a, end), 0)
        end = max(end, b)
    return total * NM


def device(kind: str, shapes, ports: dict, band: tech.Band) -> Device:
    """Measure a device of family ``kind`` (see cells.FAMILY). ``shapes(layer)`` is
    the merged region of a layer within it, ``ports`` {name: (x, y)} all of its optical ones."""
    import klayout.db as kdb

    out = Device()
    core = list(shapes(tech.CORE).each())
    at = {name: _touching(core, xy) for name, xy in ports.items()}
    lost = [name for name, p in at.items() if p is None]
    if lost:
        out.notes.append(f"no waveguide at port {', '.join(lost)}")
        return out
    cut = [f"its waveguide from {a} to {b} is cut" for a, b in _whole(at) if at[a] is not at[b]]
    if cut:
        out.notes += cut
        return out
    whole = [p for p in core if p.area() * NM * NM > 0.01]          # (without slivers of rounding)
    pieces = {"coupler": 2, "ring": 3 if "drop" in at else 2}.get(kind, 1)
    if "waveguide" in at:               # a grating: the waveguide widens up to its first tooth
        reach = kdb.Region(at["waveguide"]).sized(500)
        if kdb.Region([p for p in whole if p is not at["waveguide"]]).interacting(reach).is_empty():
            out.notes.append("its waveguide does not reach the grating")
    elif len(whole) != pieces:
        out.notes.append(f"it has {len(whole)} pieces of waveguide, not {pieces}")
        return out
    if "po_p" in at and (kdb.Region(at["po_p"]) & shapes(tech.GERMANIUM)).is_empty():
        out.notes.append("its waveguide does not reach the germanium")
    if kind == "coupler":
        arms = list({id(p): p for p in at.values()}.values())
        if len(arms) != 2:
            out.notes.append("a coupler has two waveguides side by side")
            return out
        crossing = exchange(*arms, band)
        if not crossing.angle:
            out.notes.append("its waveguides are too far apart to couple")
            return out
        for name, p in at.items():
            out.inside[name] = _from_port(p, ports[name], crossing, band.width)
        out.params["coupling"] = crossing.power
    elif kind == "ring":
        rings = [p for p in core if p.holes()]
        if len(rings) != 1:
            out.notes.append("a ring is one closed waveguide")
            return out
        ring = rings[0]
        if any(p is ring for p in at.values()):
            out.notes.append("its ring touches a waveguide beside it")
            return out
        round_trip = (_length(points(ring)) + _length(points(ring, 0))) / 2.0
        out.params["radius_um"] = round_trip / (2 * math.pi)
        for names, key in ((("pin", "pout", "thru"), "kappa2_in" if "drop" in at else "kappa2"),
                           (("drop",), "kappa2_drop")):
            names = [n for n in names if n in at]
            if names:
                crossing = exchange(at[names[0]], ring, band)
                if not crossing.angle:
                    out.notes.append(f"its ring is too far from {names[0]} to couple")
                    continue
                out.params[key] = crossing.power
                for n in names:
                    out.inside[n] = _from_port(at[n], ports[n], crossing, band.width)
    elif kind in ("junction", "modulator"):
        if kind == "modulator" and at["pin"].holes() != 1:
            out.notes.append("a modulator has two arms from pin to pout")
            return out
        length = out.params["length_um"] = min(_extent(shapes(k)) for k in (tech.N_CONTACT, tech.P_CONTACT))
        # a modulator's model has all of the way through it, a phase shifter's no length
        around = 0.0 if kind == "modulator" else \
            strip(next(iter(at.values())), 2 * band.width)[0] - (0.0 if "pin" in at else length)
        out.inside.update(dict.fromkeys(ports, max(around, 0.0) / 2.0))
    else:                               # its waveguide ends in it
        out.inside.update(dict.fromkeys(ports, 0.0))
    return out
