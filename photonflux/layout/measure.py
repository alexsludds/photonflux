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


def turning(polygon) -> tuple[float, float]:
    """(total angle in turns of 90 degrees, tightest radius of the middle) of a bent
    waveguide. Corners sharper than 20 degrees are its ends."""
    p = points(polygon)
    d = np.diff(p, axis=0)
    keep = np.hypot(*d.T) > 0
    d = d[keep]
    size = np.hypot(*d.T)
    e, f = d, np.roll(d, -1, axis=0)
    turn = np.arctan2(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0], (e * f).sum(1))
    smooth = np.abs(turn) < math.radians(20)
    total = np.abs(turn[smooth]).sum() / 2.0 / (math.pi / 2)      # (its two sides)
    along = (size + np.roll(size, -1)) / 2.0
    bent = smooth & (np.abs(turn) > math.radians(0.05)) & (along < 2.0)
    if bent.sum() < 8:
        return total, math.inf
    # the outline's radius over a few points, less half a width on the outside
    k = 5
    window = np.ones(k)
    t = np.convolve(np.where(smooth, turn, 0.0), window, "same")
    s = np.convolve(along, window, "same")
    with np.errstate(divide="ignore"):
        radius = np.where(np.convolve(bent, window, "same") == k, s / np.abs(t), np.inf)
    return total, float(radius.min())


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
        return math.sin(min(self.angle, math.pi / 2)) ** 2


def exchange(one, other, band: tech.Band) -> Exchange:
    """Adds up the coupling along the edge of ``one`` that faces ``other``."""
    outline = points(other)
    p, ds, out = _dense(points(one), 0.02)
    near = ((p >= outline.min(0) - NEAR) & (p <= outline.max(0) + NEAR)).all(1)
    p, ds, out = p[near], ds[near], out[near]
    a, d = outline[:-1], np.diff(outline, axis=0)
    share = np.zeros(len(p))
    for i in range(0, len(p), 512):
        r = p[i:i + 512, None] - a[None]
        s = np.clip((r * d).sum(2) / (d ** 2).sum(1), 0.0, 1.0)
        apart = s[..., None] * d - r                     # to each edge's nearest point
        size = np.sqrt((apart ** 2).sum(2))
        k = size.argmin(1)
        gap = np.take_along_axis(size, k[:, None], 1)[:, 0]
        faces = (apart[np.arange(len(k)), k] * out[i:i + 512]).sum(1) > 0
        share[i:i + 512] = np.where(faces & (gap < NEAR), band.kappa(gap) * ds[i:i + 512], 0.0)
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


def device(kind: str, shapes, ports: dict, band: tech.Band) -> Device:
    """Measure a device of family ``kind`` (see cells.FAMILY). ``shapes(layer)`` is
    the merged region of a layer within it, ``ports`` {name: (x, y)}."""
    out = Device()
    core = list(shapes(tech.CORE).each())
    at = {name: _touching(core, xy) for name, xy in ports.items()}
    lost = [name for name, p in at.items() if p is None]
    if lost:
        out.notes.append(f"no waveguide at port {', '.join(lost)}")
        return out
    if kind == "coupler":
        arms = list({id(p): p for p in at.values()}.values())
        if len(arms) != 2:
            out.notes.append("a coupler has two waveguides side by side")
            return out
        crossing = exchange(*arms, band)
        for name, p in at.items():
            out.inside[name] = _from_port(p, ports[name], crossing, band.width)
        out.params["coupling"] = crossing.power
    elif kind == "ring":
        rings = [p for p in core if p.holes()]
        if len(rings) != 1:
            out.notes.append("a ring is one closed waveguide")
            return out
        ring = rings[0]
        round_trip = (_length(points(ring)) + _length(points(ring, 0))) / 2.0
        out.params["radius_um"] = round_trip / (2 * math.pi)
        for names, key in ((("pin", "pout", "thru"), "kappa2_in" if "drop" in at else "kappa2"),
                           (("drop",), "kappa2_drop")):
            names = [n for n in names if n in at]
            if names:
                crossing = exchange(at[names[0]], ring, band)
                out.params[key] = crossing.power
                for n in names:
                    out.inside[n] = _from_port(at[n], ports[n], crossing, band.width)
    elif kind == "junction":
        doped = shapes(tech.N_CONTACT).bbox()
        whole = strip(next(iter(at.values())), 2 * band.width)[0]
        length = max(doped.width(), doped.height()) * NM
        out.params["length_um"] = length
        for name in at:
            out.inside[name] = max(whole - length, 0.0) / 2.0
    elif kind == "line":
        whole = strip(next(iter(at.values())), 2 * band.width)[0]
        for name in at:
            out.inside[name] = whole / 2.0
    else:                               # its waveguides end in it
        out.inside.update(dict.fromkeys(ports, 0.0))
    return out
