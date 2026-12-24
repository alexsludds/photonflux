"""Draws a planned chip with gdsfactory."""
from __future__ import annotations

import functools
import math
import tempfile
import threading
from pathlib import Path

import numpy as np

from . import cells, measure, tech
from .circuit import Chip, LayoutError, read
from .extract import TOP
from .place import Plan, Part, plan, turned
from .route import NoWay, Wires

PAD, PITCH = 100.0, 150.0       # um
WIRE, SPACE = 10.0, 6.0         # um
CROSSING = 4.0                  # um from the middle of a crossing to its ports
ROOMS = (0.0, 25.0, 60.0)       # um more between devices, when wires find no way
TRIES = 6                       # orders in which the wires look for one
_LOCK = threading.Lock()        # gdsfactory keeps one layout for the whole process


def make(schematic: dict, positions: dict | None = None, optical: dict | None = None
         ) -> tuple[bytes, Plan]:
    """(a GDS file, how it was planned) of the photonic part of a circuit. ``positions``
    gives where the editor draws each instance and pin ({"R1": (x, y), "R1,p1": ...}, y
    down); without them the instances' own coordinates are taken. The rest as in read()."""
    if positions is None:
        positions = {n: (i.get("x", 0.0), i.get("y", 0.0))
                     for n, i in schematic["instances"].items()}
    with _LOCK:
        tech.pdk()
        import gdsfactory as gf

        chip = read(schematic, optical)
        try:
            for loose in ROOMS:
                gf.clear_cache()
                planned = plan(chip, positions, loose)
                try:
                    return _draw(planned), planned
                except NoWay as exc:
                    if loose == ROOMS[-1]:
                        raise LayoutError(f"{exc}. Draw the devices farther apart") from None
        except ValueError as exc:
            if isinstance(exc, LayoutError):
                raise
            raise LayoutError(str(exc)) from exc
        finally:
            gf.clear_cache()


def _draw(planned: Plan) -> bytes:
    import gdsfactory as gf

    chip, top = planned.chip, gf.Component(name=TOP)
    for p in planned.parts.values():
        if p.cell is not None:
            _set(top << p.cell.component, p)
    strip = gf.cross_section.strip(width=chip.band.width)
    for path in chip.paths:
        if path.b is None:
            continue
        top << gf.Path(_rounded(planned.ways[path.name], chip.band.radius)).extrude(strip)
        if path.through:
            x, y = planned.ways[path.name][len(planned.ways[path.name]) // 2]
            top.add_label("+".join(n for n, _ in path.through), position=(x, y), layer=(66, 0))
    for k, (x, y) in enumerate(planned.crossings, 1):
        ref = top << _crossing(f"X${k}", chip.band)
        ref.move((x, y))
    _metal(top, planned)
    b = top.dbbox()
    cells._rect(top, (64, 0), b.left - 20, b.bottom - 20, b.right + 20, b.top + 20)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "chip.gds")
        top.write_gds(path, with_metadata=False)
        return path.read_bytes()


@functools.lru_cache(maxsize=256)
def _bend(radius: float, turn: float) -> np.ndarray:
    """An Euler bend with the ends of an arc, from the origin eastwards."""
    import gdsfactory as gf

    p = gf.path.euler(radius=radius, angle=math.degrees(abs(turn)), p=0.5, use_eff=True).points
    return p * (1.0, math.copysign(1.0, turn))


def _rounded(way: list, radius: float) -> np.ndarray:
    """The middle of a waveguide along corner points."""
    p = np.array(way, float)
    out = [p[:1]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, v = (b - a) / np.hypot(*(b - a)), (c - b) / np.hypot(*(c - b))
        turn = math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
        if abs(turn) > 1e-6:
            bend = _bend(radius, round(turn, 9))
            out.append(b - u * radius * math.tan(abs(turn) / 2)
                       + bend @ np.array([[u[0], u[1]], [-u[1], u[0]]]))
    out.append(p[-1:])
    line = np.vstack(out)
    # (bends that meet end where the next begins)
    return line[np.r_[True, np.hypot(*np.diff(line, axis=0).T) > 2e-3]]


def _set(ref, p: Part) -> None:
    """Put a device's cell where the plan has it."""
    quarter, mirror = p.turn
    if mirror:
        ref.mirror_x(0)
    ref.rotate(90 * quarter, center=(0, 0))
    dx, dy = p.shift
    ref.move((round(p.x - dx, 3), round(p.y - dy, 3)))


def _crossing(name: str, band: tech.Band):
    """Two waveguides at a right angle: gdsfactory's crossing for our width."""
    import gdsfactory as gf
    from gdsfactory.components.waveguides.crossing_waveguide import crossing_arm

    c = gf.Component(name=name)
    c << gf.components.crossing(arm=functools.partial(
        crossing_arm, cross_section=gf.cross_section.strip(width=band.width)))
    r = CROSSING
    cells._rect(c, tech.DEVICE, -r, -r, r, r)
    for port, at in (("w", (-r, 0)), ("e", (r, 0)), ("s", (0, -r)), ("n", (0, r))):
        c.add_label(f"{name}.{port}", position=at, layer=tech.PORTS)
    c.add_label(f"{name}:crossing", position=(0, 0), layer=tech.LABELS)
    return c


# ---------------------------------------------------------------------------
# metal
# ---------------------------------------------------------------------------

def _on_chip(rect: tuple, p: Part) -> tuple:
    """A rectangle of a device's cell where the device is."""
    corners = [turned(x, y, p.turn) for x in rect[::2] for y in rect[1::2]]
    (x0, y0), (x1, y1) = np.min(corners, axis=0), np.max(corners, axis=0)
    dx, dy = p.x - p.shift[0], p.y - p.shift[1]
    return tuple(round(float(v), 3) for v in (x0 + dx, y0 + dy, x1 + dx, y1 + dy))


def _box(rect: tuple):
    import klayout.db as kdb

    return kdb.Region(kdb.Box(*(round(v / measure.NM) for v in rect)))


def _metal(top, planned: Plan) -> None:
    """Bond pads above and below the devices, and the wires to them."""
    import gdsfactory as gf
    import klayout.db as kdb

    chip, pins = planned.chip, {}
    wires = Wires(WIRE, SPACE)
    owner = {pin: w.name for w in chip.wires for pin in w.pins}
    for name, p in planned.parts.items():
        if p.cell is None or not p.cell.pins:
            continue
        for pin, rect in p.cell.pins.items():
            pins[f"{name}.{pin}"] = _on_chip(rect, p)
        slot = kdb.Region()
        if "e_in" in p.cell.pins:       # a traveling-wave electrode: a net on each half of it
            a, b = p.cell.pins["e_in"], p.cell.pins["e_out"]
            x, y = (a[0] + b[2]) / 2, (a[1] + a[3]) / 2
            middle = x - 1.0, y - 6.5, x + 1.0, y + 6.5
            slot += _box(middle)
            wires.metal.append((f"{name}|", None, _on_chip(middle, p)))
        for layer in tech.METALS.values():
            for shape in (cells._region(p.cell.component, layer) - slot).each():
                whose = None
                parts = kdb.Region(shape).snapped(1000, 1000).decompose_trapezoids_to_region()
                for pin, rect in p.cell.pins.items():
                    if not kdb.Region(shape).interacting(_box(rect)).is_empty():
                        whose = owner.get(f"{name}.{pin}", f"{name}.{pin}")
                for b in (part.bbox() for part in parts.each()):
                    rect = tuple(v * measure.NM for v in (b.left, b.bottom, b.right, b.top))
                    wires.metal.append((whose or f"{name}:", None, _on_chip(rect, p)))
    if not chip.wires:
        return
    boxes = [(p.x + p.box[0], p.y + p.box[1], p.x + p.box[2], p.y + p.box[3])
             for p in planned.parts.values()]
    floor, roof = min(b[1] for b in boxes), max(b[3] for b in boxes)
    ends = {w.name: [("pin", pins[p]) for p in w.pins if p in pins] for w in chip.wires}
    for up in (True, False):
        row = []
        for w in chip.wires:
            if not w.pad or not ends[w.name]:
                continue
            x0, y0, x1, y1 = ends[w.name][0][1]
            p = planned.parts[w.pins[0].rpartition(".")[0]]
            above = (y0 + y1) / 2 >= p.y + (p.box[1] + p.box[3]) / 2
            if above == up:
                row.append(((x0 + x1) / 2, w))
        y = roof + 50.0 if up else floor - 50.0 - PAD
        for x, w in _spaced(row):
            rect = (x - PAD / 2, y, x + PAD / 2, y + PAD)
            ref = top << gf.components.pad(size=(PAD, PAD))
            ref.move((x, y + PAD / 2))
            top.add_label(f"pad:{w.name}", position=(x, y + PAD / 2), layer=tech.PORTS)
            ends[w.name].append(("pad", rect))
            wires.metal.append((w.name, 0, rect))
    # short ones first
    order = sorted(chip.wires, key=lambda w: _reach([r for _, r in ends[w.name]]))
    there = list(wires.metal)
    for attempt in range(TRIES):
        wires.metal, wires.runs, wires.vias = list(there), {}, []
        try:
            for w in order:
                first, *rest = [(w.name, 0 if kind == "pad" else None, r) for kind, r in ends[w.name]]
                if rest:
                    wires.connect(w.name, first, rest)
            break
        except NoWay:
            if attempt == TRIES - 1:
                raise
            order = [w, *(o for o in order if o is not w)]      # it goes before the others
    via = gf.components.via_stack(size=(WIRE, WIRE), layers=("M2", "M3"), vias=("via2", None))
    h = WIRE / 2
    for runs in wires.runs.values():
        for layer, a, b in runs:
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            cells._rect(top, tech.METALS["M3" if layer == 0 else "M2"],
                        x0 - h, y0 - h, x1 + h, y1 + h)
    for x, y in wires.vias:
        (top << via).move((x, y))


def _spaced(row: list) -> list:
    """Pads as near to their wishes as their pitch lets them, on a grid of 1 um."""
    row = sorted(row, key=lambda r: r[0])
    at: list[float] = []
    for want, _ in row:
        at.append(max(want, at[-1] + PITCH) if at else want)
    if at:
        shift = sum(a - want for a, (want, _) in zip(at, row)) / len(at)
        at = [round(a - shift) for a in at]
    return [(a, w) for a, (_, w) in zip(at, row)]


def _reach(rects: list) -> float:
    r = np.array(rects)
    return float(np.ptp((r[:, 0] + r[:, 2]) / 2) + np.ptp((r[:, 1] + r[:, 3]) / 2))
