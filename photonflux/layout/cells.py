"""The devices of a layout, as gdsfactory cells.

:func:`draw` gives the cell of one schematic instance. Its light comes in and goes
out at the edge of a box on the device layer, at points with the instance's port
names, and its electrical ports are rectangles of the top metal. Inside are
gdsfactory's generic devices, or simple ones drawn here where those do not have a
port outside of the ring.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import measure, tech

EAST, NORTH, WEST, SOUTH = range(4)
GAP = 0.2                       # um, between a coupler's waveguides
SPREAD, BENDS = 3.0, 12.0       # um, from a coupler's middle to its ports: aside, along
STEP = 0.5                      # degrees, of a drawn circle
TIGHTEST = 4.0                  # um, a strip's smallest radius
PIN = 10.0                      # um, the side of a ring's metal pins
MZM_LENGTH, SHIFTER_LENGTH = 2000.0, 500.0      # um, of models that have no length

# what is measured on a device, by catalog type. Everything else is off the chip.
FAMILY = {
    "dir_coupler": "coupler", "splitter": "coupler",
    "ring_mod": "ring", "ring_mod_inj": "ring", "ring_mod_thermal": "ring",
    "ring_nl": "ring", "ring_selfheat": "ring", "ring_kerr": "ring", "ring_comb": "ring",
    "pn_phase_shifter": "junction", "pn_phase_shifter_tw": "junction",
    "phase_shifter": "junction", "mzm": "modulator", "mzm_tw": "modulator",
    "photodiode": "end", "apd": "end", "grating": "end", "opt_term": "end",
}
WAVEGUIDES = {"waveguide": ("p1", "p2")}
# electrical ports that are not metal: a model's reference node, a temperature
NO_METAL = {("ring_mod", "gnd"), ("ring_mod_inj", "gnd"), ("ring_mod_thermal", "temp"),
            ("ring_nl", "gnd"), ("ring_selfheat", "gnd"), ("ring_selfheat", "lam"),
            ("ring_kerr", "gnd"), ("ring_comb", "gnd"), ("mzm_tw", "gnd"),
            ("phase_shifter", "gnd")}
# what a device does not work without: {type: {name: layer}}
_WIRED = {"M1": tech.METALS["M1"], "M2": tech.METALS["M2"]}
_JUNCTION = {"n doping": tech.N_DOPING, "p doping": tech.P_DOPING, "n contact": tech.N_CONTACT,
             "p contact": tech.P_CONTACT, **_WIRED}
NEEDS = {
    **dict.fromkeys(("ring_mod", "ring_mod_inj", "ring_mod_thermal", "pn_phase_shifter",
                     "pn_phase_shifter_tw", "phase_shifter", "mzm", "mzm_tw"), _JUNCTION),
    **dict.fromkeys(("photodiode", "apd"), {**_JUNCTION, "germanium": tech.GERMANIUM}),
    "ring_comb": {"heater": tech.HEATER, "M2": tech.METALS["M2"]},
}
# optical ports with nothing to connect: the return of a photodiode's field
UNUSED = {("photodiode", "po_n"), ("apd", "po_n")}


@dataclass
class Cell:
    component: Any
    ports: dict = field(default_factory=dict)       # optical: (x, y, side)
    pins: dict = field(default_factory=dict)        # electrical: (x0, y0, x1, y1) of M3
    measured: measure.Device | None = None


def _rect(c, layer, x0, y0, x1, y1) -> None:
    c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)


def _stack(c, x, y) -> tuple:
    """A stack of the three metals; its rectangle on the top one."""
    import gdsfactory as gf

    ref = c << gf.components.via_stack(size=(PIN, PIN), layers=("M1", "M2", "M3"),
                                       vias=("via1", "via2", None))
    ref.move((x, y))
    return x - PIN / 2, y - PIN / 2, x + PIN / 2, y + PIN / 2


# ---------------------------------------------------------------------------
# rings
# ---------------------------------------------------------------------------

GAPS = (0.2, 0.18, 0.15, 0.12, 0.1, 0.08)      # um, that a ring may be drawn with


@functools.lru_cache(maxsize=256)
def ring_shape(kappa2: float, radius: float, band: tech.Band) -> tuple[float, float]:
    """(gap, straight part) in um of a ring as long as a circle of ``radius`` that
    couples ``kappa2`` of the light: a racetrack where a circle passes too quickly."""
    from scipy.optimize import brentq

    want = math.asin(math.sqrt(min(max(kappa2, 1e-9), 0.999)))
    longest = math.pi * (radius - TIGHTEST)

    def short(gap, straight):
        """what the ring lacks of the coupling"""
        r = radius - straight / math.pi + band.width / 2
        z = np.linspace(0.0, 1.0, 1001) * min(math.sqrt(2.0 * r), r)
        curve = r - np.sqrt(r ** 2 - z ** 2)
        return want - 2.0 * np.trapezoid(band.kappa(gap + curve), z) \
            - float(band.kappa(gap)) * straight

    if short(GAPS[0], 0.0) <= 0:
        return (brentq(short, GAPS[0], 0.99, (0.0,)) if short(0.99, 0.0) > 0 else 0.99), 0.0
    for gap in GAPS:
        if short(gap, longest) <= 0:
            return gap, brentq(lambda x: short(gap, x), 0.0, longest)
    raise ValueError(f"a ring of {radius:g} um cannot couple {kappa2:g} of the light: "
                     f"{math.sin(want - short(GAPS[-1], longest)) ** 2:.2g} at most, with a gap "
                     f"of {GAPS[-1] * 1e3:.0f} nm")


def _gap_beside(kappa2: float, track: "_Track", band: tech.Band) -> float:
    """The gap [um] that couples ``kappa2`` to the other side of a racetrack."""
    from scipy.optimize import brentq

    want = math.asin(math.sqrt(min(max(kappa2, 1e-9), 0.999)))
    r = track.r + band.width / 2
    z = np.linspace(0.0, 1.0, 1001) * min(math.sqrt(2.0 * r), r)
    curve = r - np.sqrt(r ** 2 - z ** 2)

    def short(gap):
        return want - 2.0 * np.trapezoid(band.kappa(gap + curve), z) \
            - float(band.kappa(gap)) * 2 * track.half

    if short(GAPS[-1]) > 0:
        raise ValueError(f"a ring of this shape cannot couple {kappa2:g} to its second waveguide")
    return brentq(short, GAPS[-1], 0.99) if short(0.99) > 0 else 0.99


class _Track:
    """The middle of a racetrack, from which its shapes are drawn: two half circles
    of radius ``r`` and straight parts at the top and the bottom."""

    def __init__(self, c, r: float, straight: float) -> None:
        self.c, self.r, self.half = c, r, straight / 2.0

    def line(self, out: float, start: float, stop: float) -> np.ndarray:
        """Points ``out`` um outside of the middle, between two angles in degrees."""
        t = np.radians(np.linspace(start, stop, math.ceil((stop - start) / STEP) + 1))
        x, y = np.cos(t), np.sin(t)
        side = np.where(np.abs(x) < 1e-9, 0.0, np.sign(x))
        p = np.stack([(self.r + out) * x + self.half * side, (self.r + out) * y], 1)
        # a corner of each straight part where the arcs meet
        for k in np.flatnonzero(side == 0.0)[::-1]:
            way = self.half * np.sign(y[k]) * np.array([[1.0, 0.0], [-1.0, 0.0]])
            p = np.vstack([p[:k], p[k] + way, p[k + 1:]])
        return p

    def draw(self, layer, inner: float, outer: float, start=-90.0, stop=270.0) -> None:
        for a, b in ((start, (start + stop) / 2), ((start + stop) / 2, stop)):
            self.c.add_polygon(np.vstack([self.line(outer, a, b), self.line(inner, a, b)[::-1]]),
                               layer=layer)


def _ring(kind: str, s: dict, band: tech.Band) -> Cell:
    import gdsfactory as gf

    c, w = gf.Component(), band.width
    R = float(s["radius_um"])
    if R < TIGHTEST:
        raise ValueError(f"radius_um = {R:g}: a strip ring needs at least {TIGHTEST:g} um")
    active = kind in ("ring_mod", "ring_mod_inj", "ring_mod_thermal")
    drop = kind in ("ring_comb", "ring_kerr")
    first, second = ("kappa2_in", "kappa2_drop") if drop else ("kappa2", None)
    gap, straight = ring_shape(float(s[first]), R, band)
    r = R - straight / math.pi
    track = _Track(c, r, straight)
    track.draw(tech.CORE, -w / 2, w / 2)
    reach = r + straight / 2 + 4.0
    pins = {}
    if active:
        # a junction along the ring's middle, contacts on both sides, clear of the bus
        a, b = -45.0, 225.0
        inner = -min(3.0, r - 0.5)
        for layer, r0, r1 in ((tech.SLAB, inner, 3.0), ((20, 0), inner, 0.0), ((21, 0), 0.0, 3.0),
                              (tech.N_CONTACT, inner, -1.0), (tech.P_CONTACT, 1.0, 3.0),
                              (tech.METALS["M1"], 1.5, 3.0)):
            track.draw(layer, r0, r1, a, b)
        c.add_polygon(track.line(-1.5, a, b), layer=tech.METALS["M1"])
        for out in (-2.2, 2.2):
            line = track.line(out, a + 5, b - 5)
            along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
            for at in np.arange(0.5, along[-1], 1.5):
                x, y = (np.interp(at, along, line[:, k]) for k in (0, 1))
                _rect(c, (40, 0), x - 0.35, y - 0.35, x + 0.35, y + 0.35)
        top = r + 3.0 + PIN
        _rect(c, tech.VIAS["M1", "M2"], -0.35, -0.35, 0.35, 0.35)
        _rect(c, tech.METALS["M2"], -2, -2, 2, top + 2)                # over the ring
        _rect(c, tech.METALS["M2"], -PIN, top - 2, 2, top + 2)
        x = 0.7 * (r + 2.25) + straight / 2
        right = max(x, PIN)
        _rect(c, tech.METALS["M1"], x - 2, x - straight / 2 - 1, x + 2, top + 2)
        _rect(c, tech.METALS["M1"], min(x - 2, right), top - 2, right + 2, top + 2)
        pins = {"vp": _stack(c, -PIN, top), "vn": _stack(c, right, top)}
        reach = max(reach, 1.5 * PIN, right + PIN / 2)
    if kind == "ring_comb":
        track.draw(tech.HEATER, -1.25, 1.25, -50.0, 230.0)
        x, y = track.line(0.0, -50.0, -49.0)[0] + (2.0, -2.0)
        for name, side in (("hp", -1), ("hn", 1)):
            ref = c << gf.components.via_stack_heater_m3(size=(8.0, 8.0))
            ref.move((side * x, y))
            pins[name] = (side * x - 4, y - 4, side * x + 4, y + 4)
        reach = max(reach, x + 4.0)
    ports = {}
    y = -(r + w + gap)
    _rect(c, tech.CORE, -reach, y - w / 2, reach, y + w / 2)
    ports["pin"] = (-reach, y, WEST)
    ports["thru" if drop else "pout"] = (reach, y, EAST)
    if drop:
        # light goes round against the clock and leaves at the top to the west
        y = r + w + _gap_beside(float(s[second]), track, band)
        _rect(c, tech.CORE, -reach, y - w / 2, reach - 3.0, y + w / 2)
        c.add_polygon([(reach - 3.0, y - w / 2), (reach, y - 0.05), (reach, y + 0.05),
                       (reach - 3.0, y + w / 2)], layer=tech.CORE)          # the unused end
        ports["drop"] = (-reach, y, WEST)
    return Cell(c, ports, pins)


# ---------------------------------------------------------------------------
# everything else
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _coupler_bends(band: tech.Band) -> float:
    """What the bends at both ends of a coupler exchange already [rad]."""
    length = 10.0
    c, _ = _coupler_body(length, band)
    arms = list(_region(c, tech.CORE).each())
    return measure.exchange(*arms, band).angle - float(band.kappa(GAP)) * length


def _coupler_body(length: float, band: tech.Band):
    import gdsfactory as gf

    body = gf.components.coupler(gap=GAP, length=length, dy=2 * SPREAD, dx=BENDS,
                                 cross_section=gf.cross_section.strip(width=band.width))
    x0, x1 = (sorted(p.center[0] for p in body.ports)[k] for k in (0, -1))
    y = sum(p.center[1] for p in body.ports) / 4
    return body, (x0, x1, y)


def _coupler(kind: str, s: dict, band: tech.Band) -> Cell:
    """p1 (top) and p2 on the left, p3 (top) and p4 on the right. The schematic's
    splitter is one with p2 closed: its outputs are 90 degrees apart, as here."""
    import gdsfactory as gf

    coupling = float(s["coupling"]) if kind == "dir_coupler" else 1.0 - float(s["split_ratio"])
    turn = math.asin(math.sqrt(min(max(coupling, 0.0), 1.0))) - _coupler_bends(band)
    length = turn / float(band.kappa(GAP))
    if length < 0.0:
        raise ValueError(f"coupling {coupling:g}: this coupler exchanges "
                         f"{math.sin(_coupler_bends(band)) ** 2:.3g} in its bends alone")
    body, (x0, x1, y0) = _coupler_body(round(length, 3), band)
    c = gf.Component()
    c << body
    left, right = (WEST, x0), (EAST, x1)
    ports = {name: (x, y0 + side * SPREAD, way) for name, (way, x), side in
             (("p1", left, 1), ("p2", left, -1), ("p3", right, 1), ("p4", right, -1))}
    if kind == "splitter":
        x, y, _ = ports.pop("p2")
        w = band.width
        c.add_polygon([(x, y - w / 2), (x, y + w / 2), (x - 10, y + 0.05), (x - 10, y - 0.05)],
                      layer=tech.CORE)
        ports = {"p1": (x - 10, ports["p1"][1], WEST), "p2": ports["p3"], "p3": ports["p4"]}
        _rect(c, tech.CORE, x - 10, ports["p1"][1] - w / 2, x, ports["p1"][1] + w / 2)
    return Cell(c, ports)


def _bars(c) -> dict:
    """{layer of the contact under it: rectangle} of a junction's two top metal bars."""
    out = {}
    for contact in (tech.N_CONTACT, tech.P_CONTACT):
        for bar in _region(c, tech.METALS["M3"]).each():
            import klayout.db as kdb

            if not (kdb.Region(bar) & _region(c, contact)).is_empty():
                b = bar.bbox()
                out[contact] = tuple(v * measure.NM for v in (b.left, b.bottom, b.right, b.top))
    return out


def _shifter(length: float, band: tech.Band):
    """A straight junction with ``length`` um of doped waveguide."""
    import gdsfactory as gf

    taper = functools.partial(gf.components.taper_strip_to_ridge, width1=band.width,
                              width2=band.width)
    return gf.components.straight_pn(
        length=length + 20.0, taper=taper,
        cross_section=functools.partial(gf.cross_section.pn, width=band.width))


def _junction(kind: str, s: dict, band: tech.Band) -> Cell:
    length = SHIFTER_LENGTH if kind == "phase_shifter" else float(s["length_m"]) * 1e6
    if length < 5.0:
        raise ValueError(f"a junction of {length:g} um is too short to draw")
    c = _shifter(round(length, 3), band)
    bars = _bars(c)
    n, p = bars[tech.N_CONTACT], bars[tech.P_CONTACT]
    names = {"pn_phase_shifter": {"an": p, "cat": n}, "phase_shifter": {"vp": n, "vn": p}}
    pins = names.get(kind)
    if pins is None:                    # traveling-wave: the anode is the line
        x0, y0, x1, y1 = p
        end = min(PIN, (x1 - x0) / 3)
        pins = {"e_in": (x0, y0, x0 + end, y1), "e_out": (x1 - end, y0, x1, y1), "ref": n}
    ports = {name: (o.center[0], o.center[1], side) for name, o, side in
             (("p1", c.ports["o1"], WEST), ("p2", c.ports["o2"], EAST))}
    if kind == "phase_shifter":
        ports = {"pin": ports["p1"], "pout": ports["p2"]}
    return Cell(c, ports, pins)


def _modulator(kind: str, s: dict, band: tech.Band) -> Cell:
    """A Mach-Zehnder modulator: two junctions between two 1x2 couplers. Its
    cathodes are the electrical inputs, the anodes share the bias."""
    import gdsfactory as gf

    length = float(s["len_mm"]) * 1e3 if kind == "mzm_tw" else MZM_LENGTH
    c, w, half = gf.Component(), band.width, 20.0
    strip = gf.cross_section.strip(width=w)
    scale = 1.55 / band.wavelength
    split = gf.components.mmi1x2(width=w, length_mmi=round(5.5 * scale, 3), cross_section=strip)
    dy = split.ports["o2"].center[1]
    bend = gf.components.bend_s(size=(40.0, half - dy), cross_section=strip)
    arm = _shifter(length, band)
    x = split.ports["o2"].center[0] - split.ports["o1"].center[0]
    first = c << split
    first.move((-split.ports["o1"].center[0], 0))
    last = c << split
    last.mirror_x()
    end = 2 * x + 80.0 + length + 20.0
    last.move((end + split.ports["o1"].center[0], 0))
    pins, anodes, bars = {}, [], _bars(arm)
    above = 1 if bars[tech.P_CONTACT][1] > bars[tech.N_CONTACT][1] else -1
    for name, up in (("vp", 1), ("vn", -1)):
        for at, flip in ((x, False), (end - x, True)):
            b = c << bend
            if up < 0:
                b.mirror_y()
            if flip:
                b.mirror_x()
            b.move((at, up * dy))
        # its anode towards the other arm, so that they can be joined
        a, way = c << arm, -up * above
        if way < 0:
            a.mirror_y()
        a.move((x + 40.0 + 10.0, up * half))
        pins[name], anode = (_moved(bars[k], x + 50.0, up * half, way)
                             for k in (tech.N_CONTACT, tech.P_CONTACT))
        anodes.append(anode)
    (x0, _, x1, _), lows = anodes[0], sorted(a[1] for a in anodes)
    pins["bias"] = (x0, lows[0], x0 + PIN, max(a[3] for a in anodes))
    _rect(c, tech.METALS["M3"], *pins["bias"])
    return Cell(c, {"pin": (0.0, 0.0, WEST), "pout": (end, 0.0, EAST)}, pins)


def _moved(r, x, y, up):
    a, b = sorted((up * r[1], up * r[3]))
    return r[0] + x, a + y, r[2] + x, b + y


def _end(kind: str, s: dict, band: tech.Band) -> Cell:
    import gdsfactory as gf

    strip = gf.cross_section.strip(width=band.width)
    if kind == "opt_term":
        c = gf.components.terminator(length=30.0, cross_section_input=strip)
        return Cell(c, {"p1": (*c.ports["o1"].center, WEST)})
    if kind == "grating":
        c = gf.Component()
        body = c << gf.components.grating_coupler_elliptical(
            wavelength=float(s["center_wavelength_nm"]) * 1e-3,
            cross_section=strip)
        return Cell(c, {"waveguide": (*body.ports["o1"].center, WEST)})
    c = gf.Component()
    body = c << gf.components.ge_detector_straight_si_contacts()
    x, y = body.ports["o1"].center
    c.add_polygon([(x, y - 0.25), (x, y + 0.25), (x - 5, y + band.width / 2),
                   (x - 5, y - band.width / 2)], layer=tech.CORE)
    bars = _bars(c)
    return Cell(c, {"po_p": (x - 5, y, WEST)},
                {"an": bars[tech.P_CONTACT], "cat": bars[tech.N_CONTACT]})


_DRAW = {"ring": _ring, "coupler": _coupler, "junction": _junction, "modulator": _modulator,
         "end": _end}


def _region(c, layer):
    """The merged shapes of a layer of a component."""
    import klayout.db as kdb

    index = c.kcl.layout.find_layer(*layer)
    region = kdb.Region() if index is None else kdb.Region(c.kdb_cell.begin_shapes_rec(index))
    return region.merged()


def draw(name: str, kind: str, settings: dict, band: tech.Band) -> Cell:
    """The cell of instance ``name``, with its box, port names and label."""
    import gdsfactory as gf

    try:
        body = _DRAW[FAMILY[kind]](kind, settings, band)
    except KeyError as exc:
        raise ValueError(f"{name} has no setting {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    # (one name for one instance: neither character is in a schematic's names)
    c = gf.Component(name=name.replace("$", "$$").replace(".", "$"))
    c << body.component
    b = c.dbbox()
    _rect(c, tech.DEVICE, b.left, b.bottom, b.right, b.top)
    for port, (x, y, _) in body.ports.items():
        c.add_label(f"{name}.{port}", position=(x, y), layer=tech.PORTS)
    for pin, (x0, y0, x1, y1) in body.pins.items():
        c.add_label(f"{name}.{pin}", position=((x0 + x1) / 2, (y0 + y1) / 2), layer=tech.PORTS)
    c.add_label(f"{name}:{kind}", position=((b.left + b.right) / 2, (b.bottom + b.top) / 2),
                layer=tech.LABELS)
    out = Cell(c, body.ports, body.pins)
    out.measured = measure.device(FAMILY[kind], lambda layer: _region(c, layer),
                                  {n: (x, y) for n, (x, y, _) in body.ports.items()}, band)
    return out
