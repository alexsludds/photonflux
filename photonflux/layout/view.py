"""A layout as plain data: for the editor's Layout tab and the command line."""
from __future__ import annotations

import math

from . import tech
from .circuit import Chip
from .extract import Found, _Shapes, read
from .place import closing, interfering, match

# what the picture shows, from the bottom up: (name, layers)
LAYERS = (("slab", [tech.SLAB, (2, 0)]), ("n", [(20, 0), (22, 0), tech.N_CONTACT]),
          ("p", [(21, 0), (23, 0), tech.P_CONTACT]), ("silicon", [tech.CORE]), ("germanium", [(5, 0)]),
          ("heater", [tech.HEATER]), ("M1", [tech.METALS["M1"]]), ("M2", [tech.METALS["M2"]]),
          ("M3", [tech.METALS["M3"]]))


def polygons(gds: bytes) -> dict:
    """{"size": [x0, y0, x1, y1], "layers": [{"name", "shapes": [[ring, ...], ...]}],
    "devices": [{"name", "kind", "box"}], "pads": [...]} in um. A ring is a flat list of
    coordinates; the ones after the first are holes."""
    import klayout.db as kdb

    layout, top = read(gds)
    shapes = _Shapes(layout, top)
    out = {"layers": [], "devices": [], "pads": []}

    def ring(points):
        return [round(v * 1e-3, 3) for p in points for v in (p.x, p.y)]

    for name, layers in LAYERS:
        region = kdb.Region()
        for layer in layers:
            region += shapes.region(layer)
        found = [[ring(p.each_point_hull()), *(ring(p.each_point_hole(k)) for k in range(p.holes()))]
                 for p in region.merged().smoothed(2).each()]
        if found:
            out["layers"].append({"name": name, "shapes": found})
    boxes = shapes.boxes(tech.DEVICE)
    for text, (x, y) in shapes.texts(tech.LABELS):
        name, _, kind = text.partition(":")
        at = kdb.Point(round(x * 1e3), round(y * 1e3))
        around = [p.bbox() for p in boxes if p.inside(at)]
        if kind and around:
            b = min(around, key=lambda b: b.area())
            out["devices"].append({"name": name, "kind": kind,
                                   "box": [round(v * 1e-3, 3) for v in (b.left, b.bottom, b.right, b.top)]})
    out["pads"] = [{"name": t[4:], "at": [round(x, 3), round(y, 3)]}
                   for t, (x, y) in shapes.texts(tech.PORTS) if t.startswith("pad:")]
    b = top.dbbox()
    out["size"] = [round(v, 3) for v in (b.left, b.bottom, b.right, b.top)]
    return out


def _phases(chip: Chip, lights: dict) -> list[str]:
    """Where the layout's lengths change what interferes."""
    have = {p.name: lights[frozenset((p.a, p.b))].length for p in chip.paths
            if p.b is not None and frozenset((p.a, p.b)) in lights}
    if len(have) < sum(p.b is not None for p in chip.paths):
        return []                               # (something is missing: said elsewhere)
    out, back = [], closing(chip)
    ends = {p.name: (p.a, p.b) for p in chip.paths}

    def say(um):
        return f"{abs(um):.4g} um" if abs(um) >= 1.0 else f"{abs(um) * 1e3:.0f} nm"

    for name, m in match(chip, have, {}, {}).items():
        (a, b), more = ends[name], have[name] - m.wanted
        way = f"The way from {a} to {b}"
        outside = sum(e.rpartition(".")[0] in chip.beyond for e in (a, b))
        if abs(m.off) > 0.01 and outside:
            out.append(f"{way} is {say(m.off)} too {'long' if m.off > 0 else 'short'} if light "
                       "interferes by way of parts off the chip.")
        elif abs(m.off) > 0.01:
            out.append(f"{way} makes its ring {say(m.off)} longer than in the schematic: the devices "
                       "leave no shorter one." if name in back and m.off > 0 else
                       f"{way} is {say(m.off)} too {'long' if m.off > 0 else 'short'} for the "
                       "interference in the schematic.")
        elif abs(more) > 0.01 and outside == 2:
            out.append(f"{way} is {say(more)} {'longer' if more > 0 else 'shorter'} than in the "
                       "schematic. That matters if the parts at its ends reflect light.")
    # a modulator's model says nothing of the way through it
    beside = {e.rpartition(".")[0] for p in interfering(chip) for e in (p.a, p.b)}
    out += [f"{name} is on one of several ways that light can take. The length of the way through it "
            "is not in the simulation, nor made up for in the others."
            for name, (kind, _) in chip.devices.items() if kind in ("mzm", "mzm_tw") and name in beside]
    return out


def _plainly(text: str, chip: Chip) -> str:
    """A message with the schematic's names for the grating couplers added to it."""
    for name, pin in sorted(chip.added.items(), reverse=True):      # (one may begin another)
        pin = pin.replace(",", ".")
        text = text.replace(f"{name}.waveguide", pin).replace(name, f"the grating coupler of {pin}")
    return text


def report(chip: Chip, found: Found) -> dict:
    """What was read from a layout, next to what the schematic asked for."""
    def number(v):
        return float(f"{v:.7g}") if math.isfinite(v) else None

    lights = {frozenset((x.a, x.b)): x for x in found.lights if x.b is not None}
    guides = []
    for p in chip.paths:
        x = lights.get(frozenset((p.a, p.b)))
        if p.b is not None:
            guides.append({
                "from": p.a, "to": p.b, "through": [n for n, _ in p.through],
                "schematic_um": number(p.length),
                **({} if x is None else {
                    "length_um": number(x.length), "bends": round(x.bends, 1),
                    "radius_um": number(x.radius), "crossings": x.crossings})})
    return {
        "band": chip.band.name, "size_um": [round(v, 1) for v in found.size],
        "problems": [_plainly(p, chip) for p in found.problems],
        "notes": [_plainly(n, chip) for n in (*chip.notes, *_phases(chip, lights))],
        "off_chip": chip.outside,
        "added": chip.added,
        "devices": [{"name": n, "kind": found.kinds[n],
                     "measured": {k: number(v) for k, v in d.params.items()}}
                    for n, d in found.devices.items()],
        "waveguides": guides,
        "nets": [{"pins": n.pins, "pads": n.pads, "pad_fF": number(n.at_hub * 1e15),
                  "pin_fF": number(n.at_pins * 1e15),
                  "branches": [{"pin": b.pin, "ohm": number(b.resistance),
                                "pH": number(b.inductance * 1e12)} for b in n.branches]}
                 for n in found.nets]}
