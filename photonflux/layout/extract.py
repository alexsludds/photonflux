"""Reads a layout back: what is joined to what, and what the shapes are worth.

Works from the polygons, and from labels that say which box is which device and where
its ports are. Labels move with their device when somebody edits the layout, in KLayout
for instance, so an edited file is read as it is and not as it was drawn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import measure, tech
from .cells import FAMILY, NEEDS
from .circuit import Chip, LayoutError, _optical_ports

NM = measure.NM
THROUGH = {"w": "e", "e": "w", "s": "n", "n": "s"}
ON = 0.005                      # um: a port's waveguide starts this near to it
GDS = b"\x00\x06\x00\x02"         # how a GDS file begins
TOP = "chip$"                   # the top cell (no instance can have this name)
MOST = 5_000_000                # corners of all shapes in a layout, each copy of a cell counted
LABELS = 5_000                  # shapes on each of the layers that say what is where


@dataclass
class Light:
    """A waveguide between two ports; ``b`` is None where it ends in nothing."""

    a: str
    b: str | None
    length: float = 0.0         # um, with the way inside both devices
    bends: float = 0.0          # turns of 90 degrees
    radius: float = math.inf    # um, the tightest
    crossings: int = 0
    width: float = 0.0          # um, on average


@dataclass
class Branch:
    """The metal from a net's hub to one device pin."""

    pin: str
    resistance: float           # Ohm
    inductance: float           # H


@dataclass
class Net:
    """The metal that joins some pins, as a star around its bond pad (or its first pin
    if it has none)."""

    pins: list
    pads: list
    branches: list = field(default_factory=list)
    at_hub: float = 0.0         # F
    at_pins: float = 0.0        # F, at each


@dataclass
class Found:
    devices: dict = field(default_factory=dict)         # {name: measure.Device}
    kinds: dict = field(default_factory=dict)
    lights: list = field(default_factory=list)
    nets: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    size: tuple = (0.0, 0.0)                            # um


def read(gds: bytes):
    """A GDS file's top cell, in units of 1 nm. Nothing else is read: KLayout would take
    any format it knows, and some of those open other files or run commands."""
    import klayout.db as kdb

    if not gds.startswith(GDS):
        raise LayoutError("not a layout file: it needs to be GDS, not compressed")
    layout = kdb.Layout()
    try:
        layout.read_bytes(gds, _options())
    except RuntimeError as exc:
        raise LayoutError(f"not a layout file: {str(exc).splitlines()[0]}") from None
    tops = layout.top_cells()
    if len(tops) > 1:                   # deleting a device in KLayout leaves its cell behind
        tops = [c for c in tops if c.name == TOP] or tops
    if len(tops) != 1:
        raise LayoutError(f"the layout has {len(tops)} top cells ("
                          f"{', '.join(c.name for c in tops[:5])}); it needs one")
    corners = _count(layout, tops[0], range(layout.layers()), _corners, 1)
    if corners > MOST:
        raise LayoutError(f"the shapes of the layout have more than {MOST:,} corners")
    for layer in (tech.DEVICE, tech.PORTS, tech.LABELS):
        if _count(layout, tops[0], [layout.layer(*layer)], lambda s: 1) > LABELS:
            raise LayoutError(f"layer {layer[0]}/{layer[1]} has more than {LABELS:,} shapes")
    if abs(layout.dbu - NM) > 1e-9:
        layout.transform(kdb.ICplxTrans(layout.dbu / NM))
        layout.dbu = NM
    return layout, tops[0]


def _options():
    """Only the layers that are looked at."""
    import klayout.db as kdb

    options = kdb.LoadLayoutOptions()
    options.layer_map = kdb.LayerMap()
    for k, layer in enumerate(tech.READ):
        options.layer_map.map(kdb.LayerInfo(*layer), k, kdb.LayerInfo(*layer))
    options.create_other_layers = False
    return options


def _corners(shape) -> int:
    if shape.is_path():
        return 2 * shape.path.num_points()
    return shape.polygon.num_points() if shape.is_polygon() else 4


def _count(layout, top, layers, of, cells: int = 0) -> int:
    """The sum of ``of(shape)`` with every copy of a cell counted, without making them;
    a cell itself counts as ``cells``."""
    size: dict = {}
    for index in layout.each_cell_bottom_up():
        cell = layout.cell(index)
        size[index] = cells + sum(of(s) for k in layers for s in cell.shapes(k).each()) \
            + sum(i.size() * size[i.cell_index] for i in cell.each_inst())
    return size[top.cell_index()]


class _Shapes:
    def __init__(self, layout, top) -> None:
        self.layout, self.top, self.known = layout, top, {}

    def region(self, layer):
        import klayout.db as kdb

        if layer not in self.known:
            index = self.layout.find_layer(*layer)
            r = kdb.Region() if index is None else kdb.Region(self.top.begin_shapes_rec(index))
            self.known[layer] = r.merged()
        return self.known[layer]

    def boxes(self, layer) -> list:
        """Every polygon of a layer by itself, though it touches others."""
        index, out = self.layout.find_layer(*layer), []
        if index is not None:
            for it in self.top.begin_shapes_rec(index).each():
                if it.shape().is_box() or it.shape().is_polygon() or it.shape().is_path():
                    out.append(it.shape().polygon.transformed(it.trans()))
        return out

    def texts(self, layer) -> list:
        index, out = self.layout.find_layer(*layer), []
        if index is not None:
            for it in self.top.begin_shapes_rec(index).each():
                if it.shape().is_text():
                    at = it.trans() * it.shape().text.trans.disp.to_p()
                    out.append((it.shape().text.string, (at.x * NM, at.y * NM)))
        return out


def extract(gds: bytes, chip: Chip) -> Found:
    """Everything a layout of ``chip`` says about itself, and where it differs."""
    layout, top = read(gds)
    shapes, found = _Shapes(layout, top), Found()
    box = top.dbbox()
    found.size = box.width(), box.height()
    ports, pins, pads, boxes = _devices(shapes, chip, found)
    _light(shapes, chip, found, ports, boxes)
    _metal(shapes, chip, found, pins, pads, boxes)
    _compare(chip, found)
    return found


def _devices(shapes: _Shapes, chip: Chip, found: Found):
    """({optical port: (x, y)}, {electrical pin: (x, y)}, {pad: (x, y)}, boxes)"""
    import klayout.db as kdb

    places = {}
    for text, at in shapes.texts(tech.PORTS):
        places.setdefault(text, []).append(at)
    outlines, boxes = shapes.boxes(tech.DEVICE), {}
    for text, (x, y) in shapes.texts(tech.LABELS):
        name, _, kind = text.partition(":")
        if kind not in FAMILY and kind != "crossing":
            continue
        at = kdb.Point(round(x / NM), round(y / NM))
        around = [p for p in outlines if p.inside(at)]
        if not around:
            found.problems.append(f"{name} has a label but no box on layer 68/0")
        elif name in boxes:
            found.problems.append(f"{name} is there twice")
        else:
            boxes[name] = min(around, key=lambda p: p.area())
            found.kinds[name] = kind
    optical, ports, pins = _optical_ports(), {}, {}
    labels: dict = {}
    for text in places:
        labels.setdefault(text.rpartition(".")[0], []).append(text)
    for name, kind in found.kinds.items():
        lights = THROUGH if kind == "crossing" else optical[kind]
        for text in labels.get(name, ()):
            (ports if text.rpartition(".")[2] in lights else pins)[text] = places[text][0]
    pads = {t[4:]: at[0] for t, at in places.items() if t.startswith("pad:")}
    for name, outline in boxes.items():
        kind = found.kinds[name]
        if kind == "crossing":
            continue
        area = kdb.Region(outline)
        mine = {p.rpartition(".")[2]: at for p, at in ports.items() if p.rpartition(".")[0] == name}
        missing = [p for p in optical[kind] if p not in mine]
        found.devices[name] = measure.Device(
            notes=[f"no label on layer 1/10 says where {', '.join(missing)} is"]) if missing else \
            measure.device(FAMILY[kind], lambda layer: (shapes.region(layer) & area).merged(),
                           mine, chip.band)
        found.problems += [f"{name}: {n}" for n in found.devices[name].notes]
        found.problems += [f"{name}: its {what} is missing" for what, layer in NEEDS.get(kind, {}).items()
                           if (shapes.region(layer) & area).is_empty()]
    return ports, pins, pads, boxes


# ---------------------------------------------------------------------------
# light
# ---------------------------------------------------------------------------

def _light(shapes: _Shapes, chip: Chip, found: Found, ports: dict, boxes: dict) -> None:
    import klayout.db as kdb

    width = chip.band.width
    guides = shapes.region(tech.CORE) - kdb.Region(list(boxes.values()))
    pieces, at_port = [], {}
    for polygon in guides.merged().each():
        ends = [p for p, at in ports.items() if _on(polygon, at)]
        size, mean = measure.strip(polygon, 2 * width)
        if not ends and size < 0.01:
            continue                            # a sliver of rounding
        turns, radius = measure.turning(polygon, width)
        pieces.append((ends, size, mean, turns, radius))
        middle = polygon.bbox().center()
        where = f"({middle.x * NM:.0f}, {middle.y * NM:.0f})"
        if not ends:
            found.problems.append(f"the waveguide around {where} um is joined to nothing")
        elif len(ends) > 2:
            found.problems.append(f"{', '.join(sorted(ends))} meet in one waveguide")
        for p in ends:
            if p in at_port:
                found.problems.append(f"two waveguides start at {p}")
            at_port[p] = len(pieces) - 1
    # devices side by side need no waveguide between them
    names = sorted(ports)
    for k, p in enumerate(names):
        for q in names[k + 1:]:
            if p.rpartition(".")[0] != q.rpartition(".")[0] and p not in at_port \
                    and q not in at_port and math.dist(ports[p], ports[q]) < ON:
                pieces.append(([p, q], 0.0, width, 0.0, math.inf))
                at_port[p] = at_port[q] = len(pieces) - 1
    seen = set()
    for start in names:
        name, _, _ = start.rpartition(".")
        if found.kinds[name] == "crossing" or start in seen:
            continue
        light, at, passed = Light(start, None), start, set()
        weight = 0.0
        while at in at_port:
            if at in passed:
                found.problems.append(f"the waveguide from {start} leads back to {at}")
                break
            passed.add(at)
            ends, size, mean, turns, radius = pieces[at_port[at]]
            light.length += size
            light.bends += turns
            light.radius = min(light.radius, radius)
            weight += size * mean
            others = [p for p in ends if p != at]
            if len(others) != 1:
                break
            device, _, port = others[0].rpartition(".")
            if found.kinds[device] != "crossing":
                light.b = others[0]
                break
            light.crossings += 1
            at = f"{device}.{THROUGH[port]}"
            light.length += math.dist(ports[others[0]], ports[at])
            weight += math.dist(ports[others[0]], ports[at]) * width
        else:
            if at == start:
                continue                        # nothing here at all
        light.width = weight / light.length if light.length else width
        for end in (light.a, light.b):
            if end is not None:
                device, _, port = end.rpartition(".")
                light.length += found.devices[device].inside.get(port, 0.0)
        seen.update((start, light.b))
        found.lights.append(light)


def _on(polygon, at: tuple) -> bool:
    import klayout.db as kdb

    x, y, r = round(at[0] / NM), round(at[1] / NM), round(ON / NM)
    b = polygon.bbox()
    if not (b.left - r <= x <= b.right + r and b.bottom - r <= y <= b.top + r):
        return False
    probe = kdb.Region(kdb.Box(x - r, y - r, x + r, y + r))
    return not kdb.Region(polygon).interacting(probe).is_empty()


# ---------------------------------------------------------------------------
# metal
# ---------------------------------------------------------------------------

def _metal(shapes: _Shapes, chip: Chip, found: Found, pins: dict, pads: dict, boxes: dict) -> None:
    import klayout.db as kdb

    # a traveling-wave electrode is the device's own: its two ends are two pins
    slots = kdb.Region()
    for name, kind in found.kinds.items():
        if kind == "pn_phase_shifter_tw" and {f"{name}.e_in", f"{name}.e_out"} <= set(pins):
            a, b = (np.array(pins[f"{name}.{p}"]) for p in ("e_in", "e_out"))
            along = (b - a) / max(np.hypot(*(b - a)), NM)
            across = np.array([-along[1], along[0]])
            slots += kdb.Region(kdb.Polygon([kdb.Point(*(round(v / NM) for v in (a + b) / 2 + u * along + w * across))
                                             for u, w in ((-1, -6.5), (1, -6.5), (1, 6.5), (-1, 6.5))]))
    metal = {k: shapes.region(v) - slots for k, v in tech.METALS.items()}
    layers = {k: list(r.merged().each()) for k, r in metal.items()}
    nodes = [(k, i) for k, polygons in layers.items() for i in range(len(polygons))]
    parent = {n: n for n in nodes}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def under(layer, region):
        """The polygons of a layer that a region touches."""
        b = region.bbox()
        return [i for i, p in enumerate(layers[layer]) if p.bbox().touches(b)
                and not kdb.Region(p).interacting(region).is_empty()]

    for (low, high), layer in tech.VIAS.items():
        both = shapes.region(layer).sized(1500).merged() & metal[low] & metal[high]
        for blob in both.merged().each():
            blob = kdb.Region(blob)
            joined = [(low, i) for i in under(low, blob)] + [(high, i) for i in under(high, blob)]
            for n in joined[1:]:
                parent[find(n)] = find(joined[0])

    def net_of(at):
        probe = kdb.Region(kdb.Box(*(round(v / NM) + d for v, d in zip((*at, *at), (-5, -5, 5, 5)))))
        for layer in ("M3", "M2", "M1"):
            for i in under(layer, probe):
                return find((layer, i))
        return None

    groups, open_pins = {}, {}
    wanted = {p for w in chip.wires for p in w.pins}
    for kind, places in (("pin", pins), ("pad", pads)):
        for name, at in places.items():
            if kind == "pin" and name not in wanted:
                open_pins[name] = at
                continue
            net = net_of(at)
            if net is None:
                found.problems.append(f"no metal at {'the pad of ' if kind == 'pad' else ''}{name}")
            else:
                groups.setdefault(net, {"pin": [], "pad": []})[kind].append(name)
    loose: dict = {}
    for name, at in open_pins.items():
        if (net := net_of(at)) is None:
            continue
        others = [n for names in groups[net].values() for n in names] if net in groups \
            else loose.setdefault(net, [])
        if others:
            found.problems.append(f"{name} is joined to {', '.join(others)}, in the schematic to nothing")
        if net in loose:
            loose[net].append(name)
    inside = kdb.Region(list(boxes.values()))
    for net, members in groups.items():
        region = {k: kdb.Region([p for i, p in enumerate(layers[k]) if find((k, i)) == net])
                  for k in layers}
        members = {kind: sorted(names) for kind, names in members.items()}
        spots = [(pads if kind == "pad" else pins)[n] for kind in ("pad", "pin")
                 for n in members[kind]]
        found.nets.append(_parasitics(members, region, inside, spots, shapes))


def _parasitics(members: dict, region: dict, inside, places: list, shapes: _Shapes) -> Net:
    """``places`` are where the labels of the pads and then of the pins are."""
    import klayout.db as kdb

    out = Net(members["pin"], members["pad"])
    metals, pads = tech.metals(), len(out.pads)
    ends = [*out.pads, *out.pins]
    # each end is where it is at one potential: a pad, or a device's own metal bar
    spots = []
    for k, place in enumerate(places):
        x, y = (round(v / NM) for v in place)
        at = kdb.Region(kdb.Box(x - 5, y - 5, x + 5, y + 5))
        if k < pads:
            whole = region["M3"].sized(-20000).sized(20000)          # not the wires
        else:
            whole = (region["M3"] + region["M2"]).merged() & inside
        spot = whole.merged().interacting(at)
        spots.append((spot if not spot.is_empty() else at.sized(3000)).bbox())
    pad = kdb.Region([kdb.Polygon(b) for b in spots[:pads]]).merged()
    wires, taken, farads = {}, kdb.Region(), 0.0
    for name in ("M1", "M2", "M3"):                                  # what is lowest counts
        wire = (region[name] - inside - pad - taken).merged()
        farads += metals[name].capacitance(wire.area() * NM * NM, 0.0)
        taken = (taken + region[name]).merged()
        wires[name] = (region[name] - inside - pad).merged()
    outline = (wires["M1"] + wires["M2"] + wires["M3"]).merged()
    farads += metals["M3"].capacitance(0.0, outline.perimeter() * NM)
    out.at_hub = metals["M3"].capacitance(pad.area() * NM * NM, pad.perimeter() * NM) + farads / 2
    if len(ends) < 2:
        out.at_hub += farads / 2
        return out
    out.at_pins = farads / 2 / (len(ends) - 1)
    ohms = _resistances(region, spots, shapes)
    # as wide as the wires are on average, a wire of this resistance is so long
    area, edge = outline.area() * NM * NM, outline.perimeter() * NM
    width = edge / 4 - math.sqrt(max((edge / 4) ** 2 - area, 0.0)) if area else 10.0
    for name, r, spot in zip(ends[1:], ohms, spots[1:]):
        if spot == spots[0]:                    # one piece of metal: nothing in between
            continue
        length = r / metals["M3"].sheet * width if math.isfinite(r) else 0.0
        length = min(length, area / width if width else 0.0)
        out.branches.append(Branch(name, r, metals["M3"].inductance(length, width)))
    return out


def _resistances(region: dict, spots: list, shapes: _Shapes) -> list[float]:
    """From the first spot to each of the others [Ohm], by KLayout's extractor."""
    import klayout.db as kdb
    import klayout.pex as pex

    stack, metals = pex.RExtractorTech(), tech.metals()
    geometry, layers = {}, ("M1", "M2", "M3")
    for k, name in enumerate(layers):
        c = pex.RExtractorTechConductor()
        c.layer, c.resistance, c.algorithm = k, metals[name].sheet, pex.Algorithm.SquareCounting
        stack.add_conductor(c)
        geometry[k] = region[name].merged()
    for k, ((low, high), layer) in enumerate(tech.VIAS.items(), len(layers)):
        v = pex.RExtractorTechVia()
        v.cut_layer, v.bottom_conductor, v.top_conductor = k, layers.index(low), layers.index(high)
        gap = metals[high].height - metals[low].height - metals[low].thickness
        v.resistance, v.merge_distance = tech.ALUMINIUM * gap, 1.5
        stack.add_via(v)
        geometry[k] = shapes.region(layer) & geometry[layers.index(low)] & geometry[layers.index(high)]
    ports = {2: [kdb.Polygon(b) for b in spots]}
    for b in spots:                             # one potential all over
        geometry[2] += kdb.Region(b)
    geometry[2].merge()
    net = pex.RNetExtractor(NM).extract(stack, geometry, {}, ports)
    nodes = {n.object_id(): k for k, n in enumerate(net.each_node())}
    G = np.zeros((len(nodes), len(nodes)))
    for e in net.each_element():
        i, j, g = nodes[e.a().object_id()], nodes[e.b().object_id()], 1.0 / max(e.resistance(), 1e-9)
        G[[i, j], [i, j]] += g
        G[[i, j], [j, i]] -= g
    at = {n.port_index(): nodes[n.object_id()] for n in net.each_node()
          if n.type() == pex.RNodeType.PolygonPort}
    out = []
    for k in range(1, len(spots)):
        if 0 not in at or k not in at:
            out.append(math.inf)
            continue
        keep = [i for i in range(len(G)) if i != at[0]]
        reached = _joined(G, at[0])
        if at[k] not in reached:
            out.append(math.inf)
            continue
        keep = [i for i in reached if i != at[0]]
        current = np.zeros(len(keep))
        current[keep.index(at[k])] = 1.0
        out.append(float(np.linalg.solve(G[np.ix_(keep, keep)], current)[keep.index(at[k])]))
    return out


def _joined(G: np.ndarray, start: int) -> list[int]:
    seen, todo = {start}, [start]
    while todo:
        for j in np.flatnonzero(G[todo.pop()]):
            if j not in seen:
                seen.add(int(j))
                todo.append(int(j))
    return sorted(seen)


# ---------------------------------------------------------------------------
# against the schematic
# ---------------------------------------------------------------------------

def _compare(chip: Chip, found: Found) -> None:
    say = found.problems.append
    for name, (kind, _) in chip.devices.items():
        if name not in found.kinds:
            say(f"{name} ({kind}) is missing")
        elif found.kinds[name] != kind:
            say(f"{name} is a {found.kinds[name]}, in the schematic a {kind}")
    for name, kind in found.kinds.items():
        if name not in chip.devices and kind != "crossing":
            say(f"{name} ({kind}) is not in the schematic")
    want = {frozenset((p.a, p.b)) for p in chip.paths if p.b is not None}
    have = {frozenset((x.a, x.b)) for x in found.lights if x.b is not None}
    for pair in sorted(want - have, key=sorted):
        say(f"no waveguide from {' to '.join(sorted(pair))}")
    for pair in sorted(have - want, key=sorted):
        say(f"a waveguide from {' to '.join(sorted(pair))} is not in the schematic")
    for x in found.lights:
        if x.b is None and any(x.a in pair for pair in want):
            say(f"the waveguide from {x.a} ends in nothing")
        elif x.b is not None and abs(x.width / chip.band.width - 1.0) > 0.02:
            say(f"the waveguide from {x.a} to {x.b} is {x.width:.3f} um wide on average, "
                f"not {chip.band.width:g}")
    of = {pin: k for k, n in enumerate(found.nets) for pin in n.pins}
    of_pad = {pad: k for k, n in enumerate(found.nets) for pad in n.pads}
    owner = {pin: w.name for w in chip.wires for pin in w.pins}
    for w in chip.wires:
        nets = {of.get(p) for p in w.pins} | ({of_pad.get(w.name)} if w.pad else set())
        if len(nets) > 1 or None in nets:
            parts = [*w.pins, *(["its pad"] if w.pad else [])]
            say(f"open: {', '.join(parts)} are not joined")
    for n in found.nets:
        names = {owner[p] for p in n.pins} | set(n.pads)
        if len(names) > 1:
            say(f"short: {' and '.join(sorted(names))}")
