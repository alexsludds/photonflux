"""What of a schematic goes on the chip, and how its parts are joined.

Photonic devices are drawn (cells.FAMILY). Lasers, fibers, sources, transistors and
everything else stay off the chip: light reaches it through grating couplers and
current through bond pads.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import tech
from .cells import FAMILY, NO_METAL, UNUSED, WAVEGUIDES


LONGEST = 5e4                   # um of waveguide between two devices


class LayoutError(ValueError):
    """The circuit cannot be laid out, and why."""


def _ends(wire) -> tuple[str, str]:
    return tuple(wire) if isinstance(wire, (list, tuple)) else (wire["from"], wire["to"])


def _split(pin: str) -> tuple[str, str]:
    name, _, port = pin.partition(",")
    return name, port


def nets(schematic: dict) -> list[list[str]]:
    """The pins of each net, in the order of the wires. All grounds are one."""
    parent: dict[str, str] = {}

    def find(p):
        parent.setdefault(p, p)
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    grounds = [f"{n},p1" for n, i in schematic["instances"].items() if i["type"] == "ground"]
    for a, b in [*map(_ends, schematic.get("wires") or []), *zip(grounds, grounds[1:])]:
        parent[find(b)] = find(a)
    out: dict[str, list[str]] = {}
    for p in list(parent):
        out.setdefault(find(p), []).append(p)
    return list(out.values())


@dataclass
class Path:
    """A waveguide from one device to another: ``a`` and ``b`` are "INSTANCE.port" of a
    device, or None where it ends. ``through`` names the schematic's waveguides on it and
    how each is passed (True: from p1 to p2); ``length`` is their length in um."""

    a: str
    b: str | None
    through: list = field(default_factory=list)
    length: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.a}-{self.b}"


@dataclass
class Wire:
    """An electrical net on the chip: device ``pins``, and the pad to the outside if
    the schematic's net goes there."""

    name: str
    pins: list
    pad: bool


@dataclass
class Chip:
    band: tech.Band
    devices: dict                       # {name: (type, settings)}, grating couplers added
    paths: list
    wires: list
    added: dict                         # {grating coupler: the pin outside}
    outside: list                       # instances that are not on the chip
    notes: list = field(default_factory=list)


def read(schematic: dict) -> Chip:
    instances = schematic["instances"]
    known = {n: i for n, i in instances.items() if i["type"] in FAMILY}
    guides = {n: i for n, i in instances.items() if i["type"] in WAVEGUIDES}
    every = nets(schematic)
    for pins in every:
        # what the light meets beyond a grating coupler, and a terminator there
        names = [_split(p)[0] for p in pins]
        away = any(n in known and known[n]["type"] == "grating" and p == f"{n},grating"
                   for n, p in zip(names, pins))
        for n in names:
            if n in known and (away and known[n]["type"] != "grating"
                               or known[n]["type"] == "opt_term"
                               and not any(m in known or m in guides for m in names if m != n)):
                del known[n]
    if not known and not guides:
        raise LayoutError("no part of this circuit has a layout: it needs photonic devices "
                          "(couplers, rings, modulators, photodiodes, waveguides)")
    band = tech.band(_wavelength(instances))
    chip = Chip(band, {n: (i["type"], dict(i.get("settings") or {})) for n, i in known.items()},
                [], [], {}, sorted(n for n, i in instances.items() if i["type"] != "ground"
                                   and n not in known and n not in guides))
    optical = _optical_ports()
    join: dict[str, str] = {}
    for pins in every:
        light, metal, other = [], [], []
        for p in pins:
            name, port = _split(p)
            kind = instances.get(name, {}).get("type")
            if (kind, port) in UNUSED or (kind, port) in NO_METAL:
                continue
            if name in guides or port in optical.get(kind, ()):
                light.append(p)
            elif name in known and not (kind == "grating"):
                metal.append(p)
            elif name not in known:
                other.append(p)
        if len(light) > 2 or len(light) == 2 and other and any(
                instances[_split(p)[0]]["type"] != "ground" for p in other):
            raise LayoutError(f"{', '.join(pins)} are one net: light in a waveguide goes "
                              "from one port to one other. Put a splitter there")
        other = [p for p in other if instances.get(_split(p)[0], {}).get("type") != "ground"]
        if len(light) == 2:
            join[light[0]], join[light[1]] = light[1], light[0]
        elif len(light) == 1 and other:
            join[light[0]] = other[0]
        if metal:
            grounded = any(instances.get(_split(p)[0], {}).get("type") == "ground" for p in pins)
            names = [p.replace(",", ".") for p in metal]
            if grounded:                # a return for each, next to it
                chip.wires += [Wire(f"GND_{n}", [n], True) for n in names]
            elif other or len(names) > 1:
                chip.wires.append(Wire(names[0], names, bool(other)))
            else:
                chip.notes.append(f"{names[0]} is not connected")
    _trace(chip, guides, optical, join)
    return chip


def _optical_ports() -> dict:
    ports = {"dir_coupler": ("p1", "p2", "p3", "p4"), "splitter": ("p1", "p2", "p3"),
             "grating": ("waveguide",), "opt_term": ("p1",), "photodiode": ("po_p",),
             "apd": ("po_p",), "ring_comb": ("pin", "thru", "drop"),
             "ring_kerr": ("pin", "thru", "drop"), "pn_phase_shifter": ("p1", "p2"),
             "pn_phase_shifter_tw": ("p1", "p2")}
    return {kind: ports.get(kind, ("pin", "pout")) for kind in FAMILY}


def _wavelength(instances: dict) -> float:
    """The first laser's wavelength [nm], or that of a part made for one."""
    for key in ("wavelength_nm", "lambda_nm", "center_wavelength_nm", "lambda_res_nm"):
        for i in instances.values():
            value = (i.get("settings") or {}).get(key)
            if value and (key != "wavelength_nm" or i["type"] == "cw_laser"):
                return float(value)
    return 1310.0


def _trace(chip: Chip, guides: dict, optical: dict, join: dict) -> None:
    """Follow the light from every port through the waveguides to the next device."""
    done = set()

    def follow(pin):
        """(the device port, pin outside or None at the end, waveguides on the way)"""
        through = []
        while True:
            to = join.get(pin)
            if to is None:
                return None, through
            name, port = _split(to)
            if name not in guides:
                return to, through
            if any(name == n for n, _ in through):
                raise LayoutError(f"{name} is joined to itself")
            done.add(name)
            through.append((name, port == "p1"))
            pin = f"{name},{'p2' if port == 'p1' else 'p1'}"

    def length(through):
        return sum(float((guides[n].get("settings") or {}).get("length_m", 0.0)) * 1e6
                   for n, _ in through)

    def end(pin):
        """The pin's name in the layout; a grating coupler where light leaves the chip."""
        name, port = _split(pin)
        if name in chip.devices:
            return f"{name}.{port}"
        new = f"IO_{name}_{port}"
        chip.devices[new] = ("grating", {"center_wavelength_nm": chip.band.wavelength * 1e3})
        chip.added[new] = pin
        return f"{new}.waveguide"

    seen = set()
    starts = [f"{n},{p}" for n, (kind, _) in list(chip.devices.items()) for p in optical[kind]]
    for pin in starts:
        if pin in seen:
            continue
        seen.add(pin)
        to, through = follow(pin)
        if to is None and not through:
            chip.notes.append(f"{pin.replace(',', '.')} is open: it reflects")
            continue
        if to is not None:
            seen.add(to)
        chip.paths.append(Path(end(pin), to and end(to), through, length(through)))
    for name in guides:                     # between two things outside
        if name in done:
            continue
        (a, before), (b, after) = follow(f"{name},p1"), follow(f"{name},p2")
        through = [(n, not w) for n, w in reversed(before)] + [(name, True)] + after
        if a is None or b is None:
            chip.notes.append(f"{name} is open: it is not drawn")
            continue
        chip.paths.append(Path(end(a), end(b), through, length(through)))
    for p in chip.paths:
        if p.length > LONGEST:
            raise LayoutError(f"{' and '.join(n for n, _ in p.through)}: {p.length * 1e-6:.3g} m of "
                              "waveguide do not fit on a chip. A fiber stays off it")
