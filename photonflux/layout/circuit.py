"""What of a schematic goes on the chip, and how its parts are joined.

Photonic devices are drawn (cells.FAMILY). Lasers, fibers, sources, transistors and
everything else stay off the chip: light reaches it through grating couplers and
current through bond pads.
"""
from __future__ import annotations

import math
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
    guides: dict                        # {name: settings} of the schematic's waveguides
    outside: list                       # instances that are not on the chip
    paths: list = field(default_factory=list)
    wires: list = field(default_factory=list)
    added: dict = field(default_factory=dict)       # {grating coupler: the pin outside}
    beyond: dict = field(default_factory=dict)      # {grating coupler: what its light meets}
    notes: list = field(default_factory=list)

    def meets(self, end: str) -> str:
        """Where a path's end "INSTANCE.port" leads: the device, or for a grating coupler
        whatever its light meets outside. Paths that end at one place may interfere."""
        name = end.rpartition(".")[0]
        return self.beyond.get(name, name)


def read(schematic: dict, optical: dict | None = None) -> Chip:
    """What of a schematic goes on the chip. Its parts need all of their settings
    (webapp/layouts.complete puts the defaults in). ``optical`` {type: its optical ports}
    of the parts outside tells which of those light joins there."""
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
    for n, i in guides.items():
        for key, least in (("length_m", 0.0), ("loss_dB_cm", -math.inf)):
            if not least <= float(i["settings"][key]) < math.inf:
                raise LayoutError(f"{n}: {key} = {i['settings'][key]} cannot be drawn")
    band = tech.band(_wavelength(instances))
    chip = Chip(band, {n: (i["type"], dict(i.get("settings") or {})) for n, i in known.items()},
                {n: dict(i.get("settings") or {}) for n, i in guides.items()},
                sorted(n for n, i in instances.items() if i["type"] != "ground"
                       and n not in known and n not in guides))
    for n, i in instances.items():
        nm = (i.get("settings") or {}).get("wavelength_nm")
        if i["type"] == "cw_laser" and nm and not _same_band(float(nm), band):
            chip.notes.append(f"{n} is at {float(nm):g} nm, but the chip is drawn for the {band.name} "
                              "band: its couplings are not those of this light.")
        if n in known and i["type"] == "ring_mod" and (i.get("settings") or {}).get("kappa2_drop"):
            chip.notes.append(f"{n}: kappa2_drop has no waveguide in the layout.")
    group = _together(instances, every, {**(optical or {}), "grating": ("grating",)},
                      [*chip.outside, *(n for n, i in known.items() if i["type"] == "grating")])
    chip.beyond = {n: group[n] for n, i in known.items() if i["type"] == "grating"}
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
    _trace(chip, optical, join, group)
    return chip


def _same_band(nm: float, band: tech.Band) -> bool:
    try:
        return tech.band(nm) is band
    except ValueError:
        return False


def _together(instances: dict, every: list, optical: dict, parts: list) -> dict:
    """{part: the place its light goes to}, one for all that light joins off the chip."""
    group = {n: f"beyond {n}" for n in parts}       # (no instance has such a name)
    for pins in every:
        ends = [_split(p) for p in pins]
        if any(instances.get(n, {}).get("type") == "ground" for n, _ in ends):
            continue
        lit = [group[n] for n, port in ends
               if n in group and port in optical.get(instances[n]["type"], ())]
        group = {n: lit[0] if g in lit else g for n, g in group.items()}
    return group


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


def _trace(chip: Chip, optical: dict, join: dict, group: dict) -> None:
    """Follow the light from every port through the waveguides to the next device."""
    guides, done = chip.guides, set()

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
        return sum(float(guides[n]["length_m"]) * 1e6 for n, _ in through)

    def end(pin):
        """The pin's name in the layout; a grating coupler where light leaves the chip."""
        name, port = _split(pin)
        if name in chip.devices:
            return f"{name}.{port}"
        new = f"IO${name}.{port}"           # ($ is in no name of a schematic)
        chip.devices[new] = ("grating", {"center_wavelength_nm": chip.band.wavelength * 1e3})
        chip.added[new], chip.beyond[new] = pin, group.get(name, new)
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
