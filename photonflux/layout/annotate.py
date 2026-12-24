"""Puts what a layout is worth back into its schematic."""
from __future__ import annotations

import copy
import math

from .circuit import Chip, _ends, _split, nets
from .extract import Found

SIZE = (80.0, 60.0)              # px, of a symbol nobody gave the size of
# what is measured on a device, and the setting it belongs to: (its name, scale)
SETTINGS = {
    "dir_coupler": {"coupling": ("coupling", 1.0)},
    "pn_phase_shifter": {"length_um": ("length_m", 1e-6)},
    "pn_phase_shifter_tw": {"length_um": ("length_m", 1e-6)},
    "ring_comb": {k: (k, 1.0) for k in ("radius_um", "kappa2_in", "kappa2_drop")},
    "ring_kerr": {k: (k, 1.0) for k in ("radius_um", "kappa2_in", "kappa2_drop")},
    **{kind: {"radius_um": ("radius_um", 1.0), "kappa2": ("kappa2", 1.0)}
       for kind in ("ring_mod", "ring_mod_inj", "ring_mod_thermal", "ring_nl", "ring_selfheat")},
}


def annotate(schematic: dict, chip: Chip, found: Found, sizes: dict | None = None
             ) -> tuple[dict, list[dict]]:
    """(the schematic with the layout's lengths, couplings and wires, what changed).

    Waveguides take the length and loss of their layout, or are added where the
    schematic joined two ports directly. Each electrical net to a pad gets the
    resistance, inductance and capacitance of its metal. ``sizes`` {type: (w, h)} of the
    editor's symbols keep the added ones apart."""
    out = copy.deepcopy(schematic)
    out.setdefault("wires", [])
    edit = _Edit(out, sizes or {})
    changes: list[dict] = []

    def set_(name, was, key, value, unit=""):
        i = out["instances"][name]
        i["settings"] = {**(i.get("settings") or {}), key: value}
        changes.append({"instance": name, "setting": key, "before": was.get(key), "after": value,
                        "unit": unit})

    for name, (kind, was) in chip.devices.items():
        if name in chip.added or name not in found.devices:
            continue
        measured = found.devices[name].params
        for key, (setting, scale) in SETTINGS.get(kind, {}).items():
            if key in measured:
                set_(name, was, setting, float(f"{measured[key] * scale:.7g}"))
        if kind == "splitter" and "coupling" in measured:
            set_(name, was, "split_ratio", float(f"{1.0 - measured['coupling']:.7g}"))
        if kind == "mzm_tw" and "length_um" in measured:
            set_(name, was, "len_mm", float(f"{measured['length_um'] * 1e-3:.7g}"))
    lights = {frozenset((x.a, x.b)): x for x in found.lights if x.b is not None}
    like = _like(schematic, chip)
    for path in chip.paths:
        light = lights.get(frozenset((path.a, path.b)))
        if light is None:
            continue
        drawn = {n: chip.guides[n] for n, _ in path.through}
        if not drawn:
            if light.length <= 0.0:
                continue
            a, b = (chip.added.get(e.rpartition(".")[0]) or _pin(e) for e in (path.a, path.b))
            name = edit.between(a, b, "waveguide", dict(like))
            changes.append({"instance": name, "added": "waveguide"})
            drawn = {name: {**like, "length_m": 0.0}}
        extra = light.bends * chip.band.bend_loss + light.crossings * chip.band.crossing_loss
        whole = sum(float(s["length_m"]) for s in drawn.values()) * 1e6
        for n, was in drawn.items():
            um, loss = float(was["length_m"]) * 1e6, float(was["loss_dB_cm"])
            part = um / whole if whole > 0.0 else 1.0 / len(drawn)
            now = light.length * part
            set_(n, was, "length_m", float(f"{now * 1e-6:.10g}"), "m")
            if now > 0.0:
                # one index for all that the layout adds: arms that get longer by the same
                # length keep their difference in phase, whatever their own indices are
                for key, common in _index(like, float(was["center_wavelength_nm"])).items():
                    value = (float(was[key]) * um + common * (now - um)) / now
                    if abs(value - float(was[key])) > 1e-9:
                        set_(n, was, key, float(f"{value:.12g}"))
                # its own loss as far as it was drawn, the process's for what comes to it
                dB = (loss * min(now, um) + chip.band.loss * max(now - um, 0.0)) * 1e-4 + extra * part
                set_(n, was, "loss_dB_cm", float(f"{dB / (now * 1e-4):.6g}"), "dB/cm")
    for net in found.nets:
        wire = next((w for w in chip.wires if set(w.pins) == set(net.pins)), None)
        if wire is None or net.pads != ([wire.name] if wire.pad else []):
            continue                    # (joined in another way than the schematic: a problem)
        added = edit.metal([_pin(p) for p in net.pins], net)
        changes += [{"instance": n, "added": out["instances"][n]["type"],
                     "after": v} for n, v in added]
    return out, changes


def _pin(end: str) -> str:
    """A port of the layout, "INSTANCE.port", as the schematic's wires have it."""
    name, _, port = end.rpartition(".")
    return f"{name},{port}"


def _index(s: dict, center: float) -> dict:
    """The effective and the group index of a waveguide with settings ``s`` at another
    center wavelength [nm]."""
    neff, group, own = (float(s[k]) for k in ("neff", "n_group", "center_wavelength_nm"))
    return {"neff": neff + (neff - group) / own * (center - own), "n_group": group}


def _like(schematic: dict, chip: Chip) -> dict:
    """Settings of an added waveguide: the indices of the schematic's own ones, so that
    light keeps one phase velocity."""
    if chip.guides:
        s = next(iter(chip.guides.values()))
    else:
        nm = chip.band.wavelength * 1e3
        laser = next((i["settings"].get("wavelength_nm") for i in schematic["instances"].values()
                      if i["type"] == "cw_laser" and i.get("settings")), None) or nm
        s = {"neff": chip.band.neff, "n_group": chip.band.ng, "center_wavelength_nm": nm,
             "wavelength_nm": laser}
    return {**{k: v for k, v in s.items() if not k.startswith("length")},
            "loss_dB_cm": chip.band.loss}


class _Edit:
    """Adds parts to a schematic, where there is room on the canvas."""

    GRID, MARGIN = 20, 16                # px

    def __init__(self, schematic: dict, sizes: dict) -> None:
        self.schematic, self.sizes = schematic, sizes
        self.taken = []
        for i in schematic["instances"].values():
            x, y = float(i.get("x") or 0), float(i.get("y") or 0)
            w, h = sizes.get(i["type"], SIZE)
            if (i.get("rot") or 0) % 180:
                x, y, w, h = x + (w - h) / 2, y + (h - w) / 2, h, w
            self.taken.append((x, y, x + w, y + h))

    def _room(self, near: str, w: float, h: float) -> tuple[float, float]:
        """The top left corner of the nearest free place of this size to a part."""
        i = self.schematic["instances"][_split(near)[0]]
        cx, cy = (float(i.get(k) or 0) + s / 2 for k, s in
                  zip("xy", self.sizes.get(i["type"], SIZE)))
        g, m = self.GRID, self.MARGIN
        for ring in range(1, 200):
            around = [(a, b) for a in range(-ring, ring + 1) for b in range(-ring, ring + 1)
                      if max(abs(a), abs(b)) == ring]
            for a, b in sorted(around, key=lambda p: p[0] ** 2 + p[1] ** 2):
                x, y = round((cx - w / 2) / g + a) * g, round((cy - h / 2) / g + b) * g
                if not any(x < u1 + m and x + w > u0 - m and y < v1 + m and y + h > v0 - m
                           for u0, v0, u1, v1 in self.taken):
                    self.taken.append((x, y, x + w, y + h))
                    return x, y
        return cx, cy

    def _add(self, base: str, kind: str, settings: dict, x: float, y: float, rot=0) -> str:
        have, k = self.schematic["instances"], 1
        while f"{base}{k}" in have:
            k += 1
        have[f"{base}{k}"] = {"type": kind, "x": x, "y": y, "rot": rot, "settings": settings}
        return f"{base}{k}"

    def between(self, a: str, b: str, kind: str, settings: dict) -> str:
        """Put a part with ports p1 and p2 into the net of ``a`` and ``b``."""
        name = self._add("WGX", kind, settings, *self._room(b, *self.sizes.get(kind, SIZE)))
        members = next(n for n in nets(self.schematic) if a in n and b in n)
        self.schematic["wires"] = [w for w in self.schematic["wires"]
                                   if not set(_ends(w)) & set(members)]
        rest = [p for p in members if p not in (a, b)]
        self._wire(a, f"{name},p1")
        self._wire(f"{name},p2", b)
        for p in rest:
            self._wire(a, p)
        return name

    def metal(self, pins: list, net) -> list:
        """The wires of a net: [(added part, its value)]. Between the pad, which is the
        schematic's net, and each device pin come a resistance and an inductance, and
        half of the capacitance is on each side. Without a pad its first pin is the hub."""
        members = next((n for n in nets(self.schematic) if pins[0] in n), pins)
        grounded = any(self.schematic["instances"][_split(p)[0]]["type"] == "ground"
                       for p in members)
        hub = next((p for p in members if p not in pins), pins[0]) if net.pads else pins[0]
        added = []
        for pin in pins:
            branch = next((b for b in net.branches if b.pin == pin.replace(",", ".")), None)
            if branch is None or not math.isfinite(branch.resistance):
                continue
            self._cut(pin, hub)
            (lw, lh), (rw, rh) = (self.sizes.get(k, SIZE) for k in ("inductor", "resistor"))
            x, y = self._room(pin, lw + 20 + rw, max(lh, rh))
            values = [float(f"{v:.4g}") for v in (branch.inductance, branch.resistance)]
            coil = self._add("LX", "inductor", {"L": values[0]}, x, y)
            ohms = self._add("RX", "resistor", {"R": values[1]}, x + lw + 20, y + (lh - rh) / 2)
            self._wire(pin, f"{coil},p1")
            self._wire(f"{coil},p2", f"{ohms},p1")
            self._wire(f"{ohms},p2", hub)
            added += [(coil, values[0]), (ohms, values[1]), *self._shunt(pin, net.at_pins)]
        if not grounded:
            added += self._shunt(hub, net.at_hub)
        return added

    def _shunt(self, pin: str, farads: float) -> list:
        """A capacitor to ground, upright."""
        if farads <= 0:
            return []
        (w, h), (gw, gh) = (self.sizes.get(k, SIZE) for k in ("capacitor", "ground"))
        x, y = self._room(pin, max(h, gw), w + 10 + gh)
        middle, value = x + max(h, gw) / 2, float(f"{farads:.4g}")
        c = self._add("CX", "capacitor", {"C": value}, middle - w / 2, y + (w - h) / 2, 90)
        g = self._add("GNDX", "ground", {}, middle - gw / 2, y + w + 10)
        self._wire(pin, f"{c},p1")
        self._wire(f"{c},p2", f"{g},p1")
        return [(c, value)]

    def _wire(self, a: str, b: str) -> None:
        self.schematic["wires"].append({"from": a, "to": b})

    def _cut(self, pin: str, hub: str) -> None:
        """Take a pin off its net; what hung on it stays on the net."""
        keep, loose = [], []
        for w in self.schematic["wires"]:
            a, b = _ends(w)
            if pin in (a, b):
                loose.append(b if a == pin else a)
            else:
                keep.append(w)
        keep += [{"from": hub, "to": p} for p in loose if p != hub]
        self.schematic["wires"] = keep
