"""The Layout tab: a schematic's photonic part as a gdsfactory layout, and a layout
read back into the schematic (photonflux.layout does the work)."""
from __future__ import annotations

import base64
import binascii
import functools
import math
import re
import sys
from pathlib import Path

SYMBOLS = Path(__file__).parent / "static" / "symbols.js"
LARGEST = 15_000_000            # bytes of a layout file


@functools.lru_cache(maxsize=1)
def _symbols() -> dict:
    """{type: (width, height, {pin: (x, y)})} of the editor's symbols."""
    out = {}
    for m in re.finditer(r"\nS\.(\w+)\s*=\s*\{(.*?)pins:\s*\{([^}]*)\}", SYMBOLS.read_text(), re.S):
        w, h = (re.search(rf"\b{k}:\s*([\d.]+)", m[2]) for k in "wh")
        pins = re.findall(r"(\w+):\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", m[3])
        if w and h:
            out[m[1]] = float(w[1]), float(h[1]), {p: (float(x), float(y)) for p, x, y in pins}
    return out


def positions(schematic: dict) -> dict:
    """The middle of every instance ("R1") and pin ("R1,p1") on the canvas."""
    out = {}
    for name, i in schematic["instances"].items():
        x0, y0 = float(i.get("x") or 0.0), float(i.get("y") or 0.0)
        if i["type"] not in _symbols():
            out[name] = x0, y0
            continue
        w, h, pins = _symbols()[i["type"]]
        turn = math.radians(float(i.get("rot") or 0.0))
        out[name] = x0 + w / 2, y0 + h / 2
        for pin, (x, y) in pins.items():
            dx, dy = (w - x if i.get("flip") else x) - w / 2, y - h / 2
            out[f"{name},{pin}"] = (x0 + w / 2 + dx * math.cos(turn) - dy * math.sin(turn),
                                    y0 + h / 2 + dx * math.sin(turn) + dy * math.cos(turn))
    return out


def flat(schematic: dict) -> dict:
    """The schematic without subcircuits; their parts lie around the instance."""
    defs = schematic.get("subcircuits") or {}
    if not defs:
        return schematic
    from subcircuit import flatten_subcircuits

    instances, wires, probes = flatten_subcircuits(
        schematic["instances"], schematic.get("wires") or [], schematic.get("probes") or [], defs)
    out = {}
    for name, i in instances.items():
        top = schematic["instances"].get(name.split(".")[0], {})
        shift = (float(top.get("x") or 0), float(top.get("y") or 0)) if "." in name else (0.0, 0.0)
        out[name] = {**i, "x": float(i.get("x") or 0) + shift[0], "y": float(i.get("y") or 0) + shift[1]}
    rest = {k: v for k, v in schematic.items() if k != "subcircuits"}
    return {**rest, "instances": out, "wires": wires, "probes": probes}


def complete(schematic: dict) -> dict:
    """The schematic with the catalog's defaults for every setting that it leaves out."""
    from catalog import CATALOG

    def settings(i):
        known = {p["name"]: p["default"] for p in CATALOG.get(i["type"], {}).get("params", ())}
        return {**known, **{k: v for k, v in (i.get("settings") or {}).items() if v is not None}}

    return {**schematic, "instances": {n: {**i, "settings": settings(i)}
                                       for n, i in schematic["instances"].items()}}


@functools.lru_cache(maxsize=1)
def optical() -> dict:
    """{type: its optical ports} of the catalog."""
    from catalog import CATALOG

    return {k: tuple(p["name"] for p in c["ports"] if p["domain"] == "optical")
            for k, c in CATALOG.items()}


def process(schematic: dict, gds: bytes | None = None) -> dict:
    """Lay a schematic out, or read ``gds`` as its layout: the file, a picture of it,
    what was measured, and the schematic with that put in."""
    from photonflux import layout

    sch = flat(schematic)
    whole = complete(sch)
    chip = layout.read(whole, optical())
    if gds is None:
        gds, _ = layout.make(whole, positions(sch), optical())
    else:
        layout.tech.pdk()
    found = layout.extract(gds, chip)
    after, changes = layout.annotate(sch, chip, found,
                                     {k: (w, h) for k, (w, h, _) in _symbols().items()})
    after["wires"] = [w if isinstance(w, dict) else {"from": w[0], "to": w[1]} for w in after["wires"]]
    return {"gds": gds, "view": layout.polygons(gds), "report": layout.report(chip, found),
            "schematic": after, "changes": changes}


def run(payload: dict) -> dict:
    """/api/layout: {schematic, gds?: base64 of an edited layout}"""
    from subcircuit import SubcircuitError

    try:
        import gdsfactory  # noqa: F401
    except ImportError:
        return {"ok": False, "error": "layouts need the desktop app: gdsfactory does not run in a browser"
                if sys.platform == "emscripten" else
                "layouts need gdsfactory: pip install -e '.[layout]'"}
    from photonflux.layout import LayoutError

    try:
        schematic = payload.get("schematic")
        if not isinstance(schematic, dict) or not isinstance(schematic.get("instances"), dict):
            raise ValueError("no schematic")
        gds = payload.get("gds")
        if gds is not None:
            gds = base64.b64decode(gds, validate=True)
            if len(gds) > LARGEST:
                raise ValueError(f"the layout is larger than {LARGEST // 1_000_000} MB")
        out = process(schematic, gds)
    except (LayoutError, SubcircuitError, ValueError, binascii.Error, KeyError, TypeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"
                if isinstance(exc, (KeyError, TypeError)) else str(exc)}
    return {"ok": True, **out, "gds": base64.b64encode(out["gds"]).decode()}
