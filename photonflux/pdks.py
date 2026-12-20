"""Optional open PDKs: GF180MCU, FreePDK45, ASAP7 and IHP SG13G2 transistors.

    photonflux pdk install asap7          # once; also gf180, freepdk45, sg13g2, all

    from photonflux import pdks
    N = pdks.fet("gf180", "nfet_03v3", w=10, l=0.28)     # um, like cx.sky130_fet
    N = pdks.fet("freepdk45", "nmos_vtg", w=1, l=0.05)
    N = pdks.fet("asap7", "nmos_rvt", nfin=3)            # FinFET: sized in fins
    N = pdks.fet("sg13g2", "sg13_lv_nmos", w=1, l=0.13, ng=1)

Each is a circulax component like ``cx.sky130_fet`` returns: the foundry's (or
the university's) own card on the compact model it was extracted for, compiled
to OSDI. FETs have ports ``("d", "g", "s", "b")``.

===========  =========================  ============  ======================
PDK          process                    model         corners
===========  =========================  ============  ======================
gf180        180 nm, manufacturable     BSIM4         tt ss ff sf fs
freepdk45    45 nm, predictive          BSIM4         tt ss ff
asap7        7 nm FinFET, predictive    BSIM-CMG 107  tt ss ff
sg13g2       130 nm SiGe BiCMOS         PSP 103       tt ss ff sf fs
             (manufacturable)
===========  =========================  ============  ======================

The model files are downloaded from their upstreams at pinned commits and
checked by SHA-256 (``pdk_sources.json``), into ``~/.photonflux/pdks`` or
``PHOTONFLUX_PDKS``. Each PDK's license is installed next to its files.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import os
import re
from tempfile import TemporaryDirectory
from dataclasses import dataclass
from pathlib import Path

__all__ = ["PDKS", "Device", "Pdk", "fet",
           "install", "installed", "pdk_dir", "corners"]


@dataclass(frozen=True)
class Device:
    kind: str                       # "nfet" | "pfet"
    vdd: float                      # nominal supply
    label: str
    geom: dict[str, float]          # geometry arguments and their defaults


@dataclass(frozen=True)
class Pdk:
    name: str
    title: str
    corners: tuple[str, ...]
    devices: dict[str, Device]


_ALL = ("tt", "ss", "ff", "sf", "fs")
_SYM = ("tt", "ss", "ff")


def _wl(kind, vdd, label, w, l, **extra):  # noqa: E741
    return Device(kind, vdd, label, {"w": w, "l": l, **extra})


PDKS: dict[str, Pdk] = {p.name: p for p in (
    Pdk("gf180", "GF180MCU", _ALL, {
        "nfet_03v3": _wl("nfet", 3.3, "NFET 3.3V", 10.0, 0.28),
        "pfet_03v3": _wl("pfet", 3.3, "PFET 3.3V", 20.0, 0.28),
        "nfet_06v0": _wl("nfet", 6.0, "NFET 6V", 10.0, 0.7),
        "pfet_06v0": _wl("pfet", 6.0, "PFET 6V", 20.0, 0.55),
    }),
    Pdk("freepdk45", "FreePDK45", _SYM, {
        f"{t}mos_{v}": _wl(f"{t}fet", vdd, f"{t.upper()}MOS {name}", w, l)
        for t, w in (("n", 1.0), ("p", 2.0))
        for v, name, vdd, l in (  # noqa: E741
            ("vtg", "1.1V", 1.1, 0.05), ("vtl", "1.1V low-Vt", 1.1, 0.05),
            ("vth", "1.1V high-Vt", 1.1, 0.05),
            ("thkox", "2.5V thick-oxide", 2.5, 0.25))
    }),
    Pdk("asap7", "ASAP7", _SYM, {
        f"{t}mos_{v}": Device(f"{t}fet", 0.7, f"{t.upper()}MOS {v.upper()}",
                              {"nfin": 3})
        for t in "np" for v in ("rvt", "lvt", "slvt", "sram")
    }),
    Pdk("sg13g2", "SG13G2", _ALL, {
        "sg13_lv_nmos": _wl("nfet", 1.2, "NMOS 1.2V", 1.0, 0.13, ng=1),
        "sg13_lv_pmos": _wl("pfet", 1.2, "PMOS 1.2V", 2.0, 0.13, ng=1),
        "sg13_hv_nmos": _wl("nfet", 3.3, "NMOS 3.3V", 1.0, 0.45, ng=1),
        "sg13_hv_pmos": _wl("pfet", 3.3, "PMOS 3.3V", 2.0, 0.4, ng=1),
    }),
)}

_ALIASES = {"gf180mcu": "gf180", "freepdk": "freepdk45", "ihp": "sg13g2",
            "ihp-sg13g2": "sg13g2"}


def _pdk(name: str) -> Pdk:
    key = _ALIASES.get(name.lower(), name.lower())
    if key not in PDKS:
        raise ValueError(f"unknown PDK {name!r}; choose one of {', '.join(PDKS)}")
    return PDKS[key]


def corners(pdk: str) -> tuple[str, ...]:
    """The process corners ``pdk`` ships."""
    return _pdk(pdk).corners


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------

def _sources(name: str) -> list[tuple[str, str, str]]:
    """(url, destination, sha256) of every file of one PDK."""
    table = json.loads(Path(__file__).with_name("pdk_sources.json").read_text())
    return [(base + src, dst, sha) for base, files in table[name].items()
            for src, dst, sha in files]


def pdk_dir(pdk: str) -> Path:
    """Where ``pdk`` is (or would be) installed."""
    root = os.environ.get("PHOTONFLUX_PDKS")
    return (Path(root) if root else Path.home() / ".photonflux" / "pdks") \
        / _pdk(pdk).name


def installed(pdk: str) -> bool:
    d = pdk_dir(pdk)
    return all(_matches(d / dst, sha) for _, dst, sha in _sources(_pdk(pdk).name))


def _matches(path: Path, sha: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def install(pdk: str) -> Path:
    """Download the model files of ``pdk``. Files already there and intact are
    kept; every file must match its pinned SHA-256."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.request import urlopen

    dest = pdk_dir(pdk)

    def get(item):
        url, dst, want = item
        path = dest / dst
        if _matches(path, want):
            return
        with urlopen(url, timeout=60) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise RuntimeError(f"{url}: SHA-256 is {got}, expected {want}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            part.write_bytes(data)
            part.replace(path)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, _sources(_pdk(pdk).name)))
    return dest


def _lookup(pdk: str, device: str, corner: str, geom: dict) -> tuple[Pdk, Device, dict[str, float], Path]:
    """Validate a device request; returns the geometry with defaults filled."""
    p = _pdk(pdk)
    dev = p.devices.get(device)
    if dev is None:
        raise ValueError(f"{p.title} has no such device {device!r}; choose one of "
                         f"{', '.join(p.devices)}")
    if corner not in p.corners:
        raise ValueError(f"{p.title} has no {corner!r} corner; choose one of "
                         f"{', '.join(p.corners)}")
    if unknown := set(geom) - set(dev.geom):
        raise TypeError(f"{p.title} {device} takes {', '.join(dev.geom)}; "
                        f"got {', '.join(sorted(unknown))}")
    full = {k: float(geom.get(k, v)) for k, v in dev.geom.items()}
    for k, v in full.items():
        if not math.isfinite(v) or v <= 0 or (k in ("nfin", "ng") and v != int(v)):
            want = "a positive integer" if k in ("nfin", "ng") else "positive (um)"
            raise ValueError(f"{p.title} {device}: {k} must be {want}, got {v:g}")
    if not installed(p.name):
        raise FileNotFoundError(
            f"{p.title} is missing or outdated. Run: python -m photonflux pdk install {p.name}")
    return p, dev, full, pdk_dir(p.name)


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------

def fet(pdk: str, device: str, *, corner: str = "tt", **geom):
    """A FET of one of the open PDKs as a circulax component.

    Geometry is ``w``/``l`` in **um** (``ng`` gate fingers sharing ``w`` on
    SG13G2), or ``nfin`` on ASAP7, whose gate length is fixed at 20 nm.
    Omitted arguments take the defaults in :data:`PDKS`.
    """
    from . import cx

    p, dev, g, root = _lookup(pdk, device, corner, geom)
    if p.name == "asap7":
        return _asap7(root, device, corner, g)
    if p.name == "sg13g2":
        from ._sg13g2 import _sg13g2_mos
        return _sg13g2_mos(root, device, corner, g)
    card = _bsim4_card(p.name, root, device, corner, g)
    return cx.bsim4_component(card, pmos=dev.kind == "pfet", **g)


def _bsim4_card(pdk: str, root: Path, device: str, corner: str,
                g: dict[str, float]) -> dict[str, float]:
    """The card as ngspice resolves it (corner, expressions, W/L bin)."""
    from . import cx

    if pdk == "gf180":
        lib = {"tt": "typical"}.get(corner, corner)
        load = f'.include "{root}/design.spice"\n.lib "{root}/sm141064.spice" {lib}'
        model = device
    else:
        model = device.upper()
        folder = {"tt": "nom"}.get(corner, corner)
        load = f'.include "{root}/models_{folder}/{model}.inc"'
    key = cx._hash(pdk, *(sha for _u, _d, sha in _sources(pdk)), device, corner,
                   str(g["w"]), str(g["l"]))
    return cx._showmod_card(
        f".title {pdk} card extraction\n{load}\n"
        f"M1 d g 0 0 {model} w={g['w']}u l={g['l']}u\nVd d 0 0\nVg g 0 0\n.end\n",
        "m1", f"card_{pdk}_{device}_{corner}_{key}.json")


def _model_params(text: str, name: str, env: dict[str, float]) -> dict[str, float]:
    """The ``.model <name>`` card in ``text`` with its expressions evaluated."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("*")]
    start = next((i for i, ln in enumerate(lines)
                  if re.match(rf"\.model\s+{re.escape(name)}\s", ln, re.I)), None)
    if start is None:
        raise RuntimeError(f"no .model {name} in the PDK's model file")
    body = re.sub(r"^\S+\s+\S+\s+\S+", "", lines[start])
    for ln in lines[start + 1:]:
        if not ln.startswith("+"):
            break
        body += " " + ln[1:]
    return {k.lower(): _evaluate(q if q else v, env) for k, q, v in
            re.findall(r"(\w+)\s*=\s*(?:'([^']*)'|([^\s']+))", body)}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv}


def _evaluate(expr: str, env: dict[str, float]) -> float:
    """SPICE arithmetic (names are case-insensitive; ``env`` is lower case)."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        raise ValueError(f"cannot evaluate {ast.unparse(n)!r} in PDK expression {expr!r}")
    return ev(ast.parse(expr.strip().lower(), mode="eval").body)


# --- ASAP7 ------------------------------------------------------------------

def _asap7(root: Path, device: str, corner: str, g: dict[str, float]):
    from . import cx

    text = (root / f"7nm_{corner.upper()}.pm").read_text()
    params = _model_params(text, device, {})
    params["devtype"] = 1.0 if device.startswith("n") else 0.0
    # Match the 20 nm instance length in the reference bench (card default 21 nm).
    params["l"] = 20e-9
    params["nfin"] = g["nfin"]
    return cx.osdi_device(_bsimcmg_osdi(root), params, ("d", "g", "s", "b"))


def _bsimcmg_osdi(root: Path) -> Path:
    """BSIM-CMG 107 compiled to OSDI. One edit, on a copy: openvaf evaluates
    the EOTACC bound ``0.1n`` one ulp above the ``1e-10`` the cards set, which
    would reject them; writing it as ``1e-10`` restores the inclusive limit."""
    import shutil

    from . import cx

    src = root / "bsimcmg107"
    with TemporaryDirectory() as directory:
        tmp = Path(directory) / src.name
        shutil.copytree(src, tmp)
        body = tmp / "bsimcmg_body.include"
        text, n = re.subn(r"(EOTACC\s*=\s*EOT\s+from\s*\[)0\.1n:", r"\g<1>1e-10:",
                          body.read_text())
        if n != 1:
            raise RuntimeError("BSIM-CMG 107: EOTACC bound not found")
        body.write_text(text)
        va = tmp / "bsimcmg.va"
        return cx.compile_osdi(va, tuple(sorted(f for f in tmp.iterdir() if f != va)))
