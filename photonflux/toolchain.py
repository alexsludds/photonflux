"""Toolchain discovery for the circulax flow: openvaf-ir, VA includes,
libngspice (SKY130 card extraction only), and the SKY130 PDK.

Everything is overridable via environment variables:

  PHOTONFLUX_OPENVAF_IR  path to the openvaf-ir binary (cdaunt OpenVAF fork)
  PHOTONFLUX_INCLUDE     Verilog-A include directory (discipline.h, ...)
  NGSPICE_LIBRARY_PATH   libngspice shared library (PDK card extraction)
  SKY130_NGSPICE_LIB     sky130.lib.spice (wins over PDK_ROOT / volare)
  PDK_ROOT               open_pdks-style root containing sky130A/

Note: libngspice is used *only* to have ngspice parse the SKY130 PDK and hand
back resolved BSIM4 model cards (``cx.sky130_card``). There is no ngspice
simulation flow — every circuit is solved by circulax (JAX). See ``cx.py``.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ._ngspice import find_libngspice

REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO / "models"
# Desktop bundles are read-only. Keep generated files outside the install.
DATA_DIR = Path(os.environ.get("PHOTONFLUX_DATA_DIR", REPO / "webapp"))
CACHE_DIR = (DATA_DIR if "PHOTONFLUX_DATA_DIR" in os.environ else MODELS_DIR) / "__jax__"


def openvaf_ir_path() -> Path:
    """The cdaunt-fork openvaf binary: Verilog-A to OSDI, and bosdi's front end.

    Override with ``PHOTONFLUX_OPENVAF_IR``. Built from
    github.com/cdaunt/OpenVAF (pinned in scripts/build-openvaf.sh); see docs/guide.md.
    """
    env = os.environ.get("PHOTONFLUX_OPENVAF_IR")
    if env:
        return Path(env)
    return REPO / "bin" / "openvaf-ir"


def include_dir() -> Path:
    env = os.environ.get("PHOTONFLUX_INCLUDE")
    if env:
        return Path(env)
    return REPO / "include"


def openvaf_ir_version() -> str:
    out = subprocess.run(
        [str(openvaf_ir_path()), "--version"],
        capture_output=True, text=True, timeout=30,
    )
    return out.stdout.strip() or out.stderr.strip()


_DUMP_JSON_PROBE = """`include "disciplines.vams"
module probe(a, b);
  inout a, b;
  electrical a, b;
  analog I(a, b) <+ V(a, b);
endmodule
"""


def openvaf_ir_dumps_json() -> bool:
    """Whether openvaf-ir emits the --dump-json MIR (schema_version 1) bosdi
    lowers Verilog-A from. An older robtaylor@vajax build runs but fails this."""
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "probe.va"
        probe.write_text(_DUMP_JSON_PROBE)
        out = subprocess.run(
            [str(openvaf_ir_path()), "--dump-json", str(probe)],
            capture_output=True, text=True, timeout=60,
        )
    return '"schema_version": 1' in out.stdout


def sky130_lib() -> Path:
    """Locate the ngspice-ready sky130.lib.spice (volare layout by default)."""
    env = os.environ.get("SKY130_NGSPICE_LIB")
    if env and Path(env).exists():
        return Path(env)
    pdk_root = os.environ.get("PDK_ROOT")
    if pdk_root:
        cand = Path(pdk_root) / "sky130A/libs.tech/ngspice/sky130.lib.spice"
        if cand.exists():
            return cand
    home = Path.home() / ".volare"
    cand = home / "sky130A/libs.tech/ngspice/sky130.lib.spice"
    if cand.exists():
        return cand
    for p in home.glob("**/sky130A/libs.tech/ngspice/sky130.lib.spice"):
        return p
    raise FileNotFoundError(
        "sky130.lib.spice not found. Install with `python3 -m pip install volare` "
        "then `python3 -m volare enable --pdk sky130 <commit>`, or set "
        "SKY130_NGSPICE_LIB / PDK_ROOT."
    )


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    optional: bool = False      # a failure does not fail `doctor`


def doctor() -> list[Check]:
    """Verify every prerequisite of the circulax flow on this machine."""
    checks: list[Check] = []

    p = openvaf_ir_path()
    if p.exists():
        try:
            if openvaf_ir_dumps_json():
                checks.append(Check("openvaf-ir", True, f"{p}  ({openvaf_ir_version()})"))
            else:
                checks.append(Check("openvaf-ir", False,
                                    f"{p} lacks bosdi's --dump-json (old fork build); "
                                    "rebuild with scripts/build-openvaf.sh --force"))
        except Exception as e:  # binary exists but does not run
            checks.append(Check("openvaf-ir", False, f"{p} exists but failed: {e}"))
    else:
        checks.append(Check("openvaf-ir", False,
                            f"missing {p}; build it with scripts/build-openvaf.sh"))

    inc = include_dir()
    have = {f.name for f in inc.glob("*.h")} if inc.is_dir() else set()
    ok = {"discipline.h", "constants.h"} <= have
    checks.append(Check("VA includes", ok, f"{inc}  ({', '.join(sorted(have)) or 'empty'})"))

    try:
        lib = find_libngspice()
        from ._ngspice import NgSpice

        ng = NgSpice.get(lib)
        ver = ng.cmd("version -s", check=False)
        banner = next((ln for ln in ver if "ngspice" in ln.lower()), "loaded")
        checks.append(Check("libngspice", True, f"{lib}  ({banner.strip('* ').strip()})"))
    except Exception as e:
        checks.append(Check("libngspice", False, str(e)))

    try:
        checks.append(Check("SKY130 PDK", True, str(sky130_lib())))
    except FileNotFoundError as e:
        checks.append(Check("SKY130 PDK", False, str(e).splitlines()[0] + " (optional)",
                            optional=True))

    checks += ibis_ami_checks()
    return checks


def ibis_ami_checks() -> list[Check]:
    """IBIS-AMI: PyAMI, the photonflux models' build, and the optional
    pieces (Boost for the ibisami examples, Docker for foreign binaries)."""
    from importlib import metadata

    out: list[Check] = []
    try:
        out.append(Check("PyAMI (IBIS-AMI)", True,
                         f"pyibis-ami {metadata.version('pyibis-ami')}"))
    except metadata.PackageNotFoundError:
        out.append(Check("PyAMI (IBIS-AMI)", False,
                         "not installed: pip install -e . (pyproject pins PyAMI)"))
        return out
    from . import ami_build
    from .ibisami import BUILD_ROOT, host_platform

    here = host_platform()
    built = [p for p in (BUILD_ROOT / here.tag).glob("pf_*") if p.suffix in (".so", ".dll")]
    cc = ami_build.c_compiler()
    if len(built) >= 2:
        out.append(Check("IBIS-AMI models", True, f"pf_tx, pf_rx built for {here.tag}"))
    else:
        out.append(Check("IBIS-AMI models", cc is not None,
                         f"not built yet; `python -m photonflux ami build` ({cc or 'needs a C compiler'})"))
    boost = ami_build.boost_include()
    out.append(Check("Boost (ibisami)", boost is not None,
                     str(boost) if boost else "headers not found; only the ibisami "
                     "example models need them (optional)", optional=True))
    from .ibisami import docker_available

    dock = docker_available()
    out.append(Check("Docker (AMI host)", dock,
                     "daemon up: Linux-only vendor models run in containers" if dock
                     else "no daemon; Linux-only (e.g. 32-bit) vendor models cannot run "
                     "here (optional)", optional=True))
    return out


def doctor_report() -> str:
    checks = doctor()
    width = max(len(c.name) for c in checks)
    lines = [
        f"  {'OK ' if c.ok else 'FAIL':<5} {c.name:<{width}}  {c.detail}" for c in checks
    ]
    return "\n".join(lines)
