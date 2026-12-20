"""IHP SG13G2 pre-layout MOS subcircuits (quasi-static PSP 103.6)."""

import re
from pathlib import Path


def _corner_params(path: Path, section: str) -> dict[str, float]:
    match = re.search(
        rf"^\.LIB\s+{section}\s*$(.*?)^\.ENDL", path.read_text("latin-1"),
        re.S | re.M | re.I,
    )
    if match is None:
        raise RuntimeError(f"no .LIB {section} in {path}")
    return {
        key.lower(): float(value)
        for key, value in re.findall(
            r"^\s*\.param\s+(\w+)\s*=\s*([-+0-9.eE]+)", match.group(1), re.M | re.I
        )
    }


def _sg13g2_mos(root: Path, device: str, corner: str, g: dict[str, float]):
    from . import cx
    from .pdks import _model_params

    w, length, ng = g["w"] * 1e-6, g["l"] * 1e-6, int(g["ng"])
    flavor = device.split("_")[1]  # lv or hv
    models = root / "models"
    env = _corner_params(models / f"cornerMOS{flavor}.lib", f"mos_{corner}")
    env.update(w=w, l=length, ng=ng, pre_layout=1.0, rfmode=0.0, swsoa=0.0)
    params = _model_params(
        (models / f"sg13g2_mos{flavor}_parm.lib").read_text("latin-1"),
        device.replace("sg13_", "sg13g2_") + "_psp", env,
    )

    # sg13g2_mos{lv,hv}_mod.lib alternates source and drain diffusions.
    # Each outer diffusion is 0.34 um long, each shared one 0.38 um.
    wf = max(w / ng, 0.15e-6)
    for terminal, count, outer in (("s", ng // 2 + 1, 2 - ng % 2), ("d", (ng + 1) // 2, ng % 2)):
        extent = outer * 0.34e-6 + (count - outer) * 0.38e-6
        params["a" + terminal] = wf * extent
        params["p" + terminal] = 2 * (count * wf + extent)
    params.update(w=w, l=length, nf=ng, mult=1.0, dta=0.0, ngcon=2.0,
                  delvto=0.0, factuo=1.0)
    psp = root / "psp103"
    return cx.osdi_device(
        cx.compile_osdi(psp / "psp103.va", tuple(sorted(psp.glob("*.include")))),
        params, ("d", "g", "s", "b"),
    )
