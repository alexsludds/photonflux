"""Write a circuit out as an IBIS-AMI model.

The model is the circuit: ``AMI_GetWave`` steps the same equations photonflux
solves, compiled to a library without dependencies (``photonflux/engine``), with
the signal-integrity tool's waveform in place of one voltage source.
``AMI_Init`` applies the closest linear model to the tool's impulse response.

:func:`export` takes an engine circuit; ``webapp/amiexport.py`` and ``python -m
photonflux ami export`` start from a schematic. See docs/ibis-ami.md.
"""
from __future__ import annotations

import datetime
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .engine.circuit import Circuit, Source
from .engine.library import core_files, flags, run_compiler
from .engine.library import source as kinds_source
from .ibisami import host_platform
from .native import Unavailable, compiler, zig

__all__ = ["Knob", "Export", "TARGETS", "export", "targets"]

# what zig compiles for; the glibc is RHEL 7's, the oldest an EDA tool supports
TARGETS = {
    "linux-x86_64": ("x86_64-linux-gnu.2.17", "-mcpu=x86_64_v2", ".so"),
    "windows-x86_64": ("x86_64-windows-gnu", "-mcpu=x86_64_v2", ".dll"),
    "darwin-arm64": ("aarch64-macos.11.0", "", ".so"),
    "darwin-x86_64": ("x86_64-macos.11.0", "", ".so"),
    "linux-arm64": ("aarch64-linux-gnu.2.17", "", ".so"),
}
_IBIS_PLATFORM = {"linux-x86_64": "Linux_gcc_64",
                  "windows-x86_64": "Windows_VisualStudio_64"}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")


@dataclass
class Knob:
    """A circuit parameter the model offers: ``path`` is its engine path,
    which holds ``scale`` times the value the user sees."""

    name: str
    path: str
    value: float
    low: float
    high: float
    scale: float = 1.0
    text: str = ""


@dataclass
class Export:
    """What was written: the ``folder``, the library of each platform and why
    a platform is missing."""

    folder: Path
    name: str
    ami: Path
    ibs: Path
    libraries: dict[str, Path] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)


def targets() -> list[str]:
    """The platforms this machine can compile for."""
    here = host_platform().tag
    if zig():
        return [here, *(t for t in TARGETS if t != here)]
    return [here] if compiler() else []


def _numbers(name: str, kind: str, values: Any) -> str:
    texts = [repr(x) for x in np.asarray(values).tolist()] or ["0"]
    lines = [", ".join(texts[i:i + 8]) for i in range(0, len(texts), 8)]
    return f"static const {kind} {name}[] = {{\n" + ",\n".join(lines) + "};\n"


def _program(circuit: Circuit, name: str, fed: int, output: dict[int, float],
             dt: float, gain: float, start: np.ndarray, knobs: Sequence[Knob],
             first: bool) -> str:
    """The generated C file: device kinds, circuit data and the model table."""
    reals = circuit.reals()
    params = ", ".join(f'{{"{k.name}", {circuit.place(k.path)}, {k.scale!r}}}'
                       for k in knobs) or "{0, 0, 0.0}"
    return "\n".join([
        '#include "ami.h"', kinds_source(circuit.lib.kinds).replace('#include "core.h"\n', ""),
        _numbers("pf_ints", "int32_t", circuit.ints()), _numbers("pf_reals", "double", reals),
        _numbers("pf_start_", "double", start),
        _numbers("pf_out", "int32_t", list(output)),
        _numbers("pf_weight", "double", list(output.values())),
        f"static const pf_ami_param pf_params_[] = {{{params}}};",
        "const pf_ami_model pf_ami = {"
        f'"{name}", pf_ints, pf_reals, {len(reals)}, pf_start_, {len(knobs)}, '
        f"pf_params_, {circuit.place(circuit.sources[fed].name + '.offset')}, "
        f"{len(output)}, pf_out, pf_weight, {dt!r}, {gain!r}, {int(first)}}};\n"])


def _ami_file(name: str, kind: str, text: str, knobs: Sequence[Knob], gain: float,
              ignore_bits: int, rx_noise: float | None) -> str:
    def quoted(s: str) -> str:
        return '"' + " ".join(s.replace('"', "'").replace("(", "[").replace(")", "]")
                              .split()) + '"'

    def entry(key: str, usage: str, typ: str, value: str, about: str) -> str:
        return (f"        ({key} (Usage {usage}) (Type {typ}) {value}\n"
                f"            (Description {quoted(about)}))")

    info = [
        entry("AMI_Version", "Info", "String", '(Value "7.1")',
              "IBIS version this model follows."),
        entry("Init_Returns_Impulse", "Info", "Boolean", "(Value True)",
              "Init applies the circuit's closest linear model to the impulse matrix."),
        entry("GetWave_Exists", "Info", "Boolean", "(Value True)",
              "GetWave simulates the nonlinear circuit."),
        entry("Max_Init_Aggressors", "Info", "Integer", "(Value 64)",
              "Every row of the impulse matrix is filtered."),
        entry("Ignore_Bits", "Info", "Integer", f"(Value {ignore_bits})",
              "The circuit settles within this many bits."),
    ]
    if rx_noise and kind == "rx":
        info.append(entry("Rx_Noise", "Info", "Float", f"(Value {rx_noise:.6g})",
                          "Noise of the circuit at its output, V rms."))
    own = [
        entry("in_gain", "In", "Float", "(Range 1.0 0.0 20.0)",
              "Gain ahead of the circuit's input. At 1, a +-0.5 V waveform swings it as "
              "the source it replaces did."),
        entry("in_offset", "In", "Float", "(Range 0.0 -10.0 10.0)",
              "Volts added to the circuit's input bias."),
        entry("out_gain", "In", "Float", f"(Range {gain!r} -100.0 100.0)",
              "Gain of the output. The default makes a rising input a rising output."),
    ]
    own += [entry(k.name, "In", "Float", f"(Range {k.value!r} {k.low!r} {k.high!r})",
                  k.text or k.path) for k in knobs]
    own += [entry(key, "Out", "Float", "(Value 0.0)", about) for key, about in (
        ("out_low", "Settled output for a low input, V."),
        ("out_high", "Settled output for a high input, V."))]
    return (f"({name}\n    (Description {quoted(text)})\n    (Reserved_Parameters\n"
            + "\n".join(info) + "\n    )\n    (Model_Specific\n" + "\n".join(own)
            + "\n    )\n)\n")


def _ibs_file(name: str, kind: str, libraries: dict[str, Path], text: str) -> str:
    """An .ibs with one buffer: 50 Ohm to mid supply, as pf_serdes.ibs has."""
    rule = "|" + "*" * 72 + "\n"
    lines = "".join(f"Executable {_IBIS_PLATFORM[p]:<24} {lib.name:<34} {name}.ami\n"
                    for p, lib in libraries.items() if p in _IBIS_PLATFORM)
    note = "\n             ".join(re.findall(r".{1,58}(?:\s+|$)", " ".join(text.split())))
    today = datetime.date.today().isoformat()
    ramp = ("-1.0       {}20.0m      {}19.0m      {}21.0m\n 0.0        0.0         0.0"
            "         0.0\n 1.0       {}20.0m      {}19.0m      {}21.0m\n")
    up, down = ramp.format(*["-"] * 3, *[" "] * 3), ramp.format(*[" "] * 3, *["-"] * 3)
    head = "| voltage   I(typ)      I(min)      I(max)\n"
    if kind == "tx":
        model = ("Model_type  Output\nC_comp      0.10p   0.05p   0.15p\nVmeas = 0.5\n|\n",
                 f"[Pulldown]\n{head}{up}[Pullup]\n{head}{down}"
                 "[Ramp]\ndV/dt_r  0.6/10p  0.6/12p  0.6/8p\n"
                 "dV/dt_f  0.6/10p  0.6/12p  0.6/8p\n")
    else:
        model = ("Model_type  Input\nC_comp      0.10p   0.05p   0.15p\n"
                 "Vinl = 0.45\nVinh = 0.55\n|\n",
                 f"[GND Clamp]\n{head}{up}[Power Clamp]\n{head}{down}")
    return (f"{rule}| {name}: exported from a photonflux schematic\n{rule}"
            f"[IBIS Ver]   7.1\n[File Name]  {name}.ibs\n[File Rev]   1.0\n"
            f"[Date]       {today}\n[Source]     photonflux "
            "(https://github.com/alexsludds/photonflux)\n"
            f"[Notes]      {note}\n"
            "             The analog buffer is a behavioral 50 Ohm one: the circuit's\n"
            "             own input and output are ideal.\n"
            '[Disclaimer] Provided "as is", without warranty of any kind.\n|\n'
            f"[Component]     {name}\n[Manufacturer]  photonflux\n[Package]\n"
            "R_pkg     0.05     0.02     0.10\nL_pkg     0.10n    0.05n    0.20n\n"
            "C_pkg     0.05p    0.02p    0.10p\n|\n"
            "[Pin]  signal_name  model_name  R_pin  L_pin  C_pin\n"
            f"1      P            {name}\n2      N            {name}\n|\n"
            "[Diff Pin]  inv_pin  vdiff  tdelay_typ  tdelay_min  tdelay_max\n"
            "1           2        0.05V  NA          NA          NA\n|\n"
            f"{rule}[Model]     {name}\n{model[0]}[Algorithmic Model]\n{lines}"
            f"[End Algorithmic Model]\n|\n[Voltage Range]  1.0  0.95  1.05\n{model[1]}|\n[End]\n")


def _build(folder: Path, platform: str, out: Path) -> None:
    """Compile the sources in ``folder`` for one platform."""
    target, tune, _suffix = TARGETS.get(platform, ("", "", ".so"))
    here = platform == host_platform().tag
    cc = compiler() if here else zig()
    if cc is None:
        raise Unavailable("no C compiler" if here else
                          "needs the zig compiler: pip install ziglang")
    options = [*flags(native=False), "-fvisibility=hidden"]
    options += [] if platform.startswith("windows") else ["-fPIC"]
    options += [] if here else ["-target", target, *([tune] if tune else [])]
    with tempfile.TemporaryDirectory() as tmp:
        made = Path(tmp, out.name)
        run_compiler([*cc, *options, "-shared", "-I", str(folder),
                      *(str(folder / f) for f in ("model.c", "ami.c", "core.c")),
                      "-o", str(made), *([] if platform.startswith("windows") else ["-lm"])])
        shutil.copy2(made, out)


def export(circuit: Circuit, folder: str | Path, *, name: str, source: str,
           mid: float, swing: float, output: dict[str, float], dt: float,
           start: np.ndarray, kind: str = "rx", knobs: Sequence[Knob] = (),
           gain: float = 1.0, ignore_bits: int = 0, rx_noise: float | None = None,
           text: str = "", platforms: Sequence[str] | None = None) -> Export:
    """Write ``circuit`` as the IBIS-AMI model ``name`` into ``folder``.

    ``source`` names the voltage source the tool's waveform replaces: 0 V puts
    it at ``mid``, and 1 V peak to peak swings it by ``swing``. ``output`` maps
    ports to weights (one port, or +1 and -1 for a differential pair). ``dt`` is
    the longest time step; ``start`` the unknowns at the operating point, where
    AMI_Init begins its search. ``kind`` is "rx" (the output is what a decision
    is made on) or "tx" (it drives the channel).
    """
    if not _NAME.fullmatch(name):
        raise ValueError(f"model name {name!r}: letters, digits and _ only, "
                         "starting with a letter (at most 40)")
    if kind not in ("rx", "tx"):
        raise ValueError("kind is 'rx' or 'tx'")
    names = [k.name for k in knobs]
    for bad in {n for n in names if names.count(n) > 1 or not _NAME.fullmatch(n)}:
        raise ValueError(f"parameter name {bad!r} is not usable")
    fed = circuit.source(source)
    sources = [Source(s.name, s.row, None, None, mid, swing) if i == fed else s
               for i, s in enumerate(circuit.sources)]
    model = circuit.with_sources(sources)
    where = {}
    for port, weight in output.items():
        re, im = circuit.ports[port]
        if im is not None and im >= 0:
            raise ValueError(f"{port} is an optical net: the output is a voltage")
        if re >= 0:
            where[re] = weight
    if not where:
        raise ValueError("the output is ground")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "src"
    src.mkdir(exist_ok=True)
    for part, body in core_files().items():
        (src / part).write_text(body)
    (src / "model.c").write_text(_program(model, name, fed, where, dt, gain,
                                          start, knobs, kind == "tx"))
    done = Export(folder, name, folder / f"{name}.ami", folder / f"{name}.ibs")
    done.ami.write_text(_ami_file(name, kind, text, knobs, gain, ignore_bits, rx_noise))

    def build(platform: str) -> str | None:
        out = folder / f"{name}-{platform}{TARGETS.get(platform, ('', '', '.so'))[2]}"
        try:
            _build(src, platform, out)
        except Unavailable as e:
            return str(e)
        done.libraries[platform] = out
        return None

    wanted = list(targets() if platforms is None else platforms)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for platform, problem in zip(wanted, pool.map(build, wanted)):
            if problem:
                done.missing[platform] = problem
    done.libraries = {p: done.libraries[p] for p in wanted if p in done.libraries}
    # (an .ibs must name an executable, built here or not)
    listed = {p: done.libraries.get(p, folder / f"{name}-{p}{TARGETS[p][2]}")
              for p in _IBIS_PLATFORM}
    done.ibs.write_text(_ibs_file(name, kind, listed, text))
    return done
