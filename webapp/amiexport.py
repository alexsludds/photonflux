"""Export a schematic as an IBIS-AMI model (see photonflux.ami_export).

One voltage source of the schematic is handed over to the signal-integrity
tool, one electrical probe (or the difference of two) is the model's output.
The model is then run on the source's own pattern and compared with the
schematic's transient.
"""
from __future__ import annotations

import base64
import copy
import io
import math
import re
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import simulate
import wavesrc
from catalog import CATALOG
from photonflux import ami_export
from photonflux.engine import Unsupported, from_circulax
from photonflux.native import Unavailable
from simulate import NetlistError

SOURCES = ("prbs", "ami_tx", "vdc", "vpwl", "vpulse", "vsin")
NSPUI = 32                      # samples per UI of the check
CHECK_UI = 400
MAX_KNOBS = 64


def _levels(settings: dict, ctype: str) -> tuple[float, float]:
    """(value at the middle, peak-to-peak swing) of the source replaced."""
    s = {p["name"]: p["default"] for p in CATALOG[ctype]["params"]} | settings
    if ctype in ("prbs", "ami_tx"):
        low, high = float(s["v0"]), float(s["v1"])
        return (low + high) / 2, high - low
    if ctype == "vpulse":
        low, high = float(s["v1"]), float(s["v2"])
        return (low + high) / 2, high - low
    if ctype == "vsin":
        return 0.0, 2.0 * float(s["V"])
    if ctype == "vpwl":
        _t, v = wavesrc.pwl_waveform(s)
        return float(v.min() + v.max()) / 2, float(np.ptp(v))
    return float(s["V"]), 1.0


def choices(sch: dict) -> dict:
    """What an export of this schematic can use: its voltage sources, its
    electrical probes and its parameters."""
    instances = sch.get("instances") or {}
    params = []
    for name, inst in instances.items():
        entry = CATALOG.get(inst.get("type"), {})
        if entry.get("wave") or entry.get("lti") or entry.get("pdk"):
            continue
        for p in entry.get("params", []):
            if isinstance(p["default"], (int, float)) and not isinstance(p["default"], bool):
                value = float((inst.get("settings") or {}).get(p["name"], p["default"]))
                params.append({"instance": name, "param": p["name"], "value": value,
                               "unit": p.get("unit", ""), "label": p.get("label", "")})
    return {"sources": [n for n, i in instances.items() if i.get("type") in SOURCES],
            "outputs": [p["name"] for p in sch.get("probes") or []
                        if simulate._port_domain(p["at"], instances) == "electrical"],
            "params": params}


def _knobs(wanted: list, sch: dict, meta: dict, engine) -> list[ami_export.Knob]:
    if len(wanted) > MAX_KNOBS:
        raise NetlistError(f"at most {MAX_KNOBS} parameters can go into the model")
    out = []
    for w in wanted:
        inst, param = str(w.get("instance")), str(w.get("param"))
        entry = CATALOG.get(sch["instances"].get(inst, {}).get("type"), {})
        about = next((p for p in entry.get("params", []) if p["name"] == param), None)
        if about is None:
            raise NetlistError(f"no parameter {inst}.{param}")
        path, scale = simulate._param_path(inst, param, meta)
        try:
            at = engine.where(path)
        except (KeyError, ValueError) as e:
            raise NetlistError(f"{inst}.{param} is fixed when the circuit is "
                               "built, so the model cannot offer it") from e
        value = float(engine.params[at]) / scale
        span = abs(value) * 0.5 or 1.0
        low, high = (float(w[k]) if w.get(k) not in (None, "") else x for k, x in
                     (("min", max(value - span, about.get("min", -math.inf))),
                      ("max", min(value + span, about.get("max", math.inf)))))
        if not low <= value <= high:
            raise NetlistError(f"{inst}.{param}: its value {value:g} is outside "
                               f"{low:g} to {high:g}")
        out.append(ami_export.Knob(
            re.sub(r"\W+", "_", f"{inst}_{param}")[:40], path, value, low, high, scale,
            f"{inst}: {about.get('label', param)}"
            + (f", {about['unit']}" if about.get("unit") else "")))
    return out


def _step_response(engine, source: str, swing: float, y0: np.ndarray, dt: float,
                   ui: float, output: dict) -> tuple[float, int]:
    """(polarity of the largest pulse cursor, UI until the step has settled)."""
    k = engine.sources[engine.source(source)]
    level, k.k0 = k.k0, k.k0 + swing / 2
    engine.refresh()
    try:
        n = min(int(400 * ui / dt), 400_000)
        run = engine.transient(t1=n * dt, dt=dt, ts=np.arange(n + 1) * dt,
                               ports=list(output), y0=y0)
    finally:
        k.k0 = level
        engine.refresh()
    if not run.ok:
        raise NetlistError("the circuit's step response did not converge")
    v = sum(w * run.port(p).real for p, w in output.items())
    v = v - v[0]
    m = max(1, round(ui / dt))
    pulse = v - np.concatenate([np.zeros(m), v[:-m]])
    peak = pulse[np.abs(pulse).argmax()]
    if not abs(peak) > 1e-12:
        raise NetlistError("the output does not respond to the source")
    late = np.flatnonzero(np.abs(v - v[-1]) > 0.01 * np.abs(v).max())
    return (1.0 if peak > 0 else -1.0), int(math.ceil((late[-1] + 1) / m)) if len(late) else 0


def _check(done, sch: dict, spec: dict, analysis: dict, mid: float, swing: float,
           output: dict, gain: float, ui: float, log: list) -> dict | None:
    """The model on the source's own pattern against the schematic's transient."""
    from photonflux.ibisami import AmiModel, host_platform

    lib = done.libraries.get(host_platform().tag)
    if lib is None:
        return None
    circuit, meta, _ = simulate._get_circuit(sch, CHECK_UI * ui)
    wt, wv = next(iter(circuit.groups[g].params for g in circuit.groups
                       if spec["input"] in (circuit.groups[g].index_map or {})), None
                  ).__class__._pf_table
    source = circuit.groups[next(g for g in circuit.groups if spec["input"]
                                 in (circuit.groups[g].index_map or {}))]
    row = source.index_map[spec["input"]]
    offset, slope = (float(np.asarray(x)[row]) for x in
                     (source.params.offset, source.params.gain))
    ts = ui / NSPUI
    n = CHECK_UI * NSPUI
    t = np.arange(1, n + 1) * ts
    drive = (offset + slope * np.interp(t, wt, wv) - mid) / swing
    with AmiModel(lib, done.ami, kind=spec["kind"]) as model:
        impulse = np.zeros(1024)
        impulse[0] = 1.0 / ts
        began = time.perf_counter()
        model.init(impulse, ts, ui)
        init = time.perf_counter() - began
        got = model.getwave(drive).wave
        wave = time.perf_counter() - began - init
        lows = model.last_init.params_out
    res = simulate._run_transient(circuit, meta, {
        **{k: v for k, v in analysis.items() if k in ("dtmax", "t_stop", "points")},
        "solver": "bdf2", "dtmax": simulate.bdf2_step(analysis, meta),
        "t_stop": n * ts, "points": n + 1, "max_points": n + 1}, log)
    traces = {tr["name"]: np.asarray(tr["values"])[1:] for tr in res["traces"]}
    want = gain * sum(w * traces[p] for p, w in output.items())
    skip = n // 8
    error = got[skip:] - want[skip:]
    error -= error.mean()               # (the model takes out the mid level)
    return {"ui": CHECK_UI, "rms_v": float(np.std(error)),
            "relative": float(np.std(error) / max(np.std(want[skip:]), 1e-300)),
            "us_per_ui": wave / CHECK_UI * 1e6, "init_s": init,
            "levels": {k: v for k, v in (lows or {}).items() if isinstance(v, float)}}


def export(sch: dict, analysis: dict, spec: dict, folder: str | Path,
           log: list | None = None) -> tuple[ami_export.Export, dict]:
    """Write the schematic as an IBIS-AMI model into ``folder``.

    ``spec``: ``name``; ``input``, a voltage source; ``output``, a probe, and
    ``output_n`` for a differential one; ``kind`` "rx" or "tx"; ``params``, a
    list of {instance, param, min, max}; ``platforms`` (None: all this machine
    can build). Returns what was written and a report with the check.
    """
    log = [] if log is None else log
    spec = {"kind": "rx", **spec}
    instances = sch.get("instances") or {}
    source = instances.get(spec.get("input"))
    if source is None or source.get("type") not in SOURCES:
        raise NetlistError(f"input {spec.get('input')!r}: pick a voltage source of "
                           "the schematic")
    output = {str(spec.get("output")): 1.0}
    if spec.get("output_n"):
        output[str(spec["output_n"])] = -1.0
    mid, swing = _levels(source.get("settings") or {}, source["type"])
    if swing == 0:
        raise NetlistError(f"{spec['input']} has no swing: both levels are equal")

    # the same schematic with the source held at its middle
    held = copy.deepcopy(sch)
    held["instances"][spec["input"]].update(
        type="vpwl", settings={"data": f"0 {mid!r}\n1 {mid!r}"})
    for name, inst in held["instances"].items():
        if inst.get("type") in ("prbs", "ami_tx", "qam_source") and name != spec["input"]:
            log.append(f"{name}: its pattern repeats in the model")
    dt0 = analysis.get("dtmax")
    circuit, meta, built = simulate._get_circuit(held)
    log += [line for line in built if "unknowns" in line]
    for port in output:
        if meta["probe_domains"].get(port) != "electrical":
            raise NetlistError(f"output {port!r}: pick an electrical probe")
    original = simulate._get_circuit(sch)[1]
    dt = float(dt0) if dt0 else simulate.bdf2_step(analysis, original)
    ui = min((float(p.get("ui") or 100e-12) for p in original["patterns"].values()),
             default=100e-12)
    try:
        engine = from_circulax(circuit)
    except (Unsupported, Unavailable) as e:
        raise NetlistError(f"this circuit cannot be exported: {e}") from e
    for s in engine.sources:
        if s.name != spec["input"] and s.row >= 0 and s.t is not None and len(s.t) > 2:
            s.period = float(s.t[-1])
    start = np.asarray(simulate._dc_solve(circuit, meta, log))[engine.kept]
    gain, settle = _step_response(engine, spec["input"], swing, start, dt, ui, output)
    noise = None
    if spec["kind"] == "rx" and len(output) == 1:
        try:
            noise = simulate._run_noise(circuit, meta, {
                "probe": spec["output"], "f_start": 1e4, "f_stop": 2e12,
                "points": 201}, [])["rms"]
        except NetlistError:
            pass
    knobs = _knobs(spec.get("params") or [], sch, meta, engine)
    title = str(spec.get("text") or f"photonflux circuit from {spec['input']} to "
                + " - ".join(output))
    done = ami_export.export(
        engine, folder, name=str(spec.get("name") or "pf_link"), source=spec["input"],
        mid=mid, swing=swing, output=output, dt=dt, start=start, kind=spec["kind"],
        knobs=knobs, gain=gain, ignore_bits=min(settle, 100_000), rx_noise=noise,
        text=title, platforms=spec.get("platforms"))
    report = {"name": done.name, "libraries": {p: f.name for p, f in done.libraries.items()},
              "missing": done.missing, "dt": dt, "mid": mid, "swing": swing,
              "inverted": gain < 0, "ignore_bits": settle, "rx_noise": noise,
              "unknowns": engine.n, "check": None}
    if source["type"] in ("prbs", "ami_tx") and not (
            float(source.get("settings", {}).get("rlm_vpi") or 0)):
        report["check"] = _check(done, sch, spec, analysis, mid, swing, output,
                                 gain, ui, log)
    (done.folder / "README.txt").write_text(_readme(done, spec, report, knobs, title))
    return done, report


def _readme(done, spec: dict, report: dict, knobs: list, title: str) -> str:
    lines = [f"{done.name}: {title}", "",
             "An IBIS-AMI model exported from a photonflux schematic. It simulates the",
             "schematic's equations, nonlinearities included.", "",
             f"{done.name}.ibs, {done.name}.ami   open these in the signal-integrity tool"]
    lines += [f"{name:<34} library for {p}" for p, name in report["libraries"].items()]
    lines += [f"(no library for {p}: {why})" for p, why in report["missing"].items()]
    lines += ["src/                               the C sources (any C11 compiler with GNU",
              "                                   extensions: cc -std=gnu11 -O2 -shared -fPIC",
              "                                   src/*.c -lm)", "",
              f"Input: replaces {spec['input']}. A waveform of 0 V puts it at "
              f"{report['mid']:g} V; +-0.5 V",
              f"swings it by {report['swing']:g} V peak to peak, as in the schematic.",
              f"Output: {' - '.join(k for k in (spec['output'], spec.get('output_n')) if k)}, "
              "less its mid level" + (", inverted (out_gain = -1)." if report["inverted"] else "."),
              f"Time step: at most {report['dt']:.4g} s; a larger sample interval is divided.",
              "No clock recovery: the model returns no clock times."]
    if report["rx_noise"]:
        lines.append(f"Rx_Noise {report['rx_noise']:.4g} V rms is the circuit's own noise at the "
                     "output at mid level.")
    if knobs:
        lines += ["", "Parameters:"] + [
            f"  {k.name:<28} {k.value:g} ({k.low:g} to {k.high:g})  {k.text}" for k in knobs]
    c = report["check"]
    if c:
        lines += ["", f"Checked against the schematic's transient over {c['ui']} UI: "
                  f"{c['rms_v']:.3g} V rms", f"difference, {100 * c['relative']:.3g} % of the "
                  "signal's own rms."]
    return "\n".join(lines) + "\n"


def run(payload: dict) -> dict:
    """The web request: export, zip, and return it with the report."""
    log: list[str] = []
    sch = simulate.with_global_ui(payload.get("schematic") or {})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            done, report = export(sch, payload.get("analysis") or {},
                                  payload.get("export") or {}, tmp, log)
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(Path(tmp).rglob("*")):
                    if f.is_file():
                        z.write(f, f"{done.name}/{f.relative_to(tmp)}")
    except (NetlistError, ValueError, Unavailable) as e:
        return {"ok": False, "error": str(e), "log": log}
    return {"ok": True, **report, "log": log, "file": f"{done.name}.zip",
            "zip": base64.b64encode(data.getvalue()).decode()}
