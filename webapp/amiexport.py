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
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import simulate
import wavesrc
from catalog import CATALOG
from photonflux import ami_export
from photonflux.engine import EngineError, Unsupported, from_circulax
from photonflux.native import Unavailable
from simulate import NetlistError

PATTERNS = ("prbs", "ami_tx")
SOURCES = (*PATTERNS, "vpulse", "vpwl", "vsin", "vdc")      # in the order offered
NSPUI = 32                      # samples per UI of the checks
STEP_UI, CHECK_UI = 100, 400    # and their lengths
STEP_ERROR = 0.005              # halving the time step may change this much
MAX_SETTLE = 400                # UI within which a step response has to settle
WARM_UI = 100                   # given to circuits that never stand still
MAX_KNOBS = 64
MAX_PARTS = 10_000              # of a schematic the dialog looks at


def _levels(settings: dict, ctype: str) -> tuple[float, float]:
    """(value at the middle, peak-to-peak swing) of the source replaced."""
    s = {p["name"]: p["default"] for p in CATALOG[ctype]["params"]} | settings
    if ctype in PATTERNS:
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


def _stop() -> None:
    """Raise if the user has asked to stop."""
    from progress import PROGRESS, RunCancelled

    if PROGRESS.cancelled:
        raise RunCancelled("export stopped by user")


def choices(sch: dict) -> dict:
    """What an export of this schematic can use: its voltage sources, its
    electrical probes and its parameters."""
    from subcircuit import flat_size, flatten_subcircuits

    instances = sch.get("instances") or {}
    if flat_size(sch, sch.get("subcircuits") or {}) > MAX_PARTS:
        raise NetlistError(f"more than {MAX_PARTS} parts with its subcircuits filled in")
    flat, _, probes = flatten_subcircuits(instances, sch.get("wires"), sch.get("probes"),
                                          sch.get("subcircuits"))
    own = {p["name"] for p in sch.get("probes") or []}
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
    return {"sources": [n for kind in SOURCES
                        for n, i in instances.items() if i.get("type") == kind],
            "outputs": [p["name"] for p in probes if p["name"] in own
                        and simulate._port_domain(p["at"], flat) == "electrical"],
            "params": params}


def _knobs(wanted: list, sch: dict, meta: dict, engine, model: str) -> list[ami_export.Knob]:
    if len(wanted) > MAX_KNOBS:
        raise NetlistError(f"at most {MAX_KNOBS} parameters can go into the model")
    out, given, taken = [], set(), {*ami_export.RESERVED, model, f"{model}_out"}

    def named(text: str) -> str:
        name = first = re.sub(r"\W+", "_", text if text[:1].isalpha() else "p_" + text)[:40]
        k = 1
        while name in taken:
            k += 1
            name = f"{first[:37]}_{k}"
        taken.add(name)
        return name

    for w in wanted:
        inst, param = str(w.get("instance")), str(w.get("param"))
        entry = CATALOG.get(sch["instances"].get(inst, {}).get("type"), {})
        about = next((p for p in entry.get("params", []) if p["name"] == param), None)
        if about is None:
            raise NetlistError(f"no parameter {inst}.{param}")
        if (inst, param) in given:
            raise NetlistError(f"{inst}.{param} is listed twice")
        given.add((inst, param))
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
            named(f"{inst}_{param}"), path, value, low, high, scale,
            f"{inst}: {about.get('label', param)}"
            + (f", {about['unit']}" if about.get("unit") else "")))
    return out


def _step_response(engine, source: str, swing: float, y0: np.ndarray, dt: float,
                   ui: float, output: dict) -> tuple[float, int, bool]:
    """(polarity of the largest pulse cursor, UI until a step has settled,
    whether the circuit stands still at its operating point)."""
    k = engine.sources[engine.source(source)]
    m = max(1, round(ui / dt))
    n, warm = min(MAX_SETTLE * m, 400_000), WARM_UI * m
    save, columns = engine.saved(list(output))
    weight = np.zeros(len(save))
    for port, w in output.items():
        if columns[port][0] >= 0:               # (not ground)
            weight[columns[port][0]] += w

    def run(step: float, count: int, y: np.ndarray) -> np.ndarray:
        """The output after each of ``count`` steps with the source moved by ``step``."""
        level, k.k0 = k.k0, k.k0 + step
        engine.refresh()
        try:
            engine.start(y, ui / m)
            got = []
            for at in range(0, count, 4096):
                _stop()
                got.append(engine.steps(min(4096, count - at), save) @ weight)
                if len(got[-1]) < min(4096, count - at):
                    raise NetlistError("the circuit's step response did not converge")
        finally:
            k.k0 = level
            engine.refresh()
        return np.concatenate(got)

    v = run(swing / 2, n, y0) - y0[save] @ weight
    idle = run(0.0, warm, y0)
    settled = engine.state()
    others = np.ptp(idle)
    still = others < 1e-3 * np.abs(v).max()
    if not still:
        # the step's own part of what a settled circuit does (which is close: the
        # time, and with it carriers and patterns, start again)
        v = run(swing / 2, n, settled) - run(0.0, n, settled)
        if np.abs(v).max() < 0.05 * others:
            raise NetlistError(f"{' - '.join(output)} follows other sources: {source} "
                               "hardly moves it")
    pulse = v - np.concatenate([np.zeros(m), v[:-m]])
    peak = pulse[np.abs(pulse).argmax()]
    if not abs(peak) > 1e-6 * abs(swing):
        raise NetlistError(f"{' - '.join(output)} does not respond to {source}")
    late = np.flatnonzero(np.abs(v - v[-1]) > 0.01 * np.abs(v).max())
    settle = int(math.ceil((late[-1] + 1) / m)) if len(late) else 0
    return (1.0 if peak > 0 else -1.0), settle + (not still) * WARM_UI, still


def _output(run, output: dict) -> np.ndarray:
    return sum(w * run.port(p).real for p, w in output.items())


def _time_step(engine, start: np.ndarray, dt: float, ui: float, output: dict
               ) -> tuple[float, float]:
    """The step at which the output is right to STEP_ERROR, from ``dt`` down,
    and what halving it still changes (rms, relative)."""
    ts = np.arange(STEP_UI * NSPUI + 1) * (ui / NSPUI)
    m, last = max(1, math.ceil(ui / NSPUI / dt * (1 - 1e-9))), None
    for halvings in range(6):
        run = engine.transient(t1=ts[-1], dt=ui / NSPUI / m * (1 + 1e-9), ts=ts,
                               ports=list(output), y0=start, on_time=lambda _t: _stop())
        if not run.ok:
            raise NetlistError("the circuit's transient did not converge")
        v = _output(run, output)[len(ts) // 8:]
        change = (float(np.std(v - last) / max(np.std(v), 1e-300))
                  if last is not None else math.inf)
        if change < STEP_ERROR:
            break
        last, m = v, 2 * m
    return 2 * ui / NSPUI / m, change


def _check(done, circuit, pattern, start: np.ndarray, spec: dict, dt: float,
           mid: float, swing: float, output: dict, gain: float, ui: float, settle: int
           ) -> dict | None:
    """Two comparisons of the compiled model: with the app's own transient of the
    schematic at half the time step, on the source's own pattern; and with its
    own linear model (AMI_Init's), on random data of the full swing."""
    from photonflux.ibisami import AmiModel, host_platform
    from scipy.signal import fftconvolve

    lib = done.libraries.get(host_platform().tag)
    if lib is None:
        return None
    ts, n = ui / NSPUI, CHECK_UI * NSPUI
    source = pattern.sources[pattern.source(spec["input"])]
    drive = (source.k0 + source.k1 * np.interp(np.arange(1, n + 1) * ts, source.t, source.v)
             - mid) / swing
    model = AmiModel(lib, done.ami, kind="tx" if spec["kind"] == "tx" else "rx")
    try:
        levels = 4 if model.params["Modulation"] == "PAM4" else 2
        data = np.repeat(np.random.default_rng(1).integers(0, levels, CHECK_UI), NSPUI
                         ) / (levels - 1) - 0.5
        impulse = np.zeros(min(max(32, 2 * settle), 512) * NSPUI)
        impulse[0] = 1.0 / ts
        began = time.perf_counter()
        first = model.init(impulse, ts, ui)
        init = time.perf_counter() - began
        got = model.getwave(drive).wave
        wave = time.perf_counter() - began - init
        x = np.concatenate([drive, data])
        if init < 5.0:                # start again: slow circuits remember the pattern
            model.init(impulse, ts, ui)
            x = data
        random = model.getwave(data).wave
    finally:
        model.unload()
    _stop()
    # (the circuit has been at the first value for ever)
    pulse = np.ravel(first.impulse)[:len(impulse)] * ts
    linear = fftconvolve(x - x[0], pulse)[len(x) - n:len(x)] + x[0] * pulse.sum()
    times, y0 = np.arange(n + 1) * ts, np.zeros(pattern.total)
    y0[pattern.kept] = start
    run = simulate._fast_bdf2(
        circuit, t1=n * ts, dt=ts / math.ceil(ts / dt * (1 - 1e-9)) / 2, y0=y0, ts=times,
        ports=list(output), params=None, on_time=lambda _t: _stop())
    # (circuits that solver does not take)
    run = run or pattern.transient(t1=n * ts, dt=dt / 2, ts=times, ports=list(output), y0=start)
    want = gain * sum(w * np.asarray(run.port(p)).real for p, w in output.items())[1:]

    def off(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        """rms of a - b, in volts and relative (their means are mid levels)"""
        a, b = a[n // 8:], b[n // 8:]
        return float(np.std(a - b)), float(np.std(a - b) / max(np.std(b), 1e-300))

    rms, relative = off(got, want)
    return {"ui": CHECK_UI, "rms_v": rms, "relative": relative,
            "linear": off(linear, random)[1],
            "us_per_ui": wave / CHECK_UI * 1e6, "init_s": init,
            "levels": {k: v for k, v in (first.params_out or {}).items()
                       if isinstance(v, float)}}


def _start(circuit, meta, engine, like=None, log=None) -> np.ndarray:
    """The engine's operating point; from that of a circuit with the same nets,
    ``like`` (engine, its operating point), where that is close enough."""
    if like is not None:
        other, y = like
        guess = np.zeros(engine.n)
        for net, parts in engine.ports.items():
            for k, j in zip(parts, other.ports.get(net, (None, None))):
                if k is not None and j is not None and k >= 0 and j >= 0:
                    guess[k] = y[j]
        try:
            return engine.dc(guess, tol=1e-9)
        except EngineError:
            pass
    return np.asarray(simulate._dc_solve(circuit, meta, log))[engine.kept]


def export(sch: dict, analysis: dict, spec: dict, folder: str | Path,
           log: list | None = None) -> tuple[ami_export.Export, dict]:
    """Write the schematic as an IBIS-AMI model into ``folder``.

    ``spec``: ``name``; ``input``, a voltage source; ``output``, a probe, and
    ``output_n`` for a differential one; ``kind`` "rx", "tx" or "redriver";
    ``params``, a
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

    # the schematic with the source held at its middle, and with a pattern
    held, driven = copy.deepcopy(sch), copy.deepcopy(sch)
    held["instances"][spec["input"]].update(
        type="vpwl", settings={"data": f"0 {mid!r}\n1 {mid!r}"})
    for name, inst in held["instances"].items():
        if inst.get("type") in (*PATTERNS, "qam_source") and name != spec["input"]:
            log.append(f"{name}: its pattern repeats in the model")
    baud = float((sch.get("globals") or {}).get("baud") or 1e10)
    ui = float(spec.get("ui") or (source.get("settings") or {}).get("ui") or 1.0 / baud)
    if not 0.0 < ui < math.inf:
        raise NetlistError(f"the unit interval must be positive, not {ui:g} s")
    for part, form in (("params", dict), ("platforms", str)):
        given = spec.get(part)
        if given is not None and not (isinstance(given, (list, tuple))
                                      and all(isinstance(x, form) for x in given)):
            raise NetlistError(f"{part}: not a list")
    if source["type"] not in PATTERNS:
        driven["instances"][spec["input"]].update(type="prbs", settings={
            "ui": ui, "tr": ui / 4, "order": 9, "v0": mid - swing / 2, "v1": mid + swing / 2})
    span = wavesrc.span_bucket(CHECK_UI * ui)
    circuit, meta, built = simulate._get_circuit(held, span)
    log += [line for line in built if "unknowns" in line]
    for port in output:
        if meta["probe_domains"].get(port) != "electrical":
            raise NetlistError(f"output {port!r}: pick an electrical probe")
    real, real_meta, _ = simulate._get_circuit(driven, span)
    try:
        engine, pattern = from_circulax(circuit), from_circulax(real)
    except (Unsupported, Unavailable) as e:
        raise NetlistError(f"this circuit cannot be exported: {e}") from e
    for s in engine.sources:
        if s.name != spec["input"] and s.row >= 0 and s.t is not None and len(s.t) > 2:
            s.period = float(s.t[-1])
    start = _start(circuit, meta, engine, log=log)
    first = _start(real, real_meta, pattern, (engine, start))
    _stop()
    dt, change = _time_step(pattern, first, simulate.bdf2_step(analysis, real_meta), ui, output)
    gain, settle, still = _step_response(engine, spec["input"], swing, start, dt, ui, output)
    if settle >= MAX_SETTLE:
        log.append(f"the output still moves {MAX_SETTLE} UI after a step: the model is "
                   "slow to settle")
    noise = None
    if spec["kind"] != "tx" and len(output) == 1:
        try:
            noise = simulate._run_noise(circuit, meta, {
                "probe": spec["output"], "f_start": 1e4, "f_stop": 2e12,
                "points": 201}, [])["rms"]
        except NetlistError:
            pass
    _stop()
    name = str(spec.get("name") or "pf_link")
    knobs = _knobs(spec.get("params") or [], sch, meta, engine, name)
    title = str(spec.get("text") or f"photonflux circuit from {spec['input']} to "
                + " - ".join(output))
    done = ami_export.export(
        engine, folder, name=name, source=spec["input"],
        mid=mid, swing=swing, output=output, dt=dt, start=start, kind=spec["kind"],
        knobs=knobs, gain=gain, ignore_bits=settle, rx_noise=noise,
        warm=0.0 if still else WARM_UI * ui,
        code="PAM4" if (source.get("settings") or {}).get("mode") == "pam4" else "NRZ",
        text=title, platforms=spec.get("platforms"), between=_stop)
    report = {"name": done.name, "libraries": {p: f.name for p, f in done.libraries.items()},
              "missing": done.missing, "dt": dt, "dt_error": change, "mid": mid, "swing": swing,
              "inverted": gain < 0, "ignore_bits": settle, "rx_noise": noise,
              "unknowns": engine.n, "check": None}
    report["check"] = _check(done, real, pattern, first, spec, dt, mid, swing,
                             output, gain, ui, settle)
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
        lines += ["", f"Checked over {c['ui']} UI against photonflux's own transient of the "
                  "schematic at half", f"the time step: {c['rms_v']:.3g} V rms difference, "
                  f"{100 * c['relative']:.2g} % of the signal's own rms.",
                  f"AMI_Init's linear model, which statistical analysis uses, is off by "
                  f"{100 * c['linear']:.2g} %", "on random data of the full swing: the "
                  "circuit's nonlinearity. AMI_GetWave has it."]
    return "\n".join(lines) + "\n"


def offer(payload: dict) -> dict:
    """What the export dialog can offer for a schematic."""
    if sys.platform == "emscripten":
        return {"ok": False, "error": "IBIS-AMI models are compiled, which needs the desktop app"}
    sch = payload.get("schematic")
    if not isinstance(sch, dict):
        return {"ok": False, "error": "no schematic"}
    try:
        return {"ok": True, **choices(sch)}
    except NetlistError as e:
        return {"ok": False, "error": f"{e}"}
    except Exception as e:  # noqa: BLE001 - a broken schematic: say so
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def run(payload: dict) -> dict:
    """The web request: export, zip, and return it with the report. The Stop
    request of a simulation stops it too."""
    from progress import PROGRESS, RunCancelled

    log: list[str] = []
    PROGRESS.enter(payload.get("run_token"))
    try:
        sch = simulate.with_global_ui(payload.get("schematic") or {})
        with tempfile.TemporaryDirectory() as tmp:
            done, report = export(sch, payload.get("analysis") or {},
                                  payload.get("export") or {}, tmp, log)
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(Path(tmp).rglob("*")):
                    if f.is_file():
                        z.write(f, f"{done.name}/{f.relative_to(tmp)}")
    except RunCancelled:
        return {"ok": False, "cancelled": True, "error": "export stopped by user", "log": log}
    except (NetlistError, ValueError, Unavailable) as e:
        return {"ok": False, "error": str(e), "log": log}
    except Exception as e:  # noqa: BLE001 - an answer, whatever happens
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "log": log}
    finally:
        PROGRESS.leave()
    return {"ok": True, **report, "log": log, "file": f"{done.name}.zip",
            "zip": base64.b64encode(data.getvalue()).decode()}
