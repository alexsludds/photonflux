"""Schematic-JSON -> circulax netlist -> run -> plottable JSON.

The frontend sends::

    {
      "schematic": {
        "instances": {"LAS1": {"type": "cw_laser", "settings": {...}}, ...},
        "wires":     [["LAS1,p1", "MOD1,pin"], ...],
        "probes":    [{"name": "vout", "at": "OA1,out_p"}, ...]
      },
      "analysis": {"mode": "transient", "t_stop": 4e-9, "points": 800, ...}
                | {"mode": "dc"}
                | {"mode": "dcsweep", "instance": "V1", "param": "V",
                   "start": -3, "stop": 3, "points": 121}
    }

and gets back ``{"ok": true, "kind": ..., "traces": [...], "log": [...]}``.

Composites (ring_mod) are expanded here; probes are classified optical vs
electrical from the catalog port domains so the frontend can plot mW vs V.
Compiled circuits are cached on the full schematic JSON (settings included),
so a re-run with only analysis changes skips the JAX compile.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import re
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from catalog import CATALOG, build_models
from photonflux import fixedstep, solvers
from progress import RunCancelled

# Flattened subcircuits produce dotted hierarchical refdes/probe names
# (``X1.WG1``, ``X1.n_out``); accept those in addition to plain names.
_HIER_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

_CIRCUIT_CACHE: dict[str, Any] = {}   # schematic-hash -> (circuit, meta)
_MODELS_CACHE: dict[str, Any] = {}    # sky130-geometry-key set -> models_map
# Netlist + model building may extract SKY130 cards through the libngspice
# singleton or lower Verilog-A into the on-disk cache; neither is thread-safe,
# so concurrent runs (see parallel_map) build circuits one at a time.
_BUILD_LOCK = threading.RLock()

# Each circuit structure keeps its compiled XLA programs in JAX's in-memory
# jit caches, which never let go: ~0.3 GB and ~4k memory mappings for a
# mid-size photonic circuit (a DC sweep and a transient of one schematic are
# two structures: their pattern sources span different times). An optimizer
# that keeps changing structure (a TW shifter's section count follows its
# length) piles them up until LLVM can map no more code (Linux allows ~65k
# mappings per process) and the process dies. Past this many live structures
# the caches are released; a structure seen again is traced and compiled again.
_MAX_LIVE_STRUCTURES = max(
    1, int(os.environ.get("PHOTONFLUX_LIVE_STRUCTURES", "") or 6))
_LIVE_STRUCTURES: set[str] = set()
_PARALLEL_ACTIVE = 0      # parallel_map pools running (no release then)
_LIVE_LOCK = threading.Lock()

def _max_workers() -> int:
    """Threads for independent solves; PHOTONFLUX_THREADS overrides."""
    env = os.environ.get("PHOTONFLUX_THREADS", "").strip()
    if env:
        return max(1, int(env))
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def parallel_map(fn, items, *, warm_first: bool = True) -> list:
    """``[fn(x) for x in items]`` with the solves running concurrently.

    A compiled solve releases the GIL, so independent runs (noise seeds,
    sweep points, process corners) overlap on separate cores. Results come
    back in input order, each computed exactly as it would be alone.
    ``warm_first`` runs the first item by itself so the rest find the JIT
    and model caches filled instead of all compiling the same program."""
    items = list(items)
    workers = _max_workers()
    if len(items) <= 1 or workers <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor

    global _PARALLEL_ACTIVE
    head = [fn(items[0])] if warm_first else []
    rest = items[len(head):]
    with _LIVE_LOCK:
        _PARALLEL_ACTIVE += 1
    try:
        with ThreadPoolExecutor(min(workers, len(rest))) as pool:
            return head + list(pool.map(fn, rest))
    finally:
        with _LIVE_LOCK:
            _PARALLEL_ACTIVE -= 1


_PATTERN_SOURCES = ("prbs", "qam_source", "ami_tx")


def _instance_groups(sch: dict) -> list[dict]:
    """The canvas instances plus every subcircuit definition's body."""
    return [sch.get("instances") or {}] + [
        ((d or {}).get("schematic") or {}).get("instances") or {}
        for d in (sch.get("subcircuits") or {}).values()]


def with_global_ui(sch: dict) -> dict:
    """Pattern sources take their unit interval from the schematic's global
    baud rate (``globals.baud``): fill ``settings.ui = 1/baud`` wherever a
    source (on the canvas or in a subcircuit body) has none, so notebook,
    CLI and flow runs see the rate the editor shows. An explicit ``ui`` wins.
    Returns ``sch`` itself when nothing needs filling, else a filled copy."""
    baud = float((sch.get("globals") or {}).get("baud") or 0.0)
    if not baud > 0:
        return sch

    def missing(i):
        return (i.get("type") in _PATTERN_SOURCES
                and "ui" not in (i.get("settings") or {}))

    if not any(missing(i) for g in _instance_groups(sch) for i in g.values()):
        return sch
    sch = copy.deepcopy(sch)
    for g in _instance_groups(sch):
        for i in g.values():
            if missing(i):
                i.setdefault("settings", {})["ui"] = 1.0 / baud
    return sch


def sch_corners(sch: dict) -> tuple[str, ...]:
    """The common process corner(s) a schematic runs at (``sch["corner"]``,
    or the GUI's ``globals.corner``: one corner, a comma list, or ``"all"``;
    default ``tt``). A schematic without PDK FETs is corner-independent,
    so several corners collapse to one run instead of N identical ones."""
    from photonflux.corners import parse_corners

    spec = sch.get("corner") or (sch.get("globals") or {}).get("corner") or "tt"
    try:
        corners = parse_corners(spec)
    except ValueError as exc:
        raise NetlistError(str(exc)) from None
    from photonflux import pdks

    has_fet = False
    for group in _instance_groups(sch):
        for inst in group.values():
            entry = CATALOG.get(inst.get("type"), {})
            if entry.get("pdk"):
                has_fet = True
                pdk = pdks.PDKS[entry["pdk"]]
                if isinstance(spec, str) and spec.strip().lower() == "all":
                    corners = tuple(c for c in corners if c in pdk.corners)
                elif not set(corners).issubset(pdk.corners):
                    raise NetlistError(f"{pdk.title} supports {', '.join(pdk.corners)}")
            elif entry.get("sky130", {}).get("kind") == "fet":
                has_fet = True
    if not has_fet:
        return corners[:1]
    return corners


# ---------------------------------------------------------------------------
# schematic -> circulax netlist
# ---------------------------------------------------------------------------

class NetlistError(ValueError):
    pass


def _transit_note(name: str, length_m: float, n_group, n_st: int,
                  log: list) -> None:
    """Log a delayed part whose stage count hit the cap (stages > 0.5 ps)."""
    import catalog as _cat

    tau = float(length_m) * float(n_group) / 299792458.0 / n_st
    if tau > _cat.TRANSIT_STAGE_S * 1.001:
        log.append(f"WARNING {name}: optical transit split into {n_st} "
                   f"Pade stages of {tau * 1e12:.2f} ps (cap "
                   f"{_cat.TRANSIT_MAX_STAGES}); group delay accuracy falls "
                   f"above ~{0.17 / (2 * math.pi * tau) / 1e9:.0f} GHz")


def _endpoint(ep: str, instances: dict) -> tuple[str, str]:
    """Validate 'INST,port' against the catalog; returns (inst, port)."""
    try:
        inst, port = ep.split(",")
    except ValueError:
        raise NetlistError(f"bad endpoint {ep!r} (want 'INSTANCE,port')")
    if inst not in instances:
        raise NetlistError(f"endpoint {ep!r}: no such instance")
    ctype = instances[inst]["type"]
    entry = CATALOG.get(ctype)
    if entry is None:
        raise NetlistError(f"instance {inst!r}: unknown component type {ctype!r}")
    if port not in {p["name"] for p in entry["ports"]}:
        raise NetlistError(f"endpoint {ep!r}: {ctype} has no port {port!r}")
    return inst, port


def _port_domain(ep: str, instances: dict) -> str:
    inst, port = ep.split(",")
    entry = CATALOG[instances[inst]["type"]]
    return next(p["domain"] for p in entry["ports"] if p["name"] == port)


DEFAULT_WAVE_SPAN = 2.56e-8   # pattern-source coverage when no t_stop known
MAX_FLOW_POINTS = 262_144     # transient save points a flow evaluation may ask for
_C_LIGHT = 299792458.0        # optical-frequency <-> wavelength conversions


def pattern_waveform(settings: dict, wave_span: float, *, ami: bool = False,
                     log: list | None = None) -> tuple:
    """(times, values, levels) of a pattern source. With ``levels``, (v0, v1 - v0),
    the values are the shape between 0 and 1: the levels go in at run time (see
    wavesrc.level_map)."""
    import wavesrc

    levels = wavesrc.level_map(settings)
    shape = dict(settings, v0=0.0, v1=1.0) if levels else settings
    if levels and levels[1] == 0.0:
        return (*wavesrc.flat_shape(), levels)
    if str(settings.get("mode")) == "qam":
        t, v = wavesrc.qam_drive_waveform(shape, wave_span)
    else:
        t, v = wavesrc.prbs_waveform(shape, wave_span)
    if ami:
        import amilink

        t, v = amilink.tx_waveform(shape, t, v, [] if log is None else log)
    return t, v, levels


def schematic_to_netlist(sch: dict, wave_span: float = DEFAULT_WAVE_SPAN,
                         noise_cfg: dict | None = None) -> tuple[dict, dict]:
    """Returns (circulax net dict, meta).

    meta: {"probe_domains": {name: domain}, "has_osdi": bool,
           "param_root": {ui_inst: circulax_inst}}

    ``wave_span`` is how much waveform the pattern sources must cover
    (bucketed from the transient t_stop so the baked arrays outlive small
    t_stop edits).
    """
    instances = sch.get("instances") or {}
    wires = sch.get("wires") or []
    probes = sch.get("probes") or []
    corners = sch_corners(sch)
    if len(corners) > 1:
        raise NetlistError(
            f"corners {','.join(corners)}: a multi-corner run overlays one "
            "plot-producing analysis per corner (transient, DC/AC sweep, "
            "noise, pulse) or optimizes across them; this analysis runs at a "
            "single corner — pick one in the Corner menu.")
    corner = corners[0]

    # Flatten user-defined subcircuits first, so everything below operates on a
    # primitive netlist with hierarchical refdes (``X1.WG1``). Definition edits
    # ride in ``sch`` and so already invalidate the compile cache.
    subcircuits = sch.get("subcircuits") or {}
    if subcircuits:
        from subcircuit import flatten_subcircuits, SubcircuitError
        try:
            instances, wires, probes = flatten_subcircuits(
                instances, wires, probes, subcircuits)
        except SubcircuitError as e:
            raise NetlistError(str(e)) from e

    if not instances:
        raise NetlistError("empty schematic — place some components first")
    for name, inst in instances.items():
        if not _HIER_NAME_RE.match(name):
            raise NetlistError(f"bad instance name {name!r}")
        if inst.get("type") not in CATALOG:
            raise NetlistError(f"{name}: unknown component type {inst.get('type')!r}")
    if not any(i["type"] == "ground" for i in instances.values()):
        raise NetlistError("no ground symbol — every circuit needs a reference")

    # --- expand composites, build endpoint remapping ------------------------
    cx_instances: dict[str, dict] = {}
    extra_connections: list[tuple[str, str]] = []
    remap: dict[str, str] = {}          # "UIINST,port" -> "CXINST,port"
    param_root: dict[str, str] = {}     # UI instance -> instance owning its settings
    passive_reqs: list[tuple[str, str, str, float, float]] = []  # PDK R/C extractions
    patterns: dict[str, dict] = {}      # PRBS instances (for eye/BER post-proc)
    rx_eq: dict[str, dict] = {}         # Rx FFE/DFE blocks (for the link report)
    ami_rx: dict[str, dict] = {}        # IBIS-AMI Rx blocks (amilink report)
    ltis: dict[str, dict] = {}          # model key -> state-space payload
    lti_log: list[str] = []
    noisy: dict[str, tuple] = {}        # model key -> (kind, bank, dt_n)
    noise_insts: list[str] = []         # instances taking a seed_idx param
    hot_rings: dict[str, dict] = {}     # self-heating rings (DC branch choice)
    has_osdi = False
    pdk_geoms: dict[str, dict] = {}

    def _make_noisy(name: str, kind: str) -> str:
        import wavesrc

        seeds = int(noise_cfg.get("seeds", 1))
        bank, dt_n = wavesrc.noise_bank(
            # two bank rows per seed for the components that need independent
            # streams: ASE (re/im quadratures) and the CW laser (RIN amplitude
            # + phase-noise walk). Split again inside the component.
            name, seeds * 2 if kind in ("ase", "cwn") else seeds, wave_span,
            float(noise_cfg.get("bw", 50e9)),
            int(noise_cfg.get("seed", 1)))
        if kind == "ase":
            # dark start: the initial DC solve freezes n(t=0) as a constant,
            # which would coherently pre-charge every resonator at envelope
            # DC and rig laser mode competition (example 37)
            bank[:, 0] = 0.0
        key = f"_{kind}:{name}"
        noisy[key] = (kind, bank, dt_n)
        noise_insts.append(name)
        return key

    for name, inst in instances.items():
        ctype = inst["type"]
        entry = CATALOG[ctype]
        # JSON loses the int/float distinction ("V": 0 arrives as int); an int
        # setting would be traced as an int64 JAX leaf and silently truncate
        # any float sweep/override later, so coerce every number to float.
        # Catalog defaults are baked in underneath so what the UI displays is
        # exactly what simulates (they can differ from circulax's internal
        # defaults, e.g. vdc V: catalog 1.0 vs circulax 0.0). Non-numeric
        # params (enum/text, e.g. the PRBS mode) pass through untouched.
        settings = {
            p["name"]: (float(p["default"])
                        if isinstance(p["default"], (int, float))
                        and not isinstance(p["default"], bool)
                        else p["default"])
            for p in entry["params"]
        }
        settings.update({
            k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
            for k, v in (inst.get("settings") or {}).items()
        })
        # UI-unit -> component-unit mappings (e.g. fiber length_m -> length_um).
        # A legacy schematic that already sets the target key directly wins.
        for p in entry["params"]:
            m = p.get("map")
            if m and p["name"] in settings:
                v = float(settings.pop(p["name"])) * m.get("scale", 1.0)
                if m["to"] not in (inst.get("settings") or {}):
                    settings[m["to"]] = v
        # Rx FFE/DFE blocks are inline unity buffers in the transient (see
        # catalog._rx_eq_buffer); record their tap count + adaptation rate so
        # the link report can equalize the received probe in post-processing.
        if entry.get("eq"):
            rx_eq[name] = (
                {"kind": "adc", **{k: float(settings[k]) for k in
                                   ("n_bits", "vfs", "noise_rms",
                                    "jitter_rms", "eq_timing")}}
                if entry["eq"] == "adc" else
                {"kind": entry["eq"],
                 "n_taps": int(float(settings.get("n_taps", 0))),
                 "adapt_rate": float(settings.get("adapt_rate", 0.0))})
        if entry.get("ami") == "rx":
            # electrically a unity buffer; the model runs in the link report
            ami_rx[name] = {"model": settings.pop("model", "pf_rx"),
                            "params": settings.pop("ami_params", ""),
                            "noise_rms": float(settings.pop("noise_rms", 0.0))}
        expand = entry.get("expand")
        if ctype == "ring_mod_thermal":
            hot_rings[f"{name}__ring"] = settings
        if expand:
            for sub, spec in expand["instances"].items():
                sub_name = f"{name}__{sub}"
                sub_inst: dict[str, Any] = {"component": spec["component"]}
                if spec.get("settings") == "ALL":
                    sub_inst["settings"] = settings
                    param_root[name] = sub_name
                cx_instances[sub_name] = sub_inst
            for a, b in expand["connections"]:
                extra_connections.append((f"{name}__{a}", f"{name}__{b}"))
            for ui_port, target in expand["port_map"].items():
                remap[f"{name},{ui_port}"] = f"{name}__{target}"
        else:
            param_root[name] = name
            wave = entry.get("wave")
            sky = entry.get("sky130")
            if wave:
                import wavesrc

                levels = None
                try:
                    if wave == "prbs":
                        if ctype == "qam_source":
                            settings["mode"] = "qam"
                        patterns[name] = dict(settings)
                        wt, wv, levels = pattern_waveform(
                            settings, wave_span, ami=entry.get("ami") == "tx",
                            log=lti_log)
                    else:
                        wt, wv = wavesrc.pwl_waveform(settings)
                except ValueError as e:
                    raise NetlistError(f"{name}: {e}") from e
                wkey = wavesrc.wave_key(wave, wt, wv)
                cx_instances[name] = {"component": wkey, "_wave": (wt, wv)}
                settings = ({"offset": levels[0], "gain": levels[1]}
                            if levels else {})
            elif entry.get("lti"):
                import lti as lti_mod

                try:
                    lkey, payload = lti_mod.build(entry["lti"], settings,
                                                  lti_log)
                except ValueError as e:
                    raise NetlistError(f"{name}: {e}") from e
                ltis[lkey] = payload
                cx_instances[name] = {"component": lkey}
                settings = {}
            elif ctype == "pn_phase_shifter_tw":
                # the section count is structural (states per section), so
                # each count is its own model; 0 = one section per <= 100 um
                import catalog as _cat

                length_m = (float(settings["length_um"]) * 1e-6
                            if "length_um" in settings   # mapped already
                            else float(settings.get("length_m", 1e-3)))
                n_sec = _cat.tw_sections(settings.pop("n_sections", 0),
                                         length_m)
                m = 0
                if _cat.transit_on(settings.pop("transit", "")):
                    m = _cat.transit_stages(
                        length_m, settings.get("n_group", 4.0), n_sec)
                    _transit_note(name, length_m / n_sec,
                                  settings.get("n_group", 4.0), m, lti_log)
                key = f"pn_tw@{n_sec}" + (f"t{m}" if m else "")
                ltis[key] = {"pn_tw": n_sec, "stages": m}
                cx_instances[name] = {"component": key}
            elif ctype == "waveguide":
                # real group delay: the stage count is structural, so each
                # count is its own model (stages of <= 0.5 ps)
                import catalog as _cat

                if _cat.transit_on(settings.pop("transit")):
                    length_m = (float(settings["length_um"]) * 1e-6
                                if "length_um" in settings
                                else float(settings.get("length_m", 1e-4)))
                    n_st = _cat.transit_stages(length_m,
                                               settings.get("n_group", 4.0))
                    _transit_note(name, length_m,
                                  settings.get("n_group", 4.0), n_st, lti_log)
                    key = f"wg_transit@{n_st}"
                    ltis[key] = {"wg_transit": n_st}
                    cx_instances[name] = {"component": key}
                else:
                    cx_instances[name] = {"component": ctype}
            elif (noise_cfg and ctype == "cw_laser"
                  and (float(settings.get("rin_db", 0.0)) < 0
                       or float(settings.get("linewidth_hz", 0.0)) > 0)):
                cx_instances[name] = {"component": _make_noisy(name, "cwn")}
            elif noise_cfg and ctype == "photodiode":
                cx_instances[name] = {"component": _make_noisy(name, "pdn")}
            elif noise_cfg and ctype == "apd":
                cx_instances[name] = {"component": _make_noisy(name, "apdn")}
            elif noise_cfg and ctype == "ase_src":
                cx_instances[name] = {"component": _make_noisy(name, "ase")}
            elif (noise_cfg and ctype == "tia"
                  and float(settings.get("in_noise", 0.0)) > 0):
                cx_instances[name] = {"component": _make_noisy(name, "tian")}
            elif entry.get("pdk"):
                has_osdi = True
                geom = {p["name"].removesuffix("_um"): float(settings[p["name"]])
                        for p in entry["params"]}
                dimensions = "x".join(map(str, geom.values()))
                model_key = f"{ctype}:{dimensions}@{corner}"
                pdk_geoms[model_key] = dict(pdk=entry["pdk"], device=entry["device"],
                                            corner=corner, **geom)
                cx_instances[name] = {"component": model_key}
                settings = {}
            elif sky and sky["kind"] == "fet":
                has_osdi = True
                w = float(settings.pop("w_um"))
                length = float(settings.pop("l_um"))
                mult = float(settings.pop("m"))
                if not 0 < mult < math.inf:
                    raise NetlistError(f"{name}: m must be > 0")
                model_key = f"{ctype}:{w:g}x{length:g}@{corner}"
                cx_instances[name] = {"component": model_key,
                                      "_geom": (sky["device"], w, length,
                                                corner)}
                settings = {"$mfactor": mult}
            elif sky:  # res/cap: value measured from the PDK, ideal element
                w = float(settings.pop("w_um", 0.0))
                length = float(settings.pop("l_um"))
                passive_reqs.append((name, sky["kind"], sky["cell"], w, length))
                cx_instances[name] = {
                    "component": "resistor" if sky["kind"] == "res" else "capacitor"}
                settings = {}
            else:
                if ctype == "cw_laser":
                    # rin_db / linewidth_hz are webapp-side knobs; the clean
                    # cx.cw_laser doesn't take them (they need the noisy variant)
                    settings.pop("rin_db", None)
                    settings.pop("linewidth_hz", None)
                cx_instances[name] = {"component": ctype}
            if settings:
                cx_instances[name].setdefault("settings", {}).update(settings)

    # measure any PDK passives (batched: one sky130 library parse per miss set)
    extracted: dict[str, float] = {}
    if passive_reqs:
        import sky130_passives

        values = sky130_passives.resolve(
            [(cell, w, l) for _n, _k, cell, w, l in passive_reqs])
        for pname, kind, cell, w, length in passive_reqs:
            val = values[sky130_passives._key(cell, w, length)]
            cx_instances[pname]["settings"] = (
                {"R": val} if kind == "res" else {"C": val})
            extracted[pname] = (kind, val)

    def resolve(ep: str) -> str:
        return remap.get(ep, ep)

    # --- union-find nets over wire endpoints --------------------------------
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for w in wires:
        a, b = (w[0], w[1]) if isinstance(w, (list, tuple)) else (w["from"], w["to"])
        _endpoint(a, instances)
        _endpoint(b, instances)
        union(resolve(a), resolve(b))
    for a, b in extra_connections:
        union(a, b)

    nets: dict[str, list[str]] = {}
    for ep in parent:
        nets.setdefault(find(ep), []).append(ep)

    connections: dict[str, Any] = {}
    for members in nets.values():
        members = sorted(members)
        if len(members) < 2:
            continue
        head, rest = members[0], members[1:]
        connections[head] = rest[0] if len(rest) == 1 else tuple(rest)

    # --- probes -> circulax ports -------------------------------------------
    ports: dict[str, str] = {}
    probe_domains: dict[str, str] = {}
    spectrum_probes: list[str] = []       # optical probes wanting an OSA plot
    spectrum_windows: dict[str, tuple] = {}   # pname -> (start, stop) in seconds
    for probe in probes:
        pname = probe["name"]
        if not _HIER_NAME_RE.match(pname):
            raise NetlistError(f"bad probe name {pname!r}")
        _endpoint(probe["at"], instances)
        ports[pname] = resolve(probe["at"])
        probe_domains[pname] = _port_domain(probe["at"], instances)
        if probe.get("spectrum") and probe_domains[pname] == "optical":
            spectrum_probes.append(pname)
            start, stop = probe.get("spec_start"), probe.get("spec_stop")
            spectrum_windows[pname] = (
                float(start) if start is not None else None,
                float(stop) if stop is not None else None,
            )
    if not ports:
        raise NetlistError("no probes — attach at least one probe to a net "
                           "so there is something to record")

    # strip helper keys
    geoms: dict[str, tuple[str, float, float, str]] = {}
    waveforms: dict[str, tuple] = {}
    for inst in cx_instances.values():
        g = inst.pop("_geom", None)
        if g:
            geoms[inst["component"]] = g
        w = inst.pop("_wave", None)
        if w:
            waveforms[inst["component"]] = w

    # electrical-only circuits compile as real systems (half the unknowns,
    # and Circuit.ac() only supports real-valued circuits)
    any_optical = any(
        p["domain"] == "optical"
        for inst in instances.values()
        for p in CATALOG[inst["type"]]["ports"]
    )

    # hard-DC devices (laser_rate: lasing threshold bifurcation) get a
    # pseudo-transient settle before the DC point is trusted; record the
    # user's source delays so the settle can stage a clean bias ramp-up
    hard_dc = any(CATALOG[i["type"]].get("hard_dc") for i in instances.values())
    # (real optical transit adds sub-ps Pade stages: stiff too)
    import catalog as _cat

    stiff = any(CATALOG[i["type"]].get("stiff")
                or _cat.transit_on((i.get("settings") or {}).get("transit"))
                for i in instances.values())
    src_delay: dict[str, float] = {}
    if hard_dc:
        for name, inst in instances.items():
            if inst["type"] in ("vdc", "vsin"):
                src_delay[name] = float((inst.get("settings") or {}).get("delay", 0.0))
            elif inst["type"] == "vpulse":
                src_delay[name] = -1.0   # marker: pulse source

    # reference wavelength for optical-spectrum probes = the frame the field
    # envelopes live in. In a DWDM bus every laser shares one baseband
    # reference (ref_wavelength_nm); use it so each carrier lands at its true
    # wavelength. Otherwise (single carrier) the lone laser's own wavelength.
    laser_set = [(i.get("settings") or {}) for i in instances.values()
                 if i["type"] == "cw_laser"]
    ref_wl = [float(s["ref_wavelength_nm"]) for s in laser_set
              if float(s.get("ref_wavelength_nm", 0.0)) > 0.0]
    laser_wl = [float(s.get("wavelength_nm", 1310.0)) for s in laser_set]
    carrier_nm = ref_wl[0] if ref_wl else (laser_wl[0] if laser_wl else 1310.0)
    # largest WDM carrier offset from the reference frame: the transient must
    # sample fast enough (Nyquist > this) or the outer carriers alias inward.
    max_off = 0.0
    for s in laser_set:
        rw = float(s.get("ref_wavelength_nm", 0.0))
        if rw > 0.0:
            lw = float(s.get("wavelength_nm", 1310.0))
            max_off = max(max_off, abs(_C_LIGHT * (1.0 / (rw * 1e-9)
                                                   - 1.0 / (lw * 1e-9))))

    net = {"instances": cx_instances, "connections": connections, "ports": ports}
    # what a compiled program depends on: topology and models, not values
    structure = hashlib.sha256(json.dumps(
        [{n: i["component"] for n, i in cx_instances.items()}, connections,
         ports, any_optical], sort_keys=True, default=str).encode()
    ).hexdigest()
    meta = {"probe_domains": probe_domains, "has_osdi": has_osdi,
            "structure": structure,
            "spectrum_probes": spectrum_probes, "carrier_nm": carrier_nm,
            "spectrum_windows": spectrum_windows,
            "wdm_max_offset_hz": max_off,
            "param_root": param_root, "sky130_geoms": geoms,
            "pdk_geoms": pdk_geoms,
            "types": {n: i["type"] for n, i in instances.items()},
            "probe_at": {p["name"]: p["at"] for p in probes},
            "extracted": extracted, "is_complex": any_optical,
            "hot_rings": hot_rings,
            "hard_dc": hard_dc, "stiff": stiff, "src_delay": src_delay,
            "waveforms": waveforms, "patterns": patterns, "rx_eq": rx_eq,
            "ami_rx": ami_rx,
            "noisy": noisy, "noise_insts": noise_insts,
            "noise_cfg": noise_cfg, "ltis": ltis, "lti_log": lti_log}
    return net, meta


# ---------------------------------------------------------------------------
# compile (cached)
# ---------------------------------------------------------------------------

_VA_DIR = Path(__file__).resolve().parents[1] / "models"


def _va_stamp() -> str:
    """Fingerprint of the built-in Verilog-A sources (name, mtime, size), so
    an edited model invalidates the compiled circuits and models built from
    it without a server restart (~0.1 ms for the 36 files)."""
    parts = []
    for f in sorted(_VA_DIR.rglob("*.va")):
        try:
            st = f.stat()
        except OSError:
            continue
        parts.append(f"{f.name}:{st.st_mtime_ns}:{st.st_size}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _get_circuit(sch: dict, wave_span: float = DEFAULT_WAVE_SPAN,
                 noise_cfg: dict | None = None, *, osdi_reduction: bool = True
                 ) -> tuple[Any, dict, list[str]]:
    log: list[str] = []
    key = hashlib.sha256(
        (json.dumps(sch, sort_keys=True, default=str)
         + f"|{wave_span:g}|{osdi_reduction}"
         + f"|{json.dumps(noise_cfg, sort_keys=True)}|{_va_stamp()}")
        .encode()
    ).hexdigest()
    if key in _CIRCUIT_CACHE:
        circuit, meta = _CIRCUIT_CACHE[key]
        log.append("compile: cache hit")
    else:
        with _BUILD_LOCK:
            if key in _CIRCUIT_CACHE:          # built by a concurrent run
                circuit, meta = _CIRCUIT_CACHE[key]
                log.append("compile: cache hit")
            else:
                circuit, meta = _build_circuit(
                    sch, wave_span, noise_cfg, log, osdi_reduction)
                _CIRCUIT_CACHE[key] = (circuit, meta)
                if len(_CIRCUIT_CACHE) > 16:
                    _CIRCUIT_CACHE.pop(next(iter(_CIRCUIT_CACHE)))
    _note_structure(meta["structure"], log)
    return circuit, meta, log


def _note_structure(structure: str, log: list[str]) -> None:
    """Count live compiled structures; release JAX's compiled programs before
    a new one would exceed _MAX_LIVE_STRUCTURES. Never while parallel_map
    solves are in flight: another thread may be tracing or compiling."""
    with _LIVE_LOCK:
        if structure in _LIVE_STRUCTURES:
            return
        if len(_LIVE_STRUCTURES) >= _MAX_LIVE_STRUCTURES and not _PARALLEL_ACTIVE:
            import jax

            jax.clear_caches()
            log.append(f"released the compiled programs of "
                       f"{len(_LIVE_STRUCTURES)} circuit structures "
                       f"(PHOTONFLUX_LIVE_STRUCTURES = {_MAX_LIVE_STRUCTURES})")
            _LIVE_STRUCTURES.clear()
        _LIVE_STRUCTURES.add(structure)


def _need_no_transistors(sch) -> None:
    """Without JAX there is no BSIM4 or other foundry transistor model: say so
    before anything is extracted for one."""
    entries = [CATALOG.get(i.get("type"), {}) for g in _instance_groups(sch) for i in g.values()]
    kinds = sorted({e["label"] for e in entries if e.get("sky130") or e.get("pdk")})
    if kinds:
        raise NetlistError(
            f"foundry models do not run in the browser version yet ({', '.join(kinds)}): "
            "use photonflux on your computer for this circuit")


def _build_circuit(sch, wave_span, noise_cfg, log, osdi_reduction):
    from photonflux import nojax

    if nojax.active():
        _need_no_transistors(sch)
    t0 = time.perf_counter()
    net, meta = schematic_to_netlist(sch, wave_span, noise_cfg)
    for pname, (kind, val) in meta["extracted"].items():
        unit = "Ohm" if kind == "res" else "F"
        log.append(f"sky130 {pname}: PDK-measured value = {val:.6g} {unit}")
    if meta["extracted"]:
        log.append(f"netlist + PDK extraction in {time.perf_counter() - t0:.2f}s")

    for line in meta["lti_log"]:
        log.append(line)
    t0 = time.perf_counter()
    # build only the models this netlist uses (the first run otherwise
    # lowered every Verilog-A model in the catalog)
    needed = sorted({i["component"] for i in net["instances"].values()})
    mkey = ",".join(sorted(meta["sky130_geoms"]) + sorted(meta["waveforms"])
                    + sorted(meta["noisy"]) + sorted(meta["ltis"]))
    mkey += "|" + ",".join(needed) + "|" + _va_stamp()
    if meta["noisy"]:
        mkey += "|" + json.dumps(noise_cfg, sort_keys=True)
    if mkey not in _MODELS_CACHE:
        _prewarm_sky130_geoms(meta["sky130_geoms"], log)
        _MODELS_CACHE[mkey] = build_models(meta["sky130_geoms"],
                                           meta["waveforms"], meta["noisy"],
                                           meta["ltis"], needed=set(needed),
                                           pdk_geoms=meta["pdk_geoms"])
        # waveform/noise closures hold arrays; keep every live structure's
        if len(_MODELS_CACHE) > max(8, _MAX_LIVE_STRUCTURES + 2):
            _MODELS_CACHE.pop(next(iter(_MODELS_CACHE)))
    models = _MODELS_CACHE[mkey]
    log.append(f"models ready in {time.perf_counter() - t0:.2f}s")
    # a compiled program depends on the models too (noise banks key by
    # instance name, not by their settings)
    meta["structure"] = hashlib.sha256(
        f"{meta['structure']}|{mkey}|{osdi_reduction}".encode()).hexdigest()

    from circulax import compile_circuit

    t0 = time.perf_counter()
    circuit = compile_circuit(net, models, backend="dense",
                              osdi_reduction=osdi_reduction,
                              is_complex=meta["is_complex"], max_steps=300)
    kind = "complex" if meta["is_complex"] else "real"
    log.append(
        f"compiled in {time.perf_counter() - t0:.2f}s: "
        f"{circuit.sys_size} {kind} unknowns, {len(circuit.groups)} groups"
    )
    return circuit, meta


# ---------------------------------------------------------------------------
# analyses
# ---------------------------------------------------------------------------

def _trace(name: str, domain: str, values) -> dict:
    import numpy as np

    v = np.asarray(values)
    if domain == "optical":
        return {"name": name, "domain": domain, "unit": "mW",
                "values": (np.abs(v) ** 2 * 1e3).real.tolist()}
    return {"name": name, "domain": domain, "unit": "V",
            "values": v.real.tolist()}


def _param_path(instance: str, param: str, meta: dict) -> tuple[str, float]:
    """-> (circulax param path, scale to apply to swept values)."""
    ctype = meta["types"].get(instance)
    entry = CATALOG.get(ctype, {})
    if entry.get("pdk") or (entry.get("sky130") and param in ("w_um", "l_um")):
        raise NetlistError(
            f"{instance}.{param} is baked into the extracted PDK model and "
            "cannot be swept — edit the value and re-run instead.")
    if (entry.get("sky130") or {}).get("kind") == "fet" and param == "m":
        return f"{instance}.$mfactor", 1.0
    scale = 1.0
    for p in entry.get("params", []):
        if p["name"] == param and p.get("map"):
            param = p["map"]["to"]
            scale = p["map"].get("scale", 1.0)
            break
    root = meta["param_root"].get(instance, instance)
    return f"{root}.{param}", scale


def _fast_bdf2(circuit, **kwargs):
    """``fixedstep.transient``, or None where it does not apply or a step did
    not converge: circulax's own BDF2 then takes the run."""
    if not fixedstep.supported(circuit):
        return None
    try:
        sol = fixedstep.transient(circuit, **kwargs)
    except RunCancelled:
        raise
    except fixedstep.Unsupported:
        return None
    except Exception:       # a model it trips over; circulax may still run it
        traceback.print_exc()
        return None
    return sol if sol.ok else None


def _locked_ring_guess(circuit, meta, params):
    """Newton start on the hot (thermally locked) branch of every self-heating
    ring modulator, or None without one. From zero, Newton finds a bistable
    ring's cold branch, where the data barely modulates; the long-pattern
    solver starts from ``longrun.locked_idle``, so do the same here."""
    rings = meta.get("hot_rings") or {}
    if not rings:
        return None
    import numpy as np

    from longrun import locked_idle

    def at(y, ring, port):
        return complex(y[circuit.port_map[f"{ring},{port}"]]
                       + 1j * y[circuit.port_map[f"{ring},{port}"] + circuit.sys_size])

    y = np.asarray(solvers.dc(circuit, params=params))
    # solve again with each ring unheated but tuned to its hot resonance: that
    # is the locked state, short of writing in its temperature
    tuned, rise = dict(params or {}), {}
    for name, ring in rings.items():
        # the swept value, where a DC sweep steps one of the ring's own settings
        ring = {k: float((params or {}).get(f"{name}.{k}", x)) for k, x in ring.items()}
        v = (at(y, name, "vp") - at(y, name, "vn")).real
        _, rise[name], _ = locked_idle(ring, abs(at(y, name, "pin")) ** 2, v)
        tuned[f"{name}.heat_frac"] = 0.0
        tuned[f"{name}.lambda_res_nm"] = (ring["lambda_res_nm"]
                                          + ring["dl_dt_pm"] * rise[name] * 1e-3)
    y = np.array(solvers.dc(circuit, params=tuned))
    for name, temp in rise.items():
        for port in ("dt", "temp"):
            y[circuit.port_map[f"{name},{port}"]] = temp
    return y


def _dc_solve(circuit, meta, log, params=None):
    """DC operating point; pseudo-transient settling for hard-DC devices.

    A laser above threshold is a bifurcation for plain Newton: the photon
    equation stalls on the dark (spontaneous-emission) branch, which is not
    an equilibrium but a Jacobian sign-flip point. The dark point is
    dynamically *unstable* there, so integrating the real dynamics for a few
    carrier lifetimes (sources frozen at their t = 0 values) flows onto the
    lasing attractor; one Newton polish from that state then converges.
    """
    if not meta.get("hard_dc"):
        return solvers.dc(circuit, _locked_ring_guess(circuit, meta, params),
                          params=params)
    import numpy as np

    # Fixed-step BDF2 from the cold (all-zero) state with the DC sources
    # applied: the first implicit step projects onto the constraint
    # manifold, then the integration follows the physical turn-on to the
    # lasing attractor (adaptive controllers reject their way to death on
    # this trajectory). Time-shaped sources are frozen at their t = 0
    # levels so the settle target matches DC-at-t=0 semantics.
    t_settle, dt = 5e-8, 1e-11    # ~25 carrier lifetimes of the default DFB
    stage = dict(params or {})
    for inst, d in meta.get("src_delay", {}).items():
        ctype = meta["types"][inst]
        if ctype == "vpulse":
            stage[f"{inst}.td"] = 1.0        # hold at v1
        elif d > 0:
            stage[f"{inst}.delay"] = 1.0     # user-delayed: stays off
        elif ctype == "vsin":
            stage[f"{inst}.freq"] = 0.0      # hold at V*sin(phase)
    y0 = circuit._zero_guess()
    sol = _fast_bdf2(circuit, t1=t_settle, dt=dt, y0=y0, ts=[t_settle],
                     params=stage or None)
    if sol is None:
        import diffrax

        sol = solvers.transient(
            circuit,
            t0=0.0, t1=t_settle, dt0=dt, y0=y0,
            saveat=diffrax.SaveAt(t1=True), params=stage or None,
            transient_solver=solvers.bdf2_reuse_solver(circuit.solver,
                                                       newton_max_steps=40),
            max_steps=int(t_settle / dt) + 10, throw=False,
            stepsize_controller=diffrax.ConstantStepSize(),
        )
    y = solvers.dc(circuit, np.asarray(sol.ys)[-1], params=params)
    if log is not None:
        log.append(f"hard-DC device: BDF2 settle ({t_settle:g}s) "
                   "+ Newton polish")
    return y


def _run_dc(circuit, meta, log) -> dict:
    t0 = time.perf_counter()
    y = _dc_solve(circuit, meta, log)
    log.append(f"DC solve in {time.perf_counter() - t0:.2f}s")
    rows = []
    for name, domain in meta["probe_domains"].items():
        val = complex(circuit.port(y, name))
        if domain == "optical":
            rows.append({"name": name, "domain": domain,
                         "value": abs(val) ** 2 * 1e3, "unit": "mW",
                         "extra": f"|E| = {abs(val):.4g}, arg = {__import__('cmath').phase(val):.3f} rad"})
        else:
            rows.append({"name": name, "domain": domain,
                         "value": val.real, "unit": "V", "extra": ""})
    # Passive sign convention. Positive power is absorbed at p1. Read the
    # solved branch variables directly, even on nets without a voltage probe.
    import numpy as np

    branches = {}
    voltages = np.asarray(y).real
    for kind in ("vdc", "resistor"):
        group = circuit.groups.get(kind)
        if group is None:
            continue
        indices = np.asarray(group.var_indices)
        resistance = np.asarray(group.params.R) if kind == "resistor" else None
        for name, row in (group.index_map or {}).items():
            if meta["types"].get(name) != kind:
                continue
            values = voltages[indices[row]]
            drop = float(values[0] - values[1])
            if kind == "resistor" and resistance[row] == 0:
                continue
            current = float(values[2] if kind == "vdc" else drop / resistance[row])
            branches[name] = {"voltage_v": drop, "current_a": current,
                              "power_w": drop * current}
    return {"kind": "op", "rows": rows, "branches": branches}


def _run_dcsweep(circuit, meta, analysis, log) -> dict:
    import jax.numpy as jnp
    import numpy as np

    inst = analysis["instance"]
    param = analysis["param"]
    # explicit value list (from the run-config pane) or start/stop/points
    if analysis.get("values"):
        x = np.asarray([float(v) for v in analysis["values"]], float)
        points = len(x)
    else:
        start, stop = float(analysis["start"]), float(analysis["stop"])
        points = max(2, min(int(analysis.get("points", 101)), 20001))
        x = np.linspace(start, stop, points)
    color_mode = (analysis.get("overlay") or {}).get("color_mode", "shaded")

    # instance "*": sweep the named parameter on every instance that has it,
    # in lockstep — e.g. wavelength_nm across all waveguides/gratings of an
    # interferometer traces its spectral response. Compile-baked parameters
    # (pattern sources, vector-fitted channels, PDK geometry) are skipped.
    if inst == "*":
        paths = []
        for iname, ctype in meta["types"].items():
            entry = CATALOG.get(ctype, {})
            if (entry.get("wave") or entry.get("lti") or entry.get("pdk")
                    or (entry.get("sky130") and param != "m")):
                continue
            if any(p["name"] == param for p in entry.get("params", [])):
                paths.append(_param_path(iname, param, meta))
        if not paths:
            raise NetlistError(
                f"no swept instance: nothing on the canvas has a live "
                f"parameter {param!r}")
    else:
        paths = [_param_path(inst, param, meta)]
    path, scale = paths[0]
    if param == "m" and not np.all((x > 0) & np.isfinite(x)):
        raise NetlistError(f"{inst}: m must be > 0")

    # optional stepped second parameter (SPICE .step): one solve for the
    # whole family — the sweep is tiled per step value and solved vectorized
    step_inst = analysis.get("step_instance")
    svals = [float(v) for v in (analysis.get("step_values") or [])][:10]
    if step_inst and svals:
        step_param = analysis["step_param"]
        spath, sscale = _param_path(step_inst, step_param, meta)
        if step_param == "m" and not all(0 < v < math.inf for v in svals):
            raise NetlistError(f"{step_inst}: m must be > 0")
        xx = np.tile(x, len(svals))
        ss = np.repeat(np.asarray(svals, float), points)
        t0 = time.perf_counter()
        pd = {p: jnp.asarray(xx * sc) for p, sc in paths}
        pd[spath] = jnp.asarray(ss * sscale)
        y = _dc_sweep_solve(circuit, meta, pd, analysis, log)
        log.append(
            f"DC sweep ({points} points of {len(paths)} x {param} x "
            f"{len(svals)} steps of {spath}) in "
            f"{time.perf_counter() - t0:.2f}s")
        traces = []
        for name, domain in meta["probe_domains"].items():
            vals = circuit.port(y, name)
            for si, sv in enumerate(svals):
                suffix = f"{sv:g}V" if step_param == "V" else f"{sv:g}"
                tr = _trace(f"{name} @ {suffix}", domain,
                            vals[si * points:(si + 1) * points])
                tr["probe"] = name
                if color_mode == "distinct":
                    tr["color"] = _OVERLAY_PALETTE[si % len(_OVERLAY_PALETTE)]
                else:
                    tr["step_frac"] = si / max(1, len(svals) - 1)
                traces.append(tr)
        return {"kind": "sweep", "x": x.tolist(),
                "xlabel": (f"{param} (all)" if inst == "*"
                           else f"{inst}.{param}"),
                "step_label": f"{step_inst}.{step_param}", "traces": traces}

    t0 = time.perf_counter()
    pd = {p: jnp.asarray(x * sc) for p, sc in paths}
    y = _dc_sweep_solve(circuit, meta, pd, analysis, log)
    swept = path if len(paths) == 1 else f"{len(paths)} instances' {param}"
    log.append(f"DC sweep ({points} points of {swept}) in "
               f"{time.perf_counter() - t0:.2f}s")
    traces = [_trace(name, domain, circuit.port(y, name))
              for name, domain in meta["probe_domains"].items()]
    return {"kind": "sweep", "x": x.tolist(),
            "xlabel": (f"{param} (all)" if inst == "*"
                       else f"{inst}.{param}"),
            "traces": traces}


def _dc_sweep_solve(circuit, meta, pd: dict, analysis: dict, log):
    """The DC solution at every sweep point: (points, unknowns)."""
    if meta.get("hot_rings") and not meta.get("hard_dc"):
        import jax.numpy as jnp

        # a locked ring's start depends on the swept value: point by point
        points = len(next(iter(pd.values())))
        return jnp.stack([_dc_solve(circuit, meta, None, {k: v[i] for k, v in pd.items()})
                          for i in range(points)])
    y0 = (_dc_solve(circuit, meta, log) if meta.get("hard_dc")
          else _warm_guess(circuit, pd, analysis))
    return solvers.dc(circuit, y0, params=pd)


def _warm_guess(circuit, pd: dict, analysis: dict):
    """Initial guess for a DC sweep's points (``analysis["warm_start"]``):
    the converged operating point at the sweep's first value. The vmapped
    Newton runs until its slowest point converges, and from a converged
    state that is a step or two instead of a dozen from zero. Opt-in: on a
    circuit with several DC solutions (a latch, a bistable ring) the start
    picks the branch. None (start from zero) when off or not finite."""
    import numpy as np

    if not analysis.get("warm_start"):
        return None
    y = solvers.dc(circuit, params={k: v[0] for k, v in pd.items()})
    return y if bool(np.all(np.isfinite(np.asarray(y)))) else None


def _progress_save_fn(t, y, args):
    """SaveAt fn that streams solver time to the web UI's progress bar.

    Module-level, so the compiled transient (whose cache keys on this
    callable) is reused across runs; ``PROGRESS.set_span`` supplies t_stop."""
    import jax
    from progress import PROGRESS

    jax.debug.callback(PROGRESS.report_time, t)
    return y


# progress reports per transient: each is a host round-trip from inside the
# compiled loop (~0.5 ms), so one per saved point (10k on a long eye run)
# cost seconds; a bar needs a couple of hundred
_PROGRESS_POINTS = 200


def _waveform_step(meta: dict) -> float | None:
    """The longest step that still visits every UI and PWL segment.

    Pattern/PWL sources are exogenous waveforms: in a lightly-reactive circuit
    the error controller sees nothing and leaps whole symbols, and the dense
    output then interpolates across them."""
    import numpy as np

    cands = [float(p.get("ui", 100e-12)) / 8.0
             for p in meta.get("patterns", {}).values()]
    cands += [2.0 * float(np.median(np.diff(wt)))
              for key, (wt, _wv) in meta.get("waveforms", {}).items()
              if key.startswith("pwl") and len(wt) > 1]
    return min(cands, default=None)


def bdf2_step(analysis: dict, meta: dict) -> float:
    """The fixed step a BDF2 transient of this analysis takes."""
    if analysis.get("dtmax"):
        return float(analysis["dtmax"])
    t_stop = float(analysis.get("t_stop", 4e-9))
    points = max(16, min(int(analysis.get("points", 800)), MAX_FLOW_POINTS))
    return min(_waveform_step(meta) or 1e9, t_stop / max(points * 4, 2000))


STEADY, MOST_STEPS = 1e-3, 4_000_000     # of a run without an adaptive solver


def _halved_until_steady(solve, t_stop: float, dt: float, ports: list[str]):
    """``(dt, solve(dt))`` with the step halved until doing that twice changes no
    waveform by more than 0.1 % of its range (rms): for a run without an adaptive
    solver. (Once may only say that both steps are far too long.)"""
    import numpy as np

    sol, calm = solve(dt), 0
    while sol.ok and calm < 2:
        if t_stop / dt > MOST_STEPS / 2:
            raise NetlistError(
                f"the waveforms still change with time steps of {dt:.2g} s. The browser "
                "version solves this circuit with a fixed step: shorten the run, or use the "
                "desktop app")
        finer, change = solve(dt / 2), 0.0
        for name in ports if finer.ok else ():
            a, b = sol.port(name), finer.port(name)
            change = max(change, float(np.sqrt(np.mean(np.abs(a - b) ** 2)))
                         / (float(np.abs(b - b.mean()).max()) + 1e-9))
        dt, sol, calm = dt / 2, finer, calm + 1 if change < STEADY else 0
    return dt, sol


def _circulax_transient(circuit, solver, t_stop, dt, y0, ts, params, *, full, rtol, atol,
                        dtmax):
    """A transient by circulax's own compiled loop: BDF2 at the step ``dt``, or
    adaptive. The result has :mod:`photonflux.fixedstep`'s interface.

    Live progress for the web UI: a jax.debug.callback on a second, coarse save
    schedule fires on the host as the solve steps through simulated time. It is
    only wired when the web server has opted in (PROGRESS.enabled): a host
    round-trip per point is pure overhead for batch callers that loop over
    simulate.run (warmup, the optimiser, tests). (diffrax's own progress_meter=
    is a no-op here: circulax's circuit_diffeqsolve drops it.)
    """
    from types import SimpleNamespace

    import diffrax
    import jax.numpy as jnp
    import numpy as np

    from progress import PROGRESS

    if PROGRESS.enabled:
        saveat = diffrax.SaveAt(subs=[
            diffrax.SubSaveAt(ts=jnp.asarray(ts)),
            diffrax.SubSaveAt(
                ts=jnp.linspace(0.0, t_stop, min(len(ts), _PROGRESS_POINTS)),
                fn=_progress_save_fn)])
    else:
        saveat = diffrax.SaveAt(ts=jnp.asarray(ts))
    run = {"t0": 0.0, "t1": t_stop, "y0": y0, "saveat": saveat, "params": params,
           "throw": False}
    if solver == "bdf2":
        if full:
            # a fresh Jacobian + LU every iteration
            from circulax.solvers.transient import BDF2VectorizedTransientSolver

            stepper = BDF2VectorizedTransientSolver(
                linear_solver=circuit.solver, newton_max_steps=40)
        else:
            stepper = solvers.bdf2_reuse_solver(circuit.solver, newton_max_steps=40)
        sol = solvers.transient(
            circuit, dt0=dt, transient_solver=stepper, max_steps=int(t_stop / dt) + 10,
            stepsize_controller=diffrax.ConstantStepSize(), **run)
    else:
        sol = solvers.transient(
            circuit, dt0=min(1e-12, t_stop / 1e3), max_steps=400_000,
            stepsize_controller=diffrax.PIDController(
                rtol=rtol, atol=atol, **({"dtmax": dtmax} if dtmax else {})), **run)
    t, ys = ((sol.ts[0], sol.ys[0]) if isinstance(sol.ys, (tuple, list))
             else (sol.ts, sol.ys))
    return SimpleNamespace(ts=np.asarray(t), result=sol.result,
                           ok=bool(sol.result == diffrax.RESULTS.successful),
                           port=lambda name: circuit.port(ys, name))


def saved_points(analysis: dict, meta: dict, log: list | None = None) -> int:
    """How many points a transient of this analysis saves, evenly spaced."""
    # 20k saved points keeps a browser run's JSON small; a flow's evaluation
    # run (a full PRBS-13Q period at >= 16 samples/UI) raises the cap
    cap = min(int(analysis.get("max_points", 20000)), MAX_FLOW_POINTS)
    points = max(16, min(int(analysis.get("points", 800)), cap))
    if meta.get("ami_rx") and meta.get("patterns"):
        # an IBIS-AMI Rx recovers its clock from the record: ~32 samples/UI
        ui_p = min(float(p.get("ui", 100e-12))
                   for p in meta["patterns"].values())
        want = min(int(32 * float(analysis.get("t_stop", 4e-9)) / ui_p) + 1,
                   MAX_FLOW_POINTS)
        if want > points:
            if log is not None:
                log.append(f"IBIS-AMI Rx: saving {want} points (32 per UI)")
            points = want
    return points


def _run_transient(circuit, meta, analysis, log) -> dict:
    import numpy as np

    t_stop = float(analysis.get("t_stop", 4e-9))
    if not (0 < t_stop <= 1.0):
        raise NetlistError(f"t_stop out of range: {t_stop}")
    points = saved_points(analysis, meta, log)
    # BDF2 by default for OSDI devices (required), stiff devices (lasers,
    # injection rings), and pattern-driven circuits (SERDES runs want
    # uniform steps; the PID controller reject-storms on some optical link
    # topologies).
    solver = analysis.get("solver") or (
        "bdf2" if meta["has_osdi"] or meta.get("hard_dc")
        or meta.get("stiff") or meta.get("patterns") else "adaptive")
    rtol = float(analysis.get("rtol", 1e-4))
    atol = float(analysis.get("atol", 1e-7))
    dtmax_user = analysis.get("dtmax")
    dtmax_user = float(dtmax_user) if dtmax_user else None
    dtmax = dtmax_user or _waveform_step(meta)

    # transient noise: N seeds re-run the same compiled circuit, selecting
    # each component's noise-bank row through its seed_idx runtime param
    noise_cfg = meta.get("noise_cfg")
    seeds = int(noise_cfg.get("seeds", 1)) if noise_cfg else 1
    if noise_cfg and meta.get("noisy"):
        dt_n = min(v[2] for v in meta["noisy"].values())
        dtmax = min(dtmax or 1e9, dt_n)

    ts = np.linspace(0.0, t_stop, points)
    ports = list(meta["probe_domains"])
    from photonflux import nojax
    from progress import PROGRESS

    if PROGRESS.enabled:
        PROGRESS.set_span(t_stop)
        PROGRESS.set_seeds(seeds)
    on_time = PROGRESS.report_time if PROGRESS.enabled else None
    dt = dtmax_user or min(dtmax or 1e9, t_stop / max(points * 4, 2000))

    def solve_one(seed_params):
        y0 = _dc_solve(circuit, meta, None, params=seed_params)
        run = {"t1": t_stop, "y0": y0, "ts": ts, "ports": ports, "params": seed_params,
               "on_time": on_time}
        if nojax.active():
            def solve(dt):
                return fixedstep.transient(circuit, dt=dt, **run)

            return ((dt, solve(dt)) if solver == "bdf2" else
                    _halved_until_steady(solve, t_stop, dt, ports))
        full = analysis.get("newton") == "full"
        if solver == "bdf2" and not full:
            sol = _fast_bdf2(circuit, dt=dt, **run)
            if sol is not None:
                return dt, sol
        return (dt if solver == "bdf2" else None), _circulax_transient(
            circuit, solver, t_stop, dt, y0, ts, seed_params, full=full,
            rtol=rtol, atol=atol, dtmax=dtmax)

    t0c = time.perf_counter()
    finished = []

    def seed_run(k):
        seed_params = (
            {f"{i}.seed_idx": float(k) for i in meta.get("noise_insts", [])}
            or None)
        dt_k, sol = solve_one(seed_params)
        finished.append(k)
        PROGRESS.set_seed(len(finished))   # seeds run concurrently: count done
        return dt_k, sol

    # every seed re-solves the same compiled circuit: run them concurrently
    runs = parallel_map(seed_run, range(seeds))
    dt_used = runs[0][0]
    sols = []
    for k, (_dt, sol) in enumerate(runs):
        if not sol.ok:
            raise NetlistError(
                f"transient solver failed (seed {k}): {sol.result}. Try the "
                "fixed-step BDF2 solver, a smaller max step, or check for "
                "floating nodes.")
        sols.append(sol)
    tag = f"BDF2, dt = {dt_used:.3g}s" if dt_used else "adaptive PID"
    seed_tag = f" x {seeds} noise seeds" if seeds > 1 else ""
    log.append(f"transient ({tag}){seed_tag} in "
               f"{time.perf_counter() - t0c:.2f}s")
    # WDM rotating-frame accuracy: BDF2's per-step amplitude error on a tone
    # at offset f grows ~(2*pi*f*dt)^2, so an under-resolved outer carrier is
    # silently damped (channels tilt) long before it aliases. Flag it.
    max_off = float(meta.get("wdm_max_offset_hz", 0.0) or 0.0)
    if max_off > 0.0 and solver == "bdf2" and dt_used:
        import math
        wdt = 2.0 * math.pi * max_off * dt_used
        if wdt > 0.2:
            need = 0.2 / (2.0 * math.pi * max_off)
            log.append(
                f"WARNING WDM accuracy: BDF2 dt = {dt_used:.3g}s gives "
                f"w*dt = {wdt:.2f} at the outermost carrier "
                f"(±{max_off / 1e9:.0f} GHz) — its amplitude is numerically "
                f"damped and the channels will tilt. Set max dt <= "
                f"{need:.2g}s (analysis dtmax) for <2% error.")

    t = np.asarray(sols[0].ts)
    traces = []
    for name, domain in meta["probe_domains"].items():
        for k, sol in enumerate(sols):
            tr = _trace(name if seeds == 1 else f"{name}#{k}", domain,
                        sol.port(name))
            tr["probe"] = name
            if seeds > 1:
                tr["step_frac"] = k / (seeds - 1)
            traces.append(tr)
    out = {"kind": "transient", "x": t.tolist(), "xlabel": "time [s]",
           "traces": traces}

    # optical-spectrum probes: FFT the complex field envelope of each flagged
    # optical node and add an OSA-style plot (dB power vs wavelength) beside
    # the time-domain traces
    spec_names = meta.get("spectrum_probes") or []
    if spec_names:
        # aliasing guard: the saved series must resolve the WDM carriers
        max_off = float(meta.get("wdm_max_offset_hz", 0.0))
        if max_off > 0 and len(t) > 1:
            fs = 1.0 / float(t[1] - t[0])
            if max_off > 0.45 * fs:
                need = int(np.ceil(2.5 * max_off * float(t[-1] - t[0])))
                log.append(
                    f"WARNING optical spectrum: WDM carriers reach "
                    f"±{max_off / 1e9:.0f} GHz but the transient samples only "
                    f"{fs / 2e9:.0f} GHz (Nyquist) — the outer carriers ALIAS "
                    f"inward. Raise 'points' to >= {need} (or shorten t_stop) "
                    f"for an unaliased spectrum.")
        eps = _optical_spectra(sols[0], t, spec_names,
                               meta.get("carrier_nm", 1310.0), log,
                               meta.get("spectrum_windows") or {})
        if eps:
            out.setdefault("extra_plots", []).extend(eps)
    return out


def _optical_spectra(sol, t, names, carrier_nm, log, windows=None):
    """One OSA plot per flagged optical probe: |FFT(E)|^2 (dB) vs wavelength,
    centred on the CW-laser carrier.

    A single FFT (resolution fs/N, ~250 MHz over the usual full record) with a
    4-term Blackman-Harris window: the window's ~-92 dB sidelobes keep the
    floor between the lines clean (true spectrum, not leakage), and the fine
    resolution renders each tone as a sharp peak. The trace is trimmed to the
    contiguous wavelength window that holds the signal but keeps EVERY bin
    inside, so it reads as a real OSA sweep (dense floor + lines) rather than a
    handful of decimated peak samples.

    Each probe may carry a (start, stop) time window; when set, the FFT runs
    over only that slice of the transient (either bound may be None for open).
    A shorter window trades resolution for the ability to isolate a settled
    span (e.g. skipping the turn-on transient).
    """
    import numpy as np

    t = np.asarray(t)
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    f0 = _C_LIGHT / (carrier_nm * 1e-9)          # carrier optical frequency
    floor_db = -90.0                             # display floor (dB below peak)
    windows = windows or {}
    plots = []
    for name in names:
        E = np.asarray(sol.port(name)).astype(complex)
        win_t = windows.get(name)
        if win_t and (win_t[0] is not None or win_t[1] is not None):
            lo_t = win_t[0] if win_t[0] is not None else -np.inf
            hi_t = win_t[1] if win_t[1] is not None else np.inf
            if lo_t >= hi_t:
                log.append(f"WARNING optical spectrum {name}: window start "
                           f"{win_t[0]} >= stop {win_t[1]} — using the full "
                           f"record instead")
            elif int(((t >= lo_t) & (t <= hi_t)).sum()) >= 16:
                E = E[(t >= lo_t) & (t <= hi_t)]
            else:
                log.append(f"WARNING optical spectrum {name}: time window "
                           f"[{win_t[0]}, {win_t[1]}] s holds < 16 samples — "
                           f"using the full record instead")
        n = len(E)
        if n < 16:
            continue
        k = np.arange(n)
        win = (0.35875 - 0.48829 * np.cos(2 * np.pi * k / (n - 1))
               + 0.14128 * np.cos(4 * np.pi * k / (n - 1))
               - 0.01168 * np.cos(6 * np.pi * k / (n - 1)))
        X = np.fft.fftshift(np.fft.fft(E * win))
        S = np.abs(X) ** 2
        fb = np.fft.fftshift(np.fft.fftfreq(n, dt))      # baseband offset [Hz]
        # coherent envelopes use the engineering e^{+j w t} convention, so a
        # baseband component at +fb is an optical tone at f0 + fb: a WDM laser
        # blue-shifted from the reference (shorter lambda) sits at +fb.
        wl = _C_LIGHT / (f0 + fb) * 1e9                  # -> wavelength [nm]
        sdb = 10.0 * np.log10(S / S.max() + 1e-15)
        order = np.argsort(wl)
        wl, sdb = wl[order], np.maximum(sdb[order], floor_db)
        # contiguous window: the wavelength span holding every bin within 80 dB
        # of the peak, padded, then keep ALL bins inside (a real trace)
        sig = np.where(sdb > floor_db + 10.0)[0]
        if sig.size < 2:
            continue
        lo, hi = wl[sig[0]], wl[sig[-1]]
        # at least 16 bins of floor each side: a clean CW line is only ~7
        # bins wide above the floor and used to leave no plot at all
        pad = max(0.15 * (hi - lo), 16.0 * float(np.median(np.diff(wl))))
        band = (wl >= lo - pad) & (wl <= hi + pad)
        wlk, sdk = wl[band], sdb[band]
        if wlk.size < 8:
            continue
        plots.append({
            "x": wlk.tolist(), "xlabel": "wavelength [nm]", "xunit": "nm",
            "ydb": True, "yunit": "dB",
            "traces": [{"name": f"{name} spectrum", "domain": "optical",
                        "unit": "dB", "values": sdk.tolist(),
                        "color": "#e6862c"}],
        })
    if plots:
        log.append(f"optical spectrum: {len(plots)} probe(s), "
                   f"carrier {carrier_nm:g} nm")
    return plots


def _ac_freqs(analysis):
    import numpy as np

    f_start = float(analysis.get("f_start", 1e6))
    f_stop = float(analysis.get("f_stop", 1e11))
    if not (0 < f_start < f_stop):
        raise NetlistError("AC sweep needs 0 < f_start < f_stop")
    points = max(8, min(int(analysis.get("points", 121)), 2001))
    return np.logspace(np.log10(f_start), np.log10(f_stop), points)


def _ac_pairs(port_names: list[str]) -> list[tuple[str, str, str]]:
    """Probe names -> [(suffix, in_probe, out_probe)] for each in_<x>/out_<x>."""
    pairs = []
    for name in port_names:
        if name.startswith("in_") and ("out_" + name[3:]) in port_names:
            pairs.append((name[3:], name, "out_" + name[3:]))
    if not pairs:
        raise NetlistError(
            "AC analysis pairs probes by name: add probes named in_<x> "
            "(drive) and out_<x> (response), e.g. in_01v8 / out_01v8.")
    return pairs


@functools.cache
def _jit_assembly(name: str):
    """A circulax assembly function under one filter_jit (cached by name, so
    a repeat analysis of the same structure reuses the compiled program).
    Called eagerly, the linearisation dispatched every JAX op on its own:
    ~18 s cold and ~1.4 s warm for a 22-unknown EO AC sweep."""
    import equinox as eqx
    from circulax.solvers import assembly

    return eqx.filter_jit(getattr(assembly, name))


def _assembled(circuit, y_dc, quadratures) -> tuple:
    """(G, C, ground unknowns, size) as circulax assembles them."""
    import numpy as np

    from circulax.solvers.linear import _build_index_arrays

    if quadratures:
        g, c = map(np.concatenate, _jit_assembly("assemble_gc_complex_2n")(
            y_dc, circuit.groups))
    else:
        g, c = _jit_assembly("assemble_gc_real")(y_dc, circuit.groups)
    rows, cols, gnd, n = _build_index_arrays(
        circuit.groups, circuit.sys_size, is_complex=quadratures)
    G, C = np.zeros((2, n, n))
    np.add.at(G, (rows, cols), np.asarray(g))
    np.add.at(C, (rows, cols), np.asarray(c))
    return G, C, gnd, n


def _linearize(circuit, meta, *, quadratures=False) -> dict:
    """(G, C) of the circuit at its DC operating point -> dict(G, C, gnd, n,
    n_dead, y_dc).

    An optical (complex field-envelope) circuit needs ``quadratures``: the
    full 2N real-DOF (re/im) system. Detected power depends on electrode
    voltage through the fields' imaginary DOFs, which the N-sized system
    drops. (circulax fills only the real-real block of a lowered Verilog-A
    device there; the field converters read only its real part.)

    The solve is ours rather than ``circuit.sp()`` because of two things the
    DC solve does and the stock AC path does not. All-zero rows and columns
    (collapsed OSDI nodes, unused field DOFs) are genuinely decoupled
    unknowns: they are pinned to 1 on G's diagonal. And the solver's leak
    conductance goes on every diagonal entry: a group of internal nodes tied
    only to each other (a SKY130 FET's collapsed substrate network) is
    otherwise a floating island that makes G + jwC singular at every
    frequency.
    """
    import numpy as np

    if any(getattr(g, "is_fdomain", False) for g in circuit.groups.values()):
        raise NetlistError("AC analysis does not support frequency-domain "
                           "(dispersive optical) components")
    y_dc = solvers.dc(circuit, _locked_ring_guess(circuit, meta, None))
    if hasattr(circuit, "engine"):           # one compiled by photonflux.nojax
        G, C = circuit.linearized(y_dc)
        n, gnd = len(G), np.array([0, circuit.sys_size] if quadratures else [0])
    else:
        G, C, gnd, n = _assembled(circuit, y_dc, quadratures)
    dead = ~(G.any(axis=1) | C.any(axis=1) | G.any(axis=0) | C.any(axis=0))
    G[dead, dead] = 1.0
    G[np.arange(n), np.arange(n)] += float(
        getattr(circuit.solver, "g_leak", 1e-9))
    return {"G": G, "C": C, "gnd": gnd, "n": n, "n_dead": int(dead.sum()),
            "y_dc": y_dc}


def _ac_Y(sysm, f):
    import numpy as np

    from circulax.solvers.ac_sweep import GROUND_STIFFNESS

    Y = (sysm["G"] + 1j * 2.0 * np.pi * f * sysm["C"]).astype(complex)
    Y[sysm["gnd"], sysm["gnd"]] += GROUND_STIFFNESS
    return Y


# BSIM4 OSDI node order: d g s b, then the internal di si gi gm bi sb db ...
_FET_DRAIN, _FET_SOURCE = (0, 4), (2, 5)


def _fet_noise_sources(circuit, y, kT4, sky130_keys) -> list[tuple]:
    """Channel thermal noise of every SKY130 FET at the operating point:
    S_id = 4kT (gm + gds + gmb) between the internal drain and source, the
    conductances read off the device Jacobian. It holds from triode
    (S_id = 4kT gds) into saturation; against ngspice's BSIM4 noise it reads
    within +14 / -21 % in PSD for L = 0.15 um at moderate and strong
    inversion, and low by up to ~40 % for L = 0.5 um. Only BSIM4 SKY130
    groups (listed in ``sky130_keys``) are evaluated so other OSDI device
    models (e.g. PSP 103 / BSIM-CMG) with different node orders are skipped."""
    import numpy as np
    from circulax.osdi_topology import gather
    from circulax.solvers.assembly import _is_osdi
    from osdi_jax import osdi_eval, osdi_eval_with_handle

    out = []
    for name, group in circuit.groups.items():
        if name not in sky130_keys or not _is_osdi(group):
            continue
        v = gather(group, y)
        cond = (osdi_eval_with_handle(group.handle, v, group.states)
                if group.handle is not None else
                osdi_eval(group.model_id, v, group.params, group.states))[1]
        n = group.num_nodes
        i_d = np.asarray(cond).reshape(-1, n, n)[:, _FET_DRAIN, :].sum(axis=1)
        # KCL: the source column is minus the sum of the others, so the total
        # gm + gds + gmb is the source column's magnitude ...
        g_fwd = np.abs(i_d[:, _FET_SOURCE].sum(axis=1))
        # ... unless the terminals are swapped (Vds < 0): then the drain's
        g_rev = np.abs(i_d[:, _FET_DRAIN].sum(axis=1))
        vi = np.asarray(group.var_indices)
        for k in range(vi.shape[0]):
            out.append(("FET channel", int(vi[k, 4]), int(vi[k, 5]),
                        kT4 * float(max(g_fwd[k], g_rev[k]))))
    return out


def _run_noise(circuit, meta, analysis, log) -> dict:
    """Small-signal output noise: adjoint transfer x per-source PSDs.

    For each frequency one transposed solve z = Y^T \\ e_out gives the
    transfer from a current injection at any node pair to V(out); the output
    PSD is the sum of |z_p - z_n|^2 * S_i over sources. Included: resistor
    thermal 4kT/R (ideal + PDK-measured), SKY130 FET channel thermal noise
    (see _fet_noise_sources), TIA input-referred current noise, diode shot
    2qId and PIN photodiode shot 2q(R P + Idk) at the operating point. Not
    included: FET flicker noise, laser RIN, ASE and the APD's excess noise
    (the optical ones ride the transient noise seeds).
    """
    import numpy as np

    optical = meta["is_complex"]
    probe = analysis.get("probe") or next(iter(meta["probe_domains"]))
    if probe not in meta["probe_domains"]:
        raise NetlistError(f"noise analysis: no probe named {probe!r}")
    if meta["probe_domains"][probe] == "optical":
        raise NetlistError(f"noise analysis: {probe!r} is an optical probe — "
                           "pick an electrical output (optical noise runs "
                           "as transient noise seeds)")
    out_node = circuit._resolve_port_node(probe)
    if out_node == 0:
        raise NetlistError("the noise output probe sits on ground")
    freqs = _ac_freqs(analysis)
    sysm = _linearize(circuit, meta, quadratures=optical)
    if sysm["n_dead"]:
        log.append(f"noise: pinned {sysm['n_dead']} collapsed internal nodes")

    kT4 = 4.0 * 1.380649e-23 * 300.0
    q2 = 2.0 * 1.602176634e-19
    sources: list[tuple[str, int, int, float]] = []  # label, p, n, PSD [A^2/Hz]

    grp = circuit.groups.get("resistor")
    if grp is not None:
        vi = np.asarray(grp.var_indices)
        for i, r in enumerate(np.asarray(grp.params.R)):
            sources.append(("resistors", int(vi[i, 0]), int(vi[i, 1]),
                            kT4 / float(r)))
    grp = circuit.groups.get("tia")
    if grp is not None:
        vi = np.asarray(grp.var_indices)      # [inp, out, i_vg, x1, x2, i_out]
        for i, inz in enumerate(np.asarray(grp.params.in_noise)):
            if inz > 0:
                sources.append(("TIA input", int(vi[i, 0]), 0,
                                float(inz) ** 2))
    # the electrical unknowns: an optical circuit's solution is [re, im]
    y_dc = np.asarray(sysm["y_dc"])
    if optical:
        n_half = sysm["n"] // 2
        field = y_dc[:n_half] + 1j * y_dc[n_half:]
        y_dc = y_dc[:n_half]
        grp = circuit.groups.get("photodiode")
        if grp is not None:
            for v, resp, idk in zip(np.asarray(grp.var_indices),
                                    np.asarray(grp.params.R),
                                    np.asarray(grp.params.Idk)):
                iph = resp * abs(field[v[0]] - field[v[1]]) ** 2 + idk
                # Inject into the x1 equation, like _photodiode_noisy, so
                # transit-time poles and soft saturation also filter shot noise.
                sources.append(("PD shot", int(v[4]), 0,
                                q2 * max(float(iph), 0.0)))
    if meta["sky130_geoms"]:
        sources += _fet_noise_sources(
            circuit, y_dc, kT4, set(meta["sky130_geoms"]))
    grp = circuit.groups.get("diode")
    if grp is not None:
        vi = np.asarray(grp.var_indices)
        Is = np.asarray(grp.params.Is)
        nid = np.asarray(grp.params.n)
        Vt = np.asarray(grp.params.Vt)
        for i in range(vi.shape[0]):
            vd = y_dc[int(vi[i, 0])] - y_dc[int(vi[i, 1])]
            i_d = float(Is[i] * (np.exp(vd / (nid[i] * Vt[i])) - 1.0))
            sources.append(("diode shot", int(vi[i, 0]), int(vi[i, 1]),
                            q2 * abs(i_d)))
    if not sources:
        raise NetlistError(
            "no noise sources found — noise comes from resistors "
            "(incl. PDK), SKY130 FETs, TIA in_noise, photodiodes and diodes")
    if meta["sky130_geoms"]:
        log.append("noise: SKY130 FETs contribute channel thermal noise; "
                   "flicker noise is not modelled")
    if meta["pdk_geoms"]:
        log.append("noise: note — open-PDK FET channel/flicker noise is not "
                   "modelled yet")

    e = np.zeros(sysm["n"])
    e[out_node] = 1.0
    labels = sorted({s[0] for s in sources})
    by_label = {lb: np.zeros(len(freqs)) for lb in labels}
    for k, f in enumerate(freqs):
        z = np.linalg.solve(_ac_Y(sysm, f).T, e)
        for lb, p, n_, S in sources:
            tr2 = abs(z[p] - z[n_]) ** 2
            by_label[lb][k] += tr2 * S
    total = np.sum(list(by_label.values()), axis=0)
    vrms = float(np.sqrt(np.trapezoid(total, freqs)))
    log.append(f"noise: {len(sources)} sources; integrated output noise "
               f"over [{freqs[0]:.3g}, {freqs[-1]:.3g}] Hz = {vrms:.4g} Vrms")

    palette = ["#f08fb0", "#8fd18f", "#9fa8ff", "#e6c86e", "#72d5c8"]
    traces = [{"name": f"onoise({probe})", "domain": "derived",
               "unit": "V/rtHz", "values": np.sqrt(total).tolist()}]
    if len(labels) > 1:
        for i, lb in enumerate(labels):
            traces.append({"name": lb, "domain": "derived", "unit": "V/rtHz",
                           "values": np.sqrt(by_label[lb]).tolist(),
                           "color": palette[i % len(palette)]})
    return {"kind": "noise", "x": freqs.tolist(),
            "xlabel": "frequency [Hz]", "xlog": True, "traces": traces,
            "rms": vrms,
            "scalars": [{"name": "vn_rms", "value": vrms, "unit": "V"}]}


def _src_row(circuit, meta, probe_name, kind="vdc"):
    """Solution-vector indices [p1, p2(, i_src)] of the DC source a probe
    sits on."""
    import numpy as np

    inst = meta["probe_at"][probe_name].split(",")[0]
    node = circuit._resolve_port_node(probe_name)
    group = circuit.groups.get(kind)
    if group is None:
        raise NetlistError("direct AC drive needs DC-voltage (vdc) sources")
    vi = np.asarray(group.var_indices)          # rows: [p1, p2(, i_src)]
    hits = np.where((vi[:, 0] == node) | (vi[:, 1] == node))[0]
    if len(hits) != 1 or node == 0:
        raise NetlistError(
            f"probe {probe_name!r}: cannot uniquely identify source {inst!r} "
            f"by its probed terminal ({len(hits)} candidates) — probe the "
            "non-grounded terminal, and give each measured device its own "
            "source.")
    return [int(v) for v in vi[hits[0]]]


def _src_isrc_index(circuit, meta, probe_name):
    """i_src (branch-current) index of the vdc instance a probe sits on."""
    return _src_row(circuit, meta, probe_name)[2]


def _probe_type(meta, probe_name):
    return meta["types"].get(meta["probe_at"][probe_name].split(",")[0])


def _transfer_pairs(meta) -> tuple[list, list]:
    """Probe pairs split into (transfers, others). A transfer has in_<x> on a
    DC source (vdc or idc) and out_<x> on a circuit node: the response is
    V(out) per volt or per ampere of drive, with no test fixture. So is a
    pair across one vdc in a feedback loop, which measures loop gain."""
    transfer, other = [], []
    for pr in _ac_pairs(list(meta["probe_domains"])):
        t_in, t_out = _probe_type(meta, pr[1]), _probe_type(meta, pr[2])
        (transfer if t_in in ("idc", "vdc") and t_out != "vdc"
         or _is_loop(meta, *pr[1:]) else other).append(pr)
    return transfer, other


def _is_loop(meta, p_in, p_out) -> bool:
    """in_<x> and out_<x> on the two terminals of the same vdc."""
    a, b = (meta["probe_at"][p].split(",") for p in (p_in, p_out))
    return a[0] == b[0] and a[1] != b[1] and _probe_type(meta, p_in) == "vdc"


def _ac_transfer(circuit, sysm, meta, pairs, freqs) -> list:
    """[(suffix, out_probe, drive type, complex H(f)), ...] for pairs driven
    by 1 V AC on a vdc source or 1 A AC into the node of an idc source.

    A loop pair (drive type "loop") injects 1 V AC in series with a closed
    feedback loop. The signal leaves the source at in_<x> and comes back at
    out_<x>, so the loop gain is T = -V(out)/V(in). It is exact where the
    source sees a low impedance behind it or a high impedance ahead of it.
    """
    import numpy as np

    B = np.zeros((sysm["n"], len(pairs)), complex)
    outs, kinds, loop_in = [], [], {}
    for j, (suffix, p_in, p_out) in enumerate(pairs):
        node = circuit._resolve_port_node(p_out)
        if node == 0:
            raise NetlistError(f"AC pair {suffix!r}: {p_out} sits on the "
                               "ground net — move it to a signal node")
        outs.append(node)
        kind = "loop" if _is_loop(meta, p_in, p_out) else _probe_type(meta, p_in)
        kinds.append(kind)
        if kind == "loop":
            if circuit._resolve_port_node(p_in) == 0:
                raise NetlistError(f"AC pair {suffix!r}: a loop-gain source must "
                                   "sit in series with the loop, not on ground")
            loop_in[j] = circuit._resolve_port_node(p_in)
        if kind == "idc":
            if meta["probe_domains"][p_out] == "optical":
                raise NetlistError(
                    f"AC pair {suffix!r}: transimpedance needs an electrical "
                    f"output — move {p_out} to a voltage node")
            p1, p2 = _src_row(circuit, meta, p_in, "idc")[:2]
            # +1 A into the probed node, whichever way the source points
            sign = 1.0 if circuit._resolve_port_node(p_in) == p1 else -1.0
            B[p1, j], B[p2, j] = sign, -sign
        else:
            B[_src_isrc_index(circuit, meta, p_in), j] = 1.0
    H = np.empty((len(pairs), len(freqs)), complex)
    for k, f in enumerate(freqs):
        X = np.linalg.solve(_ac_Y(sysm, f), B)
        H[:, k] = X[outs, np.arange(len(pairs))]
        for j, node in loop_in.items():
            H[j, k] /= -X[node, j]
    return [(sfx, p_out, kinds[j], H[j])
            for j, (sfx, _p_in, p_out) in enumerate(pairs)]


def _loop_margins(freqs, mag_db, phase) -> dict:
    """Crossover [Hz], phase margin [deg] and gain margin [dB] of a loop gain;
    a margin the sweep does not reach is left out. With several crossings the
    smallest margin counts."""
    import numpy as np

    lf = np.log10(freqs)

    def crossings(y, other):
        k = np.flatnonzero((y[:-1] > 0) != (y[1:] > 0))
        w = y[k] / (y[k] - y[k + 1])
        return [(float(10 ** (lf[i] + a * (lf[i + 1] - lf[i]))),
                 float(other[i] + a * (other[i + 1] - other[i])))
                for i, a in zip(k, w, strict=True)]

    out = {}
    if unity := crossings(mag_db, phase + 180.0):
        out["fc"], out["pm"] = min(unity, key=lambda c: abs(c[1]))
    if flips := crossings(phase + 180.0, -mag_db):
        out["gm"] = min((g for _f, g in flips), key=abs)
    return out


def _ac_direct(circuit, sysm, meta, pairs, freqs):
    """SPICE-style fixture-free h21: drive the gate's bias source with 1 V AC
    (all other sources are AC shorts, so the drain source is the short-circuit
    ammeter) and take the ratio of the two sources' branch currents. Nothing
    but the device itself carries the measured currents — there is no bias
    resistor or choke to influence the response.

    Returns [(suffix, out_probe, h21_db, None), ...].
    """
    import numpy as np

    drives = []   # (suffix, p_out, i_src_drive, i_src_sense)
    for suffix, p_in, p_out in pairs:
        drives.append((suffix, p_out,
                       _src_isrc_index(circuit, meta, p_in),
                       _src_isrc_index(circuit, meta, p_out)))
    # one RHS column per distinct drive source; one factorization per freq
    drive_idx = sorted({d[2] for d in drives})
    col = {ix: k for k, ix in enumerate(drive_idx)}
    B = np.zeros((sysm["n"], len(drive_idx)), complex)
    for ix in drive_idx:
        B[ix, col[ix]] = 1.0    # source constraint row: (v_p1 - v_p2) = 1 AC

    h21 = {d[0]: np.empty(len(freqs), complex) for d in drives}
    for k, f in enumerate(freqs):
        X = np.linalg.solve(_ac_Y(sysm, f), B)
        for suffix, _p_out, i_drv, i_sen in drives:
            x = X[:, col[i_drv]]
            h21[suffix][k] = x[i_sen] / x[i_drv]
    floor = 1e-12
    return [(suffix, p_out,
             20.0 * np.log10(np.maximum(np.abs(h21[suffix]), floor)), None)
            for suffix, p_out, _i, _o in drives]


def _ac_sparam(circuit, sysm, pairs, freqs, z0):
    """z0-terminated S-parameter fixture method for node-attached probe pairs.

    Returns [(suffix, out_probe, h21_db, s21_db), ...]. Note: the measured
    two-port includes whatever bias network hangs on the probed nodes; prefer
    probing the bias sources directly (the fixture-free path) for f_T.
    """
    import numpy as np

    port_names = sorted({p for _s, p_in, p_out in pairs for p in (p_in, p_out)})
    port_nodes = np.asarray([circuit._resolve_port_node(p) for p in port_names])
    if (port_nodes == 0).any():
        raise NetlistError("an AC probe sits on the ground net — move it to "
                           "a signal node")
    n_ports = len(port_names)
    eye_p = np.eye(n_ports)
    rhs = np.zeros((sysm["n"], n_ports), complex)
    rhs[port_nodes, np.arange(n_ports)] = 2.0 / z0
    S = np.empty((len(freqs), n_ports, n_ports), complex)
    for k, f in enumerate(freqs):
        Y = _ac_Y(sysm, f)
        Y[port_nodes, port_nodes] += 1.0 / z0
        S[k] = np.linalg.solve(Y, rhs)[port_nodes, :] - eye_p

    idx = {nm: i for i, nm in enumerate(port_names)}
    floor = 1e-12
    out = []
    for suffix, p_in, p_out in pairs:
        i, o = idx[p_in], idx[p_out]
        s11, s21 = S[:, i, i], S[:, o, i]
        s12, s22 = S[:, i, o], S[:, o, o]
        h21 = -2.0 * s21 / ((1.0 - s11) * (1.0 + s22) + s12 * s21)
        # (behind an output without impedance h21 is infinite, short of rounding)
        out.append((suffix, p_out,
                    20.0 * np.log10(np.clip(np.abs(h21), floor, 1.0 / floor)),
                    20.0 * np.log10(np.maximum(np.abs(s21), floor))))
    return out


def _measure_ac(circuit, sysm, meta, pairs, freqs, z0, log):
    """Classify two-port probe pairs and measure each with the right method.

    A pair whose in_/out_ probes both sit on ``vdc`` source terminals is
    measured fixture-free (direct source drive / branch-current sense); pairs
    on plain circuit nodes get the z0-terminated S-parameter fixture.
    """
    direct, sparam = [], []
    for pr in pairs:
        _suffix, p_in, p_out = pr
        if _probe_type(meta, p_in) == "vdc":
            direct.append(pr)
        elif _probe_type(meta, p_out) != "vdc":
            sparam.append(pr)
        else:
            raise NetlistError(
                f"AC pair {_suffix!r}: the response probe {p_out} sits on a "
                "DC source (an AC short) — move it to a circuit node, or "
                "drive from a source too (fixture-free h21).")
    results = []
    if direct:
        results += _ac_direct(circuit, sysm, meta, direct, freqs)
        log.append(f"AC: {len(direct)} pair(s) measured fixture-free "
                   "(source-drive h21)")
    if sparam:
        results += _ac_sparam(circuit, sysm, sparam, freqs, z0)
        log.append(f"AC: {len(sparam)} pair(s) measured with z0 = {z0:g} Ohm "
                   "S-parameter ports")
    return results


def _ft_from_h21(h21_db, freqs):
    """First downward 0-dB crossing of |h21| (log-log interpolated), or None."""
    import numpy as np

    above = h21_db > 0
    for k in range(1, len(freqs)):
        if above[k - 1] and not above[k]:
            f0, f1 = np.log10(freqs[k - 1]), np.log10(freqs[k])
            d0, d1 = h21_db[k - 1], h21_db[k]
            return 10 ** (f0 + (0 - d0) * (f1 - f0) / (d1 - d0))
    return None


def _bw_3db(freqs, mag_db):
    """First -3.01 dB crossing of a roll-off, referenced to the low-freq band.

    ``mag_db`` is the absolute magnitude in dB; the reference is its value at
    the lowest sweep frequency (assumed to sit in the passband). Log-freq
    interpolated crossing, or None if the sweep never drops 3 dB."""
    import numpy as np

    rel = np.asarray(mag_db) - mag_db[0]
    target = -10.0 * np.log10(2.0)                     # -3.0103 dB
    below = rel <= target
    for k in range(1, len(freqs)):
        if below[k] and not below[k - 1]:
            lf = np.log10(freqs)
            frac = (target - rel[k - 1]) / (rel[k] - rel[k - 1])
            return float(10.0 ** (lf[k - 1] + frac * (lf[k] - lf[k - 1])))
    return None


def _transfer_traces(results, freqs, optical, log, scalars) -> list[dict]:
    """Magnitude and phase traces of the _ac_transfer responses.

    A vdc drive gives the voltage gain [dB], an idc drive the transimpedance
    [dBOhm]. In an optical circuit the vdc drive is a modulator electrode:
    that response is the EO |H(f)|, normalised to its passband (0 dB at the
    lowest sweep frequency) as a network analyser shows it. A loop gain also
    logs its margins and appends them to ``scalars``."""
    import numpy as np

    traces = []
    for suffix, p_out, kind, H in results:
        mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-18))
        if kind == "loop":
            traces += _loop_traces(suffix, p_out, H, mag_db, freqs, log, scalars)
            continue
        eo = optical and kind == "vdc"
        bw = _bw_3db(freqs, mag_db)
        if eo:
            mag_db -= mag_db[0]
        tag = "EO |H|" if eo else "ZT" if kind == "idc" else "gain"
        if bw:
            prefix = "EO " if eo else ""
            log.append(f"{prefix}-3 dB bandwidth({suffix}) = "
                       f"{bw / 1e9:.2f} GHz" if bw >= 1e8 else
                       f"{prefix}-3 dB bandwidth({suffix}) = {bw / 1e6:.4g} MHz")
        if not eo:
            log.append(f"{tag}({suffix}) = {mag_db[0]:.2f} "
                       f"{'dBOhm' if kind == 'idc' else 'dB'} at "
                       f"{freqs[0]:.3g} Hz, peak {mag_db.max():.2f}")
        bw_tag = f"  (-3dB {bw / 1e9:.1f}G)" if bw and bw >= 1e8 else ""
        traces.append({"name": f"{tag} {suffix}{bw_tag}",
                       "domain": "electrical",
                       "unit": "dBOhm" if kind == "idc" else "dB",
                       "values": mag_db.tolist(),
                       "probe": p_out, "step_frac": 1.0})
        if not eo:
            traces.append({"name": f"phase_{suffix}", "domain": "derived",
                           "unit": "deg", "values": np.degrees(
                               np.unwrap(np.angle(H))).tolist()})
    return traces


def _loop_traces(suffix, p_out, H, mag_db, freqs, log, scalars) -> list[dict]:
    """Bode traces of one loop gain, with its margins in the legend and log."""
    import numpy as np

    # unwrap from (-270, 90] deg, so 180 + phase reads as the phase margin
    phase = np.degrees(np.unwrap(np.angle(H)))
    phase -= 360.0 * np.ceil((phase[0] - 90.0) / 360.0)
    m = _loop_margins(freqs, mag_db, phase)
    tag = ""
    if "pm" in m:
        tag = f"  (PM {m['pm']:.1f}°)"
        log.append(f"loop gain({suffix}): crossover = {_eng(m['fc'])}Hz, "
                   f"phase margin = {m['pm']:.1f} deg")
    else:
        log.append(f"loop gain({suffix}): no 0 dB crossing in this sweep")
    log.append(f"gain margin({suffix}) = {m['gm']:.1f} dB" if "gm" in m else
               f"gain margin({suffix}): the phase does not cross -180 deg in "
               "this sweep")
    scalars += [{"name": f"{k}_{suffix}", "value": m[k], "unit": u}
                for k, u in (("fc", "Hz"), ("pm", "deg"), ("gm", "dB")) if k in m]
    return [{"name": f"loop gain {suffix}{tag}", "domain": "electrical",
             "unit": "dB", "loop": True, "values": mag_db.tolist(),
             "probe": p_out, "step_frac": 1.0},
            {"name": f"phase_{suffix}", "domain": "derived", "unit": "deg",
             "loop": True, "values": phase.tolist(), "probe": p_out,
             "step_frac": 1.0}]


def _eng(v: float) -> str:
    """1.234e6 -> '1.234 M'."""
    for scale, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v / scale:.4g} {prefix}"
    return f"{v:.4g} "


def _run_ac(circuit, meta, analysis, log) -> dict:
    """AC sweep; probe pairs named ``in_<x>`` / ``out_<x>``.

    ``in_<x>`` on a DC source and ``out_<x>`` on a circuit node measure the
    transfer V(out) per volt (vdc: gain, or a modulator's EO response in an
    optical circuit) or per ampere (idc: transimpedance). Both probes across
    one vdc in a feedback loop measure its loop gain. Electrical circuits
    also measure two-ports: both probes on ``vdc`` terminals give the
    fixture-free |h21| (its 0 dB crossing is f_T); both on plain nodes give
    the z0 S-parameter fixture (|S21| + |h21|).
    """
    freqs = _ac_freqs(analysis)
    optical = meta["is_complex"]
    z0 = float(analysis.get("z0", 50.0))

    t0 = time.perf_counter()
    transfer, two_port = _transfer_pairs(meta)
    if optical and two_port:
        raise NetlistError(
            f"AC pair {two_port[0][0]!r}: in an optical circuit put in_<x> on "
            "a DC voltage source (modulator electrode) or DC current source, "
            "and out_<x> on a circuit node")
    # an optical circuit needs the full 2N field-DOF system: it carries the
    # electro-optic coupling
    sysm = _linearize(circuit, meta, quadratures=optical)
    if sysm["n_dead"]:
        log.append(f"AC: pinned {sysm['n_dead']} collapsed internal nodes")
    traces, scalars = [], []
    if transfer:
        traces += _transfer_traces(
            _ac_transfer(circuit, sysm, meta, transfer, freqs), freqs,
            optical, log, scalars)
    results = (_measure_ac(circuit, sysm, meta, two_port, freqs, z0, log)
               if two_port else [])
    log.append(f"AC sweep ({len(freqs)} freqs) in {time.perf_counter() - t0:.2f}s")

    for suffix, p_out, h21_db, s21_db in results:
        ft = _ft_from_h21(h21_db, freqs)
        if ft:
            log.append(f"f_T({suffix}) = {ft / 1e9:.2f} GHz  (|h21| = 0 dB)")
        # f_T in the legend label: |h21| has no flat band (gate current rises
        # with f), so the readable "bandwidth" is the 0 dB crossing, not a
        # -3 dB corner. color: both take the out_<x> probe's hue.
        ft_tag = f"  (fT {ft / 1e9:.1f}G)" if ft else ""
        traces.append({"name": f"h21 {suffix}{ft_tag}", "domain": "electrical",
                       "unit": "dB", "values": h21_db.tolist(),
                       "probe": p_out, "step_frac": 1.0})
        if s21_db is not None:
            traces.append({"name": f"S21 {suffix}", "domain": "electrical",
                           "unit": "dB", "values": s21_db.tolist(),
                           "probe": p_out, "step_frac": 0.35})
    return {"kind": "ac", "x": freqs.tolist(), "xlabel": "frequency [Hz]",
            "xlog": True, "traces": traces,
            **({"scalars": scalars} if scalars else {})}


def _fmt_si(v: float) -> str:
    """Compact value label, no SI-prefixing (the param's own unit sets scale)."""
    return f"{v:g}"


def _run_ac_sweep(sch: dict, analysis: dict) -> dict:
    """AC sweep of one instance parameter — recompiles the circuit per value.

    Handles both runtime params (R, ideal-FET W, ...) and rebuild params
    (SKY130 ``w_um``/``l_um``, baked into the OSDI model): each swept value is
    applied to a fresh copy of the schematic and compiled through the normal
    cached path, so the same sweep re-runs instantly. Plots the |h21| family
    (shaded by value) and logs f_T for each value.
    """
    inst = analysis.get("sweep_instance")
    param = analysis.get("sweep_param")
    values = [float(v) for v in (analysis.get("sweep_values") or [])][:8]
    if not (inst and param and values):
        raise NetlistError("AC parameter sweep needs sweep_instance, "
                           "sweep_param and sweep_values")

    instances = sch.get("instances") or {}
    if inst not in instances:
        raise NetlistError(f"AC sweep: no such instance {inst!r}")
    entry = CATALOG.get(instances[inst].get("type"), {})
    spec = next((p for p in entry.get("params", []) if p["name"] == param), None)
    if spec is None:
        raise NetlistError(
            f"AC sweep: {instances[inst].get('type')} has no parameter {param!r}")
    unit = spec.get("unit", "")

    log: list[str] = []
    _prewarm_sky130_for_sweep(
        sch, [{"instance": inst, "param": param, "values": values}], log)
    if spec.get("rebuild"):
        log.append(
            f"AC sweep of {inst}.{param}: compiling {len(values)} circuits "
            "(first use of a new geometry is slow, then cached).")

    freqs = _ac_freqs(analysis)
    z0 = float(analysis.get("z0", 50.0))
    traces = []
    ft_log: list[str] = []
    t0 = time.perf_counter()
    for vi, val in enumerate(values):
        sch2 = copy.deepcopy(sch)
        sch2["instances"][inst].setdefault("settings", {})[param] = val
        circuit, meta, _clog = _get_circuit(sch2)
        frac = vi / max(1, len(values) - 1)
        vlabel = f"{_fmt_si(val)}{unit}"
        transfer, two_port = _transfer_pairs(meta)
        if meta["is_complex"] or transfer:
            rlog: list[str] = []
            for tr in _run_ac(circuit, meta, analysis, rlog)["traces"]:
                if tr["unit"] == "deg" and not tr.get("loop"):
                    continue
                traces.append({**tr, "name": f"{tr['name']} @ {param}={vlabel}",
                               "step_frac": frac})
            ft_log += [f"{param}={vlabel}: {line}" for line in rlog
                       if " = " in line]
            continue
        results = _measure_ac(circuit, _linearize(circuit, meta), meta, two_port,
                              freqs, z0, log if vi == 0 else [])
        many = len(results) > 1
        for suffix, p_out, h21_db, _s21_db in results:
            ft = _ft_from_h21(h21_db, freqs)
            ft_tag = f"  (fT {ft / 1e9:.1f}G)" if ft else ""
            nm = (f"h21 {suffix} @ {vlabel}{ft_tag}" if many
                  else f"h21 @ {param}={vlabel}{ft_tag}")
            traces.append({"name": nm, "domain": "electrical", "unit": "dB",
                           "values": h21_db.tolist(),
                           "probe": p_out, "step_frac": frac})
            tag = f"{suffix}, " if many else ""
            ft_log.append(
                f"f_T({tag}{param}={vlabel}) = "
                + (f"{ft / 1e9:.2f} GHz" if ft else "n/a (no 0 dB crossing)"))
    log.append(f"AC parameter sweep: {len(values)} values of {inst}.{param} x "
               f"{len(freqs)} freqs in {time.perf_counter() - t0:.2f}s")
    log.extend(ft_log)
    return {"kind": "ac", "x": freqs.tolist(), "xlabel": "frequency [Hz]",
            "xlog": True, "traces": traces, "log": log}


# ---------------------------------------------------------------------------
# generic parameter-sweep overlay (transient / noise / pulse / 2-axis AC)
# ---------------------------------------------------------------------------
# DC and single-axis AC sweeps keep their own fast engines (_run_dcsweep,
# _run_ac_sweep); this fans ANY plot-producing analysis out over one or two
# swept parameters by re-running it per grid point (recursive run(), reusing
# every per-mode runner) and overlaying the results. Traces share the fixed
# time/freq grid, so overlay is a concat; optical spectra keep a per-run
# wavelength mask, so they are merged onto a common (union) grid instead.

_SWEEP_MAX_RUNS = 24
_OVERLAY_PALETTE = ["#6ecbf5", "#fbbf24", "#f472d0", "#4ade80", "#f87171",
                    "#9d8cff", "#e6862c", "#38bdf8", "#facc15", "#fb7185",
                    "#34d399", "#c084fc"]


def _expand_sweep_grid(axes: list) -> list:
    """axes -> runs; each run is [(inst, param, val), ...] (one tuple per axis),
    the full Cartesian product of the axes' value lists."""
    import itertools

    per_axis = []
    for ax in axes:
        inst, param = ax.get("instance"), ax.get("param")
        vals = [float(v) for v in (ax.get("values") or [])]
        if not (inst and param and vals):
            raise NetlistError("run configuration: each sweep axis needs an "
                               "instance, a parameter and at least one value")
        per_axis.append([(inst, param, v) for v in vals])
    return [list(combo) for combo in itertools.product(*per_axis)]


def _patch_point(sch: dict, inst: str, param: str, val: float) -> None:
    """Write a swept value into per-instance ``settings`` by its UI param name
    (``_get_circuit`` applies catalog map/scale downstream — same as
    _run_ac_sweep). ``inst == "*"`` broadcasts to every
    non-baked instance that has the parameter (the _run_dcsweep skip-set)."""
    insts = sch.get("instances") or {}
    if inst == "*":
        hit = False
        for node in insts.values():
            entry = CATALOG.get(node.get("type"), {})
            if (entry.get("wave") or entry.get("lti") or entry.get("pdk")
                    or (entry.get("sky130") and param != "m")):
                continue
            if any(p["name"] == param for p in entry.get("params", [])):
                node.setdefault("settings", {})[param] = val
                hit = True
        if not hit:
            raise NetlistError(
                f"sweep '*': nothing on the canvas has a live "
                f"parameter {param!r}")
    elif inst not in insts:
        raise NetlistError(f"sweep: no such instance {inst!r}")
    else:
        insts[inst].setdefault("settings", {})[param] = val


def _prewarm_sky130_geoms(geoms: dict, log: list) -> None:
    """Extract a netlist's uncached FET cards in one library parse (each is
    otherwise its own ~30-80 s parse). Best-effort: cx.sky130_fet extracts
    whatever is still missing, one by one."""
    by_corner: dict[str, list] = {}
    for device, w, length, corner in geoms.values():
        by_corner.setdefault(corner, []).append((device, w, length))
    for corner, gs in by_corner.items():
        if len(gs) < 2:
            continue
        try:
            import sky130_cards

            t0 = time.perf_counter()
            n_new = sky130_cards.prewarm(gs, corner)
            if n_new:
                log.append(f"extracted {n_new} new SKY130 card(s) in one "
                           f"library parse ({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001 — the per-FET path still runs
            log.append(f"batch card extraction skipped "
                       f"({type(exc).__name__}: {exc})")


def _prewarm_sky130_for_sweep(sch: dict, axes: list, log: list) -> None:
    """If an axis targets a SKY130 FET geometry (w_um/l_um), extract every card
    up front in one library parse per corner so the per-point compiles are
    cache hits (each card is otherwise its own ~30-80 s library parse).
    Best-effort: on failure the per-point compiles extract cards one by one."""
    insts = sch.get("instances") or {}
    for ax in axes:
        inst, param = ax.get("instance"), ax.get("param")
        if param not in ("w_um", "l_um") or inst == "*" or inst not in insts:
            continue
        entry = CATALOG.get(insts[inst].get("type"), {})
        sky = entry.get("sky130")
        spec = next((p for p in entry.get("params", [])
                     if p["name"] == param), None)
        if not (sky and sky.get("kind") == "fet"
                and spec and spec.get("rebuild")):
            continue
        base = {p["name"]: float(p["default"]) for p in entry["params"]}
        base.update({k: float(v) for k, v in
                     (insts[inst].get("settings") or {}).items()
                     if k in ("w_um", "l_um")})
        vals = [float(v) for v in (ax.get("values") or [])]
        geoms = [(sky["device"], *((v, base["l_um"]) if param == "w_um"
                                   else (base["w_um"], v))) for v in vals]
        try:
            import sky130_cards
            t0 = time.perf_counter()
            n_new = sum(sky130_cards.prewarm(geoms, c)
                        for c in sch_corners(sch))
            if n_new:
                log.append(
                    f"extracted {n_new} new SKY130 {sky['device']} card(s) in "
                    f"one library parse per corner "
                    f"({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001 — never block the sweep on this
            log.append(f"batch card prewarm skipped "
                       f"({type(exc).__name__}: {exc})")


def _merge_run(merged, res, run_i, frac, label, color_mode):
    """Fold one run's result into the overlay. Main traces (fixed grid) concat;
    optical spectra are stashed for a union-grid merge at the end."""
    def tag(tr):
        tr = dict(tr)
        tr["name"] = f"{tr.get('name', '')} @ {label}"
        if color_mode == "distinct":
            tr["color"] = _OVERLAY_PALETTE[run_i % len(_OVERLAY_PALETTE)]
            tr.pop("step_frac", None)
        else:                                    # shaded family (default)
            tr["step_frac"] = frac               # traceStroke shades probe hue
            tr.pop("color", None)
        return tr

    if merged is None:
        merged = {"kind": res.get("kind"), "x": res.get("x"),
                  "xlabel": res.get("xlabel"), "xlog": res.get("xlog"),
                  "traces": [], "extra_plots": [], "_x0": res.get("x"),
                  "_ep": {}}
        if res.get("step_label"):
            merged["step_label"] = res["step_label"]

    x0, rx = merged["_x0"], res.get("x")
    if x0 is not None and rx is not None and len(rx) != len(x0):
        merged.setdefault("_warn", []).append(
            f"skipped '{label}': x length {len(rx)} != {len(x0)}")
    else:
        merged["traces"].extend(tag(t) for t in (res.get("traces") or []))
        for probe, eye in (res.get("eyes") or {}).items():
            merged.setdefault("eyes", {})[f"{probe} @ {label}"] = eye

    for ep in (res.get("extra_plots") or []):
        key = f"{ep.get('xlabel', '')}|{ep.get('yunit', '')}"
        slot = merged["_ep"].setdefault(key, {"tmpl": ep, "runs": []})
        slot["runs"].append((run_i, frac, label, ep))
    return merged


def _finalize_extra_plots(merged, color_mode):
    """Merge each run's optical-spectrum plots onto a common (union) x grid so
    overlaid spectra share one axis; a bin a run dropped below its -60 dB floor
    becomes null and uPlot leaves it blank (the idler line grows in with power).
    """
    out = []
    for slot in merged["_ep"].values():
        tmpl = slot["tmpl"]
        xset = set()
        for _ri, _fr, _lab, ep in slot["runs"]:
            xset.update(round(float(v), 6) for v in ep["x"])
        union = sorted(xset)
        traces = []
        for ri, fr, lab, ep in slot["runs"]:
            base = ep["traces"][0]               # OSA plots are single-trace
            lut = {round(float(ep["x"][j]), 6): base["values"][j]
                   for j in range(len(ep["x"]))}
            tr = {"name": f"{base.get('name', '')} @ {lab}",
                  "domain": base.get("domain"), "unit": base.get("unit"),
                  "values": [lut.get(w, None) for w in union]}
            if color_mode == "distinct":
                tr["color"] = _OVERLAY_PALETTE[ri % len(_OVERLAY_PALETTE)]
            else:                                # shade the source probe's hue
                tr["step_frac"] = fr
                tr["probe"] = str(base.get("name", "")).replace(" spectrum", "")
            traces.append(tr)
        out.append({"x": union, "xlabel": tmpl.get("xlabel"),
                    "xunit": tmpl.get("xunit"), "xlog": tmpl.get("xlog"),
                    "ydb": tmpl.get("ydb"), "yunit": tmpl.get("yunit"),
                    "traces": traces})
    merged["extra_plots"] = out


_OVERLAY_NEEDS_CURVE = (
    "parameter overlay needs a plot-producing analysis; the DC operating "
    "point has no curve to overlay — use DC sweep, transient, AC or noise.")


def _run_sweep_overlay(payload: dict) -> dict:
    """Fan a plot-producing analysis out over 1-2 swept parameters and overlay
    the results (the generic engine behind the run-configuration pane for
    transient / noise / pulse / 2-axis AC)."""

    sch = payload.get("schematic") or {}
    analysis = payload.get("analysis") or {}
    rc = analysis.get("run_config") or {}
    axes = rc.get("sweep") or []
    color_mode = (rc.get("overlay") or {}).get("color_mode", "shaded")

    corners = sch_corners(sch)
    multi = len(corners) > 1
    grid = [([("*corner", c)] if multi else []) + pt
            for c in corners for pt in _expand_sweep_grid(axes)]
    if not grid:
        raise NetlistError("run configuration: the sweep has no values")
    if len(grid) > _SWEEP_MAX_RUNS:
        raise NetlistError(
            f"parameter sweep expands to {len(grid)} runs (limit "
            f"{_SWEEP_MAX_RUNS}) — reduce the number of values.")

    inner = {k: v for k, v in analysis.items() if k != "run_config"}
    n = len(grid)
    log = [f"parameter sweep: {n} runs over "
           + " x ".join((["corner"] if multi else [])
                        + [f"{ax['instance']}.{ax['param']}" for ax in axes])]
    _prewarm_sky130_for_sweep(copy.deepcopy(sch), axes, log)

    from progress import PROGRESS
    PROGRESS.set_runs(n)  # spread the web-UI bar across all sweep points

    def label_of(point):
        return ", ".join(f"corner={p[1]}" if p[0] == "*corner"
                         else f"{p[0]}.{p[1]}={_fmt_si(p[2])}" for p in point)

    finished = []

    def run_point(i):
        sch_i = copy.deepcopy(sch)
        for p in grid[i]:
            if p[0] == "*corner":
                sch_i["corner"] = p[1]
            else:
                _patch_point(sch_i, p[0], p[1], float(p[2]))
        res = run({"schematic": sch_i, "analysis": inner})
        finished.append(i)
        PROGRESS.set_run(len(finished))  # points run concurrently: count done
        return res

    def first_ok(res):
        # fail fast on a misconfigured sweep before fanning out the rest
        if res.get("ok") and (res.get("kind") == "op"
                              or not res.get("traces")):
            raise NetlistError(_OVERLAY_NEEDS_CURVE)
        return res

    merged = None
    t0 = time.perf_counter()
    # the first point fills the compile caches; the rest share them and
    # solve concurrently
    results = [first_ok(run_point(0))]
    if not results[0].get("cancelled"):
        results += parallel_map(run_point, range(1, n), warm_first=False)
    for i, (point, res) in enumerate(zip(grid, results)):
        frac = i / max(1, n - 1)
        label = label_of(point)
        if res.get("cancelled"):
            # User hit Stop mid-sweep: abort the whole fan-out instead of
            # churning through the remaining points (the cancel flag stays set,
            # so each would just re-raise). _run_inner turns this into a clean
            # cancelled result.
            raise RunCancelled("run stopped by user")
        if not res.get("ok"):
            log.append(f"  [{i + 1}/{n}] {label}: FAILED — {res.get('error')}")
            continue
        if res.get("kind") == "op" or not res.get("traces"):
            raise NetlistError(_OVERLAY_NEEDS_CURVE)
        merged = _merge_run(merged, res, i, frac, label, color_mode)
        log.append(f"  [{i + 1}/{n}] {label}: "
                   f"{len(res.get('traces') or [])} traces")

    if merged is None:
        return {"ok": False, "log": log,
                "error": "every point in the parameter sweep failed — see log"}
    _finalize_extra_plots(merged, color_mode)
    warns = merged.pop("_warn", [])
    for k in ("_x0", "_ep"):
        merged.pop(k, None)
    log.append(f"parameter sweep total {time.perf_counter() - t0:.2f}s")
    merged["log"] = warns + log
    merged["sweep_overlay"] = True
    merged["ok"] = True
    return merged


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _link_cfg_with_eq(link: dict, meta: dict, log: list) -> dict:
    """Fold placed Rx ADC/FFE/DFE blocks into the link-report config.

    Receiver equalization is configured by dropping Rx FFE / Rx DFE blocks on
    the schematic (each carries a tap count + adaptation rate); the link
    report reads them here instead of from a global toolbar setting. With
    several blocks of one kind the first placed wins.
    """
    cfg = dict(link or {})
    rx_eq = meta.get("rx_eq") or {}
    for kind, taps_key, mu_key in (("ffe", "ffe_taps", "ffe_mu"),
                                   ("dfe", "dfe_taps", "dfe_mu")):
        blocks = [(n, e) for n, e in rx_eq.items() if e["kind"] == kind]
        if not blocks:
            continue
        name, eq = blocks[0]
        cfg[taps_key] = eq["n_taps"]
        cfg[mu_key] = eq["adapt_rate"]
        if len(blocks) > 1:
            log.append(f"link report: {len(blocks)} Rx {kind.upper()} blocks "
                       f"placed — using {name} ({eq['n_taps']} taps)")
    adcs = [(n, e) for n, e in rx_eq.items() if e["kind"] == "adc"]
    if adcs:
        cfg["adc"] = adcs[0][1]
        if len(adcs) > 1:
            log.append(f"link report: {len(adcs)} Rx ADC blocks placed — "
                       f"using {adcs[0][0]}")
    return cfg


def run(payload: dict) -> dict:
    # Bracket the whole run so the web UI's /api/progress poll sees a live
    # bar appear on Run and clear when the result lands. Re-entrancy safe: the
    # recursive run() calls a parameter sweep makes nest without resetting.
    from progress import PROGRESS
    PROGRESS.enter(payload.get("run_token"))   # gates the live flow record
    try:
        return _run_inner(payload)
    finally:
        PROGRESS.leave()


def _run_inner(payload: dict) -> dict:
    try:
        sch = with_global_ui(payload.get("schematic") or {})
        analysis = payload.get("analysis") or {"mode": "dc"}
        if analysis.get("sweep_enabled") is False and \
                analysis.get("sweep_values"):
            # a testbench can ship its AC sweep configured but off; the
            # browser then sends no sweep_values, so neither run them here
            analysis = {k: v for k, v in analysis.items()
                        if k != "sweep_values"}
        payload = {**payload, "schematic": sch, "analysis": analysis}
        mode = analysis.get("mode", "dc")
        if mode == "flow":
            import flow

            return flow.run_flow(payload)
        # Generic parameter-sweep overlay (transient/noise/pulse, and 2-axis
        # AC): fan the analysis out per grid point and overlay. DC and
        # single-axis AC keep their own fast engines below, so they are
        # excluded here (DC sweeps arrive as mode "dcsweep"; single-axis AC
        # carries sweep_values).
        # A multi-corner schematic (Corner menu = "all") overlays the same
        # analysis once per SKY130 corner through the same engine.
        rc = analysis.get("run_config") or {}
        multi_corner = len(sch_corners(sch)) > 1 and mode != "optimize"
        if multi_corner and mode == "dc":
            raise NetlistError(
                "Corner = all: the DC operating point is a table, not a "
                "curve, so it cannot overlay corners — pick a single corner, "
                "or use a DC sweep to overlay all five.")
        if multi_corner or (rc.get("sweep") and mode != "optimize"
                            and not (mode == "ac"
                                     and analysis.get("sweep_values"))):
            return _run_sweep_overlay(payload)
        # AC parameter sweep compiles a fresh circuit per value, so it owns
        # its own circuit lifecycle (and log) instead of a single _get_circuit.
        if mode == "ac" and analysis.get("sweep_values"):
            result = _run_ac_sweep(sch, analysis)
            result["ok"] = True
            return result
        if mode == "optimize":
            import optimize

            return optimize.run_optimize(payload)
        if mode == "long":
            import longrun

            log: list[str] = []
            return {**longrun.run(sch, analysis, log), "ok": True, "log": log}
        wave_span = DEFAULT_WAVE_SPAN
        noise_cfg = None
        if mode in ("transient", "pulse"):
            import wavesrc

            wave_span = wavesrc.span_bucket(
                float(analysis.get("t_stop", 4e-9)))
            nz = analysis.get("noise") or {}
            if int(nz.get("seeds", 0) or 0) >= 1:
                noise_cfg = {"seeds": min(int(nz["seeds"]), 16),
                             "bw": float(nz.get("bw", 50e9)),
                             "seed": int(nz.get("seed", 1))}
        if mode == "pulse":
            # rerun the schematic with the PRBS source in single-pulse mode
            sch = copy.deepcopy(sch)
            pat_inst = analysis.get("pattern") or next(
                (n for n, i in (sch.get("instances") or {}).items()
                 if i.get("type") in ("prbs", "ami_tx")), None)
            if not pat_inst:
                raise NetlistError(
                    "pulse/COM analysis needs a PRBS source on the canvas")
            pat_settings = sch["instances"][pat_inst].setdefault(
                "settings", {})
            pulse_levels = 4 if pat_settings.get("mode") == "pam4" else 2
            pat_settings["mode"] = "pulse"
        # Traced OSDI parameter updates require full node allocation. Keep
        # the compact topology for all other analyses, including flow runs.
        sweep_m = mode == "dcsweep" and "m" in (
            analysis.get("param"), analysis.get("step_param"))
        circuit, meta, log = _get_circuit(
            sch, wave_span, noise_cfg, osdi_reduction=not sweep_m)
        if mode == "dc":
            result = _run_dc(circuit, meta, log)
        elif mode == "dcsweep":
            result = _run_dcsweep(circuit, meta, analysis, log)
        elif mode == "transient":
            result = _run_transient(circuit, meta, analysis, log)
            if analysis.get("link"):
                import linkpost

                cfg = _link_cfg_with_eq(analysis["link"], meta, log)
                result["link"] = linkpost.link_report(result, meta, cfg, log)
                if meta.get("ami_rx"):
                    import amilink

                    try:
                        result["ami"] = amilink.ami_report(result, meta, cfg, log)
                    except Exception as exc:  # noqa: BLE001 - keep the run
                        log.append(f"IBIS-AMI report failed: "
                                   f"{type(exc).__name__}: {exc}")
            if analysis.get("coherent"):
                import coherent

                result["coherent"] = coherent.coherent_report(
                    result, meta, dict(analysis["coherent"]), log)
        elif mode == "pulse":
            result = _run_transient(circuit, meta, analysis, log)
            import linkpost

            result["pulse"] = linkpost.pulse_report(
                result, meta, {**analysis, "pattern": pat_inst,
                               "levels": pulse_levels}, log)
        elif mode == "ac":
            result = _run_ac(circuit, meta, analysis, log)
        elif mode == "noise":
            result = _run_noise(circuit, meta, analysis, log)
        else:
            raise NetlistError(f"unknown analysis mode {mode!r}")
        if analysis.get("expressions") and result.get("traces"):
            import exprs

            exprs.apply(result, str(analysis["expressions"]), log)
        result.update({"ok": True, "log": log})
        return result
    except RunCancelled:
        # User hit Stop: not a failure, just an aborted solve. The header shows
        # "stopped" rather than a red error.
        return {"ok": False, "cancelled": True, "error": "run stopped by user"}
    except NetlistError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # solver/compile blow-ups -> readable message
        tb = traceback.format_exc().strip().splitlines()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "traceback": tb[-12:]}
