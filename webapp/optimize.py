"""Parameter optimization over instance parameters: derivative-free
Nelder-Mead, with finite-difference sensitivities at the optimum, or (method
"gradient") a search along derivatives, for up to hundreds of parameters.

The optimizer wraps `simulate.run`: every evaluation patches the parameter
values into a copy of the schematic and runs the inner analysis, so runtime
parameters (R, gain, vpi, ...) and compile-time ones (PRBS settings, SKY130
w/l, channel fits) are handled uniformly through the caches. Objectives:

  expr:<name>     scalar defined in the expressions panel (e.g. obj = pk2pk(vout))
  eye:<probe>     worst inner eye opening at that probe (needs a PRBS source)
  ber:<probe>     log10 of the Q-fit BER from the link report (minimize)
  fom             ISI-limited FOM from the pulse analysis [dB]
  tdec:<probe>    IEEE 802.3 TDEC at an optical probe [dB] (minimize)
  omatdec:<probe> OMA - TDEC at an optical probe [dBm] (maximize)
  tdecq:<probe>   IEEE 802.3 TDECQ of PAM4 light at a probe [dB] (minimize)
  omatdecq:<probe> OMA - TDECQ at an optical probe [dBm] (maximize)

Process corners: when the schematic's corner is several SKY130 corners
(Corner menu = "all"), every evaluation runs the inner analysis once per
corner and the optimizer maximizes the *worst* corner (``aggregate:
"worst"``, default) or the corner *mean*. The per-corner objective at the
optimum is reported, and the final plots are from the worst corner.

Nelder-Mead is bounded by clipping to the user's min/max box. It needs no
derivatives, so it takes every parameter and objective: also those that rebuild
the circuit (transistor sizes) and SKY130 FETs, and it copes with several
corners, where the worst one changes.

The gradient method solves the circuit with the C engine (``photonflux.engine``)
and goes back through the solve; it is the Optimize step of a flow with one
transient (``gradopt.py``), and says what it cannot do.
"""
from __future__ import annotations

import numpy as np

# TDEC settings the browser has no UI for yet. They matter: s_noise sets the
# saturation floor of OMA - TDEC (see photonflux.tdec.oma_tdec_floor_dbm), and
# ref_bw is the reference-receiver bandwidth TDEC is defined through
# (photonflux.tdec.TDEC_REF_BW_FACTOR; spelt out because importing tdec
# needs the optional stateye).
TDEC_DEFAULTS = {"s_noise_mW": 0.01, "ber": 1e-12,
                 "ref_bw_factor": 0.5, "ref_bw_order": 4}


# the objectives the gradient method knows, as outputs of a flow's step
_AS_OUTPUT = {"expr": "{0}", "eye": "opening({0})", "tdec": "tdec({0})",
              "omatdec": "oma_dbm({0}) - tdec({0})", "tdecq": "tdecq({0})",
              "omatdecq": "oma_dbm({0}) - tdecq({0})"}


def _tdec_objective(res: dict, probe: str, ui_hint: float | None,
                    kind: str, cfg: dict | None = None):
    """TDEC / OMA-TDEC at an optical probe, via photonflux.tdec + stateye.

    Uses the ``_4140`` level-estimation family, not ``_8180``: the ``_8180``
    metrics need runs of >=8 identical bits, which only a full-period PRBS-13
    supplies (8191 bits ~ 154 ns at 53 GBd) -- far longer than a canvas
    transient. ``tdec_4140`` tracks ``tdec_8180`` to a near-constant +0.01 dB
    bias, so it ranks designs correctly; for the reportable _8180 number run
    examples/mrm_tdec_sky130.py.
    """
    from photonflux import tdec as _tdec

    if ui_hint is None or not (ui_hint > 0):
        raise ValueError(
            f"{kind}:{probe} needs the unit interval — add a PRBS source and "
            "set the top-bar baud rate")

    tr = next((t for t in res.get("traces", [])
               if (t.get("probe") or t["name"]) == probe), None)
    if tr is None:
        raise ValueError(f"{kind}: no probe {probe!r} in the result")
    if tr.get("unit") != "mW":
        raise ValueError(
            f"{kind}:{probe} needs an *optical* probe (power in mW); "
            f"{probe!r} is in {tr.get('unit') or '?'}. TDEC is a transmitter "
            "metric measured on optical power.")

    from photonflux.tdec import MIN_RECORD_UI

    t = np.asarray(res["x"], float)
    v = np.asarray(tr["values"], float)
    if t.size < 64:
        raise ValueError(f"{kind}: only {t.size} samples — raise `points`")

    # Record length is a property of the analysis, not of the design point, so
    # a short transient fails identically everywhere: raise it as the config
    # error it is instead of letting every point look like a bad design.
    n_ui = float(t[-1] - t[0]) / float(ui_hint)
    if n_ui < MIN_RECORD_UI + 8:      # +8 for the settling measure() discards
        raise ValueError(
            f"{kind}:{probe} has only {n_ui:.0f} UI of record; stateye needs "
            f">={MIN_RECORD_UI + 8}. Raise t_stop to at least "
            f"{(MIN_RECORD_UI + 8) * float(ui_hint) * 1e9:.1f} ns.")
    # the solver's dense output is not guaranteed uniform; stateye needs a
    # fixed dt, so resample onto the finest uniform grid the record supports
    dt = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1], dt)
    v = np.interp(tu, t, v)

    # A design whose eye is completely shut gives stateye no edges to lock a
    # CDR to, and its histogram reductions then run on empty arrays. That is a
    # legitimately bad point, not a broken objective, so reject it rather than
    # letting it abort the search. Everything above this line raises instead:
    # those are configuration errors that would fail identically at every point.
    span = float(np.max(v) - np.min(v))
    if not np.isfinite(span) or span < 1e-9:
        return None

    c = {**TDEC_DEFAULTS, **(cfg or {})}
    try:
        m = _tdec.measure(
            v, dt, 1.0 / float(ui_hint),
            s_noise_mW=float(c["s_noise_mW"]), ber=float(c["ber"]),
            ref_rx_bw_factor=float(c["ref_bw_factor"]),
            ref_rx_order=int(c["ref_bw_order"]),
            oma_type="8180", strict=False,
        )
    except (ValueError, IndexError, ZeroDivisionError):
        return None

    # Prefer the reportable _8180 family and fall back to _4140 only when the
    # record is too short to contain runs of >=8 identical bits. A transient
    # spanning a full PRBS-13 period gets the real metric; a short canvas run
    # gets the surrogate, which trails it by a near-constant +0.01 dB.
    want = str(c.get("oma_type", "auto"))
    if want == "auto":
        fam = ("8180" if m.counts.get("oma_8180", 0) >= _tdec.MIN_SEGMENT_COUNT
               else "4140")
    else:
        fam = want

    val = (m[f"tdec_{fam}"] if kind == "tdec"
           else _tdec.oma_tdec_dbm(m.metrics, fam))
    if val is None or not np.isfinite(val):
        return None
    return float(val)


def nelder_mead(f, x0, lo, hi, iters: int):
    """Bounded Nelder-Mead (reflect/expand/contract/shrink, clipped to the
    [lo, hi] box) minimizing ``f`` within ``iters`` evaluations. The start
    simplex is x0 (clipped) plus a 15%-of-span step along each axis.

    Returns the final ``(simplex, fs)``; non-finite values mark points ``f``
    could not score. Shared by Optimize and the flow Optimize step.

    Clipping to the box makes the simplex propose the same point again (a
    reflection past a bound lands on it); those repeats are answered from a
    memo and do not count against ``iters`` -- each evaluation is a full
    simulation. Proposals past the budget are rejected unevaluated, so ``f``
    runs at most ``iters`` times; a cap on proposals keeps a collapsed simplex
    from looping."""
    calls = {"n": 0, "proposals": 0}
    memo: dict = {}

    def g(x):
        calls["proposals"] += 1
        # exact match: a clipped point is bit-identical to the bound, and
        # rounding would merge distinct small-SI values (1e-14 F, ...)
        key = tuple(np.asarray(x, float).tolist())
        if key not in memo:
            if calls["n"] >= iters:     # budget spent mid-iteration: no new
                return np.inf           # simulation, the point is rejected
            calls["n"] += 1
            memo[key] = f(x)
        return memo[key]

    x0 = np.clip(np.asarray(x0, float), lo, hi)
    simplex = [x0]
    for i in range(len(x0)):
        step = 0.15 * (hi[i] - lo[i])
        xi = x0.copy()
        xi[i] = xi[i] + step if xi[i] + step <= hi[i] else xi[i] - step
        simplex.append(xi)
    fs = [g(x) for x in simplex]

    while calls["n"] < iters and calls["proposals"] < 5 * iters:
        order = np.argsort(fs)
        simplex = [simplex[i] for i in order]
        fs = [fs[i] for i in order]
        cen = np.mean(simplex[:-1], axis=0)
        xr = np.clip(cen + (cen - simplex[-1]), lo, hi)
        fr = g(xr)
        if fr < fs[0]:
            xe = np.clip(cen + 2.0 * (cen - simplex[-1]), lo, hi)
            fe = g(xe)
            simplex[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
        else:
            xc = np.clip(cen + 0.5 * (simplex[-1] - cen), lo, hi)
            fc = g(xc)
            if fc < fs[-1]:
                simplex[-1], fs[-1] = xc, fc
            else:
                for i in range(1, len(simplex)):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    fs[i] = g(simplex[i])
    return simplex, fs


def _objective(res: dict, spec: str, ui_hint: float | None,
               tdec_cfg: dict | None = None, nlv: int = 2, sch: dict | None = None):
    import linkpost

    kind, _, arg = spec.partition(":")
    if not res.get("ok"):
        return None
    if kind in ("tdec", "omatdec"):
        return _tdec_objective(res, arg, ui_hint, kind, tdec_cfg)
    if kind in ("tdecq", "omatdecq"):
        import flow

        out = flow._outputs({"outputs": {"objective": _AS_OUTPUT[kind].format(arg)}},
                            res, sch or {}, {}, {})
        return out["objective"]
    if kind == "expr":
        for s in res.get("scalars", []):
            if s["name"] == arg:
                return float(s["value"])
        return None
    if kind == "eye":
        tr = next((t for t in res.get("traces", [])
                   if (t.get("probe") or t["name"]) == arg), None)
        if tr is None or ui_hint is None:
            return None
        return linkpost.eye_height(res["x"], tr["values"], ui_hint, nlv)
    if kind == "ber":
        rep = res.get("link")
        if rep and rep.get("qfit", {}).get("ok"):
            return float(np.log10(max(rep["qfit"]["ber_est"], 1e-30)))
        return None
    if kind == "fom":
        rep = res.get("pulse")
        return float(rep["fom_db"]) if rep else None
    raise ValueError(f"unknown objective {spec!r} — use expr:<name>, "
                     "eye:<probe>, ber:<probe>, fom, tdec:<probe>, "
                     "omatdec:<probe>, tdecq:<probe> or omatdecq:<probe>")


def _pattern_hint(sch: dict) -> tuple[float | None, int]:
    """(UI, levels) of the first pattern source -- on the canvas or in a
    subcircuit, its UI filled from the global baud rate like the run does --
    for the eye objective: a PAM-4 eye scored as two levels measures the gap
    between the middle clusters, not the three eyes."""
    import simulate

    sch = simulate.with_global_ui(sch)
    for group in simulate._instance_groups(sch):
        for inst in group.values():
            if inst.get("type") in ("prbs", "qam_source", "ami_tx"):
                st = inst.get("settings") or {}
                return (float(st.get("ui", 100e-12)),
                        4 if str(st.get("mode")) == "pam4" else 2)
    return None, 2


def by_gradient(f, sch: dict, inner: dict, cfg: dict, spec: str, knobs: tuple, iters: int,
                ran, log: list) -> tuple[list, list, list]:
    """The method "gradient": the designs that ``f`` (the app's own solver) was
    asked for, what it said, and what the objective gains per unit of each
    parameter at the last. ``ran()`` is called for each run of the engine."""
    import flow
    import gradopt
    from progress import PROGRESS

    kind, _, arg = spec.partition(":")
    if kind not in _AS_OUTPUT or not arg:
        raise ValueError(f"{spec} has no gradient. Use " + ", ".join(
            f"{k}:<{'name' if k == 'expr' else 'probe'}>" for k in _AS_OUTPUT)
            + ", or the Nelder-Mead method")
    c = {**TDEC_DEFAULTS, **(cfg.get("tdec") or {})}
    designs, values = [], []

    def check(x) -> tuple[float, list]:
        designs.append(np.asarray(x, float))
        values.append(f(x))
        return values[-1], []

    problem = gradopt.Problem(
        flow._Runner(sch, {"stateye": {
            "s_noise": c["s_noise_mW"], "ber": c["ber"], "rx_bw": c["ref_bw_factor"],
            "rx_order": c["ref_bw_order"]} if kind in ("tdec", "omatdec") else {},
            "steps": [{"id": "run", "title": "Transient", "analysis": inner,
                       "outputs": {"objective": _AS_OUTPUT[kind].format(arg)}}]}, log),
        ["run"], {}, {}, *knobs, "objective", [], bool(cfg.get("maximize", True)),
        lambda *_: ran(), lambda: PROGRESS.set_label(f"run {problem.runs + 1} of {iters}"))
    slope = gradopt.optimize(problem, knobs[3], iters, check=check, penalty=0.0,
                             say=log.append)
    return designs, values, [float(v) if np.isfinite(v) else None for v in slope]


def run_optimize(payload: dict) -> dict:
    import flow
    import simulate

    sch = payload.get("schematic") or {}
    analysis = dict(payload.get("analysis") or {})
    cfg = analysis.pop("optimize", None) or {}
    inner = dict(analysis)
    inner["mode"] = cfg.get("inner_mode", "transient")
    params = cfg.get("params") or []
    if not params:
        return {"ok": False, "error": "optimize: no parameters given "
                "(syntax: INST.param=min:max, ...)"}
    # A CMOS inverter needs four instance params to express "the inverter
    # sizing (W, L)" — P and N width and length — so a full transmitter
    # co-optimization (bus gap, lock point, W, L) needs six, not four.
    # Nelder-Mead cost grows with dimension: budget iters accordingly.
    method = str(cfg.get("method") or "nelder-mead")
    gradient = method == "gradient"
    try:
        keys, lo, hi, start = flow._knobs(params, {}, sch, method)
    except flow.FlowError as exc:
        return {"ok": False, "error": str(exc)}
    names = [name for _, name in keys]
    if len(names) > 8 and not gradient:
        return {"ok": False, "error": "optimize: at most 8 parameters (the gradient "
                "method takes more)"}
    spec = str(cfg.get("objective", "")).strip()
    if not spec:
        return {"ok": False, "error": "optimize: no objective given"}
    maximize = bool(cfg.get("maximize", True))
    iters = min(int(cfg.get("iters", 30)), 500 if gradient else 120)
    if spec.startswith("ber:") and "link" not in inner:
        inner["link"] = {"probe": spec.split(":", 1)[1],
                         "ffe_taps": 0, "dfe_taps": 0}
    if spec.startswith("fom"):
        inner["mode"] = "pulse"

    from photonflux.corners import AGGREGATES, aggregate

    corners = simulate.sch_corners(sch)
    agg_mode = str(cfg.get("aggregate", "worst"))
    if agg_mode not in AGGREGATES:
        return {"ok": False, "error": f"optimize: aggregate must be one of "
                f"{', '.join(AGGREGATES)}, not {agg_mode!r}"}

    tdec_cfg = cfg.get("tdec") or {}
    if spec.startswith(("tdec", "omatdec")):
        try:
            import photonflux.tdec  # noqa: F401
        except ImportError as exc:
            return {"ok": False, "error":
                    f"optimize: the {spec.split(':')[0]} objective needs "
                    f"stateye, which is not installed here ({exc}). Install "
                    "the optional extra (pip install -e '.[eye]') or optimize "
                    "eye:<probe> instead."}

    if gradient and len(corners) > 1:
        return {"ok": False, "error": "optimize: the gradient method takes one "
                f"corner at a time, not {', '.join(corners)}"}

    ui_hint, nlv = _pattern_hint(sch)

    evals = {"n": 0}
    history: list[dict] = []
    per_corner: dict[tuple, dict] = {}   # x -> {corner: objective}

    def at_corner(x, corner):
        sch_c = flow._prepare(sch, {}, dict(zip(names, x)), None, {})
        sch_c["corner"] = corner
        return sch_c

    def corner_objective(x, c):
        design = at_corner(x, c)
        res = simulate.run({"schematic": design, "analysis": inner})
        try:
            return _objective(res, spec, ui_hint, tdec_cfg, nlv, design)
        except ValueError as exc:
            # a misconfigured objective (wrong probe domain, no UI) fails
            # the same way at every point, so surface it instead of
            # returning inf forever and reporting a meaningless "optimum"
            raise RuntimeError(f"optimize: {exc}") from None

    def f(x):
        x = np.clip(x, lo, hi)
        # the corners of one design point are independent runs: solve them
        # concurrently
        objs = simulate.parallel_map(lambda c: corner_objective(x, c),
                                     corners)
        vals = {}
        for c, v in zip(corners, objs):
            vals[c] = v
            if v is None:
                break          # one failed corner fails the design
        evals["n"] += 1
        # any failed corner -> None: a design that only converges at some
        # corners is not robust, and scoring the survivors would reward it
        val = aggregate(vals, agg_mode, maximize=maximize) \
            if len(vals) == len(corners) else None
        if val is None:
            return np.inf     # failed run / missing objective: reject
        per_corner[tuple(float(v) for v in x)] = vals
        history.append({"x": [float(v) for v in x], "obj": float(val)})
        return -val if maximize else val

    def ran() -> None:
        evals["n"] += 1

    log: list[str] = []
    if gradient:
        try:
            simplex, fs, slopes = by_gradient(f, sch, inner, cfg, spec, (keys, lo, hi, start),
                                            iters, ran, log)
        except ValueError as exc:
            return {"ok": False, "error": f"optimize: {str(exc).removeprefix('optimize: ')}",
                    "log": log}
    else:
        # start simplex: current values (clipped) + per-axis 15% span steps
        simplex, fs = nelder_mead(f, start, lo, hi, iters)

    if not history:
        return {"ok": False, "error":
                f"optimize: {spec} could not be evaluated at any of the "
                f"{evals['n']} points tried. Every run either failed or the "
                "objective was undefined there — widen the parameter box, or "
                "check that the objective's probe exists and carries the "
                "right quantity."}

    # rank only the vertices that actually evaluated: a simplex can finish with
    # its best corner in a region the objective could not score, and reporting
    # that as the optimum would be worse than useless
    finite = [i for i, v in enumerate(fs) if np.isfinite(v)]
    if not finite:
        return {"ok": False, "error":
                f"optimize: {spec} scored {len(history)} point(s) during the "
                "search but none of the final simplex vertices — the optimum "
                "sits against a region where the objective is undefined. "
                "Narrow the parameter box around the feasible region."}
    best_i = min(finite, key=lambda i: fs[i])
    best_x = np.asarray(simplex[best_i])
    best_f = fs[best_i]
    best_obj = -best_f if maximize else best_f

    # Sensitivities at the optimum: finite differences (central, 2% of span), or
    # the last slopes of the gradient method. None, not NaN: json.dumps emits a
    # bare NaN token, which is invalid JSON and makes the browser's JSON.parse
    # reject the whole response.
    sens = slopes if gradient and best_i == len(fs) - 1 else [None] * len(names)
    for i in range(0 if gradient else len(names)):
        h = 0.02 * (hi[i] - lo[i])
        xp, xm = best_x.copy(), best_x.copy()
        xp[i] = min(xp[i] + h, hi[i])
        xm[i] = max(xm[i] - h, lo[i])
        fp, fm = f(xp), f(xm)
        if np.isfinite(fp) and np.isfinite(fm) and xp[i] > xm[i]:
            g = (fp - fm) / (xp[i] - xm[i])
            sens[i] = float(-g if maximize else g)

    # final run at the optimum: full result for the plots, at the worst
    # corner (also when averaging -- it is the one worth looking at)
    best_corners = per_corner.get(tuple(float(v) for v in best_x)) or {}
    show = corners[0]
    if len(corners) > 1 and best_corners:
        pick = min if maximize else max
        show = pick(best_corners, key=best_corners.get)
    final = simulate.run({"schematic": at_corner(best_x, show),
                          "analysis": inner})
    final["optim"] = {
        "objective": spec, "maximize": maximize, "best_obj": float(best_obj),
        "best": [{"inst": n.partition(".")[0], "param": n.partition(".")[2], "value": float(v)}
                 for n, v in zip(names, best_x)],
        # f() already counted the FD sensitivity points; +1 is the final run
        "sens": sens, "evals": evals["n"] + 1,
        "history": [h["obj"] for h in history],
        "evals_per_point": len(corners),
    }
    if len(corners) > 1:
        final["optim"].update({
            "aggregate": agg_mode, "plotted_corner": show,
            "corners": {c: float(v) for c, v in best_corners.items()}})
        final.setdefault("log", []).append(
            f"optimize: {agg_mode} over corners "
            + ", ".join(f"{c} {v:.6g}" for c, v in best_corners.items())
            + f"; plots show the {show} corner")
    final.setdefault("log", []).extend(log)
    final["log"].append(
        f"optimize: {spec} -> {best_obj:.6g} after "
        f"{final['optim']['evals']} evaluations")
    return final
