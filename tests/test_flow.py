"""Testbench flows (``webapp/flow.py``): multi-step runs sharing variables.

Pinned here:
  * the expression rules (whitelisted AST, comparisons, an output may share
    its function's name) and the check / constraint-penalty arithmetic;
  * a DC flow on example 15's MZI: a wavelength sweep finds the null, the
    next step parks every instance there (``*.wavelength_nm``) and reads the
    operating point; the design for Apply resolves ``*`` to instances;
  * Optimize: Nelder-Mead over a flow variable re-running an inner step, the
    optimum carrying into later steps; ``only`` re-runs one step from prior
    variables; Bayesian optimization (BoTorch) splitting a ``min(...)``
    objective into modelled terms, within budget, past undefined outcomes;
  * stateye figures of merit on a synthetic PAM4 eye, and example 48's
    106.25 GBd design point (the flow's optimum) meeting its spec.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "webapp"))
sys.path.insert(0, str(_ROOT))

import flow  # noqa: E402
import simulate  # noqa: E402


def _example(name):
    return json.loads((_ROOT / "webapp/examples" / f"{name}.json").read_text())


def _run(sch, fl, **extra):
    res = simulate.run({"schematic": sch,
                        "analysis": {"mode": "flow", "flow": fl, **extra}})
    assert res["ok"], res.get("error")
    return res["flow"]


# --- expressions -------------------------------------------------------------

def test_expression_rules():
    assert flow._eval("a*2 + max(b, 1)", {"a": 1.0, "b": 3.0}) == 5.0
    assert flow._eval(2.5, {}) == 2.5
    # a call is the function, a bare name the variable (rlm = rlm(thru))
    funcs = {"rlm": lambda v: 10 * v}
    assert flow._eval("rlm(x) + rlm", {"rlm": 1.0, "x": 2.0}, funcs) == 21.0
    for bad in ("a.__class__", "a[0]", "(lambda: 1)()", "nope + 1", "open(1)"):
        with pytest.raises(flow.FlowError):
            flow._eval(bad, {"a": 1.0})
    # an undefined output (NaN) poisons a margin instead of vanishing in min()
    assert math.isnan(flow._eval("min(a, b)", {"a": 1.0, "b": float("nan")}))
    # arithmetic failures are flow errors (a step fails, not the whole run),
    # and integer powers overflow instead of hanging the server
    for bad in ("1/b", "sqrt(b - 1)", "9**9**9**9"):
        with pytest.raises(flow.FlowError):
            flow._eval(bad, {"b": 0.0})


def test_nelder_mead_memo_keeps_small_values_distinct():
    # a capacitance-sized parameter: rounding the memo key would merge every
    # point into one evaluation and return the start
    from optimize import nelder_mead

    seen = []

    def f(x):
        seen.append(float(x[0]))
        return ((x[0] - 3e-14) / 1e-14) ** 2

    simplex, fs = nelder_mead(f, np.array([8e-14]), np.array([1e-14]),
                              np.array([1e-13]), 30)
    best = simplex[int(np.argmin(fs))][0]
    assert len(set(seen)) == len(seen) > 10      # no repeats, many points
    assert len(seen) <= 30                        # never past the budget
    assert best == pytest.approx(3e-14, rel=0.05)


def test_check_and_penalty():
    c = flow.check("a >= 1", {"a": 2.0})
    assert c["ok"] and c["value"] == 2.0 and c["op"] == ">="
    assert not flow.check("a <= 1", {"a": None})["ok"]      # undefined fails
    assert flow.check("a*2 < b", {"a": 1.0, "b": 3.0})["ok"]
    assert flow.penalty(["a >= 1", "b <= 2"], {"a": 1.5, "b": 2.0}) == 0.0
    # relative violations: 0.5/1 + 1/2, times the penalty weight
    assert flow.penalty(["a >= 1", "b <= 2"], {"a": 0.5, "b": 3.0}) \
        == pytest.approx(100.0)
    assert math.isinf(flow.penalty(["a >= 1"], {"a": None}))
    with pytest.raises(flow.FlowError):
        flow.penalty(["a == 1"], {"a": 1.0})


def test_objective_terms_and_slacks():
    margins = "min((rlm - 0.95)/0.05, (1.5 - tdecq_db)/1.5)"
    assert flow.objective_terms(margins) == (
        ["(rlm - 0.95) / 0.05", "(1.5 - tdecq_db) / 1.5"], "min")
    assert flow.objective_terms("max(a, b, c)") == (["a", "b", "c"], "max")
    # anything else is one term: a bare output, a nested or 1-argument min
    for whole in ("rel_oma_db", "min(a, b) + 1", "min(a)", "2*max(a, b)"):
        assert flow.objective_terms(whole) == ([whole], None)
    # relative margins, >= 0 when met; NaN when undefined
    s = flow.slacks(["a >= 1", "b <= 2"], {"a": 0.5, "b": 1.0})
    assert s == pytest.approx([-0.5, 0.5])
    assert math.isnan(flow.slacks(["a >= 1"], {"a": None})[0])


def test_bayes_opt_min_of_terms():
    """Composite BO on a worst-of-three margin in 4-D: exact budget, the start
    design evaluated first, near the balanced optimum where Nelder-Mead with
    the same budget is not -- and an undefined region (NaN outcomes, like a
    collapsed eye) is survived, not fatal."""
    pytest.importorskip("botorch", reason="optional 'bo' extra")
    import bayesopt
    from optimize import nelder_mead

    rng = np.random.default_rng(3)
    c = rng.uniform(0.25, 0.75, (3, 4))
    w = rng.uniform(0.5, 3.0, (3, 4))

    def terms(x):
        if x[0] > 0.9:                       # an undefined corner
            return np.full(3, np.nan)
        return 1 - np.sum(w * (x - c) ** 2, axis=1)

    x0, lo, hi = np.full(4, 0.5), np.zeros(4), np.ones(4)
    X, Y = bayesopt.bayes_opt(terms, x0, lo, hi, 24, n_terms=3,
                              combine="min", maximize=True)
    assert len(X) == 24 and np.array_equal(X[0], x0)
    assert np.all((X >= lo) & (X <= hi))
    bo = np.nanmax(Y.min(axis=1))
    nm = -min(nelder_mead(lambda x: -np.min(terms(x)), x0, lo, hi, 24)[1])
    from scipy.optimize import minimize
    ref = max(-minimize(lambda x: -np.min(terms(np.clip(x, 0, 0.9))),
                        rng.uniform(0.2, 0.8, 4), method="Nelder-Mead",
                        options={"maxfev": 4000}).fun for _ in range(8))
    assert bo > np.min(terms(x0)) + 0.02
    assert bo > ref - 0.02 and bo > nm
    # undefined outcomes land one observed range past the worst; an undefined
    # slack (last column) is infeasible even when every seen slack is met
    nan = np.nan
    Y = np.array([[1.0, 0.5, 2.0], [3.0, nan, 3.0], [nan, 1.5, nan]])
    out = bayesopt._impute(Y, np.array([1.0, -1.0, 1.0]), n_terms=2)
    assert out[2, 0] == -1.0 and out[1, 1] == 2.5 and out[2, 2] == -1.0


# --- a DC flow on example 15's MZI --------------------------------------------

def _mzi_flow():
    return {
        "name": "MZI null", "vars": {"dl_um": 214.6},
        "set": {"WG2.length_m": "100e-6 + dl_um*1e-6"},
        "steps": [
            {"id": "null", "kind": "analysis", "title": "Find the null",
             "analysis": {"mode": "dcsweep", "instance": "*",
                          "param": "wavelength_nm", "start": 1309.0,
                          "stop": 1311.0, "points": 801},
             "outputs": {"lam_null": "xat_min(pout)",
                         "contrast": "dbp(min(pout)/max(pout))"},
             "checks": ["contrast < -20"]},
            {"id": "op", "kind": "analysis", "title": "Park on it",
             "set": {"*.wavelength_nm": "lam_null"},
             "analysis": {"mode": "dc"},
             "outputs": {"p_null": "pout"}, "checks": ["p_null < 1e-3"]},
        ]}


def test_flow_dc_chain_mzi():
    sch = _example("15_imbalanced_mzi_sweep")["schematic"]
    fr = _run(sch, _mzi_flow())
    assert fr["passed"], fr
    v = fr["vars"]
    # a null within the window, sub-sample accurate: parking on it leaves
    # far less than the 2.5 pm sweep grid would
    assert 1309.0 < v["lam_null"] < 1311.0
    assert v["contrast"] < -20 and v["p_null"] < 1e-3
    assert fr["origin"]["lam_null"] == "null" and fr["origin"]["dl_um"] == "vars"
    # Apply: the flow set + the last step's set, '*' resolved to instances
    design = {(d["inst"], d["param"]): d["value"] for d in fr["design"]}
    assert design[("WG2", "length_m")] == pytest.approx(314.6e-6)
    for inst in ("LAS1", "WG1", "WG2"):
        assert design[(inst, "wavelength_nm")] == pytest.approx(v["lam_null"])
    # the schematic itself is untouched
    assert sch["instances"]["WG2"]["settings"]["length_m"] == pytest.approx(
        314.6e-6)
    assert sch["instances"]["LAS1"]["settings"]["wavelength_nm"] == 1310.0


def test_flow_optimize_carries_forward_and_only():
    sch = _example("15_imbalanced_mzi_sweep")["schematic"]
    fl = _mzi_flow()
    # at 1310 nm the output falls monotonically from 0.89 mW (dl 214.3 um)
    # to ~0 (214.5 um): one crossing of 0.3 mW inside the box
    fl["vars"]["dl_um"] = 214.45
    fl["steps"] = [
        {"id": "op", "kind": "analysis", "title": "Output at 1310 nm",
         "analysis": {"mode": "dc"}, "outputs": {"p": "pout"}},
        {"id": "opt", "kind": "optimize", "title": "Hit 0.3 mW",
         "inner": ["op"], "params": [{"var": "dl_um", "min": 214.3,
                                      "max": 214.55}],
         "objective": "(p - 0.3)**2", "maximize": False,
         "constraints": ["p >= 0.25"], "iters": 24},
        {"id": "after", "kind": "analysis", "title": "Re-read",
         "analysis": {"mode": "dc"}, "outputs": {"p_after": "pout"},
         "checks": ["p_after > 0.28", "p_after < 0.32"]},
    ]
    fr = _run(sch, fl)
    assert fr["passed"], [s.get("checks") for s in fr["steps"]]
    opt = fr["steps"][1]
    assert opt["status"] == "ok" and len(opt["history"]) <= 24
    assert 214.3 <= fr["vars"]["dl_um"] <= 214.55
    assert fr["origin"]["dl_um"] == "opt"
    # the optimum carried into the next step
    assert fr["vars"]["p_after"] == pytest.approx(fr["vars"]["p"], rel=1e-9)
    # re-run one step from the prior variables: the earlier ones are skipped
    again = _run(sch, fl, only="after",
                 prior={"vars": fr["vars"], "overrides": fr["overrides"]})
    assert [s["status"] for s in again["steps"]] == ["skipped", "skipped", "ok"]
    assert again["vars"]["p_after"] == pytest.approx(fr["vars"]["p_after"])


def test_flow_optimize_bayes():
    """The same 0.3 mW target as above by Bayesian optimization: a min()
    objective split into terms plus a constraint slack, within budget."""
    pytest.importorskip("botorch", reason="optional 'bo' extra")
    sch = _example("15_imbalanced_mzi_sweep")["schematic"]
    fl = _mzi_flow()
    fl["vars"]["dl_um"] = 214.45
    fl["steps"] = [
        {"id": "op", "kind": "analysis", "title": "Output at 1310 nm",
         "analysis": {"mode": "dc"}, "outputs": {"p": "pout"}},
        {"id": "opt", "kind": "optimize", "title": "Hit 0.3 mW",
         "method": "bayes", "inner": ["op"],
         "params": [{"var": "dl_um", "min": 214.3, "max": 214.55}],
         "objective": "min(1 - abs(p - 0.3)/0.05, 1)", "maximize": True,
         "constraints": ["p >= 0.25"], "iters": 10},
        {"id": "after", "kind": "analysis", "title": "Re-read",
         "analysis": {"mode": "dc"}, "outputs": {"p_after": "pout"},
         "checks": ["p_after > 0.29", "p_after < 0.31"]},
    ]
    fr = _run(sch, fl)
    assert fr["passed"], [s.get("checks") for s in fr["steps"]]
    opt = fr["steps"][1]
    assert opt["method"] == "bayes" and len(opt["history"]) == 10
    assert opt["history"][0]["x"] == [214.45]        # the start design first
    # an unknown method is a step error, not a silent fallback
    fl["steps"][1]["method"] = "annealing"
    bad = _run(sch, fl)
    assert bad["steps"][1]["status"] == "failed"
    assert "annealing" in bad["steps"][1]["error"]


def test_flow_live_status():
    """The live record /api/progress carries while a flow runs: step states,
    each Optimize evaluation as it lands, and the log, echoed line by line."""
    from progress import PROGRESS

    sch = _example("15_imbalanced_mzi_sweep")["schematic"]
    fl = _mzi_flow()
    fl["steps"].insert(1, {
        "id": "opt", "kind": "optimize", "title": "Deepen the null",
        "inner": ["null"], "params": [{"var": "dl_um", "min": 214.0,
                                       "max": 215.0}],
        "objective": "contrast", "maximize": False, "iters": 6})
    seen = []    # (line, elapsed, live record at that moment)

    def echo(line, dt):
        seen.append((line, dt, PROGRESS.snapshot("tok").get("flow")))
        # the live record is only for the client that started the run
        assert "flow" not in PROGRESS.snapshot()
        assert "flow" not in PROGRESS.snapshot("other")

    PROGRESS.flow_echo = echo
    try:
        res = simulate.run({"schematic": sch, "run_token": "tok",
                            "analysis": {"mode": "flow", "flow": fl}})
    finally:
        PROGRESS.flow_echo = None
    fr = res["flow"]
    assert fr["passed"], fr
    lines = [ln for ln, _, _ in seen]
    assert lines == res["log"] and lines[0] == "flow: MZI null"
    assert lines[-1] == "flow: all checks pass"
    live = {ln: rec for ln, _, rec in seen}
    # entering step 2: step 1 is done with its outputs, step 3 still pending
    rec = live["[2] Deepen the null (optimize)"]
    assert [s["status"] for s in rec["steps"]] == ["ok", "running", "pending"]
    assert rec["steps"][0]["outputs"]["contrast"] < -20
    # each evaluation is on the record by the time its log line prints
    evals = [rec for ln, _, rec in seen if ln.startswith("  eval ")]
    assert 1 <= len(evals) <= 6
    for n, rec in enumerate(evals, 1):
        opt = rec["steps"][1]
        assert opt["eval"] == n and len(opt["history"]) == n
        assert opt["iters"] == 6 and opt["params"][0]["name"] == "dl_um"
        assert opt["history"][-1]["t_s"] >= 0
    final = seen[-1][2]
    assert [s["status"] for s in final["steps"]] == ["ok", "ok", "ok"]
    assert final["log_n"] == len(lines)
    # the record ends with the run
    assert "flow" not in PROGRESS.snapshot("tok")


def test_flow_errors():
    sch = _example("15_imbalanced_mzi_sweep")["schematic"]
    fl = _mzi_flow()
    dup = copy.deepcopy(fl)
    dup["steps"][1]["id"] = "null"
    res = simulate.run({"schematic": sch,
                        "analysis": {"mode": "flow", "flow": dup}})
    assert not res["ok"] and "unique" in res["error"]
    # a step error stops the flow; the run itself still reports per step
    bad = copy.deepcopy(fl)
    bad["steps"][0]["outputs"]["x0"] = "no_such_probe + 1"
    fr = _run(sch, bad)
    assert [s["status"] for s in fr["steps"]] == ["failed", "not run"]
    assert "no_such_probe" in fr["steps"][0]["error"] and not fr["passed"]
    # a spec without a comparison would always "pass": rejected up front
    spec = copy.deepcopy(fl)
    spec["steps"].append({"id": "ev", "kind": "evaluate", "inner": ["op"],
                          "probes": {"out": "pout"}, "fom": {"er_db": "-2"}})
    fr = _run(sch, spec)
    assert fr["steps"][2]["status"] == "failed"
    assert "spec" in fr["steps"][2]["error"]


# --- figures of merit ------------------------------------------------------------

def test_score_eye_figures_of_merit():
    pytest.importorskip("stateye", reason="optional 'eye' extra")
    import wavesrc

    ui = 1 / 53.125e9
    pat = {"mode": "pam4", "order": 13, "seed": 1, "ui": ui}
    nsym, sps = 800, 16
    lv = 0.1 + 0.3 * wavesrc._symbols(pat, nsym)          # 0.1 .. 0.4 mW
    t = np.arange(nsym * sps) * ui / sps
    v = lv[np.minimum((t / ui).astype(int), nsym - 1)]
    v = v + 1e-3 * np.random.default_rng(0).standard_normal(v.size)
    sc = flow.score_eye(t, v, pat, {"nx": 128, "ny": 512, "s_noise": 0.005})
    assert sc["format"] == "PAM4"
    assert sc["rlm"] == pytest.approx(1.0, abs=0.03)        # evenly spaced
    assert sc["er_db"] == pytest.approx(10 * np.log10(4), abs=0.3)
    fom = flow.fom_values(sc, p_in_mw=0.5)
    assert fom["rel_oma"] == pytest.approx(0.3 / 0.5, rel=0.05)
    assert fom["il_db"] == pytest.approx(10 * np.log10(0.5 / 0.4), abs=0.2)
    assert fom["oma_dbm"] == pytest.approx(10 * np.log10(0.3), abs=0.2)


def test_example_48_junction_rc_costs_tdecq():
    # example 48 drives the PN junctions through the driver's output
    # resistance plus their series resistance: at 106.25 GBd the junction RC
    # closes the eye. The same 300 um design with an ideal (0 Ohm) drive must
    # score clearly better -- the bandwidth limit example 47 leaves out.
    pytest.importorskip("stateye", reason="optional 'eye' extra")
    ex = _example("48_cmr_flow_106g")
    fl = ex["flow"]
    assert [s["id"] for s in fl["steps"]] == ["res", "eye", "opt", "eval"]
    out = {}
    for tag, extra in (("rc", {}), ("ideal", {"r_drv_ohm": 0.0,
                                              "rs_ohm_mm": 1e-6})):
        knobs = {**fl["vars"], **extra}
        fr = _run(ex["schematic"], fl, only="res",
                  prior={"vars": knobs, "overrides": {}})
        assert fr["steps"][0]["status"] == "ok", fr["steps"][0]
        knobs["lam_res"] = fr["vars"]["lam_res"]
        fr = _run(ex["schematic"], fl, only="eye",
                  prior={"vars": knobs, "overrides": {}})
        assert fr["steps"][1]["status"] == "ok", fr["steps"][1]
        out[tag] = fr["vars"]
    assert out["rc"]["lam_res"] == pytest.approx(out["ideal"]["lam_res"])
    assert out["rc"]["tdecq_db"] > out["ideal"]["tdecq_db"] + 1.0
    assert out["rc"]["rlm"] < out["ideal"]["rlm"]


def test_example_49_real_transit_and_optimizer_knobs():
    # example 49 closes its ring with delayed (real-transit) parts through a
    # 10 um, 0.3 dB/cm delay line, drives 30 Ohm electrodes through 30 Ohm,
    # and the optimizer owns DC1 and the TX FFE taps: the k1 variable must
    # reach DC1 (the resonance notch moves with it)
    ex = _example("49_cmr_flow_106g_tw")
    inst, fl = ex["schematic"]["instances"], ex["flow"]
    for name in ("PN_A", "PN_B", "WG_A", "WG_B", "WG_R1", "WG_R2"):
        assert inst[name]["settings"]["transit"] == "delayed", name
    for name in ("WG_R1", "WG_R2"):
        assert inst[name]["settings"]["loss_dB_cm"] == 0.3
    assert fl["vars"]["ring_um"] == 10.0
    assert fl["vars"]["r_drv_ohm"] == fl["vars"]["z0_ohm"] == 30.0
    assert fl["set"]["PRBS.ffe_pre"] == "ffe_pre"
    assert fl["set"]["PRBS.ffe_post"] == "ffe_post"
    opt = next(s for s in fl["steps"] if s["id"] == "opt")
    knobs = {p["var"] for p in opt["params"]}
    assert {"k1", "ffe_pre", "ffe_post"} <= knobs
    assert not {"k2", "z0_ohm", "ring_um"} & knobs
    notch = {}
    for k1 in (0.5, 0.35):
        fr = _run(ex["schematic"], fl, only="res",
                  prior={"vars": {**fl["vars"], "k1": k1}, "overrides": {}})
        assert fr["steps"][0]["status"] == "ok", fr["steps"][0]
        notch[k1] = fr["vars"]["notch_db"]
    assert abs(notch[0.5] - notch[0.35]) > 0.3


def test_dc_sweep_warm_start_matches_a_cold_start():
    # examples 48/49's resonance steps start every sweep point from the
    # first point's operating point (far fewer Newton iterations on a big
    # circuit); on these single-solution circuits that is the same answer as
    # starting each point from zero
    ex = _example("48_cmr_flow_106g")
    fl = ex["flow"]
    step = next(s for s in fl["steps"] if s["id"] == "res")
    assert step["analysis"].get("warm_start") is True
    sch = flow._prepare(ex["schematic"], fl, {}, step.get("set"),
                        {k: float(v) for k, v in fl["vars"].items()})
    traces = {}
    for warm in (False, True):
        res = simulate.run({"schematic": sch, "analysis": {
            **step["analysis"], "warm_start": warm}})
        assert res["ok"], res.get("error")
        traces[warm] = {t["name"]: np.asarray(t["values"])
                        for t in res["traces"]}
    for name, cold in traces[False].items():
        np.testing.assert_allclose(traces[True][name], cold,
                                   rtol=1e-9, atol=1e-12)


def test_tia_receiver_measurements():
    """Exercise the saved flow's noise-to-ADC mapping across trials without a PDK."""
    doc = _example("57_sky130_tia_rx")
    sch, spec = doc["schematic"], doc["flow"]
    ac, noise, eye = spec["steps"][:3]
    variables = dict(spec["vars"])
    response = {"x": [3e8, 1e10], "traces": [
        {"probe": "out_rx", "values": [57, 57 - 10 * math.log10(2)]}]}
    measured = flow._outputs(ac, response, sch, variables, spec)
    assert measured == pytest.approx({"zt_db": 57, "peak_db": 0, "bw_ghz": 10})
    for rms in (1e-3, 2e-3):
        result = {"scalars": [{"name": "vn_rms", "value": rms}]}
        variables.update(flow._outputs(noise, result, sch, variables, spec))
        trial = flow._prepare(sch, spec, {}, eye["set"], variables)
        assert trial["instances"]["ADC1"]["settings"]["noise_rms"] == rms
    result = {"link": {"snr_db": 12, "qfit": {"ok": True, "q": [4], "ber_est": 0}}}
    assert flow._outputs(eye, result, sch, variables, spec) == {
        "snr_db": 12, "log_ber": -300}


def test_apply_broadcast_multiplicity():
    sch = _example("57_sky130_tia_rx")["schematic"]
    simulate._patch_point(sch, "*", "m", 3.5)
    updated = {k for k, v in sch["instances"].items() if v["settings"].get("m") == 3.5}
    assert {"MN1", "MP1"} <= updated == set(flow._expand(sch, "*", "m"))
