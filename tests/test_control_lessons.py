"""Loop gain from series injection, and the numbers the control lessons quote."""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

WEBAPP = Path(__file__).resolve().parent.parent / "webapp"
FOLLOWER, PID = "62_opamp_phase_margin", "63_pid_rc_plant"
LESSONS = {"phase-margin": FOLLOWER, "pid-control": PID}
BODE = {"mode": "ac", "f_start": 1e3, "f_stop": 1e8, "points": 401}
STEP = {"mode": "transient", "solver": "bdf2", "t_stop": 3e-5, "points": 2000,
        "dtmax": 5e-8}


@pytest.fixture(scope="module")
def sim():
    import sys
    sys.path.insert(0, str(WEBAPP))
    import simulate
    return simulate


def load(path):
    return json.loads((WEBAPP / path).read_text())


def run(sim, example, analysis, **settings):
    sch = load(f"examples/{example}.json")["schematic"]
    apply(sch, {k.replace("__", "."): v for k, v in settings.items()})
    res = sim.run({"schematic": sch, "analysis": analysis})
    assert res["ok"], res.get("error")
    return res


def apply(sch, settings):
    for key, value in settings.items():
        inst, param = key.split(".")
        assert param in sch["instances"][inst]["settings"], key
        sch["instances"][inst]["settings"][param] = value


def margins(sim, example, **settings):
    res = run(sim, example, BODE, **settings)
    return {s["name"]: s["value"] for s in res.get("scalars", [])}


def vout(res):
    return np.array(next(t for t in res["traces"] if t["name"] == "vout")["values"])


def controller(kp, ti=None, td=0.0):
    return {"RP__R": kp * 1e4, "RI__R": ti * 1e4 if ti else 1e9,
            "RD__R": td * 1e4 or 0.01}


@pytest.mark.parametrize("c_load", [1e-10, 1e-9, 1e-8])
def test_follower_margin_matches_two_pole_formula(sim, c_load):
    k = 2 * math.pi * 1e6 * 100.01 * c_load
    u = math.sqrt((math.sqrt(1 + 4 * k * k) - 1) / 2)
    m = margins(sim, FOLLOWER, CL__C=c_load)
    assert m["pm_L"] == pytest.approx(90 - math.degrees(math.atan(u)), abs=0.1)
    assert "gm_L" not in m          # two poles never reach -180 deg


@pytest.mark.parametrize("kp", [2, 4, 8, 12])
def test_proportional_margins_match_three_equal_poles(sim, kp):
    m = margins(sim, PID, **controller(kp))
    pm = 180 - 3 * math.degrees(math.atan(math.sqrt(kp ** (2 / 3) - 1)))
    assert m["pm_L"] == pytest.approx(pm, abs=0.1)
    assert m["gm_L"] == pytest.approx(20 * math.log10(8 / kp), abs=0.05)


def test_no_crossover_reports_no_phase_margin(sim):
    m = margins(sim, PID, **controller(0.5))
    assert "pm_L" not in m and m["gm_L"] > 0


def test_loop_source_on_ground_is_rejected(sim):
    sch = {"instances": {"V": {"type": "vdc", "settings": {"V": 0.0}},
                         "R": {"type": "resistor", "settings": {"R": 1e3}},
                         "G": {"type": "ground", "settings": {}}},
           "wires": [["V,p1", "R,p1"], ["R,p2", "G,p1"], ["V,p2", "G,p1"]],
           "probes": [{"name": "in_L", "at": "V,p1"}, {"name": "out_L", "at": "V,p2"}]}
    res = sim.run({"schematic": sch, "analysis": BODE})
    assert not res["ok"] and "ground" in res["error"]


@pytest.mark.parametrize("settings, pm, peak", [
    ((2, 2), 47, 1.16), ((2, 1), 27, 1.44), ((4,), 27, 1.23), ((4, None, 2), 48, 1.05),
    ((4, None, 8), 38, 1.15), ((3, 1.2, 2.5), 61, 1.03), ((4.8, 0.378, 2.177), 28, 1.46),
    ((3, 1), 22, 1.46)])
def test_pid_lesson_numbers(sim, settings, pm, peak):
    s = controller(*settings)
    assert margins(sim, PID, **s)["pm_L"] == pytest.approx(pm, abs=0.7)
    assert vout(run(sim, PID, STEP, **s)).max() == pytest.approx(peak, abs=0.012)


@pytest.mark.parametrize("riso, pm, peak", [(0.01, 23, 1.53), (50, 67, 1.06), (200, 88, 1.0)])
def test_isolation_resistor_numbers(sim, riso, pm, peak):
    s = {"CL__C": 1e-8, "RISO__R": riso}
    assert margins(sim, FOLLOWER, **s)["pm_L"] == pytest.approx(pm, abs=0.7)
    assert vout(run(sim, FOLLOWER, STEP, **s)).max() == pytest.approx(peak, abs=0.01)


def test_derivative_challenge_has_a_window(sim):
    """Too little and too much both miss: the slider's ends must fail."""
    td = [0.1, 1, 2, 3, 5, 10]
    ok = [margins(sim, PID, **controller(3, 1, t))["pm_L"] >= 60 for t in td]
    assert ok == [False, False, False, True, False, False]


def test_disturbance_dip(sim):
    long = {**STEP, "t_stop": 6e-5, "points": 3000}
    v = vout(run(sim, PID, long, **controller(3, 1.2, 2.5), VD__V=-0.5))
    assert v[1600:].min() == pytest.approx(0.88, abs=0.01)
    assert v[-1] == pytest.approx(1.0, abs=2e-3)
    v = vout(run(sim, PID, long, **controller(2), VD__V=-0.5))
    assert v[-1] == pytest.approx(0.5, abs=2e-3)


@pytest.mark.parametrize("lesson", LESSONS)
def test_every_lesson_run_works(sim, lesson):
    """Play each slide: its settings exist and all of its runs succeed."""
    doc = load(f"static/tutorials/{lesson}.json")
    meta = load("static/tutorials/index.json")["lessons"][lesson]
    assert meta["slides"] == len(doc["slides"]) and meta["example"] == doc["example"]
    base = load(f"examples/{doc['example']}.json")
    sch, analysis = base["schematic"], base["analysis"]
    refs = re.compile(r"\b([A-Z]\w*)\.([A-Za-z_]\w*)")
    for slide in doc["slides"]:
        assert set(slide.get("focus", {})) <= set(sch["instances"])
        exprs = [k["param"] for k in slide.get("knobs", [])]
        if plot := slide.get("plot"):
            exprs += [plot["expr"], plot["marker"], *plot.get("vars", {}).values()]
        for inst, param in refs.findall(" ".join(exprs)):
            assert param in sch["instances"][inst]["settings"], (inst, param)
        enter = slide.get("enter", {})
        apply(sch, enter.get("set", {}))
        analysis = enter.get("analysis", analysis)
        for op in [enter, *slide.get("actions", [])]:
            if not op.get("run"):
                continue
            trial = copy.deepcopy(sch)
            apply(trial, op.get("set", {}))
            res = sim.run({"schematic": trial, "analysis": op.get("analysis", analysis)})
            assert res["ok"], (slide["title"], op, res.get("error"))
            assert res["traces"]
