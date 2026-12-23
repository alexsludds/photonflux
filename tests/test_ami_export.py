"""Schematics exported as IBIS-AMI models (``photonflux.ami_export``,
``webapp/amiexport.py``), run through photonflux's own IBIS-AMI side."""
import base64
import ctypes
import io
import json
import locale
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import amiexport  # noqa: E402
import simulate  # noqa: E402
from progress import PROGRESS  # noqa: E402

from photonflux import ami_export, ibisami, native  # noqa: E402

pytestmark = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")

HERE = ibisami.host_platform().tag
AN = {"mode": "transient", "t_stop": 1e-8}
UI = 100e-12
TS = UI / 32


def _doc(prefix):
    path = next((ROOT / "webapp" / "examples").glob(f"{prefix}*.json"))
    doc = json.loads(path.read_text())
    return simulate.with_global_ui(doc["schematic"]), doc["analysis"]


@pytest.fixture(scope="module")
def mzm_link(tmp_path_factory):
    """Example 10, an MZM link, as a redriver with the laser's power to turn."""
    sch, analysis = _doc("10")
    return amiexport.export(sch, analysis, {
        "name": "mzm_link", "input": "PAT1", "output": "vout", "kind": "redriver",
        "platforms": [HERE], "params": [{"instance": "LAS1", "param": "power"}]},
        tmp_path_factory.mktemp("mzm"))


def _load(done, **params):
    entry, = [e for e in ibisami._ibis_entries(done.ibs, "vendor") if e.runs_here]
    model = entry.load()
    model.params.update(params)
    return model


def _raw(done):
    """The library itself, with the types of its functions."""
    lib = ctypes.CDLL(str(done.libraries[HERE]))
    lib.AMI_Init.argtypes = ([ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_double,
                              ctypes.c_double, ctypes.c_char_p] + [ctypes.c_void_p] * 3)
    lib.AMI_GetWave.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_void_p] * 3
    lib.AMI_Close.argtypes = [ctypes.c_void_p]
    return lib


def _flat(n=1024):
    h = np.zeros(n)
    h[0] = 1.0 / TS
    return h


def test_model_reproduces_the_schematic(mzm_link):
    done, report = mzm_link
    assert report["check"]["relative"] < 0.005 and not report["inverted"]
    assert report["check"]["levels"]["out_high"] > 0.1
    assert "Checked over 400 UI" in (done.folder / "README.txt").read_text()


def test_files_parse_as_ibis(mzm_link):
    from pyibisami.ibis.parser import parse_ibis_file

    done, _ = mzm_link
    _status, ibis = parse_ibis_file(done.ibs.read_text())
    assert set(ibis["models"]) == {"mzm_link", "mzm_link_out"}
    files = [f for _p, f in ibis["models"]["mzm_link"].executables]
    assert ["mzm_link-linux-x86_64.so", "mzm_link.ami"] in [list(f) for f in files]
    with _load(done) as model:
        assert model.kind == "rx" and model.getwave_exists and model.init_returns_impulse
        assert {"LAS1_power", "in_gain", "out_gain", "Modulation"} <= {r["name"].split(".")[-1] for r in model.params.rows()} | {"Modulation"}
        assert "Modulation" in model.params


def test_linear_model_agrees_with_the_waveform(mzm_link):
    """A channel with 26 dB of loss leaves the modulator in its linear range."""
    done, _ = mzm_link
    data = np.repeat(np.random.default_rng(0).integers(0, 2, 200) - 0.5, 32)
    with _load(done) as model:
        first = model.init(0.05 * _flat(), TS, UI)
        wave = model.getwave(0.05 * data).wave
    pulse = np.ravel(first.impulse) * TS
    # (the waveform starts settled at its first value)
    linear = np.convolve(data - data[0], pulse)[:len(data)] + data[0] * pulse.sum()
    np.testing.assert_allclose(linear, wave, atol=2e-3 * np.abs(wave).max())


def test_parameters_reach_the_circuit(mzm_link):
    done, _ = mzm_link
    levels = []
    for power in (0.005, 0.0025):
        with _load(done, LAS1_power=power) as model:
            levels.append(model.init(_flat(), TS, UI).params_out["out_high"])
    assert levels[1] == pytest.approx(levels[0] / 2, rel=1e-3)
    with pytest.raises(ValueError):
        _load(done, LAS1_power=1.0)          # outside the range it was given


def test_blocks_of_any_size_give_the_same_waveform(mzm_link):
    done, _ = mzm_link
    data = np.repeat(np.random.default_rng(0).integers(0, 2, 60) - 0.5, 32)
    waves = []
    for bits in (60, 7):
        with _load(done) as model:
            model.init(_flat(), TS, UI)
            waves.append(model.getwave(data, block_bits=bits).wave)
    np.testing.assert_array_equal(*waves)


def test_channel_delay_only_shifts_the_impulse_response(mzm_link):
    """The nonlinear correction is taken where the channel's response is."""
    done, _ = mzm_link
    pulses = []
    for delay in (0, 60, 720):
        h = np.zeros(32 * 900)
        h[32 * delay] = 1.0 / TS
        with _load(done) as model:
            h = np.ravel(model.init(h, TS, UI).impulse)
        assert np.isfinite(h).all()
        pulses.append(np.convolve(h[32 * delay:][:32 * 40], np.ones(32))[:32 * 40] * TS)
    for pulse in pulses[1:]:
        np.testing.assert_allclose(pulse, pulses[0], atol=2e-3 * np.abs(pulses[0]).max())


def test_numbers_do_not_follow_the_locale(mzm_link):
    """A tool that runs in German writes 0.5 as 0,5, but not in an AMI string."""
    done, _ = mzm_link
    before = locale.setlocale(locale.LC_NUMERIC)
    try:
        locale.setlocale(locale.LC_NUMERIC, "de_DE.UTF-8")
    except locale.Error:
        pytest.skip("no German locale")
    try:
        with _load(done, LAS1_power=0.0025) as model:
            level = model.init(_flat(), TS, UI).params_out["out_high"]
    finally:
        locale.setlocale(locale.LC_NUMERIC, before)
    with _load(done, LAS1_power=0.0025) as model:
        assert level == model.init(_flat(), TS, UI).params_out["out_high"] != 0.0


def test_numbers_in_every_form(tmp_path):
    """Large values reach the model with an exponent: 1e+06."""
    sch = _divider()
    for name in ("R1", "R2"):
        sch["instances"][name]["settings"]["R"] = 1e6
    done, _ = amiexport.export(simulate.with_global_ui(sch), AN, {
        "name": "m", "input": "V1", "output": "vout", "platforms": [HERE],
        "params": [{"instance": "R2", "param": "R", "min": 1.0, "max": 1e7}]}, tmp_path)
    init = _raw(done).AMI_Init
    for text in ("1000000", "1e6", "1E+06", "1.5e+6", "150e4", "0.0002e10", "2.5e-1e", "3000000e-6"):
        out, memory, message = (ctypes.c_char_p(), ctypes.c_void_p(), ctypes.c_char_p())
        assert init(None, 0, 0, TS, UI, f"(m (R2_R {text}))".encode(), ctypes.byref(out),
                    ctypes.byref(memory), ctypes.byref(message)) == 1, message.value
        r = float(text.rstrip("e"))
        high = float(re.search(rb"out_high ([^)]+)\)", out.value)[1])
        assert high == pytest.approx(0.5 * r / (r + 1e6), rel=2e-5), text
        _raw(done).AMI_Close(memory)


def test_a_failed_start_does_not_run(mzm_link):
    lib = _raw(mzm_link[0])
    out, memory, message = (ctypes.c_void_p() for _ in range(3))
    wave = np.ones(64)
    assert lib.AMI_Init(None, 0, 0, 0.0, UI, b"(mzm_link)", ctypes.byref(out),
                        ctypes.byref(memory), ctypes.byref(message)) == 0
    assert b"sample interval" in ctypes.string_at(message.value)
    assert lib.AMI_GetWave(wave.ctypes.data, 64, None, ctypes.byref(out), memory) == 0
    lib.AMI_Close(memory)


def test_output_half_of_a_redriver_passes_its_input_on(mzm_link):
    done, _ = mzm_link
    model = ibisami.AmiModel(done.libraries[HERE], done.folder / "mzm_link_out.ami", kind="tx")
    data = np.linspace(-0.3, 0.4, 640)
    with model:
        np.testing.assert_array_equal(np.ravel(model.init(_flat(), TS, UI).impulse), _flat())
        np.testing.assert_array_equal(model.getwave(data).wave, data)


def test_sources_compile_on_their_own(mzm_link, tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("no cc")
    src = sorted((mzm_link[0].folder / "src").glob("*.c"))
    subprocess.run([cc, "-std=gnu11", "-O1", "-shared", "-fPIC", *map(str, src),
                    "-o", str(tmp_path / "m.so"), "-lm"], check=True)


def test_exporting_again_leaves_a_library_in_use_alone(mzm_link, tmp_path):
    """macOS kills a process whose loaded library is overwritten."""
    done, _ = mzm_link
    lib = tmp_path / "model-x.so"
    lib.write_bytes(b"in use")
    held = lib.open("rb")
    ami_export._build(done.folder / "src", HERE, lib)
    assert held.read() == b"in use" and lib.stat().st_size > 1000


def test_inverting_link_is_turned_back(tmp_path):
    """Example 17's fiber link inverts; the model's output rises with its input."""
    sch, analysis = _doc("17")
    _done, report = amiexport.export(sch, analysis, {
        "name": "inv", "input": "PAT1", "output": "vout", "platforms": [HERE]}, tmp_path)
    assert report["inverted"]
    levels = report["check"]["levels"]
    assert levels["out_high"] > 0 > levels["out_low"]
    assert report["check"]["relative"] < 0.005


def test_other_channels_keep_their_patterns(tmp_path, monkeypatch):
    """One channel of a WDM link with an SOA: the carriers beat and the other
    channels' data runs on, so nothing ever stands still."""
    monkeypatch.setattr(amiexport, "CHECK_UI", 60)
    monkeypatch.setattr(amiexport, "STEP_UI", 20)
    sch, analysis = _doc("43")
    spec = {"name": "wdm", "input": "PAT3", "output": "vout3", "platforms": [HERE]}
    _done, report = amiexport.export(sch, analysis, spec, tmp_path)
    assert report["check"]["relative"] < 0.01
    assert report["check"]["levels"]["out_high"] == pytest.approx(0.12, abs=0.03)
    with pytest.raises(simulate.NetlistError, match="follows other sources"):
        amiexport.export(sch, analysis, {**spec, "input": "PAT1"}, tmp_path)


def _divider(**instances):
    """V1 into two resistors, the output between them."""
    return {"instances": {"V1": {"type": "vdc", "settings": {"V": 1.0}},
                          "R1": {"type": "resistor", "settings": {"R": 50.0}},
                          "R2": {"type": "resistor", "settings": {"R": 50.0}},
                          "G": {"type": "ground"}, **instances},
            "wires": [["V1,p1", "R1,p1"], ["V1,p2", "G,p1"], ["R1,p2", "R2,p1"],
                      ["R2,p2", "G,p1"]],
            "probes": [{"name": "vout", "at": "R2,p1"}]}


def _request(sch, **change):
    return amiexport.run({"schematic": sch, "analysis": AN, "export": {
        "name": "m", "input": "V1", "output": "vout", "platforms": [HERE], **change}})


def test_parameter_names_stay_apart(tmp_path):
    """A driver called "out" has a gain, and so has the model's output."""
    sch = _divider(out={"type": "mod_driver", "settings": {"gain": 2.0}},
                   RN={"type": "resistor", "settings": {"R": 50.0}})
    sch["wires"] = [["V1,p1", "out,inp"], ["V1,p2", "G,p1"], ["out,outp", "R1,p1"],
                    ["R1,p2", "R2,p1"], ["R2,p2", "G,p1"], ["out,outn", "RN,p1"],
                    ["RN,p2", "G,p1"]]
    done, _ = amiexport.export(simulate.with_global_ui(sch), AN, {
        "name": "m", "input": "V1", "output": "vout", "platforms": [HERE],
        "params": [{"instance": "out", "param": "gain"}]}, tmp_path)
    levels = []
    for change in ({}, {"out_gain": 2.0}, {"out_gain_2": 1.0}):
        with _load(done, **change) as model:
            levels.append(model.init(_flat(), TS, UI).params_out["out_high"])
    assert levels[1] == pytest.approx(2.0 * levels[0])
    assert levels[2] < 0.8 * levels[0]
    for name in ("out_gain", "Rx_R"):
        knob = ami_export.Knob(name, "x", 1.0, 0.0, 2.0)
        with pytest.raises(ValueError, match=name):
            ami_export.export(None, tmp_path, name="m", source="V1", mid=0.0, swing=1.0,
                              output={}, dt=1e-12, start=None, knobs=[knob])


def test_another_source_is_not_part_of_the_response(tmp_path):
    """A sine as large as the signal leaves the linear model alone."""
    pulses = []
    for level in (0.0, 0.5):
        sch = _divider(V2={"type": "vsin", "settings": {"V": level, "freq": 3.1e8}},
                       R3={"type": "resistor", "settings": {"R": 50.0}})
        sch["wires"] += [["V2,p1", "R3,p1"], ["V2,p2", "G,p1"], ["R3,p2", "R2,p1"]]
        done, _ = amiexport.export(
            simulate.with_global_ui(sch), AN,
            {"name": "m", "input": "V1", "output": "vout", "platforms": [HERE]},
            tmp_path / str(level))
        with _load(done) as model:
            pulses.append(np.ravel(model.init(_flat(), TS, UI).impulse))
    np.testing.assert_allclose(*pulses, atol=5e-3 * np.abs(pulses[0]).max())


def test_probe_on_the_pin_of_a_subcircuit():
    sch = _divider(X1={"type": "half", "settings": {}})
    del sch["instances"]["R1"]
    sch["wires"] = [["V1,p1", "X1,a"], ["V1,p2", "G,p1"], ["X1,b", "R2,p1"], ["R2,p2", "G,p1"]]
    sch["probes"][0]["at"] = "X1,b"
    sch["subcircuits"] = {"half": {"params": [], "schematic": {
        "instances": {"A": {"type": "port", "settings": {"name": "a", "domain": "electrical"}},
                      "B": {"type": "port", "settings": {"name": "b", "domain": "electrical"}},
                      "R": {"type": "resistor", "settings": {"R": 50.0}}},
        "wires": [["A,p", "R,p1"], ["R,p2", "B,p"]], "probes": []}}}
    assert amiexport.offer({"schematic": sch})["outputs"] == ["vout"]
    assert _request(sch)["check"]["relative"] < 1e-6


def test_a_grounded_second_output():
    sch = _divider()
    sch["probes"].append({"name": "zero", "at": "G,p1"})
    one, two = (_request(sch, **more) for more in ({}, {"output_n": "zero"}))
    assert two["ok"], two
    assert two["inverted"] is False and two["check"]["levels"] == one["check"]["levels"]


def test_subcircuits_that_never_end(tmp_path, capsys):
    from photonflux import cli

    def sheet(**parts):
        return {"params": [], "schematic": {"instances": {
            name: {"type": kind, "settings": {}} for name, kind in parts.items()},
            "wires": [], "probes": []}}

    sch = _divider(X1={"type": "s0", "settings": {}})
    sch["subcircuits"] = {f"s{k}": sheet(**{f"X{i}": f"s{k + 1}" for i in range(9)})
                          for k in range(9)} | {"s9": sheet(R="resistor")}
    res = amiexport.offer({"schematic": sch})
    assert not res["ok"] and "parts" in res["error"]

    sch["subcircuits"] = {"s0": sheet(Y="s0")}
    assert "instantiates itself" in amiexport.offer({"schematic": sch})["error"]
    (tmp_path / "loop.json").write_text(json.dumps({"schematic": sch, "analysis": AN}))
    assert cli.main(["ami", "export", str(tmp_path / "loop.json")]) == 1
    assert "instantiates itself" in capsys.readouterr().err


def test_stopping_an_export(monkeypatch):
    """The Stop button works during an export, and the next one runs."""
    step = amiexport._time_step

    def stopped(*args):
        PROGRESS.request_cancel()
        return step(*args)

    monkeypatch.setattr(amiexport, "_time_step", stopped)
    res = _request(_divider())
    assert not res["ok"] and res["cancelled"]
    assert not PROGRESS.cancelled            # nor does it stop what is no request
    monkeypatch.undo()
    assert _request(_divider())["ok"] and not PROGRESS.snapshot()["active"]


def test_whatever_goes_wrong_is_an_answer(monkeypatch):
    loop = _divider(V2={"type": "vdc", "settings": {"V": 2.0}})
    loop["wires"] += [["V1,p1", "V2,p1"], ["V2,p2", "G,p1"]]
    assert _request(loop)["ok"] is False
    assert amiexport.offer({"schematic": {"instances": {"a": None}}})["ok"] is False
    monkeypatch.setattr(amiexport, "_step_response", lambda *a: 1 / 0)
    res = _request(_divider())
    assert not res["ok"] and "ZeroDivisionError" in res["error"]


def test_web_request_returns_a_zip():
    sch, analysis = _doc("13")
    offer = amiexport.offer({"schematic": sch})
    assert offer["ok"] and "PAT1" in offer["sources"] and "vout" in offer["outputs"]
    assert any(p["instance"] == "PAT1" for p in offer["params"]) is False
    res = amiexport.run({"schematic": sch, "analysis": analysis, "export": {
        "name": "ctle", "input": "PAT1", "output": "vout", "platforms": [HERE]}})
    assert res["ok"], res
    names = zipfile.ZipFile(io.BytesIO(base64.b64decode(res["zip"]))).namelist()
    assert {"ctle/ctle.ibs", "ctle/ctle.ami", "ctle/README.txt", "ctle/src/core.c"} <= set(names)


@pytest.mark.parametrize("change, message", [
    ({"input": "LAS1"}, "voltage source"), ({"output": "nothing"}, "electrical probe"),
    ({"name": "2 bad"}, "model name"), ({"kind": "both"}, "kind is one of"),
    ({"params": [{"instance": "LAS1", "param": "colour"}]}, "no parameter LAS1.colour"),
    ({"params": [{"instance": "LAS1", "param": "power"}] * 2}, "listed twice"),
    ({"params": [1]}, "params"), ({"ui": -1e-10}, "unit interval"),
    ({"platforms": ["../../x"]}, "unknown platform")])
def test_mistakes_are_named(change, message):
    sch, analysis = _doc("10")
    res = amiexport.run({"schematic": sch, "analysis": analysis, "export": {
        "name": "x", "input": "PAT1", "output": "vout", "platforms": [HERE], **change}})
    assert not res["ok"] and message in res["error"]


def test_targets_name_this_machine_first():
    assert ami_export.targets()[0] == HERE
