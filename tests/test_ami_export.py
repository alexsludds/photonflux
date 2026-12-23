"""Schematics exported as IBIS-AMI models (``photonflux.ami_export``,
``webapp/amiexport.py``), run through photonflux's own IBIS-AMI side."""
import base64
import io
import json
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

from photonflux import ami_export, ibisami, native  # noqa: E402

pytestmark = pytest.mark.skipif(native.compiler() is None, reason="no C compiler")

HERE = ibisami.host_platform().tag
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
    ({"params": [{"instance": "LAS1", "param": "colour"}]}, "no parameter LAS1.colour")])
def test_mistakes_are_named(change, message):
    sch, analysis = _doc("10")
    res = amiexport.run({"schematic": sch, "analysis": analysis, "export": {
        "name": "x", "input": "PAT1", "output": "vout", "platforms": [HERE], **change}})
    assert not res["ok"] and message in res["error"]


def test_targets_name_this_machine_first():
    assert ami_export.targets()[0] == HERE
