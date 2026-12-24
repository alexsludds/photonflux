"""Schematic to layout and back (``photonflux.layout``)."""
import base64
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gdsfactory")

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "webapp"), str(ROOT)]

import layouts  # noqa: E402

from photonflux import layout  # noqa: E402
from photonflux.layout import LayoutError, cells, tech  # noqa: E402

CORE, M3 = tech.CORE, tech.METALS["M3"]


def _example(prefix):
    path = next((ROOT / "webapp" / "examples").glob(f"{prefix}_*.json"))
    return json.loads(path.read_text())["schematic"]


@pytest.fixture(scope="module")
def made():
    """Layouts of examples, each drawn once: {prefix: (schematic, chip, gds, found)}. What
    is read back has to be what was drawn, whatever else a test looks at."""
    done = {}

    def make(prefix):
        if prefix not in done:
            sch = _example(prefix)
            chip = layout.read(sch)
            gds, plan = layout.make(sch, layouts.positions(sch))
            found = layout.extract(gds, chip)
            for x in found.lights:
                drawn = [plan.drawn[p.name] for p in chip.paths if {p.a, p.b} == {x.a, x.b}]
                assert drawn == [pytest.approx(x.length, abs=0.004)], (prefix, x)
            done[prefix] = sch, chip, gds, found
        return done[prefix]
    return make


def _edited(gds, edit):
    """The layout after ``edit(layout, top cell)``, as somebody would in KLayout."""
    import klayout.db as kdb

    lay = kdb.Layout()
    lay.read_bytes(gds, kdb.LoadLayoutOptions())
    edit(lay, lay.top_cell())
    options = kdb.SaveLayoutOptions()
    options.format = "GDS2"
    return lay.write_bytes(options)


def _box(x0, y0, x1, y1):
    import klayout.db as kdb

    return kdb.DBox(x0, y0, x1, y1)


def _device(found, name):
    return found.devices[name].params


def _length(found, a, b):
    return next(x.length for x in found.lights if {x.a, x.b} == {a, b})


# -- devices -----------------------------------------------------------------

@pytest.mark.parametrize("band", [tech.O_BAND, tech.C_BAND], ids=lambda b: b.name)
@pytest.mark.parametrize("kind, settings", [
    ("dir_coupler", {"coupling": 0.5}), ("dir_coupler", {"coupling": 0.088}),
    ("splitter", {"split_ratio": 0.7}), ("ring_mod", {"radius_um": 7.5, "kappa2": 0.1}),
    ("ring_nl", {"radius_um": 10.0, "kappa2": 0.0006}),
    ("ring_comb", {"radius_um": 20.0, "kappa2_in": 0.05, "kappa2_drop": 0.03}),
    ("pn_phase_shifter", {"length_m": 3e-4}), ("mzm_tw", {"len_mm": 1.5})])
def test_a_device_measures_as_it_was_meant(kind, settings, band):
    import gdsfactory as gf

    tech.pdk()
    gf.clear_cache()
    got = cells.draw("D1", kind, settings, band).measured
    assert not got.notes
    want = {"split_ratio": ("coupling", lambda v: 1 - v), "length_m": ("length_um", lambda v: v * 1e6),
            "len_mm": ("length_um", lambda v: v * 1e3)}
    for key, value in settings.items():
        name, scale = want.get(key, (key, lambda v: v))
        assert got.params[name] == pytest.approx(scale(value), rel=0.06 if value < 0.001 else 0.02)


def test_coupling_follows_the_mode_solver():
    """The gap's index differences that the fits of tech.py were made from."""
    for band, points in ((tech.C_BAND, {0.1: 0.05406, 0.2: 0.02092, 0.4: 0.00365}),
                         (tech.O_BAND, {0.1: 0.03641, 0.2: 0.01128, 0.4: 0.00123})):
        for gap, split in points.items():
            assert float(band.kappa(gap)) == pytest.approx(math.pi * split / band.wavelength, rel=0.015)


# -- lengths -------------------------------------------------------------------

def test_arms_keep_their_difference(made):
    _, _, _, found = made("15")
    long, short = (_length(found, f"SPL1.p{k}", f"CMB1.p{k}") for k in (3, 2))
    assert long - short == pytest.approx(214.6, abs=0.004)
    assert not found.problems


@pytest.mark.parametrize("prefix, ways, round_trip", [
    ("32", [("CPL.p2", "CPL.p4")], 199.775), ("16", [("CPL1.p2", "CPL2.p1"), ("CPL1.p4", "CPL2.p3")], 200.0)])
def test_a_ring_keeps_its_round_trip(made, prefix, ways, round_trip):
    _, _, _, found = made(prefix)
    assert sum(_length(found, *w) for w in ways) == pytest.approx(round_trip, abs=0.004)


def test_a_ring_that_cannot_be_so_short_says_so(made):
    """Its arms stay matched all the same: 20.24 against 20 um."""
    sch, chip, _, found = made("48")
    arms = [_length(found, "DC1.p3", "PN_A.p1") + _length(found, "PN_A.p2", "DC2.p1"),
            _length(found, "DC1.p4", "PN_B.p1") + _length(found, "PN_B.p2", "DC2.p2")]
    assert arms[0] - arms[1] == pytest.approx(0.2402, abs=0.004)
    note, = layout.report(chip, found)["notes"]
    assert "makes its ring" in note and "longer than in the schematic" in note


def test_the_layout_interferes_like_the_schematic(made):
    """The spectrum of an unbalanced interferometer before and after layout."""
    import simulate

    sch, chip, _, found = made("15")
    after, _ = layout.annotate(sch, chip, found)
    path = next((ROOT / "webapp" / "examples").glob("15_*.json"))
    analysis = json.loads(path.read_text())["analysis"]
    spectra = []
    for s in (sch, after):
        r = simulate.run({"schematic": s, "analysis": analysis})
        assert r["ok"], r.get("error")
        spectra.append(np.array(next(t["values"] for t in r["traces"] if t["name"] == "pout"), float))
    before, now = (s / s.max() for s in spectra)
    assert np.abs(before - now).max() < 0.02 and before.min() < 0.02


# -- what is joined to what ------------------------------------------------------

@pytest.mark.parametrize("prefix", ["10", "19", "46", "49", "58"])
def test_a_layout_is_joined_like_its_schematic(made, prefix):
    _, chip, _, found = made(prefix)
    assert found.problems == []
    assert {n for n, (k, _) in chip.devices.items()} == set(found.devices)


def test_edits_are_read_as_they_are(made):
    _, chip, gds, before = made("46")

    def nearer(lay, top):
        """the ring's straight waveguide 20 nm closer to the ring"""
        cell = lay.cell("RING1")
        index = lay.find_layer(*CORE)
        for inst in cell.each_inst():
            for shape in list(inst.cell.shapes(index).each()):
                b = shape.dbbox()
                if b.height() < 0.5 and b.width() > 20:
                    inst.cell.shapes(index).insert(_box(b.left, b.bottom + 0.02, b.right, b.top + 0.02))
                    shape.delete()

    found = layout.extract(_edited(gds, nearer), chip)
    assert _device(found, "RING1")["kappa2"] > 1.3 * _device(before, "RING1")["kappa2"]
    assert _device(found, "RING1")["radius_um"] == pytest.approx(7.5, abs=0.01)


@pytest.mark.parametrize("change, message", [
    (lambda lay, top: _cut(lay, top, CORE, _between(lay, top)), "the waveguide from"),
    (lambda lay, top: top.shapes(lay.find_layer(*M3)).insert(_box(-500, 180, 1500, 190)), "short: "),
    (lambda lay, top: [i.delete() for i in list(top.each_inst()) if i.cell.name == "OT1"],
     "OT1 (opt_term) is missing"),
    (lambda lay, top: top.shapes(lay.find_layer(*CORE)).insert(_box(-400, -300, -300, -299.6)),
     "is joined to nothing")])
def test_mistakes_in_a_layout_are_found(made, change, message):
    _, chip, gds, _ = made("46")
    found = layout.extract(_edited(gds, change), chip)
    assert any(message in p for p in found.problems), found.problems


def _between(lay, top):
    """A place on the waveguide from the ring to the terminator."""
    at = {}
    for it in top.begin_shapes_rec(lay.find_layer(*tech.PORTS)).each():
        t = it.shape().dtext
        at[t.string] = it.dtrans() * t.trans.disp.to_p()
    a, b = at["RING1.pout"], at["OT1.p1"]
    x, y = (a.x + b.x) / 2, (a.y + b.y) / 2
    return _box(x - 2, y - 2, x + 2, y + 2)


def _cut(lay, top, layer, box):
    import klayout.db as kdb

    index = lay.find_layer(*layer)
    whole = kdb.Region(top.begin_shapes_rec(index)).merged()
    lay.clear_layer(index)
    top.shapes(index).insert(whole - kdb.Region(box.to_itype(lay.dbu)))


def test_crossings_are_drawn_and_read(monkeypatch):
    """Two rings whose light changes sides, with crossings cheaper than going round."""
    from photonflux.layout.route import Guides

    monkeypatch.setattr(Guides, "CROSSING", 1.0)

    def part(kind, x, y, **settings):
        return {"type": kind, "x": x, "y": y, "settings": settings}

    sch = {"instances": {
        "L1": part("cw_laser", 0, 0, wavelength_nm=1550.0), "L2": part("cw_laser", 0, 200, wavelength_nm=1550.0),
        "R1": part("ring_nl", 200, -32), "R2": part("ring_nl", 200, 168),
        "T1": part("opt_term", 400, 8), "T2": part("opt_term", 400, 208)},
        "wires": [["L1,p1", "R1,pin"], ["L2,p1", "R2,pin"], ["R1,pout", "T2,p1"], ["R2,pout", "T1,p1"]],
        "probes": []}
    chip = layout.read(sch)
    assert chip.band.name == "C"
    gds, plan = layout.make(sch, layouts.positions(sch))
    found = layout.extract(gds, chip)
    assert found.problems == [] and len(plan.crossings) == 1
    crossed = [x for x in found.lights if x.crossings]
    assert {frozenset((x.a, x.b)) for x in crossed} == {frozenset(("R1.pout", "T2.p1")),
                                                        frozenset(("R2.pout", "T1.p1"))}
    after, changes = layout.annotate(sch, chip, found)
    for x in crossed:
        # the loss of its length, its bends and the crossing
        name = next(w["from"].partition(",")[0] for w in after["wires"] if isinstance(w, dict)
                    and w["to"] == x.b.replace(".", ","))
        s = after["instances"][name]["settings"]
        cm = s["length_m"] * 100
        assert cm == pytest.approx(x.length * 1e-4, rel=1e-6)
        assert s["loss_dB_cm"] * cm == pytest.approx(2.0 * cm + 0.1 + 0.01 * x.bends, rel=1e-3)


# -- metal ------------------------------------------------------------------------

def test_wires_are_worth_what_their_shapes_say():
    """A pad and a straight wire of 10 by 300 um to a pin."""
    import klayout.db as kdb

    from photonflux.layout.extract import _parasitics, _Shapes

    tech.pdk()
    lay = kdb.Layout()
    top = lay.create_cell("top")
    shapes = top.shapes(lay.layer(*M3))
    shapes.insert(_box(-50, 300, 50, 400))
    shapes.insert(_box(-5, 0, 5, 300))
    s = _Shapes(lay, top)
    region = {k: s.region(v) for k, v in tech.METALS.items()}
    pin = kdb.Region(kdb.Box(-5000, -10000, 5000, 0))
    net = _parasitics({"pin": ["D.p"], "pad": ["P"]}, region, pin, [(0.0, 350.0), (0.0, 0.0)], s)
    branch, = net.branches
    metal = tech.metals()["M3"]
    assert branch.resistance == pytest.approx(0.014 * 30, rel=0.03)
    assert branch.inductance == pytest.approx(0.27e-9, rel=0.05)
    assert net.at_hub + net.at_pins == pytest.approx(
        metal.capacitance(1e4, 400) + metal.capacitance(3000, 620), rel=0.01)


def test_the_schematic_gets_its_wires(made):
    sch, chip, _, found = made("46")
    after, changes = layout.annotate(sch, chip, found)
    # the source's side of the net keeps the drive, a coil and a resistor lead to the ring
    from photonflux.layout.circuit import nets

    joined = {frozenset(n) for n in map(tuple, nets(after))}
    drive = next(n for n in joined if "RD1,p2" in n)
    assert "RING1,vp" not in drive
    parts = {i["type"] for n, i in after["instances"].items() if n not in sch["instances"]}
    assert parts == {"waveguide", "resistor", "inductor", "capacitor", "ground"}
    assert sch == _example("46")                                 # the original is left alone
    assert {c["instance"] for c in changes} >= {"RING1"}


# -- the app -----------------------------------------------------------------------

def test_the_app_draws_and_reads_back():
    sch = _example("46")
    drawn = layouts.run({"schematic": copy.deepcopy(sch)})
    assert drawn["ok"], drawn.get("error")
    json.dumps(drawn, allow_nan=False)
    assert {"silicon", "M3"} <= {x["name"] for x in drawn["view"]["layers"]}
    again = layouts.run({"schematic": sch, "gds": drawn["gds"]})
    assert again["report"] == drawn["report"] and again["schematic"] == drawn["schematic"]


@pytest.mark.parametrize("payload, message", [
    ({}, "no schematic"),
    ({"schematic": {"instances": {"R1": {"type": "resistor", "settings": {}}}}}, "no part of this circuit"),
    ({"schematic": _example("46"), "gds": base64.b64encode(b"nonsense").decode()}, "not a layout file"),
    ({"schematic": _example("60")}, "do not fit on a chip")])
def test_what_cannot_be_laid_out_is_said(payload, message):
    answer = layouts.run(payload)
    assert not answer["ok"] and message in answer["error"]


def test_every_device_has_a_symbol_with_its_ports():
    from photonflux.layout.circuit import _optical_ports

    symbols = layouts._symbols()
    for kind, ports in _optical_ports().items():
        assert set(ports) <= set(symbols[kind][2]), kind


def test_too_small_a_ring_is_refused():
    with pytest.raises(LayoutError, match="needs at least 4 um"):
        sch = _example("46")
        sch["instances"]["RING1"]["settings"]["radius_um"] = 3.0
        layout.make(sch)
