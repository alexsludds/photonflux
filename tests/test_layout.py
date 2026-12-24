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


def _part(kind, x, y, **settings):
    return {"type": kind, "x": x, "y": y, "settings": settings}


def _lay(sch):
    """(chip, gds, plan, found) of a schematic. What is read back has to be what was
    drawn, whatever else a test looks at."""
    whole = layouts.complete(sch)
    chip = layout.read(whole, layouts.optical())
    gds, plan = layout.make(whole, layouts.positions(sch), layouts.optical())
    found = layout.extract(gds, chip)
    for x in found.lights:
        drawn = [plan.drawn[p.name] for p in chip.paths if {p.a, p.b} == {x.a, x.b}]
        # (the grid takes up to 0.3 nm from each bend)
        assert drawn == [pytest.approx(x.length, abs=0.003 + 0.0003 * x.bends)], x
    return chip, gds, plan, found


@pytest.fixture(scope="module")
def made():
    """Layouts of examples, each drawn once: {prefix: (schematic, chip, gds, found)}."""
    done = {}

    def make(prefix):
        if prefix not in done:
            sch = _example(prefix)
            chip, gds, _, found = _lay(sch)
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


def _joined(*names, **parts):
    """A schematic of ``parts``; each of ``names`` is a chain of pins to join in pairs."""
    pins = [chain.split() for chain in names]
    return {"instances": parts, "wires": [w for chain in pins for w in zip(chain[::2], chain[1::2])],
            "probes": []}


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


def test_too_long_a_coupler_gives_light_back():
    """Half as long again as full transfer needs: half of the light is back."""
    import gdsfactory as gf

    from photonflux.layout.measure import exchange

    tech.pdk()
    gf.clear_cache()
    band = tech.C_BAND
    length = (0.75 * math.pi - cells._coupler_bends(band)) / float(band.kappa(cells.GAP))
    body, _ = cells._coupler_body(round(length, 3), band)
    assert exchange(*cells._region(body, CORE).each(), band).power == pytest.approx(0.5, abs=0.01)


def test_settings_left_out_are_the_catalogs():
    """A schematic need not give every setting: the simulation has its defaults, and
    so has the layout."""
    sch = _joined("L,p1 R,pin R,pout S,p1 S,p2 T1,p1 S,p3 T2,p1", L=_part("cw_laser", 0, 0),
                  R=_part("ring_nl", 200, 0), S={"type": "splitter", "x": 400, "y": 0},
                  T1=_part("opt_term", 600, -40), T2=_part("opt_term", 600, 40))
    out = layouts.process(sch)
    assert out["report"]["problems"] == []
    change = {(c["instance"], c.get("setting")): (c.get("before"), c.get("after")) for c in out["changes"]}
    assert change["R", "kappa2"] == (6e-4, pytest.approx(6e-4, rel=0.06))
    assert change["R", "radius_um"] == (10.0, pytest.approx(10.0, rel=1e-3))
    assert change["S", "split_ratio"] == (0.5, pytest.approx(0.5, rel=1e-3))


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


def test_a_waveguide_keeps_its_own_loss(made):
    """Example 35 has a pad of 20 dB in 1 um. What the layout adds to it loses as much as
    the process's waveguides do, not as much as the pad."""
    sch, chip, _, found = made("35")
    after, _ = layout.annotate(sch, chip, found)
    s = after["instances"]["PAD"]["settings"]
    light = next(x for x in found.lights if "IO$LAS.p1.waveguide" in (x.a, x.b))
    more = 2.0 * (light.length - 1.0) * 1e-4 + 0.01 * light.bends + 0.1 * light.crossings
    assert s["loss_dB_cm"] * s["length_m"] * 100 == pytest.approx(20.0 + more, abs=1e-3)
    notes = layout.report(chip, found)["notes"]
    assert sum("if the parts at its ends reflect light" in n for n in notes) == 2


def test_an_arm_through_a_part_off_the_chip_keeps_its_length():
    """An interferometer with an attenuator in one arm, which cannot be drawn."""
    guide = {"neff": 2.4, "n_group": 4.0}
    sch = _joined("L,p1 A,p1 A,p2 G1,p1 G1,p2 OUT,p1 OUT,p2 G2,p1 G2,p2 B,p1 A,p3 G3,p1 G3,p2 B,p2 "
                  "B,p3 T1,p1 B,p4 T2,p1",
                  L=_part("cw_laser", 0, 100), A=_part("splitter", 200, 100), OUT=_part("opt_atten", 600, 0),
                  G1=_part("waveguide", 400, 0, length_m=9e-4, **guide),
                  G2=_part("waveguide", 800, 0, length_m=8e-4, **guide),
                  G3=_part("waveguide", 600, 200, length_m=1.5e-3, **guide),
                  B=_part("dir_coupler", 1000, 100), T1=_part("opt_term", 1200, 60), T2=_part("opt_term", 1200, 160))
    chip, _, _, found = _lay(sch)
    assert found.problems == [] and layout.report(chip, found)["notes"] == []
    arm = _length(found, "A.p2", "IO$OUT.p1.waveguide") + _length(found, "IO$OUT.p2.waveguide", "B.p1")
    assert arm - _length(found, "A.p3", "B.p2") == pytest.approx(200.0, abs=0.01)


# -- random circuits: what interferes before a layout does so after it -------------

SEEDS = 0, 3, 4, 7, 9, 12, 16, 18, 19         # (quick ones, with crossings, rings and arms)
IN = {"dir_coupler": ("p1", "p2"), "splitter": ("p1",), "ring_nl": ("pin",), "ring_comb": ("pin",),
      "pn_phase_shifter": ("p1",), "opt_atten": ("p1",)}
OUT = {"dir_coupler": ("p3", "p4"), "splitter": ("p2", "p3"), "ring_nl": ("pout",),
       "ring_comb": ("thru", "drop"), "pn_phase_shifter": ("p2",), "opt_atten": ("p2",)}


def _random_circuit(rng):
    """Two to five devices, their ports joined at random, most of the way from left to
    right; a laser at every free input and an end at every output."""
    kinds = [str(rng.choice([*IN, "dir_coupler", "dir_coupler"])) for _ in range(rng.integers(2, 6))]
    settings = {"splitter": lambda: {"split_ratio": rng.uniform(0.2, 0.8)},
                "dir_coupler": lambda: {"coupling": rng.uniform(0.1, 0.9)},
                "ring_comb": lambda: {"radius_um": 12.0}, "pn_phase_shifter": lambda: {"length_m": 6e-5}}
    parts = {f"D{k}": _part(kind, 160 * k, 120 * int(rng.integers(4)), **settings.get(kind, dict)())
             for k, kind in enumerate(kinds)}
    wires = []

    def join(a, b, x, y):
        if rng.random() < 0.6:
            name = f"W{len(parts)}"
            parts[name] = _part("waveguide", x, y, length_m=round(10 ** rng.uniform(-4.6, -3), 9))
            wires.extend([(a, f"{name},p1"), (f"{name},p2", b)])
        else:
            wires.append((a, b))

    into = [(k, f"D{k},{p}") for k, kind in enumerate(kinds) for p in IN[kind]]
    ends = [(k, f"D{k},{p}") for k, kind in enumerate(kinds) for p in OUT[kind]]
    for k, pin in [ends[i] for i in rng.permutation(len(ends))]:
        ahead = [e for e in into if e[0] > k] or [e for e in into if e[0] != k and rng.random() < 0.25]
        if ahead and rng.random() < 0.85:
            j, to = ahead[int(rng.integers(len(ahead)))]
            into.remove((j, to))
            ends.remove((k, pin))
            join(pin, to, 80 * (k + j) + 40, 100 * int(rng.integers(5)) + 30)
    for n, (k, pin) in enumerate([*into, *ends]):
        first, y = n < len(into), parts[f"D{k}"]["y"] + 20 * n
        parts[f"E{n}"] = _part("cw_laser" if first else "opt_term", 160 * k + (-200 if first else 200), y)
        join(*((f"E{n},p1", pin) if first else (pin, f"E{n},p1")), 160 * k + (-100 if first else 100), y + 30)
    return {"instances": parts, "wires": wires, "probes": []}


def _powers(sch, lengths, wavelength):
    """The power from every laser at every end, as a scattering matrix has it: a solver of
    its own, which knows only the devices and how long the ways between them are."""
    through = {"ring_nl": [("pin", "pout", 0.97)], "ring_comb": [("pin", "thru", 0.9), ("pin", "drop", 0.3j)],
               "pn_phase_shifter": [("p1", "p2", 0.97)], "opt_atten": [("p1", "p2", 0.9)]}
    pairs = {}
    for name, i in sch["instances"].items():
        kind, s = i["type"], i["settings"]
        if kind == "dir_coupler":
            t, k = math.sqrt(1 - s["coupling"]), 1j * math.sqrt(s["coupling"])
            some = [("p1", "p3", t), ("p2", "p4", t), ("p1", "p4", k), ("p2", "p3", k)]
        elif kind == "splitter":
            some = [("p1", "p2", math.sqrt(s["split_ratio"])), ("p1", "p3", 1j * math.sqrt(1 - s["split_ratio"]))]
        else:
            some = through.get(kind, [])
        pairs |= {(f"{name},{p}", f"{name},{q}"): v for p, q, v in some}
    at = {p: k for k, p in enumerate(sorted({p for pair in pairs for p in pair}))}
    S, way = np.zeros((2, len(at), len(at)), complex)
    for (p, q), v in pairs.items():
        S[at[p], at[q]] = S[at[q], at[p]] = v
    index, ends = 2.4 - 1.6 * (wavelength / 1.31 - 1), {}
    for ports, um in lengths.items():
        a, b = sorted(ports, key=lambda p: p not in at)
        turn = np.exp(-2j * math.pi * index * um / wavelength)
        if b in at:
            way[at[a], at[b]] = way[at[b], at[a]] = turn
        else:
            ends[b] = at[a]
    inside = np.linalg.solve(np.eye(len(at)) - S @ way, S)
    return np.array([[abs(inside[ends[q], ends[p]]) ** 2 for q in sorted(ends)] for p in sorted(ends)])


@pytest.mark.parametrize("seed", SEEDS)
def test_random_circuits_interfere_as_before(seed):
    from photonflux.layout.place import match

    sch = layouts.complete(_random_circuit(np.random.default_rng(seed)))
    chip, _, plan, found = _lay(sch)
    assert found.problems == []
    # crossings are whole: their cells do not overlap
    for k, (x, y) in enumerate(plan.crossings):
        assert all(max(abs(x - u), abs(y - v)) >= 8.0 for u, v in plan.crossings[:k])

    def pins(path):
        ends = (e.rpartition(".") for e in (path.a, path.b))
        return frozenset(chip.added.get(name) or f"{name},{port}" for name, _, port in ends)

    now = {pins(x): x.length for x in found.lights if x.b}
    # a ring that cannot be as short as in the schematic is longer by what the report says
    off = match(chip, {p.name: now[pins(p)] for p in chip.paths}, {}, {})
    want = {pins(p): p.length + off[p.name].off for p in chip.paths}
    assert want.keys() == now.keys()
    for wavelength in np.linspace(1.3075, 1.3125, 7):
        before, after = (_powers(sch, lengths, wavelength) for lengths in (want, now))
        assert np.abs(before - after).max() < 0.1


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


def test_names_do_not_meet():
    """Instances named like what the layout adds, or alike but for a dot or an underscore."""
    names = ["X1", "IO_X1_pin", "A_B", "A.B"]
    parts = {n: _part("ring_nl", 200, 200 * k) for k, n in enumerate(names)}
    lasers = {f"L{k}": _part("cw_laser", 0, 200 * k + 30) for k in range(4)}
    chain = " ".join(f"L{k},p1 {n},pin {n},pout T{k},p1" for k, n in enumerate(names))
    sch = _joined(chain, **parts, **lasers, **{f"T{k}": _part("opt_term", 400, 200 * k) for k in range(4)})
    chip, _, _, found = _lay(sch)
    assert found.problems == []
    after, changes = layout.annotate(sch, chip, found)
    from photonflux.layout.circuit import nets

    assert set(names) <= {c["instance"] for c in changes}
    joined = [p.split(",") for net in nets(after) for p in net]
    assert all(len(p) == 2 and p[0] in after["instances"] for p in joined)
    assert {f"{n},pin" for n in names} <= {",".join(p) for p in joined}


@pytest.mark.parametrize("change, message", [
    (lambda lay, top: _cut(lay, top, CORE, _between(lay, top)), "the waveguide from"),
    (lambda lay, top: _cut(lay, top, CORE, _under_the_ring(lay, top)), "RING1: its waveguide from pin to pout is cut"),
    (lambda lay, top: _unlabel(lay, "RING1.pin"), "RING1: no label on layer 1/10 says where pin is"),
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


def _under_the_ring(lay, top):
    """A place on the ring's straight waveguide."""
    box = lay.cell("RING1").dbbox()
    at = next(i for i in top.each_inst() if i.cell.name == "RING1").dcplx_trans
    middle = at * box.center()
    bus = next(at * it.shape().dtext.trans.disp.to_p() for it in
               lay.cell("RING1").begin_shapes_rec(lay.find_layer(*tech.PORTS)).each()
               if it.shape().dtext.string == "RING1.pin")
    x, y = (middle.x, bus.y) if abs(bus.x - middle.x) > abs(bus.y - middle.y) else (bus.x, middle.y)
    return _box(x - 1, y - 1, x + 1, y + 1)


def _unlabel(lay, text):
    index = lay.find_layer(*tech.PORTS)
    for cell in lay.each_cell():
        for shape in [s for s in cell.shapes(index).each() if s.is_text() and s.text_string == text]:
            shape.delete()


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

    sch = {"instances": {
        "L1": _part("cw_laser", 0, 0, wavelength_nm=1550.0), "L2": _part("cw_laser", 0, 200, wavelength_nm=1550.0),
        "R1": _part("ring_nl", 200, -32), "R2": _part("ring_nl", 200, 168),
        "T1": _part("opt_term", 400, 8), "T2": _part("opt_term", 400, 208)},
        "wires": [["L1,p1", "R1,pin"], ["L2,p1", "R2,pin"], ["R1,pout", "T2,p1"], ["R2,pout", "T1,p1"]],
        "probes": []}
    chip, _, plan, found = _lay(sch)
    assert chip.band.name == "C"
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


# -- what a review found -------------------------------------------------------------

def test_only_gds_is_read(tmp_path):
    """KLayout reads Magic files too, and those can run commands."""
    ran = tmp_path / "ran"
    magic = f"magic\ntech scmos\ntimestamp 1\n<< end >>\nuse child child_0 pipe:touch${{IFS}}{ran}\n"
    for data in (magic.encode(), b"%SEMI-OASIS\r\n", b"\x1f\x8b\x08", b""):
        answer = layouts.run({"schematic": _example("46"), "gds": base64.b64encode(data).decode()})
        assert not answer["ok"] and "not a layout file" in answer["error"]
    assert not ran.exists()


def test_a_small_file_with_many_shapes_is_refused(made):
    import klayout.db as kdb

    def many(lay, top):
        cell = lay.create_cell("dot")
        cell.shapes(lay.layer(*CORE)).insert(_box(0, 0, 0.1, 0.1))
        top.insert(kdb.DCellInstArray(cell.cell_index(), kdb.DTrans(), kdb.DVector(1, 0), kdb.DVector(0, 1), 30000, 30000))

    _, chip, gds, _ = made("46")
    with pytest.raises(LayoutError, match="more than 5,000,000 corners"):
        layout.extract(_edited(gds, many), chip)


def _one(kind, **settings):
    """A device by itself, with a laser at its input: (chip, gds, its symbol's name)."""
    into = {"photodiode": "po_p", "splitter": "p1", "pn_phase_shifter": "p1", "dir_coupler": "p1", "grating": "waveguide"}.get(kind, "pin")
    chip, gds, _, found = _lay(_joined(f"L,p1 D,{into}", L=_part("cw_laser", 0, 0), D=_part(kind, 200, 0, **settings)))
    assert found.problems == []
    return chip, gds


def _in_device(layer, change):
    """An edit of the merged shapes of a layer within device D: ``change(region)``."""
    import klayout.db as kdb

    def edit(lay, top):
        cell = lay.cell("D")
        index = lay.find_layer(*layer)
        whole = kdb.Region(cell.begin_shapes_rec(index)).merged()
        cell.flatten(True)
        cell.shapes(index).clear()
        cell.shapes(index).insert(change(whole, {s.text_string: s.text_pos for s in cell.shapes(
            lay.find_layer(*tech.PORTS)).each() if s.is_text()}))
    return edit


def _hole(at, dx):
    import klayout.db as kdb

    x, y = at.x + round(dx * 1e3), at.y
    return kdb.Region(kdb.Box(x - 500, y - 600, x + 500, y + 600))


def _bridge(region, at):
    import klayout.db as kdb

    y = at["D.pin"].y
    return region + kdb.Region(kdb.Box(-200, y - 200, 200, y + 700))


@pytest.mark.parametrize("kind, settings, layer, change, message", [
    ("ring_mod", {}, CORE, _bridge, "touches a waveguide|pieces of waveguide"),
    ("ring_mod", {}, tech.METALS["M2"], lambda r, at: r - r, "its M2 is missing"),
    ("pn_phase_shifter", {}, tech.N_DOPING, lambda r, at: r - r, "its n doping is missing"),
    ("ring_mod", {}, tech.N_CONTACT, lambda r, at: r - r, "its n contact is missing"),
    ("ring_comb", {"radius_um": 12.0}, tech.HEATER, lambda r, at: r - r, "its heater is missing"),
    ("ring_comb", {"radius_um": 12.0}, CORE, lambda r, at: r - _hole(at["D.drop"], 3), "pieces of waveguide"),
    ("splitter", {}, CORE, lambda r, at: r - _hole(at["D.p3"], -3), "pieces of waveguide"),
    ("photodiode", {}, tech.GERMANIUM, lambda r, at: r - r, "its germanium is missing"),
    ("photodiode", {}, CORE, lambda r, at: r - _hole(at["D.po_p"], 3), "does not reach|pieces of waveguide"),
    ("grating", {}, CORE, lambda r, at: r.interacting(_hole(at["D.waveguide"], 0)), "does not reach the grating")])
def test_a_device_that_does_not_work_is_noticed(kind, settings, layer, change, message):
    import re

    chip, gds = _one(kind, **settings)
    found = layout.extract(_edited(gds, _in_device(layer, change)), chip)
    assert any(re.search(f"D: .*({message})", p) for p in found.problems), found.problems


def _phase(after, arm):
    s = [after["instances"][n]["settings"] for n in arm]
    return sum(2 * math.pi * i["neff"] * i["length_m"] / 1.31e-6 for i in s)


def test_arms_of_different_index_keep_their_phase():
    guide = {"n_group": 4.0, "length_m": 1e-4}
    sch = _joined("L,p1 A,p1 A,p2 U,p1 U,p2 B,p1 A,p3 V,p1 V,p2 B,p2 B,p3 T1,p1 B,p4 T2,p1",
                  L=_part("cw_laser", 0, 100), A=_part("splitter", 200, 100), B=_part("dir_coupler", 700, 100),
                  U=_part("waveguide", 450, 0, neff=2.41, **guide), V=_part("waveguide", 450, 200, neff=2.40, **guide),
                  T1=_part("opt_term", 900, 60), T2=_part("opt_term", 900, 160))
    chip, _, _, found = _lay(sch)
    after, _ = layout.annotate(sch, chip, found)
    was, now = (_phase(s, ["U"]) - _phase(s, ["V"]) for s in (sch, after))
    assert now == pytest.approx(was, abs=0.06)


def test_the_way_through_a_phase_shifter_counts():
    """Its model has no length, its junction is 0.5 mm: the other arm is longer by it."""
    sch = _joined("L,p1 A,p1 A,p2 P,pin P,pout B,p1 A,p3 V,p1 V,p2 B,p2 B,p3 T1,p1 B,p4 T2,p1",
                  L=_part("cw_laser", 0, 100), A=_part("splitter", 200, 100), B=_part("dir_coupler", 900, 100),
                  P=_part("phase_shifter", 500, 0), V=_part("waveguide", 500, 200, length_m=1e-6),
                  T1=_part("opt_term", 1100, 60), T2=_part("opt_term", 1100, 160))
    chip, _, _, found = _lay(sch)
    arm = _length(found, "A.p2", "P.pin") + _length(found, "P.pout", "B.p1")
    assert arm > 500.0 and _length(found, "A.p3", "B.p2") - arm == pytest.approx(1.0, abs=0.01)


def test_a_crossing_that_leads_back_ends():
    """Its east port joined to its west one, where another waveguide ends as well."""
    from photonflux.layout.extract import Found, _light, _Shapes
    import klayout.db as kdb

    lay = kdb.Layout()
    top = lay.create_cell("t")
    core = top.shapes(lay.layer(*CORE))
    for box in ((4, -.2, 20, .2), (19.6, -.2, 20, 20), (-20, 19.6, 20, 20), (-20, -.2, -19.6, 20), (-20, -.2, -4, .2),
                (-4.4, -20, -4, .2)):
        core.insert(_box(*box))
    found = Found(kinds={"X": "crossing", "A": "opt_term"}, devices={"A": cells.measure.Device()})
    ports = {"X.w": (-4.0, 0.0), "X.e": (4.0, 0.0), "X.s": (0.0, -4.0), "X.n": (0.0, 4.0), "A.p1": (-4.2, -20.0)}
    chip = type("Chip", (), {"band": tech.C_BAND})
    _light(_Shapes(lay, top), chip, found, ports, {"X": kdb.Polygon(kdb.Box(-4000, -4000, 4000, 4000))})
    assert found.problems


def test_crossings_keep_apart_across_grid_lines():
    from photonflux.layout.route import EAST, NORTH, SOUTH, Guides

    guides = Guides(10.0)
    guides.paths = {"a": [(-300.0, 99.2), (300.0, 99.2)], "b": [(-300.0, 106.2), (300.0, 106.2)]}
    try:
        guides.paths["c"] = guides.find((0.0, 0.0, NORTH), (60.0, 200.0, SOUTH))
    except ValueError:
        pass
    at = [c[:2] for c in guides.cross()]
    assert all(max(abs(x - u), abs(y - v)) >= 10.0 for k, (x, y) in enumerate(at) for u, v in at[:k])


def test_a_way_does_not_cross_its_own_beginning():
    from photonflux.layout.route import EAST, Guides

    guides, own = Guides(10.0), ((0.0, 0.0), (0.0, -200.0))
    guides.paths = {"own": list(own)}
    way = guides.find((20.0, 0.0, EAST), (-100.0, -100.0, EAST), own)
    assert not any(a[1] == b[1] and min(a[0], b[0]) < 0 < max(a[0], b[0]) and -200 < a[1] < 0
                   for a, b in zip(way, way[1:]))


def test_both_ends_of_an_electrode_are_nets_of_their_own():
    shifters = {f"P{k}": {**_part("pn_phase_shifter_tw", 200, 200 * k, length_m=3e-4), "flip": k == 1} for k in (0, 1)}
    sch = _joined("L0,p1 P0,p1 P0,p2 T0,p1 L1,p1 P1,p1 P1,p2 T1,p1 V,p1 P0,e_out V,p1 P1,e_out V,p2 G,p1 P1,e_in G,p1",
                  V=_part("vdc", 600, 100) if "vdc" in layouts._symbols() else _part("voltage_source", 600, 100),
                  G=_part("ground", 600, 300), L0=_part("cw_laser", 0, 0), L1=_part("cw_laser", 0, 200),
                  T0=_part("opt_term", 400, 0), T1=_part("opt_term", 400, 200), **shifters)
    assert _lay(sch)[3].problems == []


def test_metal_on_an_open_pin_is_noticed():
    sch = _joined("L,p1 R,pin R,pout D,po_p S,p1 R,vp S,p2 G,p1 R,vn G,p1", L=_part("cw_laser", 0, 0),
                  R=_part("ring_mod", 200, 0), D=_part("photodiode", 400, 0), S=_part("resistor", 200, -200),
                  G=_part("ground", 100, -200))
    chip, gds, _, found = _lay(sch)
    assert found.problems == []

    def join(lay, top):
        at = {}
        for it in top.begin_shapes_rec(lay.find_layer(*tech.PORTS)).each():
            at[it.shape().text_string] = it.dtrans() * it.shape().dtext.trans.disp.to_p()
        a, b = at["pad:R.vp"], at["D.an"]
        shapes = top.shapes(lay.find_layer(*M3))
        shapes.insert(_box(min(a.x, b.x), a.y + 20, max(a.x, b.x), a.y + 24))
        shapes.insert(_box(b.x - 2, min(a.y + 20, b.y), b.x + 2, max(a.y + 24, b.y)))

    assert any(p.startswith("D.an is joined to") for p in layout.extract(_edited(gds, join), chip).problems)


def test_a_wire_between_two_devices_is_in_the_schematic():
    sch = _joined("L,p1 R,pin R,pout D,po_p D,an R,vp", L=_part("cw_laser", 0, 0),
                  R=_part("ring_mod", 200, 0), D=_part("photodiode", 400, 0))
    chip, _, _, found = _lay(sch)
    after, _ = layout.annotate(sch, chip, found)
    kinds = [i["type"] for n, i in after["instances"].items() if n not in sch["instances"]]
    assert kinds.count("resistor") == kinds.count("inductor") == 1 and kinds.count("capacitor") == 2


def test_two_bands_on_one_chip_are_noted():
    sch = _joined("A,p1 C,p1 B,p1 C,p2 C,p3 S,p1 C,p4 T,p1", A=_part("cw_laser", 0, 0, wavelength_nm=1310.0),
                  B=_part("cw_laser", 0, 100, wavelength_nm=1550.0), C=_part("dir_coupler", 200, 50),
                  S=_part("opt_term", 400, 0), T=_part("opt_term", 400, 100))
    assert any("B is at 1550 nm" in n for n in layout.read(layouts.complete(sch)).notes)


def test_names_and_lengths_that_are_odd():
    sch = _joined("L,p1 W,p1 W,p2 chip,pin chip,pout T,p1", L=_part("cw_laser", 0, 0), W=_part("waveguide", 100, 0),
                  chip=_part("ring_nl", 200, 0), T=_part("opt_term", 400, 0))
    assert _lay(sch)[3].problems == []
    for length in (-1e-4, math.nan):
        sch["instances"]["W"]["settings"]["length_m"] = length
        assert "cannot be drawn" in layouts.run({"schematic": sch})["error"]


def test_a_gap_in_the_contacts_makes_a_junction_shorter():
    import klayout.db as kdb

    def gap(region, at):
        c = region.bbox().center()
        return region - kdb.Region(kdb.Box(c.x - 50000, c.y - 50000, c.x + 50000, c.y + 50000))

    chip, gds = _one("pn_phase_shifter", length_m=3e-4)
    found = layout.extract(_edited(gds, _in_device(tech.N_CONTACT, gap)), chip)
    assert found.devices["D"].params["length_um"] == pytest.approx(200.0, abs=0.5)


def test_layers_that_mean_nothing_are_left_out(made):
    from photonflux.layout.extract import read

    def many(lay, top):
        for k in range(400):
            top.shapes(lay.layer(300 + k, 0)).insert(_box(0, 0, 1, 1))

    _, chip, gds, found = made("46")
    more = _edited(gds, many)
    assert read(more)[0].layers() < 30
    assert layout.extract(more, chip).nets == found.nets


def test_a_large_chip_is_read():
    parts, wires = {}, []
    for k in range(6):
        parts |= {f"L{k}": _part("cw_laser", 0, 200 * k), f"M{k}": _part("mzm_tw", 300, 200 * k, len_mm=5.5)}
        wires.append(f"L{k},p1 M{k},pin")
    assert _lay(_joined(" ".join(wires), **parts))[3].problems == []


def test_metal_between_two_open_pins_is_noticed():
    chip, gds = _one("photodiode")

    def join(lay, top):
        at = {}
        for it in top.begin_shapes_rec(lay.find_layer(*tech.PORTS)).each():
            at[it.shape().text_string] = it.dtrans() * it.shape().dtext.trans.disp.to_p()
        a, b = at["D.an"], at["D.cat"]
        top.shapes(lay.find_layer(*M3)).insert(
            _box(min(a.x, b.x) - 1, min(a.y, b.y) - 1, max(a.x, b.x) + 1, max(a.y, b.y) + 1))

    assert any("is joined to D." in p for p in layout.extract(_edited(gds, join), chip).problems)
