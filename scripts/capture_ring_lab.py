"""Solve the ring lab's design grid and write webapp/static/ring-lab.gz.

Every point is example 45 with a different inverter width and laser detuning.
New transistor sizes compile once (about a minute each), then the grid takes a
few minutes. Rerun this whenever example 45 or the models behind it change;
tests/ring-lab.test.cjs fails while the file no longer matches the example.
"""
import base64
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

WEBAPP = Path(__file__).resolve().parents[1] / "webapp"
WIDTHS = [7.5, 10, 15, 20, 25, 30]          # NMOS width [um]; the PMOS is twice as wide
DETUNINGS = list(range(-80, 121, 10))       # laser - cold resonance [pm]
SENSE = 0.1                                 # [ohm]; 0.01 to 1 agree within 1.6 %
SETTLE_UI = 8
WORKERS = 3                                 # processes, about 1 GB each


def payload(doc, width, pm, sense=False):
    sch = doc["schematic"]
    parts = {k: {"type": i["type"], "settings": deepcopy(i["settings"])}
             for k, i in sch["instances"].items()}
    parts["MN1"]["settings"]["w_um"] = width
    parts["MP1"]["settings"]["w_um"] = 2 * width
    for k, key in (("LAS1", "wavelength_nm"), ("RING1", "lambda_nm")):
        parts[k]["settings"][key] = 1310 + pm / 1000
    baud = sch["globals"]["baud"]
    parts["PRBS1"]["settings"]["ui"] = 1 / baud
    wires = [[w["from"], w["to"]] for w in sch["wires"]]
    probes = [{"name": p["name"], "at": p["at"]} for p in sch["probes"]]
    if sense:
        # series resistors in the supply and the gate drive measure both charges
        for r, port in (("RS", "VDD1,p1"), ("RG", "PRBS1,p1")):
            wires = [[f"{r},p2" if end == port else end for end in w] for w in wires]
            wires.append([port, f"{r},p1"])
            parts[r] = {"type": "resistor", "settings": {"R": SENSE}}
            probes += [{"name": f"{r}{n}", "at": f"{r},p{n}"} for n in (1, 2)]
    return {"schematic": {"instances": parts, "wires": wires, "probes": probes,
                          "globals": {"baud": baud}, "corner": "tt"},
            "analysis": doc["analysis"]}


def init_worker():
    import jax

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(WEBAPP))


def solve(doc, width, pm, sense=False):
    import simulate

    res = simulate.run(payload(doc, width, pm, sense))
    if not res.get("ok"):
        raise RuntimeError(f"{width} um, {pm} pm: {res.get('error')}")
    return np.array(res["x"]), {t["name"]: np.array(t["values"]) for t in res["traces"]}


def solve_width(doc, width):
    """Every laser position for one driver, and its [supply, gate charging] energy [fJ/bit]."""
    ui = 1 / doc["schematic"]["globals"]["baud"]
    vdd = doc["schematic"]["instances"]["VDD1"]["settings"]["V"]
    x, v = solve(doc, width, -30, sense=True)
    on = x > SETTLE_UI * ui

    def per_bit(volts):
        charge = np.trapezoid(volts[on] / SENSE, x[on])
        return round(float(charge * vdd * ui / np.ptp(x[on]) * 1e15), 2)

    energy = [per_bit(v["RS1"] - v["RS2"]), per_bit(np.maximum(v["RG1"] - v["RG2"], 0))]
    runs = {(width, pm): solve(doc, width, pm) for pm in DETUNINGS}
    print(f"{width} um: {energy} fJ/bit", flush=True)
    return energy, runs


def capture():
    doc = json.loads((WEBAPP / "examples/45_mrm_tdec_sky130.json").read_text())
    ui = 1 / doc["schematic"]["globals"]["baud"]
    grid = [(w, pm) for w in WIDTHS for pm in DETUNINGS]
    energies, runs = [], {}
    with ProcessPoolExecutor(WORKERS, initializer=init_worker) as pool:
        for energy, solved in pool.map(solve_width, [doc] * len(WIDTHS), WIDTHS):
            energies.append(energy)
            runs.update(solved)

    x = runs[grid[0]][0]
    assert all(np.array_equal(x, r[0]) for r in runs.values())
    assert np.allclose(np.diff(x), x[1] - x[0], rtol=1e-6), "expected a uniform time axis"
    drive = [runs[w, DETUNINGS[0]][1]["vdrv"] for w in WIDTHS]
    for w, v in zip(WIDTHS, drive):          # stored once per width
        for pm in DETUNINGS:
            assert np.abs(runs[w, pm][1]["vdrv"] - v).max() < 1e-3

    def pack(rows):
        """12-bit samples: 0.02 % of full scale, far below the eye's features."""
        lo, hi = min(r.min() for r in rows), max(r.max() for r in rows)
        return {"lo": float(lo), "hi": float(hi), "rows": [
            base64.b64encode(np.rint((r - lo) / (hi - lo) * 4095).astype("<u2").tobytes()).decode()
            for r in rows]}

    out = {"circuit": payload(doc, WIDTHS[0], DETUNINGS[0]),
           "widths": WIDTHS, "detunings": DETUNINGS, "settle_ui": SETTLE_UI,
           "samples_per_ui": ui / (x[1] - x[0]), "energy_fj": energies,
           "vdrv": pack(drive), "popt": pack([runs[p][1]["popt"] for p in grid])}
    dest = WEBAPP / "static/ring-lab.gz"
    dest.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), mtime=0))
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    capture()
