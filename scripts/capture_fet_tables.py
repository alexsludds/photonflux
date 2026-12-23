"""Tabulate the SKY130 FETs for the transistor labs: webapp/static/fet-lab.gz.

The labs size circuits in the browser, so they need the BSIM4 models without the
solver. This script evaluates the compiled model itself, the one the editor
simulates, on a grid of bias points and saves gzipped JSON:

  small   per device, corner and length: drain current, conductances and
          capacitances at zero body bias, against gate and drain voltage
  body    the shortest NFET with its body below its source: the same, with every
          capacitance between drain, gate and source
  large   both devices at the shortest length: current and terminal charges
          against gate, drain and body voltage, for transients

All values are per micron of width, from a 5 um finger. Voltages and currents of
the PFET are flipped, so both devices read like an NFET. Takes 20 seconds, and
three minutes more the first time to parse the PDK. Rerun it after changing the PDK or
the BSIM4 source.
"""
from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

WEBAPP = Path(__file__).resolve().parents[1] / "webapp"
sys.path[:0] = [str(WEBAPP), str(WEBAPP.parent)]

W = 5.0                                     # finger width [um]
LENGTHS = [0.15, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0]
CORNERS = ["tt", "ss", "ff"]
DEVICES = {"n": "nfet_01v8", "p": "pfet_01v8"}
SMALL = {"vgs": np.linspace(0, 1.8, 73), "vds": np.array([.05, .1, .15, .2, .3, .45, .6, .75, .9, 1.2, 1.5, 1.8])}
BODY = {"vgs": SMALL["vgs"], "vds": SMALL["vds"], "vsb": np.array([0, .3, .6, .9, 1.2])}
LARGE = {"vgs": np.linspace(-1.0, 2.6, 73),
         "vds": np.array([0, .025, .05, .1, .15, .2, .3, .4, .5, .6, .8, 1, 1.2, 1.5, 1.8, 2.2, 2.6, 3.2, 3.8]),
         "vsb": np.array([-.4, 0, .4, .8, 1.2, 1.6, 2.0, 2.8, 3.6])}
WORKERS = 4
# BSIM4 node order: d g s b, then the internal di si gi gm bi sb db and branch currents
TERMINAL = {"d": [0, 4], "g": [1, 6, 7], "s": [2, 5], "b": [3, 8, 9, 10]}


def model(device: str, length: float, corner: str):
    """The compiled device as f(vgs, vds, vsb) -> (current, charge, G, C) of terminals d g s b."""
    import simulate
    from circulax.solvers.assembly import _is_osdi
    from osdi_jax import osdi_eval, osdi_eval_with_handle

    kind = "sky130_" + device.split("_")[0]
    parts = {"M": {"type": kind, "settings": {"w_um": W, "l_um": length, "m": 1.0}}, "GND": {"type": "ground", "settings": {}}}
    wires = [["M,s", "GND,p1"], ["M,b", "GND,p1"]]
    for pin in "gd":
        parts["V" + pin] = {"type": "vdc", "settings": {"V": 0.0}}
        wires += [[f"V{pin},p1", f"M,{pin}"], [f"V{pin},p2", "GND,p1"]]
    sch = {"instances": parts, "wires": wires, "probes": [{"name": "d", "at": "M,d"}], "globals": {"corner": corner}}
    circuit, meta, _ = simulate._get_circuit(sch, osdi_reduction=False)
    name, group = next((k, g) for k, g in circuit.groups.items() if k in meta["sky130_geoms"] and _is_osdi(g))
    assert meta["sky130_geoms"][name][-1] == corner, name
    sign = -1.0 if device.startswith("p") else 1.0
    n = group.num_nodes
    fold = np.zeros((4, n))
    for i, pin in enumerate("dgsb"):
        fold[i, TERMINAL[pin]] = 1.0

    def one(vgs, vds, vsb):
        v = np.zeros((1, n))
        for pin, volts in {"d": vds, "g": vgs, "b": -vsb}.items():
            v[0, TERMINAL[pin]] = sign * volts      # the internal nodes have no resistance to theirs
        out = (osdi_eval_with_handle(group.handle, v, group.states) if group.handle is not None
               else osdi_eval(group.model_id, v, group.params, group.states))
        i, g, q, c = (np.asarray(x)[0] for x in out[:4])
        return sign * fold @ i / W, sign * fold @ q / W, fold @ g.reshape(n, n) @ fold.T / W, fold @ c.reshape(n, n) @ fold.T / W

    return one


def rounded(a, digits=5):
    return [float(f"{x:.{digits}g}") for x in np.ravel(a)]


def capture_small(device, length, corner):
    f = model(device, length, corner)
    rows = {k: [] for k in ("id", "gm", "gds", "gmb", "cgg", "cgd", "cdg", "cdd")}
    for vgs in SMALL["vgs"]:
        for vds in SMALL["vds"]:
            i, _, g, c = f(vgs, vds, 0.0)
            for k, v in {"id": i[0], "gm": g[0, 1], "gds": g[0, 0], "gmb": g[0, 3], "cgg": c[1, 1], "cgd": -c[1, 0], "cdg": -c[0, 1], "cdd": c[0, 0]}.items():
                rows[k].append(v)
    return {k: rounded(v, 5) for k, v in rows.items()}


def capture_body():
    f = model(DEVICES["n"], LENGTHS[0], "tt")
    rows = {k: [] for k in ("id", "gm", "gds", "gmb", *(f"c{a}{b}" for a in "dgs" for b in "dgs"))}
    for vsb in BODY["vsb"]:
        for vgs in BODY["vgs"]:
            for vds in BODY["vds"]:
                i, _, g, c = f(vgs, vds, vsb)
                for k, v in {"id": i[0], "gm": g[0, 1], "gds": g[0, 0], "gmb": g[0, 3]}.items():
                    rows[k].append(v)
                for a in range(3):
                    for b in range(3):
                        rows["c" + "dgs"[a] + "dgs"[b]].append(c[a, b])
    return {k: rounded(v, 5) for k, v in rows.items()}


def capture_large(device):
    f = model(device, LENGTHS[0], "tt")
    rows = {k: [] for k in ("id", "qg", "qd", "qs")}
    for vsb in LARGE["vsb"]:
        for vgs in LARGE["vgs"]:
            for vds in LARGE["vds"]:
                i, q, _, _ = f(vgs, vds, vsb)
                for k, v in {"id": i[0], "qd": q[0], "qg": q[1], "qs": q[2]}.items():
                    rows[k].append(v)
    return {k: rounded(v) for k, v in rows.items()}


def main():
    import sky130_cards

    for corner in CORNERS:
        print(corner, sky130_cards.prewarm([(d, W, length) for d in DEVICES.values() for length in LENGTHS], corner), "new cards", flush=True)
    data = {"lengths": LENGTHS, "corners": CORNERS, **{k: {a: rounded(v) for a, v in grid.items()} for k, grid in (("small", SMALL), ("body", BODY), ("large", LARGE))}}
    with ProcessPoolExecutor(WORKERS) as pool:
        small = {(k, c): [pool.submit(capture_small, d, length, c) for length in LENGTHS] for k, d in DEVICES.items() for c in CORNERS}
        body, large = pool.submit(capture_body), {k: pool.submit(capture_large, d) for k, d in DEVICES.items()}
        for k in DEVICES:
            data["small"][k] = {c: [job.result() for job in small[k, c]] for c in CORNERS}
            data["large"][k] = large[k].result()
        data["body"].update(body.result())
    out = WEBAPP / "static/fet-lab.gz"
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), 9, mtime=0))
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
