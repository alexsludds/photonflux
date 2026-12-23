"""Solve the sequence detection lab's symbol responses and write webapp/static/mlsd-lab.json.

The link is example 13 at ten times its speed: 100 GBd PAM4, with edges, trace and
receiver bandwidth to match. The link is linear, so the response to one symbol fixes
its response to any data. This script solves that response for each trace, then checks
its sum against a full PAM4 transient. Takes about a minute. Rerun it whenever
example 13 or its models change.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capture_eq_lab import (DENSE_UI, GRID, LEAD_UI, OSR, SPAN_UI, WEBAPP, WORKERS,
                            check, init_worker, solve)

LOSSES = [20, 25, 30, 35, 40]               # trace loss at Nyquist [dB]
LINK = {"PAT1": {"ui": 10e-12, "tr": 2.5e-12},
        "CH1": {"f_nyq": 50e9, "n_poles": 18},   # with fewer, the 35 dB fit has a bad DC gain
        "EQ1": {"f_p1": 50e9}}


def pulse(doc, loss):
    """Response at the receiver to a 1 V, one-UI pulse over the symbol starting at t = 0."""
    slot = 4                                # where wavesrc puts the pulse
    t, v = solve(doc, loss, 0.0, SPAN_UI + slot, mode="pulse")
    print(f"{loss} dB", flush=True)
    return np.interp(GRID + slot, t, v - v[0])


def capture():
    doc = json.loads((WEBAPP / "examples/13_ctle_copper_channel.json").read_text())
    parts = doc["schematic"]["instances"]
    for name, settings in LINK.items():
        parts[name]["settings"].update(settings)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker) as pool:
        saved = dict(zip(LOSSES, pool.map(pulse, [doc] * len(LOSSES), LOSSES)))
        errors = [pool.submit(check, doc, loss, 0.0, 0.0, 0.0, (np.zeros_like(GRID), saved[loss]))
                  for loss in (20, 35)]
        errors = [e.result() for e in errors]
    print("worst difference from a full PAM4 transient:", [f"{e:.2%}" for e in errors])
    assert max(errors) < 2e-3
    symbols = json.loads((WEBAPP / "static/eq-lab.json").read_text())["symbols"]
    out = {"circuit": {k: i["settings"] for k, i in parts.items()},
           "osr": OSR, "lead_ui": LEAD_UI, "dense_ui": DENSE_UI, "losses": LOSSES, "symbols": symbols,
           "pulses": [[[float(f"{x:.5g}") for x in saved[loss]]] for loss in LOSSES]}
    dest = WEBAPP / "static/mlsd-lab.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    capture()
