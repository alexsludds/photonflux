"""Solve the equalization lab's single-symbol responses and write webapp/static/eq-lab.json.

The lab's link (example 13) is linear, so its response to one symbol fixes its
response to any data. Its CTLE is linear in two parts as well: two solves per
trace loss cover every peaking setting. This script solves both, then checks
the sums against full PAM4 transients at settings that were not saved.
Takes about a minute. Rerun it whenever example 13 or its models change.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

WEBAPP = Path(__file__).resolve().parents[1] / "webapp"
LOSSES = list(range(4, 21, 2))              # channel loss at Nyquist [dB]; the 22 dB fit has a bad DC gain
PEAK_REF = 12.0                             # second CTLE setting; 0 dB is the first [dB]
OSR = 32                                    # saved samples per UI
SPAN_UI = 511                               # one PRBS9 PAM4 period, tail included
LEAD_UI = 1                                 # the edge into a symbol starts before its boundary
DENSE_UI = 48                               # full rate up to here, then one sample per UI
GRID = np.concatenate([np.arange(-LEAD_UI * OSR, DENSE_UI * OSR) / OSR,
                       np.arange(DENSE_UI, SPAN_UI - LEAD_UI)])
WORKERS = 3


def init_worker():
    import jax

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(WEBAPP))


def solve(doc, loss, peaking, span_ui, **pattern):
    """(t [UI], CTLE output) of example 13 without jitter."""
    import simulate

    sch = doc["schematic"]
    parts = {k: {"type": i["type"], "settings": deepcopy(i["settings"])}
             for k, i in sch["instances"].items()}
    parts["PAT1"]["settings"].update(rj_ui=0, sj_ui=0, dj_ui=0, **pattern)
    parts["CH1"]["settings"]["loss_db"] = loss
    parts["EQ1"]["settings"]["peaking_db"] = peaking
    ui = parts["PAT1"]["settings"]["ui"]
    res = simulate.run({
        "schematic": {"instances": parts, "wires": [[w["from"], w["to"]] for w in sch["wires"]],
                      "probes": [{"name": p["name"], "at": p["at"]} for p in sch["probes"]]},
        "analysis": {"mode": "transient", "t_stop": span_ui * ui, "points": span_ui * OSR + 1}})
    if not res.get("ok"):
        raise RuntimeError(f"{loss} dB: {res.get('error')}")
    vout = next(t["values"] for t in res["traces"] if t["name"] == "vout")
    return np.array(res["x"]) / ui, np.array(vout)


def pulses(doc, loss):
    """Response to a 1 V, one-UI pulse over the symbol starting at t = 0, in two parts.

    CTLE output = low / k + boost, with k the peaking as a ratio."""
    slot = 4                                # where wavesrc puts the pulse
    t, flat = solve(doc, loss, 0.0, SPAN_UI + slot, mode="pulse")
    _, peaked = solve(doc, loss, PEAK_REF, SPAN_UI + slot, mode="pulse")
    flat, peaked = flat - flat[0], peaked - peaked[0]
    low = (flat - peaked) / (1 - 10 ** (-PEAK_REF / 20))
    print(f"{loss} dB", flush=True)
    return [np.interp(GRID + slot, t, v) for v in (low, flat - low)]


def check(doc, loss, peaking, pre, post, saved):
    """Largest difference between the summed pulses and a full PAM4 transient [fraction of swing]."""
    import wavesrc

    t, out = solve(doc, loss, peaking, 256, mode="pam4", ffe_pre=pre, ffe_post=post)
    pat = {**doc["schematic"]["instances"]["PAT1"]["settings"], "mode": "pam4",
           "ffe_pre": pre, "ffe_post": post}
    level = wavesrc._tx_ffe(pat, wavesrc._levels(pat, wavesrc._symbols(pat, 258)))
    low, boost = saved
    pulse = low / 10 ** (peaking / 20) + boost
    # every symbol before t = 0 held the first level, so only the changes from it add up
    total = out[0] + sum((level[k] - level[0]) * np.interp(t - k, GRID, pulse, left=0, right=0)
                         for k in range(1, 258))
    return float(np.abs(out - total).max() / np.ptp(out))


def capture():
    doc = json.loads((WEBAPP / "examples/13_ctle_copper_channel.json").read_text())
    sys.path.insert(0, str(WEBAPP))
    import wavesrc

    pattern = {**doc["schematic"]["instances"]["PAT1"]["settings"], "mode": "pam4"}
    symbols = np.rint(wavesrc._symbols(pattern, 2 * SPAN_UI) * 3).astype(int)
    assert np.array_equal(symbols[:SPAN_UI], symbols[SPAN_UI:]), "expected one whole pattern period"
    with ProcessPoolExecutor(WORKERS, initializer=init_worker) as pool:
        saved = dict(zip(LOSSES, pool.map(pulses, [doc] * len(LOSSES), LOSSES)))
        trials = [(10, 5.0, 0.0, 0.0), (16, 7.5, -0.05, -0.2), (20, 3.0, -0.1, -0.1)]
        errors = [pool.submit(check, doc, *t, saved[t[0]]) for t in trials]
        errors = [e.result() for e in errors]
    print("worst difference from a full PAM4 transient:", [f"{e:.2%}" for e in errors])
    assert max(errors) < 1e-3
    out = {"circuit": {k: i["settings"] for k, i in doc["schematic"]["instances"].items()},
           "osr": OSR, "lead_ui": LEAD_UI, "dense_ui": DENSE_UI, "losses": LOSSES,
           "symbols": "".join(map(str, symbols[:SPAN_UI])),
           "pulses": [[[float(f"{x:.5g}") for x in v] for v in saved[loss]] for loss in LOSSES]}
    dest = WEBAPP / "static/eq-lab.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    capture()
