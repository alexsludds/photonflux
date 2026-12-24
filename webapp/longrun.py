"""Long-pattern analysis: a self-heating ring modulator over ~1M symbols.

The circuit solver takes an implicit Newton step for every fraction of a UI and
stores every saved point, which is out of reach for the ~20 us (1M symbols at
53 GBd) over which a ring's temperature wanders. Light only travels forward from
the laser through the ring, so the coupled equations of ``ring_mod_thermal``
need no Newton solve at all:

    dA/dt = (-j*delta(V, dT) - 1/tau) A + j*kappa^2 * s_in ,  s_out = s_in + j*A
    tau_th * d(dT)/dt + dT = R_th * heat_frac * (tau_e/tau_i) * |A|^2

Within a sample the drive is held at its midpoint value and the field equation
is integrated exactly. dT moves ~1e-4 of its range per symbol, so it is held
over one symbol and then stepped exactly with that symbol's mean heat (see
``solve_ring``). 1M symbols take well under a second per ring.

No sample is dropped: the eye is a histogram of the whole record, kept in
``SLICES`` pieces of the record so the browser can skip the start.
"""
from __future__ import annotations

import functools
import math
import time

import numpy as np

import wavesrc

C0 = 299792458.0
MAX_SYMBOLS = 2_000_000
SPS = 32            # solver samples per UI
MAX_MAPS = 1_000_000    # drive cells x temperatures a ring is tabulated at: about 3 GB
SLICES = 20         # eye histograms along the record
FOLD = 128          # eye histogram columns per UI (samples joined by lines)
ROWS = 160          # eye histogram rows
TDEC_BER = 1e-12    # target of the TDEC readout, as in the Eye tab
BINS = 1000         # points of the level and dT plots against time
PARTS = {"cw_laser", "prbs", "ring_mod_thermal", "opt_term", "ground"}


def ring_rates(radius_um, n_g, loss_db_m, kappa2):
    """(intrinsic, coupling) amplitude decay rates [1/s] of an all-pass ring."""
    v_g = C0 / n_g
    circ = 2 * math.pi * radius_um * 1e-6
    return loss_db_m * math.log(10) / 10 * v_g / 2, kappa2 * v_g / (2 * circ)


def ring_detuning(lambda_nm, lambda_res_nm, shift_pm):
    """Laser minus resonance [rad/s] with the resonance red-shifted by shift_pm."""
    return 2 * math.pi * C0 * (1 / (lambda_nm * 1e-9)
                               - 1 / (lambda_res_nm * 1e-9 + shift_pm * 1e-12))


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
def drive_table(settings: dict, n: int):
    """(cell, table, symbol): ``table[cell[k]]`` is symbol k's drive voltage at
    the SPS sample midpoints, ``symbol`` its level index. A cell depends only
    on the levels before, at and after it, so far fewer rows than symbols serve
    the whole record: 64 for PAM4, 16,384 with all four side taps of the TX FFE. Same waveform as ``wavesrc.prbs_waveform``, without jitter."""
    ui = float(settings["ui"])
    tr = min(max(float(settings["tr"]), 1e-15), 0.6 * ui)
    frac = wavesrc._symbols(settings, n)
    lv = wavesrc._tx_ffe(settings, wavesrc._levels(settings, frac))
    values, li = np.unique(np.round(lv, 12), return_inverse=True)
    k = len(values)
    prev, nxt = np.r_[li[:1], li[:-1]], np.r_[li[1:], li[-1:]]
    code, cell = np.unique((prev * k + li) * k + nxt, return_inverse=True)
    u = (np.arange(SPS) + 0.5) / SPS * ui

    def edge(t):
        return 0.5 * (1 - np.cos(np.pi * np.clip(t / tr + 0.5, 0, 1)))

    a, b, c = (values[i][:, None] for i in (code // k ** 2, code // k % k, code % k))
    table = b + (a - b) * (1 - edge(u)) + (c - b) * edge(u - ui)
    symbol = np.rint(frac * (3 if settings["mode"] == "pam4" else 1)).astype(np.int8)
    return cell.astype(np.int32), table, symbol


def symbol_maps(z, drive, dt):
    """The field after each sample of a symbol that starts at a0, as
    ``P * a0 + Q``, for sample exponents ``z`` (..., SPS)."""
    e = np.exp(z)
    f = (e - 1) / z * drive * dt
    p, q = np.empty_like(e), np.empty_like(e)
    p_m, q_m = 1.0, 0.0
    for m in range(z.shape[-1]):
        p_m, q_m = e[..., m] * p_m, e[..., m] * q_m + f[..., m]
        p[..., m], q[..., m] = p_m, q_m
    return p, q


@functools.lru_cache(maxsize=1)
def _kernels():
    import jax
    import jax.numpy as jnp

    from photonflux import nojax

    def between(table, cell, node):
        lo = jnp.clip(node.astype(jnp.int32), 0, table.shape[1] - 2)
        w = (node - lo)[..., None].astype(table.real.dtype)
        return table[cell, lo] * (1 - w) + table[cell, lo + 1] * w

    @jax.jit
    def thermal(cell, table, a0, temp0, per_k, heat, relax):
        def symbol(carry, i):
            re, im, temp = carry
            pr, pi, qr, qi, pp, pqr, pqi, qq = between(table, i, temp * per_k)
            mean = pp * (re * re + im * im) + 2 * (re * pqr + im * pqi) + qq
            return ((pr * re - pi * im + qr, pr * im + pi * re + qi,
                     temp + relax * (heat * mean - temp)), carry)

        return jax.lax.scan(symbol, (a0.real, a0.imag, temp0), cell)[1]

    def thermal_c(cell, table, a0, temp0, per_k, heat, relax):
        """The same by the engine: that loop is too long for Python."""
        from photonflux.engine.library import library

        out = np.empty((len(cell), 3))
        library([]).call("pf_symbols", len(cell), cell, np.ascontiguousarray(table),
                         table.shape[1],
                         np.array([a0.real, a0.imag, temp0, per_k, heat, relax]), out)
        return out.T

    @jax.jit
    def samples(cell, p, q, a, node, s_in):
        field = between(p, cell, node) * a[:, None] + between(q, cell, node)
        return 1e3 * ((s_in - field.imag) ** 2 + field.real ** 2)

    return (thermal_c if nojax.active() else thermal), samples


def locked_idle(ring: dict, p_in: float, v: float):
    """(largest possible dT, steady dT at drive voltage v, the field's pole as a
    function of drive and dT).

    dT is relaxed down from its largest possible value, the rise at resonance. A
    bistable ring thus settles on its hot branch, like a transmitter whose laser
    was tuned in from the blue and is thermally locked, not one that has lost its
    resonance.
    """
    inv_i, inv_e = ring_rates(ring["radius_um"], ring["n_g"],
                              ring["loss_db_m"], ring["kappa2"])
    decay, drive = inv_i + inv_e, 2 * inv_e * math.sqrt(p_in)
    heat = ring["rth_k_w"] * ring["heat_frac"] * inv_i / inv_e

    def pole(v, temp):
        return -decay - 1j * ring_detuning(
            ring["lambda_nm"], ring["lambda_res_nm"],
            ring["dl_dv_pm"] * v + ring["dl_dt_pm"] * temp)

    top = temp = max(heat * (drive / decay) ** 2, 1e-9)
    for _ in range(20000):
        step = 0.02 * (heat * (drive / abs(pole(v, temp))) ** 2 - temp)
        temp += step
        if abs(step) < 1e-13:
            break
    return top, temp, pole


def solve_ring(ring: dict, p_in: float, cell, table, ui: float):
    """(through power [mW] at the end of each sample, shape (n, SPS);
    temperature rise [K] at the start of each symbol), after a long idle at
    the first drive voltage.

    A symbol's field is an affine map of the field it starts from, fixed by
    its drive (a row of ``table``) and dT. The maps are tabulated against dT,
    finely enough that interpolating them costs ~1e-5. One pass over the
    symbols then carries field and dT from start to start, and the samples
    follow from those in parallel.
    """
    inv_i, inv_e = ring_rates(ring["radius_um"], ring["n_g"],
                              ring["loss_db_m"], ring["kappa2"])
    decay, s_in, dt = inv_i + inv_e, math.sqrt(p_in), ui / SPS
    drive = 2j * inv_e * s_in
    heat = ring["rth_k_w"] * ring["heat_frac"] * inv_i / inv_e
    v0 = table[cell[0], 0]
    top, temp, pole = locked_idle(ring, p_in, v0)
    a = -drive / pole(v0, temp)

    # tabulate over the whole range of dT, one node per 1% of the linewidth
    width = abs((pole(v0, top) - pole(v0, 0.0)).imag) / decay
    nodes = int(min(max(math.ceil(width / 0.01), 1), 2000)) + 1
    if len(table) * nodes > MAX_MAPS:
        raise ValueError("this TX FFE makes too many different symbols for Long pattern at this "
                         "laser power; set one or more of its side taps to 0, or lower the power")
    temps = np.linspace(0, top, nodes)
    p, q = symbol_maps(pole(table[:, None, :], temps[None, :, None]) * dt, drive, dt)
    pq = (p.conj() * q).mean(-1)
    step_table = np.stack([p[..., -1].real, p[..., -1].imag, q[..., -1].real, q[..., -1].imag,
                           (abs(p) ** 2).mean(-1), pq.real, pq.imag, (abs(q) ** 2).mean(-1)], -1)
    per_k = (nodes - 1) / top
    thermal, samples = _kernels()
    re, im, dts = (np.asarray(x) for x in thermal(
        cell, step_table, a, temp, per_k, heat, -math.expm1(-ui / ring["tau_th_s"])))
    p, q = p.astype(np.complex64), q.astype(np.complex64)
    a, node = (re + 1j * im).astype(np.complex64), (dts * per_k).astype(np.float32)
    power = np.empty((len(cell), SPS), np.float32)
    size = max(1, len(cell) // SLICES)
    for i in range(0, len(cell), size):
        part = slice(i, i + size)
        power[part] = samples(cell[part], p, q, a[part], node[part], np.float32(s_in))
    return power, dts


# ---------------------------------------------------------------------------
# reduction to what the browser draws
# ---------------------------------------------------------------------------
def fold(mw: np.ndarray, symbol: np.ndarray, n_lv: int) -> dict:
    """Eye histogram and level extremes of the whole record, per slice.

    ``hist[slice][column * ROWS + row]`` counts lines joining the samples;
    ``min/max/mean[slice][sample][level]`` use every sample, by sent symbol.
    """
    n, m = mw.shape
    lo, hi = float(mw.min()), float(mw.max())
    pad = 0.06 * (hi - lo) or 1e-3
    lo, hi = lo - pad, hi + pad
    up = FOLD // m
    hist, stats = [], {"min": [], "max": [], "mean": []}
    scale = np.float32(ROWS / (hi - lo))
    size = n // SLICES
    for s in range(SLICES):
        rows = slice(s * size, (s + 1) * size)
        y = (mw[rows] - np.float32(lo)) * scale
        before = np.concatenate([y[:, :1], y[:, :-1]], axis=1)
        before[1:, 0] = y[:-1, -1]                     # previous symbol's end
        counts = np.empty((m, up, ROWS), np.int64)
        for j in range(m):
            for q in range(up):
                w = np.float32((q + 1) / up)
                row = (before[:, j] + (y[:, j] - before[:, j]) * w).astype(np.int16)
                counts[j, q] = np.bincount(row, minlength=ROWS)[:ROWS]
        hist.append(counts.ravel().tolist())
        cols = {k: [] for k in stats}
        for lv in range(n_lv):
            v = mw[rows][symbol[rows] == lv]
            for k in stats:
                cols[k].append(getattr(v, k)(axis=0) if len(v) else np.full(m, np.nan))
        for k in stats:
            stats[k].append(np.asarray(cols[k], float).T.tolist())
    return {"lo": lo, "hi": hi, "rows": ROWS, "columns": FOLD, "samples": m,
            "slices": SLICES, "symbols": n, "hist": hist, "unit": "mW", **stats}


def decision_sample(mw, symbol, n_lv) -> int:
    """The sample where the worst eye of the second half is most open."""
    half = len(mw) // 2
    late, sym = mw[half:], symbol[half:]
    groups = [late[sym == lv] for lv in range(n_lv)]
    if any(len(g) == 0 for g in groups):
        return mw.shape[1] // 2
    # the levels run up or down with the drive, depending on the ring's bias
    means = [g.mean(axis=0) for g in groups]
    tops, bottoms = [g.max(axis=0) for g in groups], [g.min(axis=0) for g in groups]
    gap = np.min([np.where(means[i + 1] > means[i], bottoms[i + 1] - tops[i],
                           bottoms[i] - tops[i + 1]) for i in range(n_lv - 1)], axis=0)
    return int(np.argmax(gap))


def tdec_by_skip(mw: np.ndarray, symbol: np.ndarray, ui: float) -> dict:
    """NRZ TDEC [dB] and OMA [mW] of the record with its first s slices dropped,
    for every s: IEEE 802.3 Clause 95 through the BT4 receiver at baud/2.

    ``photonflux.tdec.measure`` builds a full stateye eye, which takes far longer
    than the simulation at 1M symbols. TDEC only needs the power histograms in two
    0.04 UI windows, 0.4 and 0.6 UI after the eye crossing, and the OMA of runs of
    8 or more (4 in a pattern without them, like PRBS7); those are counted here
    over every symbol and stateye's own Clause 95 solver takes it from there. The
    tests hold it to ``measure``. TDEC decides at the record's average power, so
    it is NaN once a level crosses that, even if the eye is open elsewhere.
    """
    from photonflux.tdec import reference_receiver
    from stateye.measurements.histogram_analysis import Qinv_BER, compute_tdec_r

    n, m = mw.shape
    y = np.empty(n * m, np.float32)
    lead = 16 * m                                 # the receiver's memory
    flat = np.concatenate([np.full(lead, mw[0, 0], np.float32), mw.ravel()])
    size = n // SLICES * m
    for i in range(0, n * m, size):
        y[i:i + size] = reference_receiver(flat[i:i + size + lead], ui / m, 1 / ui)[lead:]
    mean = y[len(y) // 2:].mean()

    # eye crossing, then whole symbols of delay from the best level split
    side = y > mean
    k = np.flatnonzero(side[1:] != side[:-1])
    phase = k + (mean - y[k]) / (y[k + 1] - y[k])
    cross = np.angle(np.exp(2j * np.pi * phase / m).mean()) / (2 * np.pi) % 1 * m
    core = np.arange(16, n - 16)

    def split(d):
        v = y[(core * m + cross + (d + 0.5) * m).astype(int)]
        return abs(v[symbol[core] == 1].mean() - v[symbol[core] == 0].mean())

    delay = cross + max(range(-1, 4), key=split) * m

    # OMA: the central 20% of the long runs, by slice
    edges = np.flatnonzero(np.diff(symbol)) + 1
    start, stop = np.r_[0, edges], np.r_[edges, n]
    run, inside = stop - start, stop < n - 8
    long = inside & (run >= 8)
    if len(set(symbol[start[long]])) < 2:
        long = inside & (run >= 4)
    total, count = np.zeros((2, SLICES)), np.zeros((2, SLICES))
    for a, b in zip(start[long], stop[long]):
        i, j = (int(round(a * m + delay + f * (b - a) * m)) for f in (0.4, 0.6))
        at = symbol[a], min(a * SLICES // n, SLICES - 1)
        total[at] += y[i:j].sum(dtype=float)
        count[at] += j - i

    # vertical histograms of both windows, by slice
    rows = 2048
    lo, hi = float(y.min()) - 1e-6, float(y.max()) + 1e-6
    dy = (hi - lo) / rows
    hist = np.zeros((SLICES, 2, rows))
    sums = y.reshape(SLICES, -1).sum(1, dtype=float)
    where = np.minimum(core * SLICES // n, SLICES - 1) * rows
    for w, centre in enumerate((0.4, 0.6)):
        for off in (-0.015, -0.005, 0.005, 0.015):
            x = core * m + delay + (centre + off) * m
            i = x.astype(int)
            v = y[i] + (y[i + 1] - y[i]) * (x - i)
            hist[:, w] += np.bincount(((v - lo) / dy).astype(int) + where,
                                      minlength=SLICES * rows).reshape(SLICES, rows)

    centres = lo + (np.arange(rows) + 0.5) * dy
    out: dict = {"tdec_db": [], "oma": []}
    for s in range(SLICES):
        with np.errstate(invalid="ignore", divide="ignore"):
            level = total[:, s:].sum(1) / count[:, s:].sum(1)
        oma = abs(level[1] - level[0])
        average = sums[s:].sum() / (y.size - s * size)
        eye = {"x": np.array([0.4, 0.6, 1.0]), "dx": 0.0, "y": centres, "dy": dy,
               "hd": np.vstack([hist[s:].sum(0), np.zeros(rows)]),
               "tidx": int(np.searchsorted(centres, average))}
        noise = compute_tdec_r(eye, {"average": average}, 0.0, 0.0, 0.0, TDEC_BER)
        out["oma"].append(float(oma))
        out["tdec_db"].append(float(10 * np.log10(oma / 2 / (Qinv_BER(TDEC_BER) * noise))))
    return out


def _binned(values, index, n_bins, keep=None):
    if keep is not None:
        values, index = values[keep], index[keep]
    count = np.bincount(index, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(index, values, n_bins) / count


# ---------------------------------------------------------------------------
# schematic -> rings -> result
# ---------------------------------------------------------------------------
def _find_rings(sch: dict, error) -> dict[str, tuple[dict, dict, dict]]:
    """ring name -> (ring, laser, pattern) settings with defaults filled in."""
    from catalog import CATALOG

    instances = sch.get("instances") or {}
    other = sorted(n for n, i in instances.items() if i["type"] not in PARTS)
    if other:
        raise error(
            "Long pattern steps a self-heating ring directly and has no model for "
            f"{', '.join(other)}. Use only CW lasers, pattern sources, self-heating "
            "ring modulators, optical terminators and grounds, or run a transient.")
    net = {}

    def find(x):
        while net.setdefault(x, x) != x:
            x = net[x]
        return x

    for w in sch.get("wires") or []:
        a, b = (w["from"], w["to"]) if isinstance(w, dict) else w
        net[find(a)] = find(b)
    members: dict[str, list[tuple[str, str]]] = {}
    for ep in list(net):
        members.setdefault(find(ep), []).append(tuple(ep.split(",")))

    def on_net(ep):
        return [(n, p, instances[n]["type"]) for n, p in members.get(find(ep), [])]

    def settings(name):
        inst = instances[name]
        out = {p["name"]: p["default"] for p in CATALOG[inst["type"]]["params"]}
        return {**out, **(inst.get("settings") or {})}

    def grounded(ep):
        return any(t == "ground" for _, _, t in on_net(ep))

    rings = {}
    for name in (n for n, i in instances.items() if i["type"] == "ring_mod_thermal"):
        light = [e for e in on_net(f"{name},pin") if e[0] != name]
        if len(light) != 1 or light[0][1:] != ("p1", "cw_laser") \
                or not grounded(f"{light[0][0]},p2"):
            raise error(f"{name}: Long pattern needs one CW laser wired straight to pin "
                        "(laser p1 to pin, p2 grounded).")
        drive = [n for n, p, t in on_net(f"{name},vp") if t == "prbs" and p == "p1"]
        if len(drive) != 1 or grounded(f"{name},vp") \
                or not grounded(f"{drive[0]},p2") or not grounded(f"{name},vn"):
            raise error(f"{name}: Long pattern needs one pattern source wired straight to vp "
                        "(source p1 to vp, with p2 and vn grounded).")
        if any(t != "opt_term" for n, _, t in on_net(f"{name},pout") if n != name):
            raise error(f"{name}: in Long pattern pout can only go to an optical terminator.")
        ring, laser, pattern = settings(name), settings(light[0][0]), settings(drive[0])
        pattern.setdefault("ui", 100e-12)
        if float(laser["ref_wavelength_nm"]) > 0:
            raise error(f"{light[0][0]}: Long pattern runs one carrier; set the WDM reference to 0.")
        if any(float(pattern[k]) for k in ("rj_ui", "sj_ui", "dj_ui", "dcd_ui")):
            raise error(f"{drive[0]}: Long pattern has no jitter model; set its jitter to 0.")
        if pattern["mode"] == "pulse":
            raise error(f"{drive[0]}: Long pattern needs mode nrz or pam4.")
        ring = {k: float(v) for k, v in ring.items()}
        bad = [k for k in ("radius_um", "n_g", "loss_db_m", "kappa2", "tau_th_s") if not ring[k] > 0]
        if bad:
            raise error(f"{name}: {', '.join(bad)} must be positive.")
        if not float(laser["power"]) > 0:
            raise error(f"{light[0][0]}: Long pattern needs a laser power above 0.")
        rings[name] = (ring, laser, pattern)
    if not rings:
        raise error("Long pattern needs a Microring Modulator, Self-Heating on the canvas.")
    return rings


def run(sch: dict, analysis: dict, log: list) -> dict:
    from simulate import NetlistError, parallel_map

    n = float(analysis.get("symbols") or 1_000_000)
    if not 1000 <= n <= MAX_SYMBOLS:
        raise NetlistError(f"symbols must be 1000 to {MAX_SYMBOLS:,}")
    n = int(n)
    n -= n % SLICES
    rings = _find_rings(sch, NetlistError)
    probes = {}                       # ring -> [(probe name, port)]
    for p in sch.get("probes") or []:
        name, port = p["at"].split(",")
        if name not in rings or port not in ("pout", "temp"):
            raise NetlistError(f"probe {p['name']}: Long pattern records pout and temp of "
                               "the self-heating rings. Move the probe there.")
        probes.setdefault(name, []).append((p["name"], port))
    if not probes:
        raise NetlistError("no probes: probe a ring's pout or temp")

    t0 = time.perf_counter()
    uis = {float(rings[r][2]["ui"]) for r in probes}
    if len(uis) > 1:
        raise NetlistError("Long pattern needs one symbol rate for every pattern source")
    ui = uis.pop()
    bins = min(BINS, n // 500)
    index = np.arange(n) * bins // n
    tables = {}
    for r in probes:
        key = repr(sorted(rings[r][2].items()))
        if key not in tables:
            try:
                tables[key] = drive_table(rings[r][2], n)
            except ValueError as e:
                raise NetlistError(f"{r}: {e}") from e

    def one(name):
        ring, laser, pattern = rings[name]
        cell, table, symbol = tables[repr(sorted(pattern.items()))]
        try:
            power, temp = solve_ring(ring, float(laser["power"]), cell, table, ui)
        except ValueError as e:
            raise NetlistError(f"{name}: {e}") from e
        ports = {port for _, port in probes[name]}
        out = {"temp": _binned(temp, index, bins)}
        if "pout" in ports:
            n_lv = 4 if pattern["mode"] == "pam4" else 2
            at = decision_sample(power, symbol, n_lv)
            # read each level on repeated symbols, where the ring has settled:
            # the plot then shows wander, and the eye shows wander plus ISI
            settled = np.r_[False, False, (symbol[2:] == symbol[1:-1])
                            & (symbol[1:-1] == symbol[:-2])]
            out["pout"] = [_binned(power[:, at], index, bins, settled & (symbol == lv))
                           for lv in range(n_lv)]
            out["eye"] = fold(power, symbol, n_lv)
            if n_lv == 2:
                try:
                    out["eye"].update(tdec_by_skip(power, symbol, ui))
                except ImportError:               # stateye is an optional extra
                    pass
        return out

    names = list(probes)
    solved = dict(zip(names, parallel_map(one, names, warm_first=False)))
    traces, eyes = [], {}
    for name in names:
        tau = rings[name][0]["tau_th_s"]
        if tau < 50 * ui:
            log.append(f"WARNING {name}: tau_th_s is {tau / ui:.3g} symbols. Long pattern holds "
                       "the temperature over each symbol, so below about 50 symbols the error "
                       "passes 1% of the swing. Use a transient.")
        lam, las = rings[name][0]["lambda_nm"], float(rings[name][1]["wavelength_nm"])
        if abs(lam - las) > 1e-6:
            log.append(f"WARNING {name}: its laser wavelength is {lam:g} nm but the laser is "
                       f"at {las:g} nm. The ring uses its own setting.")
        for probe, port in probes[name]:
            if port == "temp":
                traces.append({"name": probe, "probe": probe, "domain": "electrical",
                               "unit": "V", "values": solved[name]["temp"].tolist()})
                continue
            eyes[probe] = solved[name]["eye"]
            levels = solved[name]["pout"]
            for lv in reversed(range(len(levels))):
                traces.append({"name": f"{probe} level {lv}", "probe": probe,
                               "domain": "optical", "unit": "mW",
                               "values": levels[lv].tolist()})
            for part, k in (("whole record", 0), ("second half", SLICES // 2)):
                if "tdec_db" in eyes[probe]:
                    v = eyes[probe]["tdec_db"][k]
                    log.append(f"{probe}: TDEC, {part}: "
                               + (f"{v:.2f} dB" if np.isfinite(v) else "undefined, a level crosses the average power")
                               + f" (BER {TDEC_BER:g}, BT4 receiver at baud/2)")
            q = max(1, bins // 50)
            log.append(f"{probe}: level " + ", ".join(
                f"{lv} drifts {np.nanmean(v[:q]):.4g} -> {np.nanmean(v[-10 * q:]):.4g} mW"
                for lv, v in enumerate(levels)))
    log.insert(0, f"long pattern: {n:,} symbols, {n * ui * 1e6:.3g} us, {SPS} samples/UI, "
                  f"{len(names)} ring{'s' * (len(names) > 1)} in {time.perf_counter() - t0:.2f}s")
    return {"kind": "long", "x": ((np.arange(bins) + 0.5) * n / bins * ui).tolist(),
            "xlabel": "time [s]", "traces": traces, "eyes": eyes}
