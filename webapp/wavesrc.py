"""Waveform builders for the pattern (PRBS) and PWL sources.

The sources are compiled as closures over precomputed (t, v) breakpoint
arrays — a transient-friendly piecewise-linear waveform evaluated with
``jnp.interp`` (clamped at both ends). Everything here is plain numpy at
netlist-build time; nothing is traced.

PRBS conventions:
  * Fibonacci LFSR taps PRBS_TAPS below (IEEE 802.3 PRBS-13 for order 13),
    seed != 0. Same sequences as photonflux.signals.prbs, started at a
    different phase.
  * PAM4 is Gray-coded: bit pairs 00,01,11,10 -> symbol levels 0,1,2,3.
  * TX FFE is a symbol-spaced FIR [pre2, pre, main, post, post2]; ``ffe_pre``,
    ``ffe_post``, ``ffe_pre2`` and ``ffe_post2`` are the side taps relative to the main cursor, linear and
    signed (c(-1)/c(0), c(+1)/c(0); negative = de-emphasis, 0 = tap off).
  * Jitter offsets per UI boundary: RJ (Gaussian, sigma in UI), PJ
    (sinusoidal, amplitude in UI), DCD (alternating +-d/2).

RLM predistortion: with ``rlm_vpi`` > 0 the level ladder is warped so the
*optical* eye of a quadrature-biased MZM (T = 0.5 + 0.5*sin(pi*v/vpi)) has
equally spaced levels: v_k = (vpi/pi) * asin(2*T_k - 1) with T_k linearly
spaced between the transmissions reached at v0/v1. ``level1_shift`` and
``level2_shift`` move the inner PAM4 levels directly, by a share of the swing,
for modulators with another curve (a ring).
"""
from __future__ import annotations

import functools
import hashlib

import numpy as np

# Feedback taps as exponents of G(x), excluding the x^0 term. Most orders take
# a primitive trinomial, but degree 13 has none — PRBS-13 is the four-term
# IEEE 802.3 polynomial (the pattern 802.3bs/cd specify for TDECQ), which is
# why the tap values are tuples of arbitrary length rather than pairs.
PRBS_TAPS = {7: (7, 6), 9: (9, 5), 11: (11, 9),
             13: (13, 12, 2, 1),          # x^13 + x^12 + x^2 + x + 1
             15: (15, 14), 23: (23, 18), 31: (31, 28)}

EDGE_PTS = 9      # samples across one raised-cosine edge


def prbs_bits(order: int, n: int, seed: int = 1) -> np.ndarray:
    """First n bits of PRBS-<order> from the standard LFSR (seed != 0)."""
    if order not in PRBS_TAPS:
        raise ValueError(f"PRBS order must be one of {sorted(PRBS_TAPS)}")
    taps = PRBS_TAPS[order]
    state = int(seed) & ((1 << order) - 1) or 1
    out = np.empty(max(n, order), dtype=np.int8)
    out[:order] = state >> np.arange(order) & 1
    # a bit is the sum (modulo 2) of the bits t before it, over the taps t; so
    # is it of the bits t s before it, for any power of two s (the polynomial
    # squared): whole stretches at once
    done, s = order, 1
    while done < n:
        while 2 * s * order <= done:
            s *= 2
        m = min(n - done, s * min(taps))
        out[done:done + m] = np.bitwise_xor.reduce(
            [out[done - t * s:done - t * s + m] for t in taps])
        done += m
    return out[:n]


@functools.cache
def sspr_bits() -> np.ndarray:
    """One period of the Short Stress Pattern Random, OIF-CEI-03.1 2.D.2.

    Four blocks, then their inverse: PRBS28 from seed 0x0080080 (5437 bits); a
    1 and 72 zeros; PRBS28 from all ones (5437 bits); and block 1 without its
    last 3 bits, differentially encoded so that a 0 toggles the output.
    """
    def prbs28(seed: int) -> list[int]:
        b = [seed >> i & 1 for i in range(27, -1, -1)]
        for i in range(28, 5437):
            b.append(b[i - 25] ^ b[i - 28])
        return b

    first = prbs28(0x0080080)
    toggled = np.cumsum(1 - np.array(first[:-3])) % 2
    half = np.concatenate([first, [1], np.zeros(72, int), prbs28(0xFFFFFFF), toggled])
    return np.concatenate([half, 1 - half]).astype(np.int8)


SEQUENCES = ("prbs", "prbs+oma", "square", "staircase", "sspr")
DATA_SEQUENCES = ("prbs", "prbs+oma", "sspr")   # pseudo-random: BER can be counted
# "prbs+oma" runs: the first block sits past the settling a flow and stateye
# drop, then one every 512 symbols. Denser blocks skew TDECQ: their
# full-swing edges after a settled level are worst-case ISI that fills the
# SER-target tail of a short record (every 256 UI read 10.7 dB on example 46
# against 4.7 dB for a full PRBS-13Q).
OMA_RUNS_EVERY = 512
OMA_RUNS_START = 64
RUN_UI_MAX = 64


def _symbols(settings: dict, nsym: int) -> np.ndarray:
    """Symbol fractions in [0, 1]: NRZ 0/1, PAM4 Gray {0,1/3,2/3,1}.

    ``sequence`` picks the pattern (``run_ui`` symbols per run):

    - ``prbs``: the PRBS (PAM4: PRBS bits Gray-paired, i.e. PRBS13Q at
      order 13).
    - ``prbs+oma``: the PRBS with a run of the top level then a run of the
      bottom level written over it every 512 symbols (from symbol 16) --
      PAM4 at least 7 threes / 6 zeros, NRZ at least 8 ones / 8 zeros -- so
      OMA_outer (TDECQ) and OMA_8180 (TDEC) are measurable on a record far
      shorter than a full PRBS-13Q period.
    - ``square``: alternating runs of the top and bottom level (OMA,
      extinction ratio, settled levels).
    - ``staircase``: PAM4 0,1,2,3,2,1,... runs (level linearity, RLM);
      NRZ falls back to ``square``.
    - ``sspr``: the OIF Short Stress Pattern Random, repeated (NRZ only).
    """
    mode = str(settings.get("mode", "nrz"))
    order = int(settings.get("order", 7))
    seed = int(settings.get("seed", 1))
    seq = str(settings.get("sequence", "prbs"))
    run = float(settings.get("run_ui", 8))
    if not 1 <= run <= RUN_UI_MAX:
        raise ValueError(f"run_ui must be 1..{RUN_UI_MAX} UI")
    run = int(run)
    if seq not in SEQUENCES:
        raise ValueError(f"sequence must be one of {SEQUENCES}")
    if mode == "pulse":
        f = np.zeros(nsym)
        f[min(4, nsym - 1)] = 1.0        # one-UI pulse after a short runway
        return f
    pam4 = mode == "pam4"
    if seq == "sspr":
        if pam4:
            raise ValueError("the sspr sequence is NRZ; set mode to nrz")
        return np.resize(sspr_bits(), nsym).astype(float)
    k = np.arange(nsym) // run
    if seq == "square" or (seq == "staircase" and not pam4):
        return (k % 2 == 0).astype(float)
    if seq == "staircase":
        return np.array([0, 1, 2, 3, 2, 1], float)[k % 6] / 3.0
    if pam4:
        first, second = prbs_bits(order, 2 * nsym, seed).reshape(-1, 2).T
        f = (2 * first + (first ^ second)).astype(float) / 3.0    # Gray
    else:
        f = prbs_bits(order, nsym, seed).astype(float)
    if seq == "prbs+oma":
        n_top = max(run, 7 if pam4 else 8)
        n_bot = max(run, 6 if pam4 else 8)
        for s0 in range(OMA_RUNS_START, nsym, OMA_RUNS_EVERY):
            f[s0:s0 + n_top] = 1.0
            f[s0 + n_top:s0 + n_top + n_bot] = 0.0
    return f


def _levels(settings: dict, frac: np.ndarray) -> np.ndarray:
    """Fractions -> drive levels: RLM warp, then linear map v0..v1."""
    v0 = float(settings.get("v0", -0.5))
    v1 = float(settings.get("v1", 0.5))
    shift = [float(settings.get(f"level{i}_shift", 0.0)) for i in (1, 2)]
    if any(shift) and str(settings.get("mode")) == "pam4":
        thirds = np.arange(4) / 3.0
        frac = np.interp(frac, thirds, thirds + [0.0, *shift, 0.0])
    rlm_vpi = float(settings.get("rlm_vpi", 0.0))
    if rlm_vpi > 0.0:
        # equal *optical* spacing on T(v) = 0.5 + 0.5 sin(pi v / vpi):
        # ladder endpoints keep their drive levels, inner levels are warped
        # through the exact inverse. Requires |v0|,|v1| <= vpi/2.
        def trans(v: float) -> float:
            v = float(np.clip(v, -rlm_vpi / 2, rlm_vpi / 2))
            return 0.5 + 0.5 * np.sin(np.pi * v / rlm_vpi)

        tk = trans(v0) + frac * (trans(v1) - trans(v0))
        return (rlm_vpi / np.pi) * np.arcsin(np.clip(2.0 * tk - 1.0, -1, 1))
    return v0 + frac * (v1 - v0)


def level_map(settings: dict) -> tuple[float, float] | None:
    """(v0, v1 - v0) when the drive is v0 + (v1 - v0) * g(t), g being the same
    pattern built for v0 = 0, v1 = 1: every sequence, pulse and QAM drive
    (TX FFE included) except the RLM-warped ladder (rlm_vpi > 0). The netlist then
    bakes g and passes the levels at run time, so a level change (a bias
    sweep, an optimizer step) reuses the compiled circuit."""
    if float(settings.get("rlm_vpi", 0.0)) > 0.0:
        return None
    v0 = float(settings.get("v0", -0.5))
    return v0, float(settings.get("v1", 0.5)) - v0


def flat_shape() -> tuple[np.ndarray, np.ndarray]:
    """The baked shape of a flat drive (v0 == v1, e.g. a flow's DC-bias
    step): with zero gain no pattern, FFE or jitter shows, so one canonical
    shape serves them all and editing them never recompiles that circuit."""
    return np.array([0.0, 1.0]), np.zeros(2)


def _ffe_tap(settings: dict, name: str) -> float:
    """Side tap relative to the main cursor (linear, signed). The legacy
    ``<name>_db`` knob (tap = -10^(-dB/20), 0 dB = off) still drives an
    unset tap."""
    tap = float(settings.get(name, 0.0))
    db = float(settings.get(name + "_db", 0.0))
    if tap == 0.0 and db > 0.0:
        tap = -(10.0 ** (-db / 20.0))
    return tap


def _tx_ffe(settings: dict, levels: np.ndarray) -> np.ndarray:
    """Symbol-spaced [pre2, pre, main, post, post2] FIR, taps relative to the main cursor."""
    pre2, pre, post, post2 = (_ffe_tap(settings, "ffe_" + k)
                              for k in ("pre2", "pre", "post", "post2"))
    if not any((pre2, pre, post, post2)):
        return levels
    # peak-constrained normalisation: transitions reach full swing, runs of
    # identical symbols sit de-emphasised — the standard TX FFE behaviour
    taps = np.array([pre2, pre, 1.0, post, post2])
    taps = taps / np.abs(taps).sum()
    mid = 0.5 * (levels.min() + levels.max())
    x = levels - mid           # pre-emphasise around the ladder midpoint
    # y[k] = pre2*x[k+2] + pre*x[k+1] + main*x[k] + post*x[k-1] + post2*x[k-2]
    y = np.convolve(x, taps, mode="full")[2:2 + len(x)]
    return y + mid


def _edge_offsets(settings: dict, nsym: int, ui: float) -> np.ndarray:
    """Per-boundary time offsets [s]: RJ + SJ + DJ + DCD (in UI units).

    RJ is Gaussian (rms). SJ is sinusoidal (peak amplitude at sj_freq). DJ is
    dual-Dirac: every edge moves by +DJ/2 or -DJ/2 at random, so ``dj_ui`` is
    the peak-to-peak DJ(dd) of the TJ = DJ + 2*Q*RJ budget. (``pj_ui`` /
    ``pj_freq`` are the old names for SJ and are still read.)
    """
    rj = float(settings.get("rj_ui", 0.0))
    sj = float(settings.get("sj_ui", settings.get("pj_ui", 0.0)))
    sj_f = float(settings.get("sj_freq", settings.get("pj_freq", 10e6)))
    dj = float(settings.get("dj_ui", 0.0))
    dcd = float(settings.get("dcd_ui", 0.0))
    if rj == 0.0 and sj == 0.0 and dj == 0.0 and dcd == 0.0:
        return np.zeros(nsym + 1)
    rng = np.random.default_rng(int(settings.get("seed", 1)) + 12345)
    k = np.arange(nsym + 1, dtype=float)
    off = np.zeros(nsym + 1)
    if rj > 0:
        off += rj * rng.standard_normal(nsym + 1)
    if sj > 0:
        off += sj * np.sin(2 * np.pi * sj_f * k * ui)
    if dj > 0:
        off += np.where(rng.random(nsym + 1) < 0.5, -dj / 2, dj / 2)
    if dcd > 0:
        off += np.where(k % 2 == 0, +dcd / 2, -dcd / 2)
    return np.clip(off, -0.4, 0.4) * ui


def prbs_waveform(settings: dict, span: float) -> tuple[np.ndarray, np.ndarray]:
    """(t, v) breakpoints for the pattern source covering [0, span]."""
    ui = float(settings.get("ui", 100e-12))
    tr = min(float(settings.get("tr", 20e-12)), 0.6 * ui)
    nsym = max(4, min(int(np.ceil(span / ui)) + 2, 1_000_000))
    frac = _symbols(settings, nsym)
    lv = _tx_ffe(settings, _levels(settings, frac))
    # a pulse-response (COM) run needs the clean single-UI pulse: jitter
    # would move its two edges and corrupt the extracted response
    off = (np.zeros(nsym + 1) if str(settings.get("mode")) == "pulse"
           else _edge_offsets(settings, nsym, ui))

    # raised-cosine edge template centred on each symbol boundary
    s = np.linspace(0.0, 1.0, EDGE_PTS)
    shape = 0.5 * (1.0 - np.cos(np.pi * s))
    a, b = lv[:-1, None], lv[1:, None]
    edge = (np.arange(1, nsym) * ui + off[1:nsym] - tr / 2)[:, None]
    ts, vs = edge + s * tr, a + (b - a) * shape
    # a boundary without a step is one point
    flat = b[:, 0] == a[:, 0]
    ts[flat, 0], vs[flat, 0] = edge[flat, 0] + tr / 2, b[flat, 0]
    keep = np.ones(ts.shape, bool)
    keep[flat, 1:] = False
    t = np.concatenate([[0.0], ts[keep], [nsym * ui + 10 * ui]])
    v = np.concatenate([lv[:1], vs[keep], lv[-1:]])
    # jitter can (rarely) reorder points; enforce strict monotonicity
    return np.maximum.accumulate(t + np.arange(len(t)) * 1e-18), v


def pwl_waveform(settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """Parse the PWL source's `data` text: 't v' or 't,v' per line/pair."""
    raw = str(settings.get("data", "") or "")
    toks = [x for x in raw.replace(",", " ").split() if x]
    if len(toks) < 4 or len(toks) % 2:
        raise ValueError(
            "PWL source needs at least two 't v' breakpoint pairs "
            "(one per line, comma or space separated)")
    vals = np.asarray([float(x) for x in toks], dtype=float)
    t, v = vals[0::2], vals[1::2]
    if np.any(np.diff(t) <= 0):
        raise ValueError("PWL breakpoint times must be strictly increasing")
    return t, v


# ---------------------------------------------------------------------------
# QAM symbol maps + RRC pulse shaping (coherent transceiver, ALE-77)
#
# Square Gray-coded QAM: the transmitted symbol integer's bits split into an
# I half (high bits) and a Q half (low bits); each half Gray-codes onto an
# odd-integer PAM ladder so nearest-neighbour points differ by exactly one
# bit. The constellation is normalised to unit average power. QPSK is the
# M = 4 case. These regenerate the exact TX symbols for the data-aided
# coherent DSP (webapp/coherent.py), the same way `_symbols` feeds linkpost.
# ---------------------------------------------------------------------------

QAM_ORDERS = {"qpsk": 4, "qam16": 16, "qam64": 64}


def qam_order(settings: dict | str | int) -> int:
    """Constellation size M from a source settings dict, mode name, or int."""
    if isinstance(settings, dict):
        mode = str(settings.get("qam", settings.get("mode", "qpsk")))
    else:
        mode = settings
    if isinstance(mode, (int, float)):
        m = int(mode)
    else:
        m = QAM_ORDERS.get(str(mode).lower(), 0)
    if m not in (4, 16, 64, 256):
        raise ValueError(f"QAM order must be one of {sorted(QAM_ORDERS)} "
                         "(qpsk/qam16/qam64)")
    return m


def qam_bits_per_symbol(m: int) -> int:
    return int(round(np.log2(m)))


def _gray(i: int) -> int:
    return i ^ (i >> 1)


def qam_constellation(m: int) -> np.ndarray:
    """Unit-average-power square QAM points indexed by transmitted symbol.

    `const[s]` is the complex point for symbol integer `s in [0, m)`; its bits
    (MSB-first, I half then Q half) place it on the Gray-coded PAM grid.
    """
    L = int(round(np.sqrt(m)))
    if L * L != m:
        raise ValueError("only square QAM (m = 4, 16, 64, 256) is supported")
    mbits = qam_bits_per_symbol(L * L) // 2      # bits per axis
    pts = np.zeros(m, dtype=complex)
    for iI in range(L):
        for iQ in range(L):
            sym = (_gray(iI) << mbits) | _gray(iQ)
            pts[sym] = (2 * iI - (L - 1)) + 1j * (2 * iQ - (L - 1))
    pts /= np.sqrt(np.mean(np.abs(pts) ** 2))    # unit average power
    return pts


def qam_symbols(settings: dict, nsym: int) -> np.ndarray:
    """Complex, unit-power QAM symbols from the source PRBS (data-aided TX)."""
    m = qam_order(settings)
    order = int(settings.get("order", 15))
    seed = int(settings.get("seed", 1))
    bps = qam_bits_per_symbol(m)
    bits = prbs_bits(order, bps * nsym, seed).astype(int)
    const = qam_constellation(m)
    idx = np.zeros(nsym, dtype=int)
    for b in range(bps):
        idx = (idx << 1) | bits[b::bps][:nsym]
    return const[idx]


def qam_drive_waveform(settings: dict,
                       span: float) -> tuple[np.ndarray, np.ndarray]:
    """(t, v) drive for one QAM rail (I or Q) — RRC-shaped, scaled to v0..v1.

    Feeds the IQ modulator's I or Q electrode: the ``qam_drive`` setting picks
    the real or imaginary part of the RRC-pulse-shaped QAM symbol stream,
    mapped to [v0, v1] around their midpoint (full-scale symbol = the rail
    peak). ``sps`` samples per UI; ``rrc_beta`` roll-off.
    """
    ui = float(settings.get("ui", 100e-12))
    sps = max(int(settings.get("sps", 16)), 2)
    beta = float(settings.get("rrc_beta", 0.1))
    v0 = float(settings.get("v0", -0.5))
    v1 = float(settings.get("v1", 0.5))
    rail = str(settings.get("qam_drive", "i")).lower()
    m = qam_order(settings)
    nsym = max(8, min(int(np.ceil(span / ui)) + 2, 2_000_000))
    syms = qam_symbols(settings, nsym)
    comp = syms.real if rail == "i" else syms.imag
    # normalise so the outermost rail level hits full swing (v0..v1)
    peak = float(np.max(np.abs(qam_constellation(m).real))) or 1.0
    frac = comp / peak                                   # in [-1, 1]
    mid = 0.5 * (v0 + v1)
    amp = 0.5 * (v1 - v0)
    up = np.zeros(nsym * sps)
    up[::sps] = frac
    h = rrc_taps(beta, sps, 12)
    shaped = np.convolve(up, h * np.sqrt(sps), mode="same")
    v = mid + amp * shaped
    t = np.arange(len(v)) * (ui / sps)
    t = np.append(t, t[-1] + 10 * ui)
    v = np.append(v, mid)
    return t, v


def rrc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """Root-raised-cosine FIR (unit-energy), span symbols each side, sps/UI."""
    beta = float(np.clip(beta, 1e-6, 1.0))
    n = np.arange(-span * sps, span * sps + 1, dtype=float)
    t = n / sps                                  # time in symbols
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 - beta + 4.0 * beta / np.pi
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-9:
            h[i] = (beta / np.sqrt(2.0)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = (np.sin(np.pi * ti * (1 - beta))
                   + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    return h / np.sqrt(np.sum(h ** 2))


def wave_key(kind: str, t: np.ndarray, v: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(t.tobytes())
    h.update(v.tobytes())
    return f"{kind}:{h.hexdigest()[:16]}"


def noise_bank(inst: str, seeds: int, span: float, bw: float,
               master_seed: int = 1) -> tuple[np.ndarray, float]:
    """(bank, dt_n): unit-variance Gaussian samples, shape (seeds, N).

    Each instance gets an independent, reproducible stream (seeded from the
    master seed + a stable hash of the instance name). Samples are spaced
    dt_n = 1/(2*bw) and linearly interpolated by the components; scaled by
    sqrt(PSD/(2*dt_n)) the process has exactly the target one-sided PSD at
    low frequency, shaped by the interpolation kernel as sinc^4(f*dt_n):
    -0.45 dB at bw/4, -1.8 dB at bw/2, -7.8 dB at bw. Pick bw at least twice
    the receiver bandwidth so the band it integrates is flat.
    """
    dt_n = 1.0 / (2.0 * max(bw, 1e6))
    n = max(int(np.ceil(span / dt_n)) + 4, 16)
    salt = int(hashlib.sha256(inst.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng((int(master_seed) * 100003 + salt) % 2**63)
    return rng.standard_normal((max(int(seeds), 1), n)), dt_n


def span_bucket(t_stop: float) -> float:
    """Round the needed span up to a power-of-2 ns so small t_stop tweaks
    reuse the compiled circuit (the waveform is baked into the model)."""
    ns = max(t_stop, 1e-9) / 1e-9
    return (2.0 ** int(np.ceil(np.log2(ns)))) * 1e-9
