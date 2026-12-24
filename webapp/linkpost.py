"""Serial-link post-processing: BER report, bathtub, RX EQ, pulse/COM.

Everything here is data-aided: the PRBS source's settings regenerate the
exact transmitted symbol sequence (`wavesrc._symbols`), so alignment,
equalizer design and error counting use the known data — no CDR, no blind
adaptation. Conventions:

  * decision samples: symbol lag from the correlation peak, sampling phase
    at the centre of the bathtub floor (as a BERT picks it), symbol-spaced
  * an Rx ADC block quantizes the decision samples (plus its input noise and
    aperture jitter) before the equalizer sees them
  * RX FFE/DFE designed by data-aided least squares (the Wiener solution
    computed from the record itself); the DFE feeds back known symbols
  * Q-fit BER: per-eye Q = (mu2 - mu1)/(sigma1 + sigma2), each eye's error
    rate 0.5*erfc(Q/sqrt(2)); PAM4 (Gray) BER = sum over the three eyes / 4
    (each eye is crossed by two of the four equiprobable levels, and a
    symbol slip there costs one of the symbol's two bits)
  * bathtub: Q(phase) across the UI from per-phase Gaussian fits
  * ISI-limited figure of merit (pulse mode): half the equalized eye
    (cursor / (2 (L-1)) for L levels) over the RMS residual ISI of random
    equiprobable data, FOM = 20*log10(half-eye / sigma_isi)
"""
from __future__ import annotations

import numpy as np

import wavesrc


# math.erfc is scalar; a tiny vectorized wrapper keeps the module scipy-free
def _erfc(x):
    from math import erfc as _e
    return np.vectorize(_e)(x)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _uniform(t, v, ui, osr=16):
    """Resample onto an osr-per-UI grid; returns (dt, samples)."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    dt = ui / osr
    n = int(np.floor((t[-1] - t[0]) / dt))
    tu = t[0] + np.arange(n) * dt
    return tu, np.interp(tu, t, v)


def _tdecq_report(t, values, pattern: dict, ui: float, cfg: dict,
                  log: list) -> dict | None:
    """IEEE TDECQ of a PAM-4 *optical* probe via stateye, raw and through
    the lane rate's reference equalizer (802.3dj: 15-tap FFE + 1 DFE tap;
    802.3cd: 5-tap FFE) designed on the known source pattern.

    TDECQ proper uses OMA_outer, which needs a run of 7 threes and 6 zeros
    (a full PRBS-13Q, or the source's sequence=prbs+oma). Records without
    them fall back to TDECQ on the crossing-point OMA (``tdecq_xp``) and
    say so.
    """
    try:
        from photonflux import tdec
        from photonflux.ref_equalizer import common_family, oma_families
    except ImportError as exc:
        log.append(f"link report: TDECQ needs stateye ({exc})")
        return None
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1], dt)
    p = np.interp(tu, t, np.asarray(values, float))
    nsym = int(np.ceil((tu[-1] - tu[0]) / ui)) + 1
    sym = np.rint(_tx_fracs(pattern, nsym) * 3).astype(int)
    # S credits measured scope noise back to the transmitter; a simulated
    # probe has none
    s_noise = float(cfg.get("tdecq_s_noise", 0.0))
    ser = cfg.get("tdecq_ser")
    ref = tdec.tdecq_reference(1.0 / ui)
    kw = dict(s_noise_mW=s_noise,
              ser=ref["ser"] if ser in (None, "", "auto") else float(ser),
              strict=False, nx=256, ny=1024)      # the Eye tab's histogram
    try:
        raw = tdec.measure_pam4(p, dt, 1.0 / ui, ffe_taps=0, symbols=sym, **kw)
        # the raw eye is also the equalizer's OMA reference: analyse it once
        eq = tdec.measure_pam4(p, dt, 1.0 / ui, symbols=sym,
                               oma_reference=oma_families(raw), **kw)
    except Exception as exc:  # noqa: BLE001 -- an optional report line must
        # never take the transient result down with it
        log.append(f"link report: TDECQ unavailable "
                   f"({type(exc).__name__}: {exc})")
        return None

    fam = common_family(raw, eq)
    v_eq, v_raw = (float(m.get(f"tdecq_{fam}", np.nan)) for m in (eq, raw))
    if not np.isfinite(v_eq):
        log.append("link report: TDECQ undefined (eye closed)")
        return None
    b = eq.get("dfe_b") or []
    log.append(f"link report: TDECQ {v_eq:.3f} dB with the {ref['standard']} "
               f"reference equalizer ({len(eq['ffe_taps'])}-tap FFE"
               + (f" + DFE b {b[0]:.3f}" if b else "")
               + f", C_eq {eq['ceq']:.3f}), "
               + (f"{v_raw:.3f} dB unequalized" if np.isfinite(v_raw)
                  else "unequalized eye closed")
               + ("" if fam == "outer" else
                  "; OMA_outer needs runs of 7 threes and 6 zeros (set the "
                  "PRBS source's sequence to prbs+oma), so this is TDECQ on "
                  "the crossing-point OMA"))
    return {"tdecq_db": v_eq, "tdecq_raw_db": v_raw if np.isfinite(v_raw) else None,
            "family": fam,
            "s_noise_mw": s_noise, "ser": kw["ser"],
            "ceq": eq["ceq"], "ffe_taps": eq["ffe_taps"], "dfe_b": b,
            "standard": ref["standard"],
            "oma_mw": float(eq.get(f"oma_{fam}", np.nan))}


def _tx_fracs(pattern: dict, nsym: int) -> np.ndarray:
    return wavesrc._symbols(pattern, nsym)


def _levels_of(pattern: dict) -> int:
    return 4 if str(pattern.get("mode", "nrz")) == "pam4" else 2


def _align(samples: np.ndarray, tx: np.ndarray, osr: int,
           skip: int) -> tuple[int, int, float]:
    """Best (phase, symbol lag) by correlating each phase's symbol stream
    with the transmitted fractions. Returns (phase, lag, corr)."""
    nsym_rec = len(samples) // osr
    tx_z = tx[:nsym_rec] - tx[:nsym_rec].mean()
    best = (0, 0, -np.inf)
    for ph in range(osr):
        s = samples[ph::osr][:nsym_rec]
        if len(s) < skip + 32:
            continue
        s_z = s - s.mean()
        # search integer symbol lags: RX sample k corresponds to TX k - lag
        # (up to 32 UI of link latency, e.g. a dispersive fiber's transit)
        for lag in range(0, 33):
            a = s_z[skip + lag:]
            b = tx_z[skip:len(tx_z) - lag] if lag else tx_z[skip:]
            m = min(len(a), len(b))
            if m < 32:
                continue
            c = float(np.dot(a[:m], b[:m]) /
                      (np.linalg.norm(a[:m]) * np.linalg.norm(b[:m]) + 1e-30))
            if c > best[2]:
                best = (ph, lag, c)
    return best


def _adc(samples: np.ndarray, phase: int, osr: int, nsym: int, ui: float,
         adc: dict, seed: int) -> tuple[np.ndarray, dict]:
    """Baud-rate ADC: one sample per UI at ``phase`` with input noise and
    aperture jitter, quantized mid-rise to n_bits over the full scale.
    The noise draw is fixed by ``seed``, so an optimizer sees a smooth cost."""
    rng = np.random.default_rng(1000 + seed)
    k = np.arange(nsym) * osr + phase
    k = k[k < len(samples)].astype(float)
    pos = k + rng.standard_normal(len(k)) * adc["jitter_rms"] / ui * osr
    y = np.interp(pos, np.arange(len(samples)), samples)
    y = y + rng.standard_normal(len(y)) * adc["noise_rms"]
    if not 1 <= adc["n_bits"] <= 16 or not float(adc["n_bits"]).is_integer():
        raise ValueError("Rx ADC resolution must be an integer from 1 to 16 bits")
    n_bits = int(adc["n_bits"])
    if adc["vfs"] < 0.0:
        raise ValueError("Rx ADC full-scale range (vfs) must be >= 0")
    # range on the settled half of the record: a start-up transient (an
    # offset loop acquiring) must not set the full scale
    tail = y[len(y) // 2:]
    if len(tail) == 0:
        raise ValueError("Rx ADC received no samples to quantize")
    if adc["vfs"] > 0.0:
        mid, vfs = float(tail.mean()), float(adc["vfs"])
        clipped = float(np.mean(np.abs(tail - mid) > vfs / 2))
    else:
        mid = 0.5 * float(tail.max() + tail.min())
        vfs = max(float(np.ptp(tail)), 1e-12)
        clipped = 0.0
    lsb = vfs / 2 ** n_bits
    code = np.floor((y - mid) / lsb)
    top = 2 ** (n_bits - 1)
    return ((np.clip(code, -top, top - 1) + 0.5) * lsb + mid,
            {"n_bits": n_bits, "vfs": vfs, "lsb": lsb, "clipped": clipped,
             "noise_rms": float(adc["noise_rms"]),
             "jitter_rms": float(adc["jitter_rms"])})


def _slicer_snr_db(eq: np.ndarray, tx: np.ndarray, nlv: int) -> float:
    """Slicer SNR: level variance over the mean-square error about each
    level's own mean (ISI + noise + quantization)."""
    err = np.zeros(len(eq))
    mus = np.zeros(len(eq))
    for f in np.linspace(0, 1, nlv):
        sel = np.isclose(tx, f, atol=1e-6)
        if sel.any():
            mus[sel] = eq[sel].mean()
            err[sel] = eq[sel] - mus[sel]
    return float(10.0 * np.log10(np.var(mus) / (np.mean(err ** 2) + 1e-30)
                                 + 1e-30))


def _ls_equalize(y: np.ndarray, a: np.ndarray, n_ffe: int, n_dfe: int,
                 skip: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data-aided least-squares FFE(+DFE): min ||a_k - w.y_k - b.a_prev||.

    y: symbol-spaced RX samples aligned to a (targets). Returns
    (equalized, ffe_taps, dfe_taps). n_ffe = 0 -> pass-through.
    """
    n = min(len(y), len(a))
    y, a = y[:n], a[:n]
    if n_ffe <= 0:
        return y, np.array([1.0]), np.zeros(0)
    pre = n_ffe // 2
    # stop where the pre-cursor taps would read past the record
    k = np.arange(skip + n_ffe + n_dfe, n - pre)
    A = np.concatenate([y[k[:, None] + pre - np.arange(n_ffe)],
                        a[k[:, None] - 1 - np.arange(n_dfe)]], axis=1)
    b = a[k]
    # fit about the means: without an offset term, a signal that is not centred
    # like the 0..1 targets makes the taps, above all the DFE's, supply it
    w, *_ = np.linalg.lstsq(A - A.mean(axis=0), b - b.mean(), rcond=None)
    eq = (A - A.mean(axis=0)) @ w + b.mean()
    ffe, dfe = w[:n_ffe], w[n_ffe:]
    # rebuild the full-length equalized stream (aligned with `a[start:]`)
    return eq, ffe, dfe


def _time_on_equalized(samples: np.ndarray, tx: np.ndarray, osr: int,
                       phase: int, lag: int, skip: int, n_ffe: int,
                       n_dfe: int, ui: float, adc: dict) -> tuple[int, int]:
    """(phase, lag) with the best slicer SNR after a least-squares equalizer.

    Searches half a UI around the received eye's centre, for each number of
    FFE pre-cursor taps from 0 to n_ffe // 2. A negative lag means that the
    FFE's middle tap reads a later symbol than its main one."""
    nlv, centre = len(np.unique(tx)), lag * osr + phase
    best = (-np.inf, phase, lag)
    for at in range(centre - n_ffe // 2 * osr - osr // 2, centre + osr // 2 + 1):
        lag_i, phase_i = divmod(at, osr)
        y, _ = _adc(samples, phase_i, osr, len(samples) // osr, ui, adc, 0)
        eq, _, _ = _ls_equalize(_from_lag(y, lag_i), tx, n_ffe, n_dfe, skip)
        a = tx[skip + n_ffe + n_dfe:][:len(eq)]
        best = max(best, (_slicer_snr_db(eq, a, nlv), phase_i, lag_i))
    return best[1:]


def _from_lag(y: np.ndarray, lag: int) -> np.ndarray:
    """RX samples indexed by the TX symbol they carry."""
    return y[lag:] if lag >= 0 else np.concatenate([np.full(-lag, y[0]), y])


def _lms_equalize(y: np.ndarray, a: np.ndarray, n_ffe: int, n_dfe: int,
                  skip: int, mu: float) -> tuple[np.ndarray, np.ndarray,
                                                 np.ndarray]:
    """Data-aided normalized-LMS FFE(+DFE) at step size ``mu``.

    Same regressor as :func:`_ls_equalize` but the taps adapt symbol-by-symbol
    (the receiver's real adaptation loop) instead of a one-shot Wiener solve.
    The FFE centre tap is seeded to 1 so an unconverged loop still passes the
    signal through. Returns the a-priori equalized stream aligned with
    ``a[start:]`` plus the final tap vectors.
    """
    n = min(len(y), len(a))
    y, a = y[:n], a[:n]
    if n_ffe <= 0:
        return y, np.array([1.0]), np.zeros(0)
    pre = n_ffe // 2
    w = np.zeros(n_ffe)
    w[min(pre, n_ffe - 1)] = 1.0
    b = np.zeros(n_dfe)
    eq = []
    eps = 1e-9
    for k in range(skip + n_ffe + n_dfe, n):
        yv = np.array([y[k - i + pre] if 0 <= k - i + pre < n else 0.0
                       for i in range(n_ffe)])
        av = np.array([a[k - 1 - j] for j in range(n_dfe)])
        out = float(w @ yv + b @ av)         # a-priori decision statistic
        err = a[k] - out
        norm = float(yv @ yv + av @ av) + eps
        step = mu * err / norm
        w = w + step * yv
        b = b + step * av
        eq.append(out)
    return np.asarray(eq), w, b


def _qfit(eq: np.ndarray, tx: np.ndarray, nlv: int) -> dict:
    """Per-eye Gaussian Q fit on equalized samples grouped by known symbol."""
    lv_fracs = np.linspace(0, 1, nlv)
    mus, sigmas, counts = [], [], []
    for f in lv_fracs:
        sel = np.isclose(tx, f, atol=1e-6)
        s = eq[sel]
        if len(s) < 8:
            return {"ok": False, "reason": f"level {f:.2f}: too few samples"}
        mus.append(float(s.mean()))
        sigmas.append(float(s.std() + 1e-30))
        counts.append(int(len(s)))
    qs, bers = [], []
    for e in range(nlv - 1):
        q = (mus[e + 1] - mus[e]) / (sigmas[e] + sigmas[e + 1])
        qs.append(float(q))
        bers.append(float(0.5 * _erfc(max(q, 0.0) / np.sqrt(2.0))))
    # PAM4 Gray: an eye's slips come from its two adjacent levels (1/4 each),
    # and each costs one bit of the symbol's two
    ber = float(np.sum(bers) / 4.0) if nlv == 4 else float(bers[0])
    return {"ok": True, "levels": mus, "sigmas": sigmas, "counts": counts,
            "q": qs, "ber_est": ber}


def _count_errors(eq: np.ndarray, tx: np.ndarray, nlv: int) -> dict:
    """Slice with midpoints between fitted level means; count errors."""
    lv_fracs = np.linspace(0, 1, nlv)
    mus = [float(eq[np.isclose(tx, f, atol=1e-6)].mean()) for f in lv_fracs]
    thr = [(mus[i] + mus[i + 1]) / 2 for i in range(nlv - 1)]
    dec = np.zeros(len(eq), dtype=int)
    for t in thr:
        dec += (eq > t).astype(int)
    sym_tx = np.rint(tx * (nlv - 1)).astype(int)
    serrs = int(np.sum(dec != sym_tx))
    if nlv == 4:
        # Gray: adjacent-level slips are 1 bit; count exact bit differences
        gray = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
        bits_err = sum(int(gray[int(d)][0] != gray[int(s)][0]) +
                       int(gray[int(d)][1] != gray[int(s)][1])
                       for d, s in zip(dec, sym_tx) if d != s)
        nbits = 2 * len(eq)
    else:
        bits_err = serrs
        nbits = len(eq)
    return {"symbols": int(len(eq)), "sym_errors": serrs,
            "ser": serrs / max(len(eq), 1),
            "bits": nbits, "bit_errors": int(bits_err),
            "ber": bits_err / max(nbits, 1)}


def _bathtub(samples: np.ndarray, tx: np.ndarray, osr: int, phase: int,
             lag: int, skip: int, nlv: int) -> dict:
    """log10(BER) vs sampling phase from per-phase Gaussian Q fits (raw,
    unequalized samples — the classic scope-style bathtub).

    Phase d/osr in [-0.5, 0.5) UI is the sample d steps from the decision
    sample of each symbol (absolute index ``(k + lag) * osr + phase + d``),
    so the curve is centred on the decision phase and every point compares
    a symbol's own samples with its own data -- the same lag at every
    stream phase put half the points a symbol off, at BER ~ 0.5."""
    nsym = len(samples) // osr
    lv_fracs = np.linspace(0, 1, nlv)
    k = np.arange(skip, min(len(tx), nsym))
    phases = []
    log_ber = []
    for d in range(-(osr // 2), osr - osr // 2):
        idx = (k + lag) * osr + phase + d
        ok = (idx >= 0) & (idx < len(samples))
        if ok.sum() < 64:
            continue
        s_k, a_k = samples[idx[ok]], tx[k[ok]]
        bers = []
        for e in range(nlv - 1):
            lo = s_k[np.isclose(a_k, lv_fracs[e], atol=1e-6)]
            hi = s_k[np.isclose(a_k, lv_fracs[e + 1], atol=1e-6)]
            if len(lo) < 8 or len(hi) < 8:
                break
            q = (hi.mean() - lo.mean()) / (lo.std() + hi.std() + 1e-30)
            bers.append(0.5 * float(_erfc(max(q, 0.0) / np.sqrt(2.0))))
        else:
            tot = float(np.sum(bers) / (4.0 if nlv == 4 else 1.0))
            phases.append(d / osr)
            log_ber.append(float(np.log10(max(tot, 1e-30))))
    return {"phase_ui": phases, "log10_ber": log_ber}


def _centre_on_bathtub(samples: np.ndarray, tx: np.ndarray, osr: int,
                       phase: int, lag: int, skip: int,
                       nlv: int) -> tuple[int, int]:
    """(phase, lag) moved to the middle of the bathtub's floor -- the run of
    phases within a decade of the best BER around it -- the way a BERT picks
    its sampling point. The correlation peak finds the symbol lag reliably
    but can sit next to an eye edge, where the +-1/2 UI bathtub window cuts
    the floor short: re-centre until the point stops moving."""
    for _ in range(3):
        tub = _bathtub(samples, tx, osr, phase, lag, skip, nlv)
        ph = np.asarray(tub["phase_ui"])
        lb = np.asarray(tub["log10_ber"])
        if ph.size < 4:
            break
        floor = lb <= lb.min() + 1.0
        lo = hi = int(np.argmin(lb))
        while lo > 0 and floor[lo - 1]:
            lo -= 1
        while hi < len(lb) - 1 and floor[hi + 1]:
            hi += 1
        new = phase + int(round(0.5 * (ph[lo] + ph[hi]) * osr))
        # past a UI boundary the decision sample belongs to the next slot
        new_phase, new_lag = new % osr, lag + new // osr
        if new_lag < 0 or (new_phase, new_lag) == (phase, lag):
            break
        phase, lag = new_phase, new_lag
    return phase, lag


# ---------------------------------------------------------------------------
# BER / link report (task: transient with a PRBS source)
# ---------------------------------------------------------------------------

def link_report(result: dict, meta: dict, cfg: dict, log: list) -> dict | None:
    patterns = meta.get("patterns") or {}
    if not patterns:
        log.append("link report: no PRBS source in the schematic")
        return None
    pat_inst = cfg.get("pattern") or next(iter(patterns))
    pattern = patterns.get(pat_inst)
    if pattern is None:
        log.append(f"link report: no PRBS instance {pat_inst!r}")
        return None
    if pattern.get("sequence", "prbs") not in wavesrc.DATA_SEQUENCES:
        log.append(f"link report: skipped, {pattern['sequence']} is a level "
                   "pattern, not data; set the PRBS source's sequence to prbs, "
                   "prbs+oma or sspr for BER")
        return None
    probe = cfg.get("probe")
    # multi-seed noise runs produce a family "probe#k" sharing tr["probe"]
    trs = [t for t in result["traces"]
           if t["name"] == probe or t.get("probe") == probe]
    if not trs:
        log.append(f"link report: probe {probe!r} not found")
        return None

    ui = float(pattern.get("ui", 100e-12))
    nlv = _levels_of(pattern)
    osr = 16
    t = np.asarray(result["x"], float)
    _tu, samples0 = _uniform(t, trs[0]["values"], ui, osr)
    nsym_rec = len(samples0) // osr
    if nsym_rec < 100:
        log.append(f"link report: only {nsym_rec} symbols in the record — "
                   "run a longer transient (>= ~100 UI)")
        return None
    tx = _tx_fracs(pattern, nsym_rec + 16)
    skip = int(cfg.get("skip", max(32, nsym_rec // 20)))

    phase, lag, corr = _align(samples0, tx, osr, skip)
    phase, lag = _centre_on_bathtub(samples0, tx, osr, phase, lag, skip, nlv)
    n_ffe = int(cfg.get("ffe_taps", 0))
    n_dfe = int(cfg.get("dfe_taps", 0))
    mu = float(cfg.get("ffe_mu", 0.0)) or float(cfg.get("dfe_mu", 0.0))
    # a DFE placed without an FFE still equalizes: give it a single main tap
    if n_dfe > 0 and n_ffe == 0:
        n_ffe = 1
    eq_active = n_ffe > 0
    start = skip + (n_ffe + n_dfe if eq_active else 0)

    eq_all, a_all = [], []
    ffe, dfe = np.array([1.0]), np.zeros(0)
    adc = cfg.get("adc")
    if adc and trs[0].get("unit", "V") != "V":
        log.append("link report: Rx ADC skipped for a non-voltage probe")
        adc = None
    adc_info = None
    eye_phase, eye_lag = phase, lag
    if adc and eq_active and adc.get("eq_timing"):
        phase, lag = _time_on_equalized(samples0, tx, osr, phase, lag, skip,
                                        n_ffe, n_dfe, ui, adc)
    for i, tr in enumerate(trs):
        samples = samples0 if i == 0 else _uniform(t, tr["values"], ui, osr)[1]
        if adc:
            y, info = _adc(samples, phase, osr, nsym_rec, ui, adc, i)
            adc_info = adc_info or info
        else:
            y = samples[phase::osr][:nsym_rec]
        y_k = _from_lag(y, lag)[:nsym_rec]
        m = len(y_k)
        a_k = tx[:m]
        if eq_active:
            if mu > 0.0:
                eq_i, ffe_i, dfe_i = _lms_equalize(y_k, a_k, n_ffe, n_dfe,
                                                   skip, mu)
            else:
                eq_i, ffe_i, dfe_i = _ls_equalize(y_k, a_k, n_ffe, n_dfe, skip)
            if i == 0:
                ffe, dfe = ffe_i, dfe_i
        else:
            eq_i = y_k[start:]
        eq_all.append(eq_i)
        a_all.append(a_k[start:start + len(eq_i)])
    eq = np.concatenate(eq_all)
    a_eq = np.concatenate(a_all)

    counted = _count_errors(eq, a_eq, nlv)
    qfit = _qfit(eq, a_eq, nlv)
    snr_db = _slicer_snr_db(eq, a_eq, nlv)
    tub = _bathtub(samples0, tx, osr, eye_phase, eye_lag, skip, nlv)

    if adc_info:
        log.append(
            f"Rx ADC: {adc_info['n_bits']} bits over {adc_info['vfs']:.4g} V "
            f"(LSB {adc_info['lsb'] * 1e3:.3g} mV), noise "
            f"{adc_info['noise_rms'] * 1e3:.3g} mVrms, jitter "
            f"{adc_info['jitter_rms'] * 1e15:.3g} fs rms"
            + (f", {adc_info['clipped']:.2%} of second-half samples clip"
               if adc_info["clipped"] else ""))
    seed_tag = f" x {len(trs)} seeds" if len(trs) > 1 else ""
    eq_tag = ""
    if eq_active:
        eq_tag = (f"; {'LMS' if mu > 0 else 'LS'} EQ "
                  f"{n_ffe}-tap FFE + {n_dfe}-tap DFE"
                  + (f" (mu {mu:g})" if mu > 0 else ""))
    log.append(f"link report: {counted['symbols']} symbols{seed_tag} @ phase "
               f"{phase}/{osr}, lag {lag} UI (corr {corr:.3f}); counted BER "
               f"{counted['ber']:.3g}, Q-fit BER "
               f"{qfit.get('ber_est', 0):.3g}, slicer SNR {snr_db:.1f} dB"
               f"{eq_tag}")
    tdecq = None
    if nlv == 4 and trs[0].get("unit") == "mW":
        tdecq = _tdecq_report(t, trs[0]["values"], pattern, ui, cfg, log)
    return {
        "tdecq": tdecq,
        "pattern": pat_inst, "probe": probe, "ui": ui, "nlv": nlv,
        "unit": trs[0].get("unit", ""),
        "sampling_phase_ui": phase / osr, "lag_ui": lag, "corr": corr,
        "seeds": len(trs),
        "counted": counted, "qfit": qfit, "bathtub": tub,
        "snr_db": snr_db, "adc": adc_info,
        "ffe_taps": [float(x) for x in ffe],
        "dfe_taps": [float(x) for x in dfe],
        "adapt_rate": mu, "adaptive": bool(mu > 0.0),
        "skip": skip,
    }


def eye_height(t, values, ui: float, nlv: int = 2, skip_frac: float = 0.1,
               osr: int = 32) -> float:
    """Worst-case inner eye opening at the decision phase (server-side twin
    of the UI's eye metric; used as an optimizer objective)."""
    t = np.asarray(t, float)
    v = np.asarray(values, float)
    t0 = t[0] + skip_frac * (t[-1] - t[0])
    sel = t >= t0
    _tu, s = _uniform(t[sel], v[sel], ui, osr)
    if len(s) < 8 * osr:
        return 0.0
    # samples near each phase; pick the decision phase as the one with the
    # best opening (no alignment information here)
    best = 0.0
    for ph in range(0, osr, 2):
        smp = s[ph::osr]
        lv = np.quantile(smp, np.linspace(0.03, 0.97, nlv))
        for _ in range(12):        # tiny 1-D k-means
            idx = np.argmin(np.abs(smp[:, None] - lv[None, :]), axis=1)
            for c in range(nlv):
                if (idx == c).any():
                    lv[c] = smp[idx == c].mean()
            lv.sort()
        idx = np.argmin(np.abs(smp[:, None] - lv[None, :]), axis=1)
        opening = np.inf
        for e in range(nlv - 1):
            top = smp[idx == e].max() if (idx == e).any() else -np.inf
            bot = smp[idx == e + 1].min() if (idx == e + 1).any() else np.inf
            opening = min(opening, bot - top)
        if np.isfinite(opening):
            best = max(best, opening)
    return float(max(best, 0.0))


# ---------------------------------------------------------------------------
# pulse response + Wiener/COM figure of merit
# ---------------------------------------------------------------------------

def _wiener_ffe_dfe(h: np.ndarray, cursor: int, n_ffe: int, n_dfe: int,
                    snr_reg: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """MMSE FFE (+ ideal DFE) from a symbol-spaced pulse response.

    Standard construction: convolution matrix H (data symbols x taps),
    solve (H^T H + reg I) w = H^T e_cursor with the DFE-cancelled
    post-cursors excluded from the error.
    """
    L = len(h)
    pre = n_ffe // 2
    # rows: shifted copies of h -> received y_k = sum_i h_i a_{k-i}
    # FFE output cursor c = sum_j w_j y_{k+pre-j}
    n = L + n_ffe
    H = np.zeros((n, n_ffe))
    for j in range(n_ffe):
        H[j:j + L, j] = h
    d = np.zeros(n)
    cur_row = cursor + pre
    d[cur_row] = 1.0
    # residual ISI rows the DFE will cancel (the n_dfe symbols after cursor)
    mask = np.ones(n, bool)
    if n_dfe > 0:
        mask[cur_row + 1: cur_row + 1 + n_dfe] = False
    A = H[mask]
    dd = d[mask]
    w = np.linalg.solve(A.T @ A + snr_reg * np.eye(n_ffe), A.T @ dd)
    resid = H @ w
    dfe = resid[cur_row + 1: cur_row + 1 + n_dfe].copy() if n_dfe else np.zeros(0)
    return w, dfe


def pulse_report(result: dict, meta: dict, cfg: dict, log: list) -> dict | None:
    """Pulse-response extraction + Wiener EQ + ISI-limited FOM.

    ``cfg["levels"]`` is the source's modulation (2 = NRZ, 4 = PAM4; the
    pulse run itself always emits a single 0 -> 1 pulse)."""
    patterns = meta.get("patterns") or {}
    pat_inst = cfg.get("pattern") or next(iter(patterns), None)
    pattern = patterns.get(pat_inst) if pat_inst else None
    probe = cfg.get("probe")
    tr = next((t for t in result["traces"] if t["name"] == probe), None)
    if pattern is None or tr is None:
        log.append("pulse report: needs a PRBS source (mode=pulse) and a "
                   "probed output")
        return None
    ui = float(pattern.get("ui", 100e-12))
    osr = 32
    t = np.asarray(result["x"], float)
    _tu, samples = _uniform(t, tr["values"], ui, osr)
    base = np.median(samples[:2 * osr])     # runway baseline
    p = samples - base
    # pulse was emitted in symbol slot 4 (wavesrc pulse mode)
    peak = int(np.argmax(np.abs(p)))
    # symbol-spaced pulse response at the peak's phase
    ph = peak % osr
    h_full = p[ph::osr]
    cur = int(np.argmax(np.abs(h_full)))
    lo = max(0, cur - 8)
    hi = min(len(h_full), cur + 16)
    h = h_full[lo:hi]
    cursor = cur - lo
    scale = float(np.abs(h[cursor]) + 1e-30)

    n_ffe = int(cfg.get("ffe_taps", 5) or 0)
    n_dfe = int(cfg.get("dfe_taps", 1) or 0)
    if n_ffe > 0:
        w, dfe = _wiener_ffe_dfe(h / scale, cursor, n_ffe, n_dfe)
        Hc = np.zeros(len(h) + n_ffe)
        for j in range(n_ffe):
            Hc[j:j + len(h)] += w[j] * (h / scale)
        cur_row = cursor + n_ffe // 2
    else:
        w, dfe = np.array([1.0]), np.zeros(0)
        Hc = (h / scale).copy()
        cur_row = cursor
    cursor_amp = float(Hc[cur_row])
    isi = Hc.copy()
    isi[cur_row] = 0.0
    if n_dfe:
        isi[cur_row + 1: cur_row + 1 + n_dfe] = 0.0
    # data are the source's level fractions a in {0, 1/(L-1), ..., 1}: the
    # eye between adjacent levels is cursor/(L-1) tall, and equiprobable
    # levels have Var(a) = (L+1)/(12 (L-1)) (1/4 for NRZ, 5/36 for PAM4)
    nlv = 4 if int(cfg.get("levels", 2)) == 4 else 2
    var_a = (nlv + 1) / (12.0 * (nlv - 1))
    sigma_isi = float(np.sqrt(var_a * np.sum(isi ** 2)))
    half_eye = cursor_amp / (2.0 * (nlv - 1))
    fom_db = float(20.0 * np.log10(max(half_eye, 1e-30) /
                                   max(sigma_isi, 1e-30)))
    log.append(f"pulse report: cursor {scale:.4g} at symbol {cur}, "
               f"FOM {fom_db:.1f} dB with {n_ffe}-tap FFE + {n_dfe}-tap DFE")
    return {
        "probe": probe, "ui": ui,
        "h": [float(v) for v in h / scale], "cursor": cursor,
        "h_raw_peak": scale,
        "ffe_taps": [float(v) for v in w],
        "dfe_taps": [float(v) for v in dfe],
        "eq_pulse": [float(v) for v in Hc], "eq_cursor": cur_row,
        "sigma_isi": sigma_isi, "fom_db": fom_db, "levels": nlv,
    }
