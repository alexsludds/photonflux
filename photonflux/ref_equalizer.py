"""TDECQ reference equalizer: a T-spaced feed-forward equalizer (FFE).

IEEE 802.3 (clause 121.8.5 and its successors) measures TDECQ through a
reference receiver followed by a reference equalizer: an N-tap T-spaced FFE
whose tap weights sum to 1 (unit DC gain). The equalizer's noise enhancement
factor

    C_eq = sqrt(sum(c_i ** 2))

scales the added-noise term of TDECQ. stateye scores the eye (:func:`eye_tdecq`)
but does not equalize it; :func:`photonflux.tdec.measure_pam4` runs both.

The standard chooses the taps that minimize TDECQ. This module designs them by
MMSE (least squares on symbol-centre samples against an equally spaced PAM-4
ladder, with the known test pattern or decision-directed) under the sum-to-1
constraint -- one linear solve, where a direct TDECQ minimization needs one
full eye analysis per trial tap set. MMSE taps open the eye the same way and are the usual scope default;
the resulting TDECQ is at or slightly above the TDECQ-optimal value.

Typical use::

    taps, info = ffe_mmse(wvf, samples_per_symbol, n_taps=5, n_dfe=1)
    eq = equalize(wvf, taps, info, samples_per_symbol)   # FFE, then DFE
    eye, msmts = eye_tdecq(eq, dt_sec, gbps, ceq=noise_enhancement(taps))

A decision-feedback equalizer (``n_dfe`` > 0) is designed jointly with the
FFE. Its taps are in signal units per symbol step (u = symbol / (L-1),
centred), and it subtracts ``sum_j g_j * (u[k-j] - mean u)`` over symbol
k's UI, using the known pattern when given (an ideal DFE: no error
propagation) or the equalizer's own decisions otherwise. A DFE feeds back
noiseless decisions, so it adds nothing to C_eq.
"""
from __future__ import annotations

import numpy as np

# IEEE P802.3dj D3.2, Table 180-16 -- reference equalizer tap coefficients.
# FFE taps w(i) sum to 1 (DC gain 1); the limits bound the main tap and each
# tap relative to it, w(i)/w(0); the 1-tap DFE coefficient b(1) is referenced
# to OMA/2 at the FFE input (applied to symbol values -1, -1/3, 1/3, 1). The
# DFE enters two FFE limits: w(0) >= 0.9 - b(1), and the pre/post difference
# |w(1)/w(0) - b(1) - w(-1)/w(0)| <= 0.25 (b(1) acts as a post-cursor).
DJ_LIMITS = {
    "main": (0.9, 2.5),            # minimum is 0.9 - b(1)
    "ratio": {-3: (-0.15, 0.1), -2: (-0.1, 0.25), -1: (-0.5, 0.1),
              1: (-0.6, 0.2), 2: (-0.2, 0.3), 3: (-0.15, 0.15),
              4: (-0.15, 0.15), 5: (-0.15, 0.15), 6: (-0.15, 0.15)},
    "ratio_far": (-0.1, 0.1),      # i >= 7
    "pre_post": 0.25,              # |w(1)/w(0) - b(1) - w(-1)/w(0)|
    "max_pre": 3,
    "dfe": (0.0, 0.33),            # b(j)
}

# IEEE 802.3bs/cd/cu/df (100G/lane and below): the taps sum to 1 and "tap 1, tap
# 2, or tap 3, has the largest magnitude tap coefficient, which is constrained to
# be at least 0.8" (quoted in ghiasi_3dj_01_2411). Without that floor the FFE
# can turn into a low-pass that averages the noise away (C_eq well below 1).
CD_LIMITS = {
    "main": (0.8, np.inf), "ratio": {}, "ratio_far": (-1.0, 1.0),
    "pre_post": np.inf, "max_pre": 2,
    "dfe": (-np.inf, np.inf),      # those clauses have no DFE to limit
}
LIMITS = {"802.3dj": DJ_LIMITS, "802.3cd": CD_LIMITS}


def _main_floor(limits, b1):
    """Least main tap: only 802.3dj lets the DFE take some of its share."""
    return LIMITS[limits]["main"][0] - (b1 if limits == "802.3dj" else 0.0)


def _ratio(w, n_pre, i):
    """w(i)/w(0), zero for a tap the FFE does not have."""
    j = n_pre + i
    return w[j] / w[n_pre] if 0 <= j < w.size and w[n_pre] != 0 else 0.0


def tap_limit_violations(taps, n_pre: int, dfe_b=(),
                         limits: str = "802.3dj") -> list:
    """Reference-equalizer limit violations, as ``(what, excess)``.

    ``limits`` names the standard, a key of :data:`LIMITS`.

    ``taps`` are the FFE taps (normalized here to sum to 1), pre-cursors
    first; ``dfe_b`` the DFE coefficients in the standard's normalization.
    An empty list means the equalizer is a legal reference equalizer.
    """
    w = np.asarray(taps, dtype=float)
    w = w / w.sum()
    L = LIMITS[limits]
    b1 = float(dfe_b[0]) if len(dfe_b) else 0.0
    out = []

    def check(name, v, lo, hi):
        if v < lo - 1e-12:
            out.append((f"{name} = {v:.3f} < {lo:g}", lo - v))
        elif v > hi + 1e-12:
            out.append((f"{name} = {v:.3f} > {hi:g}", v - hi))

    if n_pre > L["max_pre"]:
        out.append((f"{n_pre} pre-cursor taps > {L['max_pre']}", 1.0))
    w0 = w[n_pre]
    check("main tap w(0)", w0, _main_floor(limits, b1), L["main"][1])
    for j, wj in enumerate(w):
        i = j - n_pre
        if i == 0 or w0 == 0:
            continue
        lo, hi = L["ratio"].get(i, L["ratio_far"])
        check(f"w({i})/w(0)", wj / w0, lo, hi)
    d = abs(_ratio(w, n_pre, 1) - b1 - _ratio(w, n_pre, -1))
    if d > L["pre_post"] + 1e-12:
        out.append((f"|w(1)/w(0) - b(1) - w(-1)/w(0)| = {d:.3f} > "
                    f"{L['pre_post']}", d - L["pre_post"]))
    for j, b in enumerate(dfe_b, start=1):
        check(f"DFE b({j})", float(b), *L["dfe"])
    return out


def project_to_limits(taps, n_pre: int, dfe_b=(), limits: str = "802.3dj"):
    """A legal FFE close to ``taps``, for the DFE ``dfe_b``.

    Clamps every ratio r(i) = w(i)/w(0) into range and r(1) into the
    pre/post window r(-1) + b(1) +- 0.25; the sum-to-1 rule then fixes the
    main tap, w(0) = 1 / (1 + sum r). If that lands outside
    [0.9 - b(1), 2.5], the positive (or negative) ratios are shrunk
    proportionally until it lands on the bound. Shrinking moves r(-1) and
    so the pre/post window, hence a few rounds until nothing moves. (With
    no w(1) tap, a b(1) > 0.25 + r(-1) cannot be met by the FFE alone and
    is left to :func:`tap_limit_violations` to report.)
    """
    w = np.asarray(taps, dtype=float)
    w = w / w.sum()
    L = LIMITS[limits]
    b1 = float(np.clip(dfe_b[0], *L["dfe"])) if len(dfe_b) else 0.0
    idx = [j for j in range(w.size) if j != n_pre]
    r = np.zeros(w.size)
    r[idx] = w[idx] / w[n_pre]
    lo_m, hi_m = _main_floor(limits, b1), L["main"][1]
    # allowed sum-of-ratios range, a hair inside so rounding stays legal
    t_max, t_min = (1 / lo_m - 1) - 1e-9, (1 / hi_m - 1) + 1e-9
    for _ in range(50):
        r0 = r.copy()
        for j in idx:
            lo, hi = L["ratio"].get(j - n_pre, L["ratio_far"])
            r[j] = np.clip(r[j], lo, hi)
        if n_pre + 1 < w.size:
            c = (r[n_pre - 1] if n_pre >= 1 else 0.0) + b1
            r[n_pre + 1] = np.clip(r[n_pre + 1], c - L["pre_post"] + 1e-9,
                                   c + L["pre_post"] - 1e-9)
        r[n_pre] = 0.0
        pos, neg = r.clip(min=0).sum(), r.clip(max=0).sum()
        if pos + neg > t_max and pos > 0:
            r = np.where(r > 0, r * max(0.0, t_max - neg) / pos, r)
        elif pos + neg < t_min and neg < 0:
            r = np.where(r < 0, r * min(0.0, t_min - pos) / neg, r)
        if np.allclose(r, r0, rtol=0.0, atol=1e-12):
            break
    r[n_pre] = 1.0
    return r / r.sum()


def noise_enhancement(taps) -> float:
    """C_eq = sqrt(sum c_i^2) for taps normalized to sum to 1."""
    c = np.asarray(taps, dtype=float)
    return float(np.sqrt(np.sum((c / np.sum(c)) ** 2)))


def apply_ffe(wvf, taps, samples_per_symbol: float, n_pre: int = 1) -> np.ndarray:
    """T-spaced FFE on an oversampled waveform.

    y(t) = sum_j c_j * x(t - (j - n_pre) * T), with ``n_pre`` pre-cursor
    taps. ``samples_per_symbol`` may be fractional; shifted copies are
    linearly interpolated (edges hold their end values).
    """
    x = np.asarray(wvf, dtype=float)
    n = np.arange(x.size, dtype=float)
    y = np.zeros_like(x)
    for j, c in enumerate(np.asarray(taps, dtype=float)):
        y += c * np.interp(n - (j - n_pre) * samples_per_symbol, n, x)
    return y


def _symbol_samples(x, sps, phase):
    idx = phase + sps * np.arange(int((x.size - 1 - phase) // sps) + 1)
    return np.interp(idx, np.arange(x.size, dtype=float), x)


def _slice(s, n_levels, iterations: int = 20):
    """Symbol index 0..n_levels-1 per sample: 1-D k-means (Lloyd) seeded at
    the equiprobable quantiles, thresholds at midpoints of the level means."""
    thr = np.quantile(s, np.arange(1, n_levels) / n_levels)
    for _ in range(iterations):
        d = np.searchsorted(thr, s)
        means = np.array([s[d == k].mean() if np.any(d == k) else np.nan
                          for k in range(n_levels)])
        if np.isnan(means).any():
            break
        new = 0.5 * (means[1:] + means[:-1])
        if np.allclose(new, thr):
            break
        thr = new
    return np.searchsorted(thr, s)


def best_sampling_phase(wvf, samples_per_symbol: float, n_levels: int = 4,
                        n_phases: int = 32) -> float:
    """Sampling phase [samples] with the tightest level clusters.

    Scores each candidate phase by the within-level variance of the
    symbol-rate samples (after equiprobable slicing) relative to their total
    variance -- the phase where the eye is most open vertically. A flat
    optimum (an unfiltered, staircase-like eye) returns the centre of the
    plateau, not its first phase: the DFE holds its feedback over the UI
    centred on this phase, so it must sit mid-eye.
    """
    x = np.asarray(wvf, dtype=float)
    phases = np.linspace(0.0, samples_per_symbol, n_phases, endpoint=False)
    scores = np.empty(n_phases)
    for i, phase in enumerate(phases):
        s = _symbol_samples(x, samples_per_symbol, phase)
        d = _slice(s, n_levels)
        within = sum(np.var(s[d == k]) * np.mean(d == k)
                     for k in range(n_levels) if np.any(d == k))
        scores[i] = within / max(np.var(s), 1e-300)
    i0 = int(np.argmin(scores))
    near = scores <= scores[i0] + 0.25 * (scores.max() - scores[i0])
    if near.all():
        return float(phases[i0])
    lo = hi = 0                    # the circular run of near-best phases
    while near[(i0 - lo - 1) % n_phases]:
        lo += 1
    while near[(i0 + hi + 1) % n_phases]:
        hi += 1
    mid = (i0 + (hi - lo) / 2.0) % n_phases
    return float(mid * samples_per_symbol / n_phases)


def eye_center_phase(wvf, samples_per_symbol: float, n_levels: int = 4) -> float:
    """Sampling phase [samples] where TDECQ samples the eye: half a UI after
    the ideal CDR's average crossing (stateye's half_ui mode). The
    equalizer is designed there so its taps and the DFE, which acts only at
    the sampling instant, correct the ISI TDECQ actually sees; the most-open
    phase of :func:`best_sampling_phase` can sit a sizeable fraction of a UI
    away on a band-limited, post-cursor-heavy pulse. Falls back to
    that for fractional samples per UI (the CDR
    needs whole ones)."""
    sps = float(samples_per_symbol)
    if abs(sps - round(sps)) > 1e-9:
        return best_sampling_phase(wvf, sps, n_levels)
    from stateye.ideal_cdr import lock_ideal_cdr

    x = np.asarray(wvf, dtype=float)
    thr = float(np.mean(x))
    edge, _ = lock_ideal_cdr(time=np.arange(x.size, dtype=float), wvf=x,
                             threshold=thr, one_threshold=thr,
                             zero_threshold=thr,
                             samples_per_symbol=int(round(sps)))
    return float((edge + sps / 2) % sps)


def _align(s, symbols):
    """The stretch of the known symbol sequence that lines up with ``s``.

    Two readings of ``symbols`` are tried and the better |correlation| wins:
    a *periodic* pattern (one PRBS period, the record a rotation of it
    repeated), searched circularly; and, when it is at least as long as the
    record, a *linear* sequence (the pattern from t = 0, the record a window
    starting later), searched over its windows so no wrapped-around symbol
    becomes a target. |correlation| lets an inverting transmitter (power
    falling as the symbol rises) align too -- :func:`ffe_mmse`'s ladder
    gain is free to go negative.
    """
    sym = np.asarray(symbols)
    n = s.size
    x = s - s.mean()
    ref = sym.astype(float) - sym.mean()

    rep = np.resize(sym, n)
    xc = np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(np.resize(ref, n))), n=n)
    lag = int(np.argmax(np.abs(xc)))
    best, best_c = np.roll(rep, lag), abs(xc[lag])

    if sym.size >= n:
        m = sym.size
        size = 1 << int(np.ceil(np.log2(m + n)))
        # corr[off] = sum_i x[i] * ref[off + i], off = 0 .. m - n
        corr = np.fft.irfft(np.conj(np.fft.rfft(x, size)) * np.fft.rfft(ref, size),
                            size)[: m - n + 1]
        off = int(np.argmax(np.abs(corr)))
        if abs(corr[off]) >= best_c:
            best = sym[off: off + n]
    return best


def ffe_mmse(wvf, samples_per_symbol: float, n_taps: int = 5, n_pre: int = 1,
             n_levels: int = 4, symbols=None, iterations: int = 6,
             skip_symbols: int = 16, n_dfe: int = 0, noise_rms=None):
    """Design an N-tap T-spaced FFE by MMSE under sum(taps) = 1.

    Returns ``(taps, info)``; ``info`` holds ``n_pre``, the sampling
    ``phase`` [samples], ``ceq`` and the rms error before/after.

    This is the Wiener (max-SNR) FFE: least squares against an equally
    spaced ``n_levels`` ladder whose span is fixed at the raw outer-level
    separation, so the equalizer flattens the ladder as well as the ISI but
    cannot win by shrinking the eye; the taps are then scaled to sum to 1.

    ``noise_rms`` is the receiver noise assumed at the FFE input (default 2 %
    of the outer-level span; TDECQ's S is the natural choice): the Wiener
    solution charges each FFE tap for the noise it passes, sigma^2 |c|^2.
    Without it a noiseless simulation leaves the FFE post-cursor and the DFE
    near-collinear, and least squares splits the correction between them
    arbitrarily (a positive FFE post tap fighting a large DFE tap); with it
    the DFE, which adds no noise, takes the post-cursor as it should.
    With ``symbols`` (the transmitted sequence: either one period of a
    periodic pattern such as PRBS-13Q, in any rotation, or the sequence from
    the start of transmission covering the whole record; it is aligned by
    cross-correlation) the targets are exact, as on a
    TDECQ scope that knows its test pattern -- use this whenever the pattern
    is known. Without it the design is decision-directed (equiprobable
    slicing, refined ``iterations`` times): fine while the unequalized eye is
    still mostly open, but it cannot recover an eye that starts closed.
    """
    s, k, X, d, known, phase = _regression(
        wvf, samples_per_symbol, n_taps, n_pre, n_levels, symbols, skip_symbols,
        n_dfe)
    # Wiener solution: equalized samples X c should hit a ladder of FIXED
    # span a0 (the settled outer-level separation, i.e. the OMA at the FFE
    # input that TDECQ references) plus a free offset b, i.e.
    # min |X c - b - a0 u|^2 with u = symbol / (L-1); then normalize the
    # taps to sum to 1. The fixed span matters: with a free ladder gain the
    # fit can shrink the residual by shrinking the eye (a low-pass "average
    # it all away" FFE with C_eq < 1 that closes the eye), which is exactly
    # what a max-SNR design must not do. Scaling c afterwards changes signal
    # and noise alike, so the normalized taps keep the Wiener SNR.
    # With a DFE the unknowns grow to [c, g, b]: X c - U g - b = a0 u,
    # U the centred past decisions; g scales with c when c is normalized.
    a0 = _settled_span(s, d, n_levels)
    sigma = 0.02 * a0 if noise_rms is None else float(noise_rms)
    # noise rows: sqrt(N) sigma I on the FFE columns, target 0
    R = np.zeros((n_taps, n_taps + n_dfe + 1))
    R[:, :n_taps] = np.sqrt(k.size) * sigma * np.eye(n_taps)
    for _ in range(1 if known else max(1, iterations)):
        u = d[k] / (n_levels - 1)
        U = _dfe_matrix(d, k, n_dfe, n_levels)
        A = np.hstack([X, -U, -np.ones((k.size, 1))])
        z = np.linalg.lstsq(np.vstack([A, R]),
                            np.concatenate([a0 * u, np.zeros(n_taps)]),
                            rcond=None)[0]
        scale = z[:n_taps].sum()
        c, g = z[:n_taps] / scale, z[n_taps:n_taps + n_dfe] / scale
        y = X @ c - U @ g
        if not known:        # re-decide on the equalized samples
            d = _redecide(d, k, y, n_levels)

    # DFE limits (802.3dj: 0 <= b <= 0.33 with b = g / OMA): clamp, then
    # re-solve the FFE around the fixed feedback (a few passes converge)
    lo, hi = DJ_LIMITS["dfe"]
    if n_dfe and np.any((g / a0 < lo) | (g / a0 > hi)):
        g = np.clip(g / a0, lo, hi) * a0
        A1 = np.vstack([np.hstack([X, -np.ones((k.size, 1))]),
                        R[:, list(range(n_taps)) + [-1]]])  # keep the noise rows
        u = d[k] / (n_levels - 1)
        U = _dfe_matrix(d, k, n_dfe, n_levels)
        scale = 1.0
        for _ in range(4):
            z = np.linalg.lstsq(A1, np.concatenate(
                [a0 * u + U @ (g * scale), np.zeros(n_taps)]), rcond=None)[0]
            scale = z[:n_taps].sum()
            c = z[:n_taps] / scale
        y = X @ c - U @ g

    return c, _info(c, X, d[k], n_pre, phase, n_levels, y=y,
                    dfe_taps=[float(v) for v in g],
                    dfe_b=[float(v / a0) for v in g], decisions=d, span=a0)


def _settled_span(s, d, n_levels, n_pre: int = 3, n_post: int = 16):
    """Outer-level separation the symbol-rate samples s settle to on
    long runs -- the OMA at the equalizer input, which TDECQ references --
    from the least-squares pulse response on the decisions d: the sum of
    its cursors. Post-cursor ISI of the cursor's sign leaves the settled
    span wider than the sample-instant ladder; an equalizer that cancels it
    (a DFE) gives that eye away, and the target must charge it for that."""
    u = np.asarray(d, float) / (n_levels - 1)
    k = np.arange(n_post, min(s.size, u.size) - n_pre)
    if k.size < 4 * (n_pre + n_post + 1):
        return _span(s[k], np.asarray(d)[k], n_levels)
    A = np.stack([u[k - j] for j in range(-n_pre, n_post + 1)]
                 + [np.ones(k.size)], axis=1)
    h = np.linalg.lstsq(A, s[k], rcond=None)[0][:-1]
    span = float(h.sum())
    # an inverted link settles to a negative span; keep its sign convention
    # (the ladder target a0 * u must match the samples' orientation)
    return span if span != 0 else _span(s[k], np.asarray(d)[k], n_levels)


def _span(y, dk, n_levels):
    """Outer-level separation of samples y given their decisions (> 0)."""
    lo, hi = np.mean(y[dk == 0]), np.mean(y[dk == n_levels - 1])
    return float(hi - lo) if hi != lo else 1.0


def _regression(wvf, sps, n_taps, n_pre, n_levels, symbols, skip_symbols,
                n_dfe=0):
    """Symbol-rate samples, the tap regression matrix and the decisions."""
    if n_taps < 1 or not 0 <= n_pre < n_taps:
        raise ValueError("need n_taps >= 1 and 0 <= n_pre < n_taps")
    x = np.asarray(wvf, dtype=float)
    sps = float(sps)
    phase = eye_center_phase(x, sps, n_levels)
    s = _symbol_samples(x, sps, phase)
    n_post = n_taps - 1 - n_pre
    k = np.arange(max(skip_symbols, n_post, n_dfe), s.size - n_pre)
    X, k = _tap_rows(x, sps, phase, k, n_taps, n_pre)
    known = symbols is not None
    d = _align(s, symbols) if known else _slice(s, n_levels)
    return s, k, X, d, known, phase


# TDECQ reads the eye in two windows, 0.45 and 0.55 UI (+-0.05 UI about the
# centre); the equalizer is fitted at both instants, so it cannot buy the
# centre sample at the cost of the eye TDECQ actually scores
TDECQ_WINDOWS_UI = (-0.05, 0.05)


def _tap_rows(x, sps, phase, k, n_taps, n_pre):
    """Regression rows for symbols k at each TDECQ window: tap j sees
    sample k - (j - n_pre). Returns (X, k); the windows are interleaved
    (symbol-major), so each symbol's rows sit together and k repeats each
    symbol once per window -- LMS then steps through the record in time
    order rather than sweeping one window and then the other."""
    rows = []
    for w in TDECQ_WINDOWS_UI:
        s = _symbol_samples(x, sps, phase + w * sps)
        kk = k[k < s.size - n_pre]
        rows.append(np.stack([s[kk - (j - n_pre)] for j in range(n_taps)],
                             axis=1))
    n = min(r.shape[0] for r in rows)
    X = np.stack([r[:n] for r in rows], axis=1).reshape(-1, n_taps)
    return X, np.repeat(k[:n], len(rows))


def _redecide(d, k, y, n_levels):
    """Decision-directed update: slice each symbol on the mean of its
    window samples y (rows as :func:`_tap_rows` orders them)."""
    nw = len(TDECQ_WINDOWS_UI)
    d = d.copy()
    d[k[::nw]] = _slice(y.reshape(-1, nw).mean(axis=1), n_levels)
    return d


def _ladder(y, dk, n_levels):
    """Best-fit ladder a * u + b through equalized samples y (u = d/(L-1))."""
    a, b = np.polyfit(dk / (n_levels - 1), y, 1)
    return a, b


def _info(c, X, dk, n_pre, phase, n_levels, y=None, **extra):
    y = X @ c if y is None else y
    a, b = _ladder(y, dk, n_levels)
    ar, br = _ladder(X[:, n_pre], dk, n_levels)
    u = dk / (n_levels - 1)
    return {"n_pre": n_pre, "phase": phase, "ceq": noise_enhancement(c),
            "rms_error_before": float(np.sqrt(np.mean(
                (X[:, n_pre] - (ar * u + br)) ** 2))),
            "rms_error_after": float(np.sqrt(np.mean(
                (y - (a * u + b)) ** 2))), **extra}


def _dfe_matrix(d, k, n_dfe, n_levels):
    """Rows k: centred past decisions u[k-1..k-n_dfe] (u = d / (L-1))."""
    u = d / (n_levels - 1)
    ubar = (n_levels - 1) / 2 / (n_levels - 1)
    return np.stack([u[k - j] - ubar for j in range(1, n_dfe + 1)], axis=1) \
        if n_dfe else np.zeros((k.size, 0))


def apply_dfe(wvf, dfe_taps, samples_per_symbol: float, phase: float,
              decisions, n_levels: int = 4) -> np.ndarray:
    """Subtract the DFE feedback from an (FFE-equalized) waveform.

    ``decisions`` are symbol indices 0..L-1, one per symbol k sampled at
    ``phase + k * samples_per_symbol``; the feedback for symbol k,
    ``sum_j g_j * (u[k-j] - mean u)``, is held over that symbol's UI.
    """
    x = np.asarray(wvf, dtype=float)
    g = np.asarray(dfe_taps, dtype=float)
    if g.size == 0:
        return x.copy()
    d = np.asarray(decisions)
    u = d / (n_levels - 1) - 0.5
    fb_sym = np.zeros(d.size)
    for j, gj in enumerate(g, start=1):
        fb_sym[j:] += gj * u[:-j]
    k = np.rint((np.arange(x.size) - phase) / samples_per_symbol).astype(int)
    k = np.clip(k, 0, d.size - 1)
    return x - fb_sym[k]


def refit_dfe(wvf, samples_per_symbol: float, taps, info, n_levels: int = 4,
              skip_symbols: int = 16):
    """Re-solve the DFE for fixed FFE ``taps`` (e.g. after projecting the
    FFE into the 802.3dj limits): least squares of the FFE output against
    past decisions plus a free ladder, b clamped to its 0..0.33 range.
    Returns ``info`` with new ``dfe_taps`` / ``dfe_b``."""
    n_dfe = len(info.get("dfe_taps", ()))
    if not n_dfe:
        return info
    x = np.asarray(wvf, dtype=float)
    sps = float(samples_per_symbol)
    s = _symbol_samples(x, sps, info["phase"])
    d = np.asarray(info["decisions"])[: s.size]
    n_pre = info["n_pre"]
    n_taps = len(taps)
    k = np.arange(max(skip_symbols, n_taps - 1 - n_pre, n_dfe), s.size - n_pre)
    X, k = _tap_rows(x, sps, info["phase"], k, n_taps, n_pre)
    U = _dfe_matrix(d, k, n_dfe, n_levels)
    u = d[k] / (n_levels - 1)
    # X c = U g + a u + b  (the ladder span a is free: U holds only past
    # symbols, so it cannot shrink the current one)
    A = np.hstack([U, u[:, None], np.ones((k.size, 1))])
    g = np.linalg.lstsq(A, X @ np.asarray(taps, float), rcond=None)[0][:n_dfe]
    span = info["span"]
    b = np.clip(g / span, *DJ_LIMITS["dfe"])
    return {**info, "dfe_b": [float(v) for v in b],
            "dfe_taps": [float(v * span) for v in b]}


def equalize(wvf, taps, info, samples_per_symbol: float,
             n_levels: int = 4) -> np.ndarray:
    """FFE (``taps``), then the DFE in ``info`` (from :func:`ffe_mmse`,
    :func:`ffe_lms` or :func:`ffe_tdecq_optimal`)."""
    y = apply_ffe(wvf, taps, samples_per_symbol, n_pre=info["n_pre"])
    if len(info.get("dfe_taps", ())):
        y = apply_dfe(y, info["dfe_taps"], samples_per_symbol, info["phase"],
                      info["decisions"], n_levels)
    return y


def ffe_lms(wvf, samples_per_symbol: float, n_taps: int = 5, n_pre: int = 1,
            n_levels: int = 4, symbols=None, mu: float = 0.05, passes: int = 5,
            skip_symbols: int = 16, n_dfe: int = 0):
    """Adapt an N-tap T-spaced FFE by normalized LMS, sum(taps) held at 1.

    Starts from a single main tap and sweeps the record ``passes`` times.
    Each symbol takes a normalized gradient step on the taps and the target
    ladder's offset (``mu`` is dimensionless: 1e-3 slow and smooth, 0.3 fast
    and noisy); the taps are normalized to sum to 1 at the end. Decisions come from ``symbols`` when given (training)
    or from the equalized samples (decision-directed). This is how an adaptive receiver
    converges; :func:`ffe_mmse` is the block solution it converges toward.
    Returns ``(taps, info)`` like :func:`ffe_mmse`, plus ``info["mse"]``,
    the per-pass mean squared error.
    """
    s, k, X, d, known, phase = _regression(
        wvf, samples_per_symbol, n_taps, n_pre, n_levels, symbols, skip_symbols,
        n_dfe)
    # Stochastic gradient on the same problem ffe_mmse solves in one block:
    # e = x.c - U g - b - a0 u against a ladder of fixed span a0 (free
    # offset b), DFE taps g on the centred past decisions U; normalized LMS
    # on the scale-free parameters [c, g / a0, b / a0]; FFE taps scaled to
    # sum to 1 (and g with them) once adapted.
    c = np.zeros(n_taps)
    c[n_pre] = 1.0
    g = np.zeros(n_dfe)
    dk0 = d[k] if known else _slice(X[:, n_pre], n_levels)
    a0 = _settled_span(s, d if known else _slice(s, n_levels), n_levels)
    b = float(np.mean(X[:, n_pre]) - a0 * np.mean(dk0) / (n_levels - 1))
    mse = []
    for _ in range(max(1, int(passes))):
        if not known:
            d = _redecide(d, k, X @ c - _dfe_matrix(d, k, n_dfe, n_levels) @ g,
                          n_levels)
        U = _dfe_matrix(d, k, n_dfe, n_levels)
        u = d[k] / (n_levels - 1)
        err2 = 0.0
        for i in range(k.size):
            e = X[i] @ c - U[i] @ g - b - a0 * u[i]
            err2 += e * e
            step = mu * e / (X[i] @ X[i] + a0 * a0 * (U[i] @ U[i] + 1.0))
            c -= step * X[i]
            g += step * a0 * a0 * U[i]
            if n_dfe:        # 802.3dj DFE range, in OMA units (scaled by sum c)
                s_c = c.sum()
                g = np.clip(g / (a0 * s_c), *DJ_LIMITS["dfe"]) * a0 * s_c
            b += step * a0 * a0
        mse.append(err2 / k.size / a0 ** 2)
    scale = c.sum()
    c, g = c / scale, g / scale
    U = _dfe_matrix(d, k, n_dfe, n_levels)
    y = X @ c - U @ g
    dk = d[k] if known else _slice(y, n_levels)
    return c, _info(c, X, dk, n_pre, phase, n_levels, y=y, mse=mse,
                    dfe_taps=[float(v) for v in g],
                    dfe_b=[float(v / a0) for v in g], decisions=d, span=a0)


def _known_oma(eye, wvf, samples_per_symbol: float, symbols, dfe: bool = False) -> None:
    """Measure the OMAs of stateye's ``eye`` again, on the ``symbols`` sent.

    802.3 takes OMA_outer in the middle 2 UI of runs of 7 threes and 6 zeros.
    stateye does that, but finds the runs by slicing the waveform: a closed
    eye holds false runs that have not settled, and its OMA reads low (7 % on
    a 19 GHz driver at 53 GBd, or 0.3 dB of TDECQ). Here stateye gets the
    pattern instead. Its slicing stays if ``wvf`` does not follow the pattern.

    The levels "xp" are read between two equal symbols. That is right where a DFE's
    feedback switches, so with ``dfe`` they are read in the middle of the second.
    """
    from stateye.measurements.waveform_analysis import (
        compute_oma_outer, compute_value_at_crossing)

    x = eye.convert_to_default_units(wvf, "mW")
    at = np.arange(eye_center_phase(x, samples_per_symbol), x.size,
                   round(samples_per_symbol))
    s = _symbol_samples(x, samples_per_symbol, at[0])
    at = at[:s.size]
    d = _align(s, symbols).astype(int)
    follows = float(np.corrcoef(s, d)[0, 1])
    if not abs(follows) > 0.5:
        return
    runs = (7, 6)
    if follows < 0:                      # an inverting transmitter swaps the runs
        d, runs = 3 - d, (6, 7)
    # stateye's own dictionaries, before its histogram analysis reads them
    m, counts = eye.get_current_measurements(), eye.get_measurement_counts()
    for (three, zero), suffix in ((runs, "outer"), ((4, 4), "outer4")):
        compute_oma_outer(s, d, x, at, samples_per_symbol, m, counts,
                          three_run_length=three, zero_run_length=zero,
                          suffix=suffix)
    between = s[1:] if dfe else np.interp((at[1:] + at[:-1]) / 2, np.arange(x.size), x)
    for level, name in enumerate(("zero", "one", "two", "three")):
        compute_value_at_crossing(between, d, level, f"{name}_level_xp", m, counts)
    top, bottom = m["three_level_xp"], m["zero_level_xp"]
    m["oma_xp"] = top - bottom
    m["extinction_ratio_xp"] = (10 * np.log10(top / bottom)
                                if min(top, bottom) > 0 else np.nan)
    if np.isfinite(m["oma_outer"]):
        for name, side in (("threshold_lower", -1), ("threshold_upper", 1)):
            m[name] = m["average"] + side * m["oma_outer"] / 3
            setattr(eye, name, m[name])


def eye_tdecq(wvf, dt_sec: float, datarate_gbps: float, *, nx: int = 512,
              ny: int = 2048, s_noise: float = 0.0, ser: float = 4.56e-4,
              ceq: float = 1.0, symbols=None, oma_reference=None,
              dfe: bool = False):
    """stateye's PAM-4 analysis of ``wvf`` [mW] -> ``(eye, measurements)``.

    stateye puts the OMA of the eye it is given into the TDECQ formula.
    802.3dj references the OMA at the reference equalizer's *input*, which a
    DFE would otherwise shrink: ``oma_reference`` ({"outer": .., "xp": ..})
    replaces it. TDECQ = 10 log10(OMA / (6 Qt R)), so that is an offset.

    With the transmitted ``symbols`` (as :func:`ffe_mmse` takes them) the OMA
    is measured on the runs that were sent; without them, on the runs stateye
    decides, which a closed eye gets wrong. ``dfe`` says that ``wvf`` holds a
    DFE's feedback.
    """
    from stateye import IdealEye

    eye = IdealEye(datarate_gbps=datarate_gbps, dt_sec=dt_sec, nx=nx, ny=ny,
                   format="PAM4",
                   sampling_offset_mode="half_ui")  # TDECQ's windows need it
    eye.set_tdecq_s_noise(s_noise)
    eye.set_tdecq_ceq(ceq)
    eye.set_tdecq_ser(ser)
    eye.add_data(wvf, "mW")
    if symbols is not None:
        _known_oma(eye, wvf, 1.0 / (datarate_gbps * 1e9 * dt_sec), symbols, dfe)
    m = dict(eye.get_measurements())
    for family, oma in (oma_reference or {}).items():
        m[f"tdecq_{family}"] += 10 * np.log10(oma / m[f"oma_{family}"])
    return eye, m


def oma_families(m) -> dict:
    """The OMAs of an eye's measurements, as an ``oma_reference``."""
    return {f: m[f"oma_{f}"] for f in ("outer", "outer4", "xp")}


def common_family(*omas) -> str:
    """The OMA family to score by: "outer" when every eye (a dict with
    ``oma_outer``) has it, else "xp". Judged by OMA and not by TDECQ, because
    a closed eye has no TDECQ in either family."""
    return ("outer" if all(np.isfinite(m["oma_outer"]) for m in omas)
            else "xp")


# The optimal search's scores for candidates without a TDECQ: a legal equalizer
# that leaves the eye closed, and any equalizer outside the standard's limits.
_CLOSED, _ILLEGAL = 1e3, 1e4


def describe_score(v: float) -> str:
    """A search score, as :func:`ffe_tdecq_optimal` reports it, in words."""
    return ("outside the standard's limits" if v >= _ILLEGAL
            else "eye closed" if v >= _CLOSED else f"{v:.3f} dB")


def ffe_tdecq_optimal(wvf, dt_sec: float, datarate_gbps: float,
                      n_taps: int = 5, n_pre: int = 1, symbols=None,
                      start_taps=None, max_evals: int = 60,
                      tdecq_s_noise: float = 0.0, tdecq_ser: float = 4.56e-4,
                      oma: str = "auto", nx: int = 256, ny: int = 1024,
                      n_dfe: int = 0, limits: str = "802.3dj",
                      oma_reference=None, progress=None, noise_rms=None):
    """The taps that minimize TDECQ itself -- the 802.3 definition.

    Nelder-Mead over the ``n_taps - 1`` free FFE taps (the main tap closes
    the sum to 1) and the ``n_dfe`` DFE taps, started from the MMSE design
    (or ``start_taps`` for the FFE), scoring each candidate with a full
    PAM-4 eye analysis (:func:`eye_tdecq`) (``tdecq_<oma>``, C_eq from the FFE).

    ``limits="802.3dj"`` (default) confines the search to the legal
    reference equalizer of P802.3dj D3.2 Table 180-16 (see
    :data:`DJ_LIMITS`), ``"802.3cd"`` to :data:`CD_LIMITS`: the start is projected into range and any candidate
    outside it scores worse than every legal one. Unconstrained
    (``limits=None``) the search finds low-pass "equalizers" with a main tap
    below 0.9 and C_eq < 1 whose noise credit outweighs the ISI they add --
    a better TDECQ number for a worse eye, which the limits exist to stop.

    The OMA in the TDECQ formula is referenced at the equalizer input, as
    802.3dj specifies (a DFE shrinks the output OMA): ``oma_reference``
    ({"outer": .., "xp": ..}) or, if None, measured on ``wvf`` itself.
    ``oma="auto"`` scores ``tdecq_outer`` when the record holds the
    OMA_outer runs (7 threes, 6 zeros) and ``tdecq_xp`` when it does not.

    ``progress``, if given, is called after every evaluation as
    ``progress(evaluation, max_evals, tdecq_this, tdecq_best)`` -- e.g.
    ``progress=lambda i, n, v, b: print(f"{i}/{n}: {describe_score(v)}")``.
    Returns ``(taps, info)`` with ``info["tdecq"]``, ``info["evals"]``,
    ``info["violations"]`` and the DFE fields of :func:`ffe_mmse`.
    """
    from scipy.optimize import minimize

    sps = 1.0 / (datarate_gbps * 1e9 * dt_sec)
    if oma_reference is None:
        oma_reference = oma_families(eye_tdecq(
            wvf, dt_sec, datarate_gbps, nx=nx, ny=ny, s_noise=tdecq_s_noise,
            ser=tdecq_ser, symbols=symbols)[1])
    c_mmse, info0 = ffe_mmse(wvf, sps, n_taps, n_pre, symbols=symbols,
                             n_dfe=n_dfe, noise_rms=noise_rms)
    c0 = np.asarray(c_mmse if start_taps is None else start_taps, dtype=float)
    c0 = c0 / c0.sum()
    g0 = np.asarray(info0["dfe_taps"], dtype=float)
    span = info0["span"]
    if limits and tap_limit_violations(c0, n_pre, g0 / span, limits):
        c0 = project_to_limits(c0, n_pre, g0 / span, limits)
        g0 = np.asarray(refit_dfe(wvf, sps, c0, info0)["dfe_taps"], float)
    free = [j for j in range(n_taps) if j != n_pre]
    nf = len(free)

    def taps_of(z):
        c = np.empty(n_taps)
        c[free] = z[:nf]
        c[n_pre] = 1.0 - np.sum(z[:nf])
        return c, z[nf:]

    # a main tap placed too late is the caller's choice, which no taps can mend:
    # it is reported in the end, and the search goes by the other limits
    too_early = float(bool(limits) and n_pre > LIMITS[limits]["max_pre"])
    evals = {"n": 0, "best": (np.inf, c0, g0), "oma": oma}

    def tdecq(z):
        c, g = taps_of(z)
        evals["n"] += 1
        excess = (sum(e for _, e in tap_limit_violations(
            c, n_pre, g / span, limits)) - too_early if limits else 0.0)
        if excess > 0:
            v = _ILLEGAL * (1.0 + excess)
        else:
            try:
                _, m = eye_tdecq(
                    equalize(wvf, c, {**info0, "dfe_taps": g}, sps),
                    dt_sec, datarate_gbps, nx=nx, ny=ny,
                    s_noise=tdecq_s_noise, ser=tdecq_ser,
                    ceq=noise_enhancement(c), symbols=symbols,
                    oma_reference=oma_reference, dfe=bool(n_dfe))
                if evals["oma"] == "auto":
                    evals["oma"] = common_family(
                        {"oma_outer": oma_reference["outer"]}, m)
                v = float(m[f"tdecq_{evals['oma']}"])
            except (ValueError, IndexError, ZeroDivisionError):
                v = np.nan
            v = v if np.isfinite(v) else _CLOSED
        if v < evals["best"][0]:
            evals["best"] = (v, c, g)
        if progress is not None:
            progress(evals["n"], int(max_evals), v, evals["best"][0])
        return v

    z0 = np.concatenate([c0[free], g0])
    steps = np.concatenate([np.full(nf, 0.01), np.full(n_dfe, 0.01 * span)])
    minimize(tdecq, z0, method="Nelder-Mead",
             options={"maxfev": int(max_evals), "xatol": 1e-4, "fatol": 1e-3,
                      "initial_simplex": np.vstack(
                          [z0] + [z0 + steps[i] * np.eye(z0.size)[i]
                                  for i in range(z0.size)])})
    best_v, c, g = evals["best"]
    return c, {**info0, "ceq": noise_enhancement(c),
               "tdecq": best_v if best_v < _CLOSED else np.nan,
               "evals": evals["n"], "oma": evals["oma"],
               "dfe_taps": [float(v) for v in g],
               "dfe_b": [float(v / span) for v in g],
               "oma_reference": oma_reference,
               "violations": [w for w, _ in tap_limit_violations(
                   c, n_pre, np.asarray(g) / span, limits or "802.3dj")]}
