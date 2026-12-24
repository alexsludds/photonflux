"""TDECQ, TDEC, OMA, RLM and extinction ratio, with derivatives.

:func:`measure` scores a waveform whose pattern is known, by the definitions the
Eye tab's stateye measurement uses (``photonflux/tdec.py``): the Bessel-Thomson
reference receiver, the MMSE reference equalizer inside the standard's limits, two
sampling windows, thresholds trimmed by up to 2 % of the OMA, and the noise that
brings the symbol error ratio to its target. Given a :class:`photonflux.tape.Var`,
every figure is one too, so an optimizer gets its gradient.

It is smooth where the measurement is not:

* sums over the known symbols take the place of histograms and decisions;
* of the two windows' error ratios it takes a smooth maximum;
* where the eye is closed and TDECQ is undefined, it goes on growing with the
  error ratio, so a search finds its way out.

The equalizer is differentiated through, and so is the delay of the signal, which
the levels are read by. The sampling phase of TDECQ and the threshold trims are
where TDECQ is smallest, so they need no derivative.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import tape as T
from .ref_equalizer import LIMITS

__all__ = ["Eye", "latency", "measure", "openings", "reference"]

WINDOW = {4: 0.05, 2: 0.1}      # UI from the sampling point to each window's centre
SPREAD = 0.04 / math.sqrt(12)   # two samples this far apart stand for its 0.04 UI
TRIM = 0.02                     # of the OMA: how far a threshold may be moved
REACH = 0.4                     # UI from the middle of the eye to the sampling point
CLOSED_DB = 10.0                # beyond this penalty the closed-eye extension takes over
CLOSED_SLOPE = 4.0              # dB per decade of error ratio, there
PRE, POST = 3, 16               # cursors of the settled-level fit


def reference(baud: float, levels: int, cfg: dict | None = None) -> dict:
    """What to score with: the standard's settings for the lane rate, changed
    by the Eye tab's (``cfg``)."""
    from .tdec import resolve_reference

    cfg = cfg or {}

    def given(key):
        v = cfg.get(key)
        return None if v in (None, "", "auto") else v

    bw = given("rx_bw")
    out = {"bandwidth": None if bw in (0, "off") else float(bw or 0.5),
           "order": int(cfg.get("rx_order", 4)), "noise": float(cfg.get("s_noise") or 0.0),
           "taps": 0, "pre": 0, "dfe": 0, "limits": None, "manual": None,
           "feedback": np.zeros(0), "runs": (6, 7)}
    if levels == 2:
        n = 8 if cfg.get("oma_type") == "8180" else 4
        return {**out, "target": float(given("ber") or 1e-12), "runs": (n, n)}
    method = given("method") or "mmse"
    if method not in ("mmse", "manual"):
        raise ValueError(f"an equalizer adapted by {method!r} has no derivative; "
                         "set the method to mmse")
    taps, back = ([float(x) for x in str(cfg.get(key) or "").replace(",", " ").split()]
                  if method == "manual" else [] for key in ("manual", "manual_dfe"))
    if method == "manual" and not sum(taps):
        raise ValueError("manual equalizer: enter FFE taps with a sum other than 0")
    r = resolve_reference(baud, ser=given("ser"), ffe_taps=len(taps) or given("taps"),
                          ffe_pre=given("pre"), dfe_taps=len(back) if taps else given("dfe"),
                          ffe_limits="auto" if cfg.get("limits", True) else None)
    out.update(taps=r["ffe_taps"], pre=r["ffe_pre"], dfe=r["dfe_taps"],
               limits=r["limits"], target=r["ser"])
    if taps:
        out.update(manual=np.array(taps) / sum(taps), feedback=np.array(back), limits=None)
    if out["pre"] >= max(out["taps"], 1):
        out["pre"] = (max(out["taps"], 1) - 1) // 2
    return out


@dataclass
class Eye:
    """Figures of merit; Vars if the waveform was one. ``tdecq`` [dB] is TDEC for
    two levels; ``oma``, ``low`` and ``high`` (the settled outer levels) and
    ``noise`` (what a receiver may add) are in the waveform's unit. ``spacings``
    are the four values whose least is ``rlm``. ``phase`` is where it was sampled:
    samples from the start of a symbol."""

    tdecq: Any
    oma: Any
    low: Any
    high: Any
    rlm: Any
    noise: Any
    ceq: Any
    taps: np.ndarray
    dfe: np.ndarray
    phase: float
    closed: bool
    inverted: bool
    family: str
    levels: list = field(default_factory=list)
    spacings: tuple = ()

    @property
    def er(self) -> Any:
        """Extinction ratio [dB]."""
        return 10.0 * T.log10(self.high / self.low)


# ---------------------------------------------------------------------------
# what depends on the pattern alone
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Pattern:
    """Symbols 0..levels-1 and where they are used: ``rows`` are the scored
    ones, ``span`` the weights whose sum with their samples is the settled
    distance between the outer levels, ``runs`` where the lowest and the highest
    level are read in runs of equal symbols (in UI from the middle of symbol 0),
    ``pairs`` the symbols of each level that the same one follows. The last two
    use every symbol from ``first`` to ``last``."""

    d: np.ndarray
    u: np.ndarray
    rows: np.ndarray
    span: np.ndarray
    runs: tuple
    pairs: tuple


@functools.lru_cache(maxsize=64)
def _pattern(data: bytes, levels: int, first: int, end: int, last: int, run: tuple,
             sps: int) -> _Pattern:
    d = np.frombuffer(data, np.int8)
    u = d / (levels - 1.0)
    rows = np.arange(max(first, POST), end)
    A = np.stack([u[rows - j] for j in range(-PRE, POST + 1)] + [np.ones(len(rows))], 1)
    # (a small weight: patterns too short to tell all cursors apart)
    G = A.T @ A + 1e-6 * len(rows) * np.eye(A.shape[1])
    span = A @ np.linalg.solve(G, np.r_[np.ones(PRE + POST + 1), 0.0])

    def runs(symbol, length):
        """Of PAM4 the middle two UI of the first ``length`` equal symbols, of NRZ
        the middle fifth of every run at least that long."""
        same = np.diff(np.r_[0, d[first:last + 1] == symbol, 0])
        start, stop = np.flatnonzero(same > 0), np.flatnonzero(same < 0)
        at = [np.zeros(0)]
        for a, b in zip(start, stop):
            if b - a >= length:
                whole, part = (length, 2.0) if levels == 4 else (b - a, 0.2 * (b - a))
                n = round(part * sps)
                at.append(first + a + (whole - 1) / 2.0 + (np.arange(n) - n / 2.0) / sps)
        return np.concatenate(at)

    every = np.arange(first, last)
    pairs = tuple(every[(d[every] == k) & (d[every + 1] == k)] for k in range(levels))
    return _Pattern(d, u, rows, span, (runs(0, run[0]), runs(levels - 1, run[1])), pairs)


@functools.lru_cache(maxsize=16)
def _receiver(order: int, bandwidth: float, sps: int) -> np.ndarray:
    from scipy.signal import bessel

    return bessel(order, bandwidth, fs=sps, output="sos", norm="mag")


def latency(y: Any, u: np.ndarray, sps: int) -> tuple[Any, bool, float]:
    """How a signal follows the symbols u: (samples from the start of a symbol
    to the middle of its pulse, whether the signal falls where they rise, how
    closely: 1 for the symbols themselves, 0 for other data). It may be late by up to
    half the record."""
    n = min(len(u), len(T.value(y)) // sps) * sps
    u = u[:n // sps] - u[:n // sps].mean()
    x, v = np.zeros(n), T.value(y)[:n]
    middle = v.mean()
    v = v - middle
    x[::sps] = u
    size = 1 << math.ceil(math.log2(2 * n))
    c = np.fft.irfft(np.fft.rfft(v, size) * np.conj(np.fft.rfft(x, size)),
                     size)[:n // sps // 2 * sps]
    # the middle of the pulse: the centre of the UI that holds the most of it
    whole = np.convolve(c, np.ones(sps), "valid")
    k = int(np.argmax(np.abs(whole)))
    most = math.sqrt(sps * (x @ x) * (v @ v))
    at = k + (sps - 1) / 2.0
    if 0 < k < len(whole) - 1:         # between samples: the parabola's top
        held = np.repeat(u, sps)
        a, b, c = (T.dot(held[:n - j], y[j:n] - middle) for j in (k - 1, k, k + 1))
        bend = a - 2.0 * b + c
        if float(T.value(bend)):
            at = at + (a - c) / bend * 0.5
    return at, bool(whole[k] < 0), abs(whole[k]) / most if most else 0.0


def _clock(y: Any, average: Any, late: float, sps: int, settle: int) -> Any:
    """Where a symbol's middle is by the signal's own clock, from the symbol's
    start: half a UI from the average time at which it crosses its mean. That is
    where the app reads the levels. (``late`` if it crosses nowhere.)"""
    v, middle, half = T.value(y), float(T.value(average)), sps // 2
    low, high = v < middle, v > middle
    low, high = low[:-1] & low[1:], high[:-1] & high[1:]
    i = np.arange(settle * sps, len(v) - sps - 1)        # one crossing in a UI, not a dip
    a, b = v[i + half], v[i + half + 1]
    up = low[i] & high[i + sps] & (a < middle) & (b >= middle)
    down = high[i] & low[i + sps] & (a > middle) & (b <= middle)
    at = i[up | down] + half
    if not len(at):
        return late
    when = (average - y[at]) / (y[at + 1] - y[at]) + at
    turn = (when - late) * (2.0 * math.pi / sps) - math.pi
    s, c = T.mean(T.sin(turn)), T.mean(T.cos(turn))          # their mean on a circle
    s0, c0 = float(T.value(s)), float(T.value(c))
    size = s0 * s0 + c0 * c0
    if size < 1e-6:
        return late
    angle = math.atan2(s0, c0) + ((s - s0) * c0 - (c - c0) * s0) * (1.0 / size)
    return angle * (sps / (2.0 * math.pi)) + late


# ---------------------------------------------------------------------------
# the equalizer
# ---------------------------------------------------------------------------

def _limits(name: str, n: int, pre: int, dfe: int, ratio: float) -> np.ndarray:
    """The standard's limits as rows C of C z <= 0, for the unscaled unknowns z
    (taps, feedback, offset); ``ratio`` is the main tap over the sum of taps."""
    L, rows = LIMITS[name], []
    tap = np.eye(n + dfe + 1)
    whole = tap[:n].sum(0)
    main = tap[pre]
    back = tap[n] if dfe else 0.0 * main
    rows.append(L["main"][0] * whole - main - (back if name == "802.3dj" else 0.0))
    if np.isfinite(L["main"][1]):
        rows.append(main - L["main"][1] * whole)
    for j in range(n):
        if j != pre:
            low, high = L["ratio"].get(j - pre, L["ratio_far"])
            rows += [low * main - tap[j], tap[j] - high * main]
    if np.isfinite(L["pre_post"]):
        apart = ((tap[pre + 1] if pre + 1 < n else 0.0 * main)
                 - (tap[pre - 1] if pre else 0.0 * main) - ratio * back)
        rows += [apart - L["pre_post"] * main, -apart - L["pre_post"] * main]
    for j in range(dfe):
        low, high = L["dfe"]
        if np.isfinite(high):
            rows += [low * whole - tap[n + j], tap[n + j] - high * whole]
    return np.array(rows)


def _equalizer(X, u: np.ndarray, U: np.ndarray, ref: dict, noise: float):
    """(taps, feedback) for the rows X of samples (in units of the OMA) that
    should be u: least squares, with noise, within the limits. The taps sum to
    1; the feedback is per unit of symbol, in OMAs."""
    n, dfe, pre = T.value(X).shape[1], ref["dfe"], ref["pre"]
    A = T.join([X, -U, -np.ones((len(u), 1))], 1)
    M = T.dot(A.T, A) + np.diag(np.r_[np.full(n, len(u) * noise ** 2), np.zeros(dfe),
                                      1e-9 * len(u)])
    r = T.dot(A.T, u)
    z = T.solve(M, r)
    if ref["limits"]:
        from scipy.linalg import cholesky, solve_triangular
        from scipy.optimize import nnls

        for _ in range(2):       # (the limits depend a little on the main tap)
            v = T.value(z)[:n]
            C = _limits(ref["limits"], n, pre, dfe, v[pre] / v.sum())
            if (C @ T.value(z)).max() <= 1e-12:
                break
            # which limits hold it: from the dual problem
            L = cholesky(T.value(M), lower=True)
            hold = nnls(solve_triangular(L, C.T, lower=True),
                        solve_triangular(L, T.value(r), lower=True))[0] > 0
            E = C[hold]
            k = len(E)
            if not k:
                break
            K = T.join([T.join([M, E.T], 1), np.hstack([E, np.zeros((k, k))])])
            z = T.solve(K, T.join([r, np.zeros(k)]))[:n + dfe + 1]
    whole = T.total(z[:n])
    return z[:n] / whole, z[n:n + dfe] / whole


# ---------------------------------------------------------------------------
# the error ratio
# ---------------------------------------------------------------------------

def _root(f, low: float, high: float) -> float:
    from scipy.optimize import brentq

    return brentq(f, low, high, xtol=1e-14 * high, rtol=1e-12)


def measure(p: Any, symbols: np.ndarray, sps: int, *, levels: int = 4, ref: dict,
            settle: int = 16) -> Eye:
    """Score the waveform ``p``, ``sps`` samples per symbol from the start of
    symbol 0, whose symbols (0 to levels - 1) are known. The first ``settle``
    UI of the record are not scored. ``ref`` comes from :func:`reference`."""
    raw = T.value(p)
    if not np.isfinite(raw).all():
        raise ValueError("the waveform is not finite")
    if ref["bandwidth"]:
        sos = _receiver(ref["order"], ref["bandwidth"], sps)
        y = T.filtered(sos, p - p[0]) + p[0]
    else:
        y = p
    v = T.value(y)
    data = np.asarray(symbols, np.int8)
    late, inverted, _ = latency(y, data / (levels - 1.0), sps)
    begin = float(T.value(late))
    if inverted:
        data = (levels - 1 - data).astype(np.int8)
    after = max(ref["pre"], PRE) + math.ceil(begin / sps + 0.7)
    end = min(len(v) // sps, len(data)) - after
    if end - settle < 8 * levels:
        raise ValueError(f"only {end - settle} symbols to score")
    average = T.mean(y[int(settle * sps):])
    clock = _clock(y, average, begin, sps, settle)
    # the symbols whose middle the app sees: it cuts the start off the waveform
    seen = float(T.value(clock)) / sps
    S = _pattern(data.tobytes(), levels, max(math.ceil(settle - seen), 0), end,
                 min(int(len(v) / sps - seen), len(data) - 1),
                 ref["runs"][::-1] if inverted else ref["runs"], sps)

    far = WINDOW[levels]
    windows = np.array([-far - SPREAD, -far + SPREAD, far - SPREAD, far + SPREAD])
    n, pre, dfe = max(ref["taps"], 1), ref["pre"], ref["dfe"]
    rows, u = S.rows, S.u[S.rows]
    middle = u.mean()
    U = np.stack([S.u[rows - 1 - j] for j in range(dfe)], 1) - middle if dfe \
        else np.zeros((len(rows), 0))
    at = rows[:, None] - (np.arange(n) - pre)         # the symbols each tap sees

    family = "outer" if all(len(r) for r in S.runs) else "xp"

    def settled(y, phase):
        """(the lowest level, the highest, each one between two equal symbols)"""
        ladder = [T.mean(T.lerp(y, (r + 0.5) * sps + phase)) if len(r) else None
                  for r in S.pairs]
        if family == "xp":
            if ladder[0] is None or ladder[-1] is None:
                raise ValueError("the pattern has no two equal outer symbols in a row")
            return ladder[0], ladder[-1], ladder
        return *(T.mean(T.lerp(y, r * sps + phase)) for r in S.runs), ladder

    low, high, ladder = settled(y, clock)
    oma = high - low
    size = float(T.value(oma))
    if not size > 1e-9 * max(np.abs(v).max(), 1e-300):
        raise ValueError("the signal does not follow its pattern")

    q = _inverse_tail(ref["target"] * (levels / (2.0 * (levels - 1))) if levels > 2
                      else ref["target"])
    log_target = math.log(ref["target"])
    floor = 10.0 ** (-CLOSED_DB / 10.0) / (2 * (levels - 1) * q)      # of the OMA

    def equalized(k, y, e, phase, c):
        """The outer level k behind the equalizer, from pairs of equal symbols:
        between the two, or with a DFE, which switches there, in the second."""
        r = S.pairs[k][(S.pairs[k] >= rows[0]) & (S.pairs[k] <= rows[-1])]
        if not dfe:
            return T.mean(T.dot(T.lerp(y, (r[:, None] + 0.5 - np.arange(n) + pre) * sps
                                       + phase), c))
        second = r[r < rows[-1]] + 1 - rows[0]
        return T.mean(sum(x[second] for x in e)) * 0.25

    def design():
        """(taps, feedback, the settled distance of the outer levels). They are made
        once, at the signal's clock, and stay when TDECQ tries other phases."""
        if not ref["taps"] and not dfe:
            return np.ones(1), np.zeros(0), 0.0
        apart = T.dot(S.span, T.lerp(y, rows * sps + clock))
        if ref["manual"] is not None:
            return ref["manual"], ref["feedback"], apart
        scale = 1.0 / apart
        seen = [T.lerp(y, at * sps + clock + w * sps) for w in (-far, far)]
        noise = ref["noise"] * abs(float(T.value(scale))) if ref["noise"] else 0.02
        return *_equalizer(T.join(seen) * scale, np.r_[u, u], np.vstack([U, U]), ref, noise), apart

    def score(y, average, phase, oma, equalizer):
        """Everything at one sampling phase; plain numbers for plain inputs."""
        X = [T.lerp(y, at * sps + phase + w * sps) for w in windows]
        c, g, apart = equalizer
        ceq = T.sqrt(T.total(c * c))
        fed = T.dot(U, g) * apart if dfe else 0.0
        e = [T.dot(x, c) - fed for x in X]
        if family == "outer":
            step = (oma - T.total(g) * apart if dfe else oma) * (1.0 / (levels - 1))
        else:                    # without long runs: the equalized levels as they are
            low, high = (equalized(k, y, e, phase, c) for k in (0, -1))
            step = (high - low) * (1.0 / (levels - 1))
        base = [average + step * (i - (levels - 2) / 2.0) for i in range(levels - 1)]
        return e, base, step, ceq, c, g

    d = S.d[rows]
    above = [np.flatnonzero(d == i) for i in range(levels - 1)]    # the symbols below threshold i
    below = [np.flatnonzero(d == i + 1) for i in range(levels - 1)]

    # each sample's share of the error ratio: of all symbols, or half of its own kind (NRZ)
    kinds = len(above[0]), len(below[0])
    share = 0.5 / len(d) if levels > 2 else np.tile(
        np.repeat(0.25 / np.maximum(kinds, 1), kinds), 2)

    def log_ratio(e, thresholds):
        """log of the error ratio, as a function of the noise at the slicer"""
        # how far each sample is on the right side, for the two windows
        room = [T.join([r for x in pair for t, a, b in zip(thresholds, above, below)
                        for r in (t - x[a], x[b] - t)]) for pair in (e[:2], e[2:])]

        def f(s):
            sides = [T.total(T.tail(r / s) * share) + 1e-300 for r in room]
            top = max(float(T.value(x)) for x in sides)
            # their maximum, rounded off where they are close
            both = ((sides[0] / top) ** 4 + (sides[1] / top) ** 4) * 0.5
            return T.log(both) * 0.25 + math.log(top)
        return f

    trims = np.linspace(-TRIM, TRIM, 17)

    def trimmed(e, base, step, s):
        """Each threshold moved to where it makes the fewest errors."""
        out = []
        for t, a, b in zip(base, above, below):
            tt = float(t) + trims * float(step) * (levels - 1)
            wrong = sum(_tails((tt[:, None] - x[a]) / s) + _tails((x[b] - tt[:, None]) / s)
                        for x in e)
            out.append(trims[int(np.argmin(wrong))])
        return out

    def tolerated(e, base, step, ceq):
        """(noise at the input, trims, log error ratio at the least noise)"""
        moved, sigma, start = [0.0] * len(base), None, 0.0
        for _ in range(3):
            at = log_ratio(e, [float(b) + m * float(step) * (levels - 1)
                               for b, m in zip(base, moved)])

            def f(s, at=at):
                return float(at(s * float(ceq))) - log_target

            start = f(floor * size)
            now = floor * size if start >= 0 else _root(f, floor * size, 100.0 * size)
            if levels == 2 or sigma is not None and abs(now / sigma - 1.0) < 1e-4:
                return now, moved, start
            sigma = now
            better = trimmed(e, base, step, sigma * float(ceq))
            if better == moved:
                break
            moved = better
        return sigma, moved, start

    equalizer = design()
    fixed = tuple(T.value(x) for x in equalizer)

    def penalty(phase):
        e, base, step, ceq, _, _ = score(v, float(T.value(average)), phase, size, fixed)
        s, _, start = tolerated(e, base, step, ceq)
        return -10.0 * math.log10(s) + max(start, 0.0) * CLOSED_SLOPE / math.log(10.0)

    # TDECQ is that of the best phase, TDEC that of the signal's own clock
    centre = seen * sps
    phase = _best_phase(penalty, centre, sps) if levels > 2 else centre
    spacings: tuple = ()
    if levels == 4 and all(x is not None for x in ladder):
        half = (ladder[0] + ladder[3]) * 0.5
        e1, e2 = (ladder[1] - half) / (ladder[0] - half), (ladder[2] - half) / (ladder[3] - half)
        spacings = 3.0 * e1, 3.0 * e2, 2.0 - 3.0 * e1, 2.0 - 3.0 * e2
    rlm = min(spacings, key=lambda x: float(T.value(x)), default=math.nan)
    # (the best phase needs no derivative, but one at the end of its range moves with that)
    stuck = levels == 2 or abs(phase - centre) > (REACH - 2e-3) * sps
    e, base, step, ceq, c, g = score(y, average, clock + (phase - centre) if stuck else phase,
                                     oma, equalizer)
    plain = [T.value(x) for x in e]
    s, moved, start = tolerated(plain, [T.value(b) for b in base], T.value(step), T.value(ceq))
    thresholds = [b + step * (m * (levels - 1)) for b, m in zip(base, moved)]
    closed = start >= 0
    if closed:                      # s is the least noise, a fixed part of the OMA
        s = oma * (s / size)
    ratio = log_ratio(e, thresholds)(ceq * s)
    if not closed:
        # the noise follows the error ratio so that it stays at the target
        h, c0 = 1e-4, float(T.value(ceq))
        at = log_ratio(plain, [float(T.value(t)) for t in thresholds])
        slope = (at(c0 * s * (1 + h)) - at(c0 * s * (1 - h))) / (2 * h * s)
        added = s - (ratio - float(T.value(ratio))) * (1.0 / float(slope))
        extra = 0.0
    else:
        added = s
        extra = (ratio - log_target) * (CLOSED_SLOPE / math.log(10.0))
    r = T.sqrt(added * added + ref["noise"] ** 2)
    tdecq = 10.0 * T.log10(oma / (r * (2 * (levels - 1) * q))) + extra
    return Eye(tdecq, oma, low, high, rlm, r, ceq, T.value(c), T.value(g), phase,
               closed, inverted, family, ladder, spacings)


def openings(p: Any, symbols: np.ndarray, sps: int, *, levels: int = 4, settle: int = 16
             ) -> tuple[list, float]:
    """The gaps between the samples of neighbouring levels, at the phase where the
    smallest is largest (in the waveform's unit; negative for a closed eye), and
    that smallest one. The gaps are rounded off: every sample near the edge of a
    level has a say, which makes them a little smaller."""
    v, data = T.value(p), np.asarray(symbols, np.int8)
    late, inverted, _ = latency(v, data / (levels - 1.0), sps)
    if inverted:
        data = (levels - 1 - data).astype(np.int8)
    rows = np.arange(settle, min(len(v) // sps, len(data)) - math.ceil(late / sps) - 1)
    where = [rows[data[rows] == k] for k in range(levels)]
    if not all(len(r) for r in where):
        raise ValueError("the pattern does not visit every level")

    def gaps(phase: float) -> float:
        x = [T.lerp(v, r * sps + phase) for r in where]
        return min(b.min() - a.max() for a, b in zip(x, x[1:]))

    near = late + np.linspace(-0.45, 0.45, 31) * sps
    phase = near[int(np.argmax([gaps(q) for q in near]))]
    x = [T.lerp(p, r * sps + phase) for r in where]
    width = 0.004 * float(np.ptp(v[settle * sps:])) + 1e-300

    def top(y):                      # their largest, with a say for those close to it
        most = float(T.value(y).max())
        near = np.flatnonzero(T.value(y) > most - 20 * width)
        return T.log(T.total(T.exp((y[near] - most) * (1 / width)))) * width + most

    return [-(top(a) + top(-b)) for a, b in zip(x, x[1:])], float(gaps(phase))


def _inverse_tail(p: float) -> float:
    from scipy.special import ndtri

    return float(-ndtri(p))


def _tails(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(-x).sum(axis=-1)


def _best_phase(f, start: float, sps: int) -> float:
    """Where f is smallest within REACH UI of ``start``."""
    from scipy.optimize import minimize_scalar

    near = start + np.linspace(-REACH, REACH, 9) * sps
    k = int(np.argmin([f(x) for x in near]))
    low, high = near[max(k - 1, 0)], near[min(k + 1, len(near) - 1)]
    return float(minimize_scalar(f, bounds=(low, high), method="bounded",
                                 options={"xatol": 1e-3 * sps}).x)
