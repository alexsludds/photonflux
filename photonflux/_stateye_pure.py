"""NumPy versions of stateye's three compiled modules, for the browser.

stateye's eye drawing, its clock recovery and its waveform helpers are Cython,
which Pyodide cannot load. The functions here have the same arguments and give
the same results. :func:`install` puts them, and stand-ins for the packages
stateye imports but does not need for a measurement, where ``import stateye``
finds them.

The algorithms are stateye's (BSD-3-Clause, Copyright (c) 2024 Derek Kita,
Ayar Labs), from commit db947b27 of https://github.com/DerekK44/stateye.
"""
from __future__ import annotations

import importlib.machinery
import math
import sys
import types

import numpy as np

# Line segments drawn per step: their pixels fit a processor's cache
CHUNK = 2048


# --- stateye.xiaolin_wu -----------------------------------------------------
def quick_draw(time, wvf, st, f, patterns, hist_data):
    """Draw the waveform into the histogram [column, row, pattern], each
    symbol centred on its sampling time. A pixel gets the time spent in it."""
    nx, ny, nz = hist_data.shape
    symbol = np.minimum(np.searchsorted(f[:-1], time[1:]), len(f) - 1)
    pattern = np.asarray(patterns)[symbol]
    centre = nx / 2 - np.asarray(st)[symbol]
    x0, x1 = time[:-1] + centre, time[1:] + centre
    y0, y1 = wvf[:-1], wvf[1:]
    drawn = (pattern != -1) & (x1 > x0)
    shallow = np.abs(y1 - y0) <= x1 - x0
    flat = hist_data.reshape(-1)
    for which, draw in ((drawn & shallow, _by_column), (drawn & ~shallow, _by_row)):
        at = np.flatnonzero(which)
        for k in range(0, len(at), CHUNK):
            i = at[k:k + CHUNK]
            for column, row, weight, line in draw(x0[i], y0[i], x1[i], y1[i]):
                pixel = (column % nx) * ny + np.clip(row, 0, ny - 1)
                np.add.at(flat, pixel * nz + pattern[i[line]], weight)


def _pieces(first, last):
    """Every whole number from ``first`` to ``last`` of each line, and its line."""
    n = last - first + 1
    line = np.repeat(np.arange(len(n)), n)
    return np.arange(len(line)) - np.repeat(np.cumsum(n) - n, n) + first[line], line


def _by_column(x0, y0, x1, y1):
    """A shallow line shares each column's time between its two nearest rows."""
    c, line = _pieces(np.floor(x0 + 0.5).astype(int), np.floor(x1 + 0.5).astype(int))
    a, b = np.maximum(x0[line], c - 0.5), np.minimum(x1[line], c + 0.5)
    slope = (y1 - y0) / (x1 - x0)
    y = y0[line] + slope[line] * (0.5 * (a + b) - x0[line])
    row = np.floor(y)
    above, time = y - row, np.maximum(b - a, 0.0)
    row = row.astype(int)
    yield c, row, time * (1 - above), line
    yield c, row + 1, time * above, line


def _by_row(x0, y0, x1, y1):
    """A steep line shares each row's time between at most two columns."""
    r, line = _pieces(np.floor(np.minimum(y0, y1) + 0.5).astype(int),
                      np.floor(np.maximum(y0, y1) + 0.5).astype(int))
    slope = ((x1 - x0) / (y1 - y0))[line]
    xa = x0[line] + slope * (r - 0.5 - y0[line])
    xb = x0[line] + slope * (r + 0.5 - y0[line])
    lo = np.maximum(np.minimum(xa, xb), x0[line])
    hi = np.minimum(np.maximum(xa, xb), x1[line])
    first = np.floor(lo + 0.5)
    for c in (first, first + 1):
        weight = np.minimum(hi, c + 0.5) - np.maximum(lo, c - 0.5)
        yield c.astype(int), r, np.maximum(weight, 0.0), line


# --- stateye.ideal_cdr ------------------------------------------------------
def lock_ideal_cdr(time, wvf, threshold, one_threshold, zero_threshold,
                   samples_per_symbol, debug_mode=False, format="NRZ"):
    """Where in the unit interval the waveform crosses the threshold, and how
    far after that to sample it, both in samples."""
    time, wvf, sps = np.asarray(time), np.asarray(wvf), int(samples_per_symbol)
    n, half = len(time), math.floor(0.5 * sps + 0.5)
    i = np.arange(max(n - (sps + 1), 0))
    low, high = wvf < zero_threshold, wvf > one_threshold
    low, high = low[:-1] & low[1:], high[:-1] & high[1:]
    edge1, edge2 = wvf[i + half], wvf[i + half + 1]
    rising = low[i] & high[i + sps] & (edge1 < threshold) & (edge2 >= threshold)
    falling = high[i] & low[i + sps] & (edge1 > threshold) & (edge2 <= threshold)
    at = np.flatnonzero(rising | falling)
    if not len(at):
        return 0.0, 0.0
    period = sps * (time[1] - time[0])
    t1, t2 = time[at + half], time[at + half + 1]
    crossing = t1 + (threshold - edge1[at]) * (t2 - t1) / (edge2[at] - edge1[at])
    mean = np.mean(np.exp(2j * np.pi * crossing / period))
    edge = math.fmod(sps * math.atan2(mean.imag, mean.real) / (2 * math.pi), sps)
    start = int(math.copysign(math.floor(abs(edge) + 0.5), edge))
    if format == "PAM4":
        return edge, pam4_sampling_offset(wvf, start, sps) + start - edge

    # Average only ~1 % of the values (1 added to prevent zeros)
    symbols = wvf[start + np.arange((n // sps - 1) * sps)].reshape(-1, sps)
    n_avg = len(symbols) // 100 + 1
    ones = (np.sum(symbols, axis=1) / sps > threshold)[:, None]
    lowest = np.partition(np.where(ones, symbols, np.max(wvf)), n_avg - 1, axis=0)
    highest = np.partition(np.where(ones, np.min(wvf), symbols), -n_avg, axis=0)
    opening = np.mean(lowest[:n_avg], axis=0) - np.mean(highest[-n_avg:], axis=0)
    return edge, float(middle_of_best(opening, 0.0)) + start - edge


def middle_of_best(values, tolerance):
    """Index of the largest value; of several within ``tolerance``, the middle one."""
    best = np.flatnonzero(values >= np.max(values) - tolerance)
    return int(best[len(best) // 2])


def four_levels(samples):
    """Sorted samples split into the four groups closest to their own means:
    the means, and the summed squared distance of the samples from them."""
    levels = np.percentile(samples, [12.5, 37.5, 62.5, 87.5])
    edges = None
    for _ in range(100):
        middles = 0.5 * (levels[1:] + levels[:-1])
        new = np.concatenate(([0], np.searchsorted(samples, middles), [len(samples)]))
        if edges is not None and np.array_equal(new, edges):
            break
        edges = new
        for i in range(4):
            if edges[i + 1] > edges[i]:
                levels[i] = np.mean(samples[edges[i]:edges[i + 1]])
    return levels, np.sum((samples - np.repeat(levels, np.diff(edges))) ** 2)


def pam4_sampling_offset(wvf, edge_index, samples_per_symbol):
    """Samples from the edge to where the smallest of the three eyes is most
    open; half a unit interval if there are no four levels."""
    sps = int(samples_per_symbol)
    first = int(edge_index) % sps
    n = (len(wvf) - first) // sps
    if n < 4:
        return sps // 2
    symbols = np.ascontiguousarray(wvf[first:first + n * sps]).reshape(n, sps)
    scale = np.max(symbols) - np.min(symbols)
    if scale == 0:
        return sps // 2
    # Decide the symbols at the phase where the samples lie closest to four levels
    spread, levels = np.full(sps, np.inf), {}
    for j in range(sps // 4, (3 * sps) // 4 + 1):
        levels[j], spread[j] = four_levels(np.sort(symbols[:, j]))
    phase = middle_of_best(-spread, 1e-9 * n * scale**2)
    middles = 0.5 * (levels[phase][1:] + levels[phase][:-1])
    decided = np.searchsorted(middles, symbols[:, phase])
    if np.any(np.bincount(decided, minlength=4) == 0):
        return sps // 2
    lowest, highest = np.empty((4, sps)), np.empty((4, sps))
    for level in range(4):
        rows = symbols[decided == level]
        n_avg = len(rows) // 100 + 1
        rows = np.partition(rows, sorted({n_avg - 1, len(rows) - n_avg}), axis=0)
        lowest[level] = np.mean(rows[:n_avg], axis=0)
        highest[level] = np.mean(rows[-n_avg:], axis=0)
    return middle_of_best(np.min(lowest[1:] - highest[:-1], axis=0), 1e-9 * scale)


# --- stateye.measurements.utilities -----------------------------------------
def get_wvf_pt(s_idx, wvf):
    return float(get_wvf_pts(np.array([s_idx], dtype=float), wvf)[0])


def get_wvf_pts(s_idx, wvf):
    """The waveform at fractional sample numbers, wrapping round at the end."""
    s_idx, wvf = np.asarray(s_idx), np.asarray(wvf)
    i = np.floor(s_idx).astype(int)
    after = np.where(i + 1 == len(wvf), 0, i + 1)
    return wvf[i] + (wvf[after] - wvf[i]) * (s_idx - i)


def get_time_crossing(w_threshold, t0, w0, t1, w1):
    return t0 + (w_threshold - w0) / (w1 - w0) * (t1 - t0)


def filter(value, fbefore, fafter, data):
    """1 at each symbol equal to ``value`` with the given neighbours, else 0."""
    data = np.asarray(data)
    wanted = np.concatenate([fbefore, [value], fafter]).astype(int)
    matches = np.zeros(len(data), dtype=int)
    n = len(data) - len(wanted) + 1
    if n > 0:
        found = np.ones(n, dtype=bool)
        for j, symbol in enumerate(wanted):
            found &= data[j:j + n] == symbol
        matches[len(fbefore):len(fbefore) + n] = found
    return matches


def _crossings(y, threshold):
    """Samples after which ``y`` crosses the threshold."""
    a, b = y[:-1], y[1:]
    return np.flatnonzero(((a <= threshold) & (b > threshold))
                          | ((a >= threshold) & (b < threshold)))


def find_crossing(times, y, ythreshold):
    """When ``y`` first crosses the threshold, or NaN."""
    times, y = np.asarray(times), np.asarray(y)
    at = _crossings(y, ythreshold)
    if not len(at):
        return math.nan
    i = at[0]
    return float(get_time_crossing(ythreshold, times[i], y[i], times[i + 1], y[i + 1]))


def compute_abs_edge_time(pattern_matches, threshold, s_idx, t, y, period):
    """Mean time from the matched symbol to the threshold crossing within the
    next two symbols, and the number of edges that have one."""
    matches, t, y = np.asarray(pattern_matches), np.asarray(t), np.asarray(y)
    edges, at = int(np.sum(matches)), np.flatnonzero(matches[:-2])
    start = np.ceil(s_idx[at]).astype(int)
    stop = np.floor(s_idx[at + 2]).astype(int)
    crossings = np.append(_crossings(y, threshold), len(y))
    i = crossings[np.searchsorted(crossings, start)]
    found = i < stop - 1
    edges -= int(np.count_nonzero(~found))
    if edges == 0:
        return 0.0, 0.0
    i = i[found]
    times = get_time_crossing(threshold, t[i], y[i], t[i + 1], y[i + 1])
    return float(np.sum(times - at[found] * period) / edges), edges


def _extreme(pick, pattern_matches, s_idx, t, y, period):
    """Mean time and value of the extreme (``np.argmax`` or ``np.argmin``)
    in the four symbols after each match."""
    t, y, width = np.asarray(t), np.asarray(y), 4
    times, values = [], []
    for i in np.flatnonzero(np.asarray(pattern_matches)[:-width]):
        start, stop = math.ceil(s_idx[i]), math.floor(s_idx[i + width])
        k = start + int(pick(y[start:stop]))
        times.append(t[k] - i * period)
        values.append(y[k])
    if not times:
        return math.nan, math.nan, 0.0
    return float(np.mean(times)), float(np.mean(values)), len(times)


def compute_overshoot(pattern_matches, s_idx, t, y, period):
    return _extreme(np.argmax, pattern_matches, s_idx, t, y, period)


def compute_undershoot(pattern_matches, s_idx, t, y, period):
    return _extreme(np.argmin, pattern_matches, s_idx, t, y, period)


# --- the packages stateye imports --------------------------------------------
# Unit: what it measures, and its power of ten
_UNITS = {
    "sec": ("s", 0), "psec": ("s", -12), "Gbps": ("1/s", 9),
    "V": ("V", 0), "mV": ("V", -3), "A": ("A", 0), "mA": ("A", -3),
    "uA": ("A", -6), "W": ("W", 0), "mW": ("W", -3), "uW": ("W", -6),
}


class _Quantity:
    """As much of a ``pint.Quantity`` as stateye's measurements use."""

    def __init__(self, value, unit):
        self.value = value
        self.measures, self.power = _UNITS[unit]

    def m_as(self, unit):
        measures, power = _UNITS[unit]
        if measures != self.measures:
            raise ValueError(f"cannot convert {self.measures} to {unit}")
        return self.value * 10.0 ** (self.power - power)

    def is_compatible_with(self, unit):
        return _UNITS[unit][0] == self.measures

    def __rtruediv__(self, number):
        if self.measures != "1/s":
            raise TypeError("only a data rate can be inverted")
        q = _Quantity(number / self.value, "sec")
        q.power = -self.power
        return q


class _Missing(types.ModuleType):
    """A package that is imported but not there: using it says so."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError(f"{self.__name__}.{name} is not available in the browser")


def _module(name, kind=types.ModuleType, **contents):
    module = kind(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(contents)
    sys.modules[name] = module
    return module


def install() -> None:
    """Make ``import stateye`` work without its compiled modules, and without
    pint, matplotlib, h5py, colorama and ``scipy.stats``."""
    _module("pint", UnitRegistry=lambda: types.SimpleNamespace(Quantity=_Quantity))
    pyplot = _module("matplotlib.pyplot", _Missing, Figure=None)
    _module("matplotlib", _Missing, pyplot=pyplot, __path__=[])
    _module("h5py", _Missing)
    _module("colorama", Fore=_Missing("Fore"), Back=_Missing("Back"),
            Style=_Missing("Style"))
    _module("stateye.xiaolin_wu", quick_draw=quick_draw)
    _module("stateye.ideal_cdr", lock_ideal_cdr=lock_ideal_cdr,
            middle_of_best=middle_of_best, four_levels=four_levels,
            pam4_sampling_offset=pam4_sampling_offset)
    _module("stateye.measurements.utilities", get_wvf_pt=get_wvf_pt,
            get_wvf_pts=get_wvf_pts, get_time_crossing=get_time_crossing,
            filter=filter, find_crossing=find_crossing,
            compute_abs_edge_time=compute_abs_edge_time,
            compute_overshoot=compute_overshoot,
            compute_undershoot=compute_undershoot)
    # the eye of explicit sampling times, which photonflux does not use
    _module("stateye.custom_eye", CustomEye=None)
