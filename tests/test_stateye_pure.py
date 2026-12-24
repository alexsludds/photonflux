"""stateye's compiled functions against their NumPy versions
(``photonflux._stateye_pure``), which measure eyes in the browser."""
import numpy as np
import pytest

pytest.importorskip("stateye")

from scipy import signal  # noqa: E402
from stateye import ideal_cdr, xiaolin_wu  # noqa: E402
from stateye.measurements import utilities  # noqa: E402

from photonflux import _stateye_pure as pure  # noqa: E402


def _same(want, got, tol):
    want, got = np.asarray(want, float), np.asarray(got, float)
    size = np.nanmax(np.abs(want)) if np.isfinite(want).any() else 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * max(size, 1e-300))


def _record(levels, sps, bw, noise, symbols=600):
    """(times, a filtered pattern, the symbol middles, the symbols read there)"""
    rng = np.random.default_rng(levels * sps)
    x = np.repeat(rng.integers(0, levels, symbols) / (levels - 1), sps)
    w = signal.lfilter(*signal.butter(3, 2 * bw / sps), x) + 0.2 + noise * rng.normal(size=len(x))
    middles = 0.4 * sps + sps * np.arange(symbols - 2)
    seen = (np.asarray(pure.get_wvf_pts(middles, w)) - w.min()) / np.ptp(w) * levels
    return np.arange(len(w)) * 1.3, w, middles, np.minimum(seen, levels - 1).astype(int)


@pytest.fixture(params=[(2, 32, 0.6, 0.0), (2, 33, 0.4, 0.02), (4, 16, 0.6, 0.0), (4, 10, 0.4, 0.02)],
                ids=lambda p: f"{p[0]} levels, {p[1]} samples")
def record(request):
    levels, sps, *_ = request.param
    return levels, sps, *_record(*request.param)


def test_clock_recovery(record):
    levels, sps, t, w, _, _ = record
    middle, form = float(w.mean()), {2: "NRZ", 4: "PAM4"}[levels]
    _same(ideal_cdr.lock_ideal_cdr(t, w, middle, middle, middle, sps, format=form),
          pure.lock_ideal_cdr(t, w, middle, middle, middle, sps, format=form), 1e-12)


def test_reading_the_waveform(record):
    _, sps, t, w, middles, _ = record
    for at in (middles, np.array([len(w) - 0.5])):
        _same(utilities.get_wvf_pts(at, w), pure.get_wvf_pts(at, w), 1e-12)
    for level in (float(w.mean()), w.max() + 1, w.min()):
        _same(utilities.find_crossing(t[5:300], w[5:300], level),
              pure.find_crossing(t[5:300], w[5:300], level), 1e-9)


@pytest.mark.parametrize("before, after", [(1, 1), (1, 2), (3, 2), (0, 0), (2, 0)])
def test_edges(record, before, after):
    levels, sps, t, w, middles, symbols = record
    for first, last in ((0, levels - 1), (levels - 1, 0)):
        pattern = np.full(before, first), np.full(after, last)
        mine = pure.filter(first, *pattern, symbols)
        theirs = utilities.filter(first, *pattern, symbols)
        _same(theirs, mine, 0)
        for level in (0.2, 0.5, 0.9, 2.0, np.nan):
            at = w.min() + level * np.ptp(w)
            _same(utilities.compute_abs_edge_time(theirs, at, middles, t, w, sps * 1.3),
                  pure.compute_abs_edge_time(mine, at, middles, t, w, sps * 1.3), 1e-9)
        for name in ("compute_overshoot", "compute_undershoot"):
            _same(getattr(utilities, name)(theirs, middles, t, w, sps * 1.3),
                  getattr(pure, name)(mine, middles, t, w, sps * 1.3), 1e-9)


def test_drawing_the_eye(record):
    levels, sps, t, w, middles, _ = record
    shape = 64, 100, levels ** 3
    pattern = np.random.default_rng(1).integers(-1, shape[2], len(middles))
    column = middles * shape[0] / sps
    ends = np.r_[np.round((column[1:] + column[:-1]) / 2), len(t)]
    height = (w - w.min()) / np.ptp(w) * 110 - 5          # some of it outside
    drawn = []
    for draw in (xiaolin_wu.quick_draw, pure.quick_draw):
        drawn.append(np.zeros(shape))
        draw(np.arange(len(w)) * shape[0] / sps, height, column, ends, pattern, drawn[-1])
    assert drawn[0].sum() > 0
    _same(*drawn, 1e-11)
