"""The TDECQ reference equalizer (photonflux.ref_equalizer)."""
import numpy as np
import pytest

pytest.importorskip("stateye", reason="optional 'eye' extra")

from photonflux.ref_equalizer import (  # noqa: E402
    apply_ffe,
    ffe_mmse,
    noise_enhancement,
)


def _isi_pam4(n=4000, sps=16, post=0.35, seed=0):
    rng = np.random.default_rng(seed)
    sym = rng.integers(0, 4, n)
    lv = sym / 3.0
    # one post-cursor of ISI at the symbol rate, then hold each symbol
    isi = lv + post * np.concatenate([[0.0], lv[:-1]])
    return np.repeat(isi, sps), sym, sps


def test_taps_sum_to_one_and_ceq():
    assert noise_enhancement([1.0]) == 1.0
    assert noise_enhancement([-0.1, 1.2, -0.1]) == pytest.approx(np.sqrt(1.46))
    w, _, sps = _isi_pam4()
    taps, info = ffe_mmse(w, sps, n_taps=5, symbols=_isi_pam4()[1])
    assert np.isclose(np.sum(taps), 1.0)
    assert taps[2] < 0          # the post-cursor tap cancels the ISI
    assert info["ceq"] == noise_enhancement(taps) > 1.0


@pytest.mark.parametrize("known,post", [(True, 0.35), (False, 0.08)])
def test_ffe_cancels_a_post_cursor(known, post):
    """Known pattern: exact even when the raw eye is closed (post 0.35 >
    level spacing 1/3). Blind: only while the raw eye is still open."""
    w, sym, sps = _isi_pam4(post=post)
    taps, info = ffe_mmse(w, sps, n_taps=5, n_pre=1,
                          symbols=sym if known else None)
    assert info["rms_error_after"] < 0.1 * info["rms_error_before"]
    eq = apply_ffe(w, taps, sps, n_pre=info["n_pre"])
    s = eq[int(sps // 2)::sps][20:-20]
    d = sym[20:-20]
    # equalized levels separate cleanly: max of each level < min of the next
    for k in range(3):
        assert s[d == k].max() < s[d == k + 1].min()


def test_align_linear_window_and_inversion():
    """A long pattern from t = 0 against a record that starts later: no
    wrap-around targets; an inverted record aligns on |correlation|."""
    from photonflux.ref_equalizer import _align

    rng = np.random.default_rng(3)
    sym = rng.integers(0, 4, 900)
    rec = sym[12:812].astype(float)
    assert np.array_equal(_align(rec, sym), sym[12:812])
    assert np.array_equal(_align(-rec, sym), sym[12:812])
    per = sym[:500]                       # one period, rotated record
    assert np.array_equal(_align(np.roll(per, 37).astype(float), per),
                          np.roll(per, 37))


def test_inverting_transmitter_is_equalized():
    w, sym, sps = _isi_pam4(post=0.2)
    taps, info = ffe_mmse(-w, sps, n_taps=5, symbols=sym)
    assert info["rms_error_after"] < 0.1 * info["rms_error_before"]


def test_lms_converges_to_the_mmse_taps():
    from photonflux.ref_equalizer import ffe_lms

    w, sym, sps = _isi_pam4(post=0.2)
    ref, _ = ffe_mmse(w, sps, symbols=sym)
    taps, info = ffe_lms(w, sps, symbols=sym, mu=0.1, passes=6)
    assert np.isclose(np.sum(taps), 1.0)
    assert np.allclose(taps, ref, atol=0.02)
    assert info["mse"][-1] < info["mse"][0]


def test_tdecq_optimal_is_no_worse_than_its_mmse_start():
    from photonflux.ref_equalizer import ffe_tdecq_optimal

    w, sym, sps = _isi_pam4(n=2400, post=0.2)
    rng = np.random.default_rng(1)
    w = w + 0.01 * rng.standard_normal(w.size)
    dt = 1e-12
    gbps = 1.0 / (dt * sps) / 1e9
    start, _ = ffe_mmse(w, sps, symbols=sym)
    _, info0 = ffe_tdecq_optimal(w, dt, gbps, symbols=sym, start_taps=start,
                                 max_evals=1)
    taps, info = ffe_tdecq_optimal(w, dt, gbps, symbols=sym, start_taps=start,
                                   max_evals=12)
    assert np.isclose(np.sum(taps), 1.0)
    assert info["tdecq"] <= info0["tdecq"] + 1e-9
    assert info["violations"] == []

    seen = []
    taps, info = ffe_tdecq_optimal(w, dt, gbps, symbols=sym, max_evals=12,
                                   n_dfe=1, progress=lambda *a: seen.append(a))
    assert np.isclose(np.sum(taps), 1.0) and len(info["dfe_b"]) == 1
    assert 0.0 <= info["dfe_b"][0] <= 0.33 and info["violations"] == []
    assert info["tdecq"] <= seen[0][2] + 1e-9           # no worse than start
    # progress: one callback per evaluation, counting up, best never rising
    assert [a[0] for a in seen] == list(range(1, len(seen) + 1))
    assert all(a[1] == 12 for a in seen) and len(seen) >= 12
    assert all(seen[i][3] >= seen[i + 1][3] for i in range(len(seen) - 1))


def test_tdecq_optimal_on_a_closed_eye_stays_legal():
    """No candidate has a TDECQ, so none may win by breaking the limits."""
    from photonflux.ref_equalizer import describe_score, ffe_tdecq_optimal

    w, sym, sps = _isi_pam4(n=2400, post=0.2)
    w = w + 0.3 * np.random.default_rng(1).standard_normal(w.size)
    seen = []
    _, info = ffe_tdecq_optimal(
        w, 1e-12, 1e3 / sps, symbols=sym, max_evals=12,
        oma_reference={"outer": 1.0, "xp": 1.0},
        progress=lambda *a: seen.append(describe_score(a[2])))
    assert info["violations"] == [] and np.isnan(info["tdecq"])
    assert "eye closed" in seen


@pytest.mark.parametrize("method", ["mmse", "lms"])
def test_noise_only_eye_is_not_averaged_away(method):
    """No ISI, just noise: the max-SNR FFE is (nearly) a pass-through. A
    design with a floating target span instead low-passes the eye shut
    (C_eq < 1, smaller opening) to shrink its residual."""
    from photonflux.ref_equalizer import ffe_lms

    w, sym, sps = _isi_pam4(post=0.0)
    w = w + 0.03 * np.random.default_rng(2).standard_normal(w.size)
    fn = ffe_mmse if method == "mmse" else ffe_lms
    taps, info = fn(w, sps, symbols=sym)
    assert info["ceq"] == pytest.approx(1.0, abs=0.05)
    assert taps[1] > 0.95


def _isi_long_tail(n=4000, sps=16, seed=0):
    """A long post-cursor tail -- what a DFE is for."""
    rng = np.random.default_rng(seed)
    sym = rng.integers(0, 4, n)
    lv = sym / 3.0
    h = [1.0, 0.3, 0.2, 0.1]
    isi = sum(hj * np.concatenate([[lv[0]] * j, lv[:n - j]]) for j, hj in enumerate(h))
    return np.repeat(isi, sps), sym, sps


@pytest.mark.parametrize("method", ["mmse", "lms"])
def test_dfe_cancels_post_cursors_without_noise_enhancement(method):
    from photonflux.ref_equalizer import equalize, ffe_lms

    w, sym, sps = _isi_long_tail()
    w = w + 0.01 * np.random.default_rng(3).standard_normal(w.size)
    fn = ffe_mmse if method == "mmse" else ffe_lms
    kw = {"mu": 0.1, "passes": 6} if method == "lms" else {}
    c0, i0 = fn(w, sps, n_taps=3, n_pre=1, symbols=sym, **kw)
    c1, i1 = fn(w, sps, n_taps=3, n_pre=1, symbols=sym, n_dfe=3, **kw)
    assert len(i1["dfe_taps"]) == 3 and all(g > 0 for g in i1["dfe_taps"])
    # the DFE takes the tail off the FFE: less noise enhancement, less error
    assert i1["ceq"] < i0["ceq"]
    assert i1["rms_error_after"] < 0.7 * i0["rms_error_after"]
    eq = equalize(w, c1, i1, sps)
    s = eq[int(i1["phase"])::sps][40:-40]
    d = sym[40:-40]
    for k in range(3):
        assert s[d == k].max() < s[d == k + 1].min()


def test_802_3dj_tap_limits():
    from photonflux.ref_equalizer import project_to_limits, tap_limit_violations

    # the low-pass "equalizer" an unconstrained TDECQ search found: main tap
    # 0.885 < 0.9 (C_eq 0.899) -- not a legal reference equalizer
    bad = [0.089, -0.074, 0.885, -0.010, 0.110]
    v = tap_limit_violations(bad, n_pre=2)
    assert any("main tap" in what for what, _ in v)
    good = project_to_limits(bad, n_pre=2)
    assert tap_limit_violations(good, n_pre=2) == []
    assert np.isclose(good.sum(), 1.0) and good[2] >= 0.9
    assert tap_limit_violations([0, 1, 0], 1, dfe_b=[0.35]) != []
    assert tap_limit_violations([-0.05, 1.1, -0.05], 1, dfe_b=[0.2]) == []


def test_802_3dj_d3p2_dfe_coupled_limits():
    """D3.2: w(0) >= 0.9 - b(1), b(1) <= 0.33, and the DFE tap counts as a
    post-cursor in |w(1)/w(0) - b(1) - w(-1)/w(0)| <= 0.25."""
    from photonflux.ref_equalizer import project_to_limits, tap_limit_violations

    peaked = [0.05, 0.85, 0.1]            # main tap 0.85 (sums to 1)
    assert any("main tap" in w for w, _ in tap_limit_violations(peaked, 1))
    assert tap_limit_violations(peaked, 1, dfe_b=[0.1]) == []
    assert tap_limit_violations([0, 1, 0], 1, dfe_b=[0.32]) != []  # pre/post
    assert any("DFE" in w for w, _ in
               tap_limit_violations([0, 1, 0.1], 1, dfe_b=[0.34]))
    # a post-cursor-heavy FFE that is legal alone breaks the pre/post limit
    # once the DFE adds its post-cursor
    w = np.array([-0.15, 1.0, -0.3]) / 0.55
    assert tap_limit_violations(w, 1) == []
    v = tap_limit_violations(w, 1, dfe_b=[0.2])
    assert [x for x, _ in v if "b(1)" in x and "w(1)" in x]
    good = project_to_limits(w, 1, dfe_b=[0.2])
    assert tap_limit_violations(good, 1, dfe_b=[0.2]) == []
    assert np.isclose(good.sum(), 1.0)


def test_equalizer_samples_where_tdecq_does():
    """A flat-topped eye (unfiltered steps) has no single most-open phase;
    the design phase must be mid-UI, where TDECQ samples, or the DFE -- held
    over the UI centred on it -- steps inside the eye."""
    from photonflux.ref_equalizer import best_sampling_phase, eye_center_phase
    rng = np.random.default_rng(3)
    sps, off = 25, 7                      # symbol edges at sample 7 mod 25
    sym = rng.integers(0, 4, 800)
    x = np.roll(np.repeat(sym / 3.0, sps), off)
    x = x + 0.002 * rng.standard_normal(x.size)
    mid = (off + sps / 2) % sps
    for ph in (eye_center_phase(x, sps), best_sampling_phase(x, sps)):
        assert abs((ph - mid + sps / 2) % sps - sps / 2) < 0.15 * sps


def test_fast_bathtub_matches_stateye():
    """The vectorized bathtub fits give stateye's own numbers, including for
    columns with no samples or with all of them in one bin."""
    from stateye.measurements import bathtub as ref

    from photonflux import _stateye_fast as fast

    rng = np.random.default_rng(0)
    nx, ny = 6, 200
    y = np.linspace(-0.2, 1.2, ny)
    for levels, name, n_eyes, extra in (
            (2, "generate_vertical_bathtub_nrz", 1, {"sensitivity": 0.05}),
            (4, "generate_vertical_bathtub_pam4", 3, {})):
        hist = np.stack([[np.histogram(
            lv / (levels - 1) + 0.03 * rng.standard_normal(500), ny,
            (-0.2, 1.2))[0] for _ in range(nx)]
            for lv in range(levels)], axis=2).astype(float)
        hist[1, :, 0] = 0.0
        hist[2, :, 1] = 0.0
        hist[2, 90, 1] = 7.0
        out = []
        for mod in (ref, fast):
            b, raw = np.empty((2, nx, ny, n_eyes))
            getattr(mod, name)(
                hist=hist, bathtub=b, raw_bathtub=raw,
                pattern_indices=np.arange(levels),
                pattern_counts=np.arange(1, levels + 1),
                data_values=np.arange(levels), y_scale=y, **extra)
            out.append((b, raw))
        for a, c in zip(*out):
            np.testing.assert_allclose(c, a, rtol=1e-9, atol=1e-12)


def test_802_3cd_main_tap_floor():
    """At 100G/lane the largest of the first three taps is the main one, and at
    least 0.8: a low-pass "equalizer" may not average the noise away."""
    from photonflux.ref_equalizer import project_to_limits, tap_limit_violations
    lowpass = [0.6, 0.28, 0.09, 0.02, 0.01]
    assert tap_limit_violations(lowpass, 0, limits="802.3cd")
    good = project_to_limits(lowpass, 0, limits="802.3cd")
    assert good[0] == pytest.approx(0.8) and good.sum() == pytest.approx(1)
    assert tap_limit_violations(good, 0, limits="802.3cd") == []
    # strong peaking is legal here, and a fourth-tap main is not
    assert tap_limit_violations([-0.4, 1.8, -0.4], 1, limits="802.3cd") == []
    assert tap_limit_violations([0, 0, 0, 1, 0], 3, limits="802.3cd")
    assert tap_limit_violations([0, 1, -1.2, 1.2], 1, limits="802.3cd")   # not the largest


def test_tdecq_optimal_searches_with_too_many_pre_cursors():
    """More pre-cursors than the standard allows are reported, not searched for
    in vain: the other limits still hold and TDECQ still improves."""
    from photonflux.ref_equalizer import ffe_tdecq_optimal

    w, sym, sps = _isi_pam4(n=2400, post=0.2)
    w = w + 0.01 * np.random.default_rng(1).standard_normal(w.size)
    seen = []
    _, info = ffe_tdecq_optimal(w, 1e-12, 1e3 / sps, symbols=sym, n_taps=7, n_pre=3, max_evals=12,
                                limits="802.3cd", progress=lambda *a: seen.append(a[2]))
    assert len(info["violations"]) == 1 and "pre-cursor" in info["violations"][0]
    assert info["tdecq"] <= seen[0] < 10
