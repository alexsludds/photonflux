"""The error correction labs (webapp/static/ec-lab.js and fec-lab.js) against independent arithmetic and the Link report."""
from __future__ import annotations

import numpy as np
import pytest

from lab_js import example, js, needs_node

pytestmark = needs_node


def times(a: int, b: int) -> int:
    """Product in GF(1024) by shifting and adding, with x^10 = x^3 + 1."""
    out = 0
    while b:
        out ^= a if b & 1 else 0
        a = a << 1 ^ (0x409 if a & 512 else 0)
        b >>= 1
    return out


@pytest.mark.parametrize("parity", [14, 30])
def test_encoded_words_vanish_at_every_root(parity):
    data = np.random.default_rng(1).integers(0, 1024, 514).tolist()
    word = js("ec", "ecEncode(data, parity)", data=data, parity=parity)
    assert word[:514] == data and len(word) == 514 + parity
    root = 1
    for _ in range(parity):
        value = 0
        for c in word:
            value = times(value, root) ^ c
        assert value == 0
        root = times(root, 2)


def test_word_loss_matches_scipy():
    from scipy.stats import binom
    got = js("fec", "[1e-5, 1e-4, 2.4e-4, 1e-3, 1e-2].map(p => ['kr4', 'kp4'].map(c => fcRs(c, p)))")
    p = 1 - (1 - np.array([1e-5, 1e-4, 2.4e-4, 1e-3, 1e-2])) ** 10
    assert np.array(got) == pytest.approx(np.stack([binom.sf(7, 528, p), binom.sf(15, 544, p)], 1), rel=1e-6)


@pytest.mark.parametrize("job, pick", [("fiber", "inner"), ("metro", "ofec")])
def test_editor_link_has_the_snr_and_errors_of_the_lab(job, pick):
    import simulate
    doc, want = js("fec", """(() => {
        const r = fcRun({ ...FC_START, job, pick }), d = fcDesign(r);
        return [labDocument(doc, labCases.fec, d), [d.snr, fcPam(d.snr)]]; })()""", doc=example("13_ctle_copper_channel"), job=job, pick=pick)
    res = simulate.run({"schematic": doc["schematic"], "analysis": doc["analysis"]})
    assert res.get("ok"), res.get("error")
    link = res["link"]
    assert link["snr_db"] == pytest.approx(want[0], abs=0.5)
    # only about 950 bits, so the estimate from the noise, within a factor of two
    assert 0.5 < link["qfit"]["ber_est"] / want[1] < 2
