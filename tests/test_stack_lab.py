"""The link layers lab (webapp/static/stack-lab.js) against independent coding and statistics."""
from __future__ import annotations

import zlib

import numpy as np
import pytest
from scipy import stats

from lab_js import js, needs_node

pytestmark = needs_node


@pytest.fixture(scope="module")
def sent():
    return js("stack", '(({ frames, scrambled, coded, pairs, lanes, symbols }) => ({ frames, scrambled, coded, pairs, lanes, symbols }))(skSend({ data: "gradients" }))')


def test_frames_carry_valid_checksums(sent):
    for k, frame in enumerate(sent["frames"]):
        f = bytes(frame)[8:]
        assert zlib.crc32(f[:-4]).to_bytes(4, "little") == f[-4:]
        ip = f[14:34]
        words = sum(int.from_bytes(ip[i:i + 2], "big") for i in range(0, 20, 2))
        assert (words & 0xFFFF) + (words >> 16) == 0xFFFF
        assert int.from_bytes(ip[2:4], "big") == len(f) - 18
        # the ICRC, with the fields that routers change read as ones
        masked = bytearray(b"\xff" * 8 + f[14:-8])
        for i in (1, 8, 10, 11, 26, 27, 32):
            masked[8 + i] = 0xFF
        assert zlib.crc32(bytes(masked)).to_bytes(4, "little") == f[-8:-4]
        assert int.from_bytes(f[51:54], "big") == 1000 + k


def test_scrambler_follows_its_polynomial(sent):
    s, d = np.array(sent["scrambled"]), np.array(sent["coded"])
    assert np.array_equal(s[58:] ^ s[19:-39] ^ s[:-58], d[58:])


def test_codewords_vanish_at_the_roots(sent):
    def times(a, b):  # multiply in GF(1024), without tables
        out = 0
        while b:
            if b & 1:
                out ^= a
            a, b = a << 1, b >> 1
            if a & 1024:
                a ^= 0b10000001001
        return out

    for word in sent["pairs"][0]:
        root = 1
        for _ in range(30):
            y = 0
            for c in word:
                y = times(y, root) ^ c
            assert y == 0
            root = times(root, 2)


def test_lanes_and_symbols_keep_every_bit(sent):
    lanes = np.array(sent["lanes"])

    def symbol(lane, row):
        return int((lanes[lane][row * 10:row * 10 + 10] << np.arange(10)).sum())

    # symbols alternate between the codewords, and every second row swaps them
    a, b = sent["pairs"][0]
    assert [symbol(i, 0) for i in range(4)] == [a[0], b[0], a[1], b[1]]
    assert [symbol(i, 1) for i in range(4)] == [b[8], a[8], b[9], a[9]]
    gray = np.array([(0, 0), (0, 1), (1, 1), (1, 0)])
    for p, levels in enumerate(sent["symbols"]):
        assert np.array_equal(gray[levels].ravel(), lanes[4 * p:4 * p + 4].T.ravel())


@pytest.mark.parametrize("ber", [1e-4, 2.4e-4, 1e-3])
def test_codeword_failures_are_binomial(ber):
    assert js("stack", "skFail(ber)", ber=ber) == pytest.approx(stats.binom.sf(15, 544, 1 - (1 - ber) ** 10), rel=1e-6)


def test_optical_error_rate_matches_counted_errors():
    n = 4_000_000
    ber, sigma, (early, late, later) = js("stack", "(({ ber, sigma, current }) => [ber, sigma / current, SK_PMD.isi])(skPmd({ loss: 9.5 }))")
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, n)
    x = a / 1.5 - 1
    z = x + early * np.roll(x, -1) + late * np.roll(x, 1) + later * np.roll(x, 2) + sigma * rng.standard_normal(n)
    gray = np.array([0, 1, 3, 2])
    wrong = gray[a] ^ gray[np.clip(np.round((z + 1) * 1.5), 0, 3).astype(int)]
    assert ((wrong & 1) + (wrong >> 1)).sum() / (2 * n) == pytest.approx(ber, rel=0.05)
