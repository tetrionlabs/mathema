# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A counted stream gives the plain stream's values and counts its words.

`Counted` is a `random.Random` that counts the 32-bit words of the
Mersenne Twister it uses: two for each `random()` and `ceil(k / 32)` for
each `getrandbits(k)`. Every method the probe draws with goes through
those two, so a counted stream seeded alike gives the same values as a
plain one, and the count says how far into the stream a claim went.
"""
import random

import pytest

from mathema._stream import Counted, claim_seed


def _uses(rng):
    out = [rng.random(), rng.uniform(-3, 7), rng.randint(1, 8),
           rng.randrange(1000), rng.choice("abcdefg"), rng.getrandbits(70),
           rng.choices([1, 2, 3], weights=[1, 5, 2], k=4),
           rng.sample(range(50), 5)]
    pool = list(range(20))
    rng.shuffle(pool)
    out.append(pool)
    out.append(rng.getrandbits(0))
    return out


def test_counted_and_plain_streams_give_the_same_values():
    assert _uses(Counted(20260718)) == _uses(random.Random(20260718))


def test_the_count_is_the_words_the_plain_stream_used():
    counted = Counted(5)
    _uses(counted)
    plain = random.Random(5)
    _uses(plain)
    # the words used are the twister's position: advancing a fresh
    # stream by that many words reaches the same state
    fresh = random.Random(5)
    for _ in range(counted.words):
        fresh.getrandbits(32)
    assert fresh.getstate() == plain.getstate()


def test_each_draw_counts_its_words():
    rng = Counted(1)
    rng.random()
    assert rng.words == 2
    rng.getrandbits(32)
    assert rng.words == 3
    rng.getrandbits(33)
    assert rng.words == 5
    rng.getrandbits(0)
    assert rng.words == 5


def test_gauss_is_refused():
    with pytest.raises(NotImplementedError):
        Counted(1).gauss(0, 1)


def test_a_claim_seed_is_stable_and_depends_on_the_text_and_the_seed():
    a = claim_seed(20260718, "for x in [0, 1], f(x) >= 0")
    assert a == claim_seed(20260718, "for x in [0, 1], f(x) >= 0")
    assert a != claim_seed(20260718, "for x in [0, 1], f(x) >= 1")
    assert a != claim_seed(1, "for x in [0, 1], f(x) >= 0")
    assert 0 <= a < 2 ** 64
    # sha256 of the seed and the text, read as a big-endian integer
    import hashlib
    digest = hashlib.sha256(b"20260718\x00for x in [0, 1], f(x) >= 0").digest()
    assert a == int.from_bytes(digest[:8], "big")
