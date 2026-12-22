# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Each aspect's share of a group is its Shapley value in three games
played on the group's own answers.

For a set S of aspects, with P the group's state, Q the uniform prior
on its allowed tuples, and P_S, Q_S their marginals on the questions of
aspects in S:

    open    h(S) = H(P_S)
    settled d(S) = D(P_S || Q_S)
    posed   c(S) = H(P_S, Q_S) = h(S) + d(S)

Each game is 0 on no aspect and grows with S, so no share is negative;
the shares sum to the group's open, settled and posed bits; an aspect's
posed share is its open share plus its settled share; and with no
evidence every settled share is 0. A group whose questions all belong
to one aspect gives that aspect its own bits, so a function none of
whose groups spans two aspects reports each aspect's own weighted bits.
"""
from __future__ import annotations

import itertools
import math
import random

import pytest

from mathema.scores.clarity.measure import (
    entropy_bits, posed_bits, shapley_shares, total,
)
from mathema.scores.clarity.score import score_function
from mathema.scores.clarity.types import Group
from tests.fixtures import clarity_bits_shop as shop

ROUND = 1e-9
ASPECT_OF = {"likeness": "domain", "shape": "mapping", "dir": "character"}

#: two questions in two aspects; domain answer 1 allows one mapping answer
UNEVEN = Group("j", ("likeness", "shape"),
               (("0", "0"), ("0", "1"), ("0", "2"), ("0", "3"), ("1", "0")))


def _random_joint(rng):
    sizes = [rng.randint(1, 4) for _ in range(3)]
    full = list(itertools.product(*[[str(i) for i in range(k)]
                                    for k in sizes]))
    keep = rng.sample(full, rng.randint(1, len(full)))
    return Group("j", ("likeness", "shape", "dir"), tuple(keep))


def _random_posterior(rng, g):
    w = [rng.choice([0.0, rng.random()]) for _ in g.allowed]
    if not any(w):
        w[rng.randrange(len(w))] = 1.0
    z = math.fsum(w)
    return tuple(x / z for x in w)


def _random_aspects(rng, g):
    return {q: rng.choice(["domain", "mapping", "character"])
            for q in g.question_ids}


def _cases(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        g = _random_joint(rng)
        yield g, _random_aspects(rng, g), _random_posterior(rng, g)


def test_with_no_evidence_every_settled_share_is_zero_on_a_group_spanning_two_aspects():
    for post in (None, (0.2,) * 5):
        shares = shapley_shares(UNEVEN, ASPECT_OF, post)
        assert set(shares) == {"domain", "mapping"}
        for f in shares.values():
            assert f.settled == pytest.approx(0.0, abs=ROUND)


def test_with_no_evidence_every_settled_share_is_zero_on_random_groups():
    rng = random.Random(7)
    for _ in range(500):
        g = _random_joint(rng)
        shares = shapley_shares(g, _random_aspects(rng, g))
        for f in shares.values():
            assert f.settled == pytest.approx(0.0, abs=ROUND)


def test_no_share_is_negative_on_random_states():
    for g, aspects, post in _cases(2026, 3000):
        for f in shapley_shares(g, aspects, post).values():
            assert f.posed >= -ROUND
            assert f.open >= -ROUND
            assert f.settled >= -ROUND


def test_the_shares_sum_to_the_group_s_bits():
    for g, aspects, post in _cases(61, 2000):
        whole = total(shapley_shares(g, aspects, post).values())
        assert whole.posed == pytest.approx(posed_bits(g), abs=ROUND)
        assert whole.open == pytest.approx(entropy_bits(post), abs=ROUND)
        assert whole.settled == pytest.approx(
            posed_bits(g) - entropy_bits(post), abs=ROUND)


def test_an_aspect_s_posed_share_is_its_open_share_plus_its_settled_share():
    for g, aspects, post in _cases(5, 2000):
        for f in shapley_shares(g, aspects, post).values():
            assert f.posed == pytest.approx(f.open + f.settled, abs=ROUND)
            assert f.settled <= f.posed + ROUND


def test_a_group_in_one_aspect_gives_that_aspect_exactly_its_own_bits():
    rng = random.Random(11)
    for _ in range(500):
        g = _random_joint(rng)
        post = _random_posterior(rng, g)
        aspect = rng.choice(["domain", "mapping", "character"])
        shares = shapley_shares(g, {q: aspect for q in g.question_ids}, post)
        assert list(shares) == [aspect]
        assert shares[aspect].posed == posed_bits(g)
        assert shares[aspect].open == pytest.approx(entropy_bits(post), abs=ROUND)


def test_the_review_s_unexamined_group_settles_nothing_in_either_aspect():
    # Under the earlier games, with no evidence this group showed domain
    # +0.100 and mapping -0.100 bits settled.
    shares = shapley_shares(UNEVEN, ASPECT_OF)
    assert shares["domain"].settled == pytest.approx(0.0, abs=ROUND)
    assert shares["mapping"].settled == pytest.approx(0.0, abs=ROUND)


def test_the_review_s_settled_group_splits_its_relative_entropy():
    # Evidence leaves (0, 0) and (1, 0) equally likely. The domain
    # marginal (1/2, 1/2) against its prior (4/5, 1/5) holds
    # D = log2 5 - 2 bits, the mapping marginal (1, 0, 0, 0) against
    # (2/5, 1/5, 1/5, 1/5) holds log2 5 - 1, and the pair holds
    # log2 5 - 1. Domain's Shapley share is
    # (D_domain + D_pair - D_mapping) / 2 = (log2 5 - 2) / 2, and
    # mapping's is the rest of the pair's log2 5 - 1.
    shares = shapley_shares(UNEVEN, ASPECT_OF, (0.5, 0.0, 0.0, 0.0, 0.5))
    domain = (math.log2(5) - 2) / 2
    assert shares["domain"].settled == pytest.approx(domain)
    assert shares["mapping"].settled == pytest.approx(math.log2(5) - 1 - domain)
    assert shares["domain"].settled == pytest.approx(0.161, abs=5e-4)
    assert shares["mapping"].settled == pytest.approx(1.161, abs=5e-4)


@pytest.mark.parametrize("fn", [shop.add, shop.label, shop.order_total, shop.clamp_rate],
                         ids=lambda f: f.__name__)
def test_a_function_with_no_group_spanning_two_aspects_reports_each_aspect_s_own_bits(fn):
    scored = score_function(fn)
    own: dict = {}
    for g in scored.groups:
        assert len(g.aspects) == 1
        ((aspect, share),) = g.shares
        assert aspect == g.aspects[0]
        assert share.posed == pytest.approx(g.weight * g.figure.posed, abs=ROUND)
        assert share.open == pytest.approx(g.weight * g.figure.open, abs=ROUND)
        own[aspect] = own.get(aspect, 0.0) + g.weight * g.figure.settled
    for aspect, f in scored.aspects:
        assert f.settled == pytest.approx(own[aspect], abs=ROUND)
