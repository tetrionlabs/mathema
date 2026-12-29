# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The draws of one sampled claim count once on a group, and point the
way its outcome does.

A sampled claim checked on n draws gives one set of n passing draws.
However many of a group's questions it bears on, it is one item on that
group: the draws hold on the tuples every one of its outcomes leaves,
so a tuple under which the claim fails takes 1/(n+1) once. On a group
of two answers the outcomes leave the same tuples, so the reading is
the one a single query gives.

A sampled claim covering part of the domain that implies a property one
point decides (a raise) leaves that property's answer likely, as the
same claim proven leaves it certain.
"""
from __future__ import annotations

import math

import pytest

from mathema.scores.clarity import premises as P
from mathema.scores.clarity.measure import entropy_bits, posterior
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import DRAWS, Evidence


def ident(x: float) -> float:
    return x


POSED = pose(ident)
JOINT = next(g for g in POSED.groups if g.size == 33)

FIVE = (P.Query("character.direction[x]", ("up", "both"), "monotonic_increasing"),
        P.Query("character.curvature[x]", ("convex", "both"), "convex"),
        P.Query("character.curvature[x]", ("concave", "both"), "concave"),
        P.Query("character.mirrored[x]", ("odd", "both"), "odd"),
        P.Query("character.applied_twice[x]", ("yes",), "idempotent"))


def _read(premise, pairs):
    items = [P.Asked(premise, q, P.Outcome(verdict, "")) for q, verdict in pairs]
    return P.once(P.read_asked(POSED, items).evidence)


def _settled(g, evidence):
    return math.log2(g.size) - entropy_bits(posterior(g, evidence))


def test_a_sampled_claim_answering_five_queries_is_one_item_on_the_joint_group():
    prem = P.Premise("ident", "f(x) == x", P.SAMPLED, n=127)
    mine = [e for e in _read(prem, [(q, P.FOLLOWS) for q in FIVE])
            if e.group_id == JOINT.id]
    assert len(mine) == 1
    (item,) = mine
    assert item.kind == DRAWS and item.n == 127
    qi = {q: i for i, q in enumerate(JOINT.question_ids)}
    for a, v in zip(JOINT.allowed, item.likelihood):
        leaves = all(a[qi[q.question_id]] in q.holds for q in FIVE)
        assert v == (1.0 if leaves else 0.0)


def test_the_reviewer_s_identity_claim_settles_3_123_bits_not_3_977():
    prem = P.Premise("ident", "f(x) == x", P.SAMPLED, n=127)
    ev = [e for e in _read(prem, [(q, P.FOLLOWS) for q in FIVE])
          if e.group_id == JOINT.id]
    assert _settled(JOINT, ev) == pytest.approx(3.123, abs=5e-4)


def test_follows_and_ruled_out_on_one_question_count_once():
    prem = P.Premise("my_claim", "f(-x) == -f(x)", P.SAMPLED, n=127)
    m = "character.mirrored[x]"
    pairs = [(P.Query(m, ("odd", "both"), "odd"), P.FOLLOWS),
             (P.Query(m, ("even",), f"{m} is even"), P.RULED_OUT),
             (P.Query(m, ("neither",), f"{m} is neither"), P.RULED_OUT)]
    mine = [e for e in _read(prem, pairs) if e.group_id == JOINT.id]
    assert len(mine) == 1
    one = [e for e in _read(prem, pairs[:1]) if e.group_id == JOINT.id]
    assert posterior(JOINT, mine) == pytest.approx(posterior(JOINT, one))


def _two_answer_questions():
    for g in POSED.groups:
        if g.size == 2 and len(g.question_ids) == 1:
            q = POSED.question(g.question_ids[0])
            if len(q.answers) == 2:
                yield g, q


@pytest.mark.parametrize("g,q", list(_two_answer_questions()),
                         ids=lambda v: getattr(v, "id", ""))
def test_on_a_two_answer_group_the_reading_is_one_set_of_draws(g, q):
    prem = P.Premise("c", "a claim", P.SAMPLED, n=40)
    yes, no = q.answers
    pairs = [(P.Query(q.id, (yes,), f"{q.id} is {yes}"), P.FOLLOWS),
             (P.Query(q.id, (no,), f"{q.id} is {no}"), P.RULED_OUT)]
    mine = [e for e in _read(prem, pairs) if e.group_id == g.id]
    assert len(mine) == 1
    expected = posterior(g, [Evidence(g.id, DRAWS, tuple(
        1.0 if a[0] == yes else 0.0 for a in g.allowed), n=40)])
    assert posterior(g, mine) == pytest.approx(expected)
    assert posterior(g, mine)[[a[0] for a in g.allowed].index(yes)] == \
        pytest.approx(41 / 42)


def test_a_partial_sampled_raise_leaves_refusing_some_input_likely():
    q = P.Query("domain.refuses", ("refuses some",), "raises", universal=False)
    g = next(x for x in POSED.groups if x.id == "domain.refuses")
    at = [a[0] for a in g.allowed].index("refuses some")
    got = {}
    for strength in (P.PROVEN, P.SAMPLED):
        prem = P.Premise("part", "f(x) raises", strength, n=50, whole=False,
                         share=0.5)
        ev = P.read_asked(POSED, [P.Asked(prem, q, P.Outcome(P.FOLLOWS, ""))]).evidence
        got[strength] = posterior(g, ev)[at]
    assert got[P.PROVEN] == pytest.approx(1.0)
    assert got[P.SAMPLED] == pytest.approx(51 / 52)
