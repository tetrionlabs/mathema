# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Premises that state a listed answer outright.

A claim stating a bound on f settles "bounded above" or "bounded below",
a claim that f raises settles "refuses some input", and a claim that f
equals a constant settles form "constant", each over the claim's region
and with the claim's own strength. Nothing beyond what the statement
literally says is read. The hand-worked tests run no engine; the
engine-backed test asserts only what the engine returns today.
"""
from types import SimpleNamespace

import pytest
import sympy

from mathema._clarity_bits._evidence import Reading
from mathema._clarity_bits._measure import posterior
from mathema._clarity_bits._premises import (
    UNDECIDED, Outcome, evidence_stated, premises_of, stated_outright,
)
from mathema._clarity_bits._questions import pose
from mathema._clarity_bits._regions import Axis, PathRegion, Partition
from mathema._clarity_bits._score import score_claims, score_function
from mathema._clarity_bits._types import DRAWS, PROOF, REMAINDER, WITNESS

X = sympy.Symbol("x", real=True)
INF = float("inf")


def line(x: float) -> float:
    return 3 * x + 1


def pair(a: float, b: float) -> float:
    return a * b


def kink(x: float) -> float:
    if x < 0:
        return -x
    return x


def row(statement, verdict="proven", domain=None, n=0):
    meta = ({"mathema.sampling": f"x~U(0,1), seed=1, n={n}"}
            if verdict == "holds" else {})
    return SimpleNamespace(name="given", statement=statement,
                           verdict=verdict, route="derive", n=n,
                           domain=domain, meta=meta, counterexample=None,
                           note="")


def premise(statement, verdict="proven", domain=None, n=0, fn=line,
            partition=None, posed=None):
    (p,) = premises_of([row(statement, verdict, domain, n)],
                       posed or pose(fn), partition)
    return p


def marginal(posed, reading, question_id, region=None):
    g = next(g for g in posed.groups if question_id in g.question_ids)
    post = posterior(g, [e for e in reading.evidence if e.group_id == g.id
                         and e.region in (None, region)],
                     per_region=region is not None)
    at = g.question_ids.index(question_id)
    out = {}
    for t, p in zip(g.allowed, post):
        out[t[at]] = out.get(t[at], 0.0) + p
    return out


def from_premise(reading):
    return [e for e in reading.evidence if "row given (" in e.source]


@pytest.mark.parametrize("statement, expected", [
    ("f(x) <= 100", {("mapping.bounded_above", "yes")}),
    ("f(x) < 100", {("mapping.bounded_above", "yes")}),
    ("f(x) >= -3", {("mapping.bounded_below", "yes")}),
    ("f(x) > -3", {("mapping.bounded_below", "yes")}),
    ("100 >= f(x)", {("mapping.bounded_above", "yes")}),
    ("0 <= f(x) <= 5", {("mapping.bounded_below", "yes"),
                        ("mapping.bounded_above", "yes")}),
    ("f(x) == 3", {("mapping.form[x]", "constant")}),
    ("raises(f(x), ValueError)", {("domain.refuses", "refuses some")}),
    ("f(x) >= 2 * x", set()),
    ("f(x) == 3 * x + 1", set()),
    ("f(2 * x) <= 100", set()),
    ("f(x) == f(x)", set()),
])
def test_a_claim_states_an_answer_outright_only_when_it_says_it(
        statement, expected):
    got = stated_outright(pose(line), premise(statement))
    assert {(s.question_id, s.holds) for s in got} == {
        (q, (a,)) for q, a in expected}


def test_equality_to_a_constant_gives_constant_form_in_every_parameter():
    got = stated_outright(pose(pair), premise("f(a, b) == 0", fn=pair))
    assert {s.question_id for s in got} == {"mapping.form[a]",
                                            "mapping.form[b]"}


def test_a_proven_bound_over_the_whole_domain_is_a_proof():
    posed = pose(line)
    reading = evidence_stated(posed, (premise("f(x) <= 100"),))
    (e,) = from_premise(reading)
    assert e.kind == PROOF and "stated outright" in e.source
    assert marginal(posed, reading, "mapping.bounded_above")["yes"] == 1.0


def test_a_sampled_bound_settles_as_draws_with_its_n():
    posed = pose(line)
    reading = evidence_stated(posed, (premise("f(x) <= 100", "holds",
                                              n=40),))
    (e,) = from_premise(reading)
    assert e.kind == DRAWS and e.n == 40


def test_a_bound_on_part_of_a_one_region_function_settles_nothing():
    posed = pose(line)
    p = premise("for x in [0, 10], f(x) <= 31", domain={"x": {
        "lo": 0.0, "hi": 10.0, "closed_lo": True, "closed_hi": True}})
    assert not p.whole
    reading = evidence_stated(posed, (p,))
    assert from_premise(reading) == []


def test_a_bound_over_one_region_settles_that_region_only():
    posed = pose(kink, single_region=False)
    part = Partition(
        regions=(PathRegion("path1", 0.5, 0.0, "x < 0", X < 0),
                 PathRegion("path2", 0.5, 0.0, "x >= 0", X >= 0),
                 PathRegion(REMAINDER, 0.0, 0.0, "", sympy.false)),
        refused=(), axes=(Axis("x", "doubles"),))
    c = row("for x in (-inf, 0), f(x) >= 0", domain={"x": {
        "lo": -INF, "hi": 0.0, "closed_lo": False, "closed_hi": False}})
    s = score_claims(kink, posed, Reading(), [c], regions=part.regions,
                     partition=part,
                     checker=lambda p, qs: [Outcome(UNDECIDED) for _ in qs],
                     queries=())
    g = next(g for g in s.groups
             if g.question_ids == ("mapping.bounded_below",))
    assert {e.region for e in g.evidence if "row given (" in e.source} \
        == {"path1"}
    assert g.figure.settled == pytest.approx(0.5 * g.figure.posed)


def test_a_stated_raise_on_part_of_the_domain_rules_out_accepting_all():
    posed = pose(line)
    p = premise("for x in (-inf, 0), raises(f(x), ValueError)",
                domain={"x": {"lo": -INF, "hi": 0.0, "closed_lo": False,
                              "closed_hi": False}})
    (e,) = from_premise(evidence_stated(posed, (p,)))
    assert e.group_id == "domain.refuses" and e.kind == WITNESS
    assert e.region is None


def test_an_unknown_or_falsified_claim_states_nothing():
    posed = pose(line)
    assert premises_of([row("f(x) <= 100", "unknown")], posed, None) == ()
    assert premises_of([row("f(x) <= 100", "falsified")], posed,
                       None) == ()


# The engine


def capped(x: float) -> float:
    return min(x, 100.0)


def checked(x: float) -> float:
    if x < 0:
        raise ValueError("negative")
    return x


def _verified(fn, text):
    from mathema.claims import check_conjectures, claim
    (p,) = check_conjectures(fn, [claim(text, name="given")])
    return p


def test_capped_states_its_bound_above_outright():
    p = _verified(capped, "f(x) <= 100")
    assert (p.verdict, p.route) == ("proven", "derive")
    without = score_function(capped)
    withc = score_function(capped, claims=[p])
    g = next(g for g in withc.groups
             if g.question_ids == ("mapping.bounded_above",))
    stated = [e for e in g.evidence if "stated outright" in e.source]
    assert [e.kind for e in stated] == [PROOF]
    assert g.figure.open == pytest.approx(0.0)
    assert withc.settled > without.settled


def test_a_raise_settled_by_the_checker_and_stated_outright_counts_once():
    p = _verified(checked, "for x in (-inf, 0), raises(f(x), ValueError)")
    assert p.verdict == "proven"
    s = score_function(checked, claims=[p])
    moved = [(g.id, e.kind, e.likelihood) for g in s.groups
             for e in g.evidence if "row given (" in e.source]
    assert len(moved) == len(set(moved))
    assert [m[:2] for m in moved] == [("domain.refuses", WITNESS)]
