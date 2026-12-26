# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Claims people write, read as premises by region.

A verified claim is a premise when it is proven, or when it holds by a
stated number of generated draws. Each posed question is asked of the
premise: does an answer follow from it, or is one ruled out. The
hand-worked tests answer those questions with stand-in checkers, so no
engine runs, and check how the answers roll up: by the share of each
region the claim's binding covers, and for a whole-function question
only when the binding covers the whole accepted domain.

The engine-backed tests ask the engine itself, through a claim resting
on the premise (`assuming <name> is proven`), and assert only what it
returns today. A resting claim's verdict counts only where it differs
from the same claim checked without the premise: a verdict the code
decides alone is the code's own fact, already read from the engine's
check of the function, and is undecided as evidence from the premise.
"""
import math
from types import SimpleNamespace

import pytest
import sympy

from mathema.scores.clarity.evidence import Reading
from mathema.scores.clarity.measure import binary_entropy_bits, posterior
from mathema.scores.clarity.premises import (
    FOLLOWS, OWN_FACT, PROVEN, RULED_OUT, SAMPLED, UNDECIDED, Outcome, Query,
    answer_queries, asked, evidence_from_premises, premises_of,
    split_regions,
)
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.regions import Axis, PathRegion, Partition, Refused
from mathema.scores.clarity.score import (
    Unmoved, score_claims, score_function, score_posed, unmoved,
)
from mathema.scores.clarity.types import DRAWS, PROOF, REMAINDER, WITNESS

X = sympy.Symbol("x", real=True)
INF = float("inf")


def line(x: float) -> float:
    return 3 * x + 1


def kink(x: float) -> float:
    if x < 0:
        return -x
    return x


def row(name, statement, verdict="proven", domain=None, n=0, meta=None,
        counterexample=None, note=""):
    """A verified claim row as `mathema verify` and `check` record it."""
    return SimpleNamespace(name=name, statement=statement, verdict=verdict,
                           route="derive" if verdict == "proven" else "probe",
                           n=n, domain=domain, meta=meta or {},
                           counterexample=counterexample, note=note)


def bound(lo, hi, closed_lo=True, closed_hi=False):
    return {"base_type": "R", "pieces": [
        {"lo": lo, "hi": hi, "closed_lo": closed_lo, "closed_hi": closed_hi}]}


def stand_in(follows=None, ruled_out=None):
    """A premise checker answering each question from two tables,
    question id to answer: the answer that follows, and the answer
    ruled out. Every other query is undecided."""
    follows, ruled_out = follows or {}, ruled_out or {}

    def check(premise, queries):
        out = []
        for q in queries:
            if follows.get(q.question_id) in q.holds and len(q.holds) == 1:
                out.append(Outcome(FOLLOWS, note="stand-in"))
            elif ruled_out.get(q.question_id) in q.holds \
                    and len(q.holds) == 1:
                out.append(Outcome(RULED_OUT, note="stand-in"))
            else:
                out.append(Outcome(UNDECIDED, note="stand-in"))
        return tuple(out)
    return check


def marginal(score, question_id):
    """The posterior marginal of one question, from the group holding
    it with weight above zero."""
    for g in score.groups:
        if question_id in g.question_ids and g.group is not None:
            post = posterior(g.group, g.evidence)
            at = g.question_ids.index(question_id)
            out = {}
            for t, p in zip(g.group.allowed, post):
                out[t[at]] = out.get(t[at], 0.0) + p
            return out
    raise KeyError(question_id)


def group_with(score, question_id):
    return next(g for g in score.groups if question_id in g.question_ids)


def two_regions(axis=None):
    """kink's partition by hand: x < 0 and x >= 0, half the weight each."""
    return Partition(
        regions=(PathRegion("path1", 0.5, 0.0, "x < 0", X < 0),
                 PathRegion("path2", 0.5, 0.0, "x >= 0", X >= 0),
                 PathRegion(REMAINDER, 0.0, 0.0, "every path enumerated",
                            sympy.false)),
        refused=(), axes=(axis or Axis("x", "doubles"),))


LINE_ANSWERS = {"mapping.form[x]": "straight line",
                "character.direction[x]": "up",
                "character.curvature[x]": "both",
                "mapping.bounded_below": "no",
                "mapping.bounded_above": "no"}


# Which claims are premises


def test_a_proven_claim_is_a_premise_and_a_sampled_one_carries_its_draws():
    posed = pose(line)
    proven = row("ident", "f(x) == 3*x + 1")
    sampled = row("pos", "f(x) >= -1e9", verdict="holds", n=200,
                  meta={"mathema.sampling": "x~U(-10,10), seed=1, n=200"})
    got = premises_of([proven, sampled], posed, None)
    assert [(p.name, p.strength, p.n) for p in got] == [
        ("ident", PROVEN, 0), ("pos", SAMPLED, 200)]
    assert all(p.whole for p in got)


@pytest.mark.parametrize("verdict", ["unknown", "falsified", "skipped"])
def test_a_claim_neither_proven_nor_held_is_not_a_premise(verdict):
    posed = pose(line)
    assert premises_of([row("c", "f(x) >= 0", verdict=verdict)], posed,
                       None) == ()


def test_a_held_claim_without_separated_draws_is_not_a_premise():
    posed = pose(line)
    held = row("c", "f(x) >= 0", verdict="holds", n=40,
               meta={"mathema.sampling": "x~U(-1,1) lap first, n=40"})
    assert premises_of([held], posed, None) == ()


def test_a_binding_covers_each_region_by_its_share_under_mu():
    part = two_regions(Axis("x", "length", -1, 1))
    c = row("half", "for x in [0, 0.5], f(x) == x",
            domain={"x": bound(0.0, 0.5, True, True)})
    (p,) = premises_of([c], pose(kink, single_region=False), part)
    assert dict(p.covers) == pytest.approx(
        {"path1": 0.0, "path2": 0.5, REMAINDER: 0.0})
    assert not p.whole


def test_a_binding_over_every_returning_region_covers_the_whole_domain():
    part = two_regions()
    c = row("all", "for x in (-inf, inf), f(x) == abs(x)",
            domain={"x": bound(-INF, INF, False, False)})
    (p,) = premises_of([c], pose(kink, single_region=False), part)
    assert p.whole


# Roll-up, with stand-in checkers


def _line_score(claims, checker):
    posed = pose(line)
    return score_claims(line, posed, Reading(), claims, checker=checker,
                        queries=answer_queries(posed))


def test_a_proven_identity_over_the_whole_domain_settles_its_answers():
    s = _line_score([row("ident", "f(x) == 3*x + 1")],
                    stand_in(LINE_ANSWERS))
    for qid, answer in LINE_ANSWERS.items():
        assert marginal(s, qid)[answer] == pytest.approx(1.0), qid
        moved = [e for e in group_with(s, qid).evidence
                 if e.kind == PROOF and "row ident (" in e.source]
        assert moved, qid


def test_the_same_identity_on_half_of_two_regions_settles_that_half():
    posed = pose(kink, single_region=False)
    part = two_regions()
    c = row("right", "for x in [0, inf), f(x) == x",
            domain={"x": bound(0.0, INF)})
    answers = {"mapping.form[x]": "straight line",
               "mapping.bounded_below": "yes",
               "mapping.bounded_above": "no",
               "character.direction[x]": "up"}
    s = score_claims(kink, posed, Reading(), [c], regions=part.regions,
                     partition=part, checker=stand_in(answers),
                     queries=answer_queries(posed))
    base = score_posed(posed, Reading(), regions=part.regions)
    for qid in ("mapping.form[x]", "mapping.bounded_below",
                "mapping.bounded_above"):
        g = group_with(s, qid)
        assert g.regional
        assert g.figure.settled == pytest.approx(0.5 * g.figure.posed), qid
        assert {e.region for e in g.evidence} == {"path2"}, qid
    direction = group_with(s, "character.direction[x]")
    assert not direction.regional
    assert direction.figure == group_with(
        base, "character.direction[x]").figure


def test_a_partly_covered_region_is_settled_by_the_covered_share():
    posed = pose(kink, single_region=False)
    part = two_regions(Axis("x", "length", -1, 1))
    c = row("quarter", "for x in [0, 0.5], f(x) == x",
            domain={"x": bound(0.0, 0.5, True, True)})
    s = score_claims(kink, posed, Reading(), [c], regions=part.regions,
                     partition=part,
                     checker=stand_in({"mapping.form[x]": "straight line"}),
                     queries=answer_queries(posed))
    g = group_with(s, "mapping.form[x]")
    assert g.figure.settled == pytest.approx(0.25 * g.figure.posed)
    assert sum(r.weight for r in s.regions) == pytest.approx(1.0)


def test_splitting_by_a_premise_keeps_each_region_weight():
    part = two_regions(Axis("x", "length", -1, 1))
    c = row("quarter", "for x in [0, 0.5], f(x) == x",
            domain={"x": bound(0.0, 0.5, True, True)})
    premises = premises_of([c], pose(kink, single_region=False), part)
    pieces = split_regions(part.regions, premises, part)
    by_parent = {}
    for r in pieces.regions:
        by_parent[pieces.parent(r.id)] = by_parent.get(
            pieces.parent(r.id), 0.0) + r.weight
    assert by_parent == pytest.approx({"path1": 0.5, "path2": 0.5,
                                       REMAINDER: 0.0})
    assert len([r for r in pieces.regions if pieces.parent(r.id) == "path2"
                ]) == 2


def test_a_partial_premise_reaches_a_whole_function_question_by_exclusion():
    posed = pose(kink, single_region=False)
    part = two_regions()
    c = row("right", "for x in [0, inf), f(x) == x",
            domain={"x": bound(0.0, INF)})
    s = score_claims(kink, posed, Reading(), [c], regions=part.regions,
                     partition=part,
                     checker=stand_in(
                         {"character.direction[x]": "up"},
                         {"character.direction[x]": "down"}),
                     queries=answer_queries(posed))
    g = group_with(s, "character.direction[x]")
    kinds = {e.kind for e in g.evidence if "row right (" in e.source}
    assert kinds == {WITNESS}
    assert marginal(s, "character.direction[x]")["down"] == 0.0


def test_an_existential_property_on_part_of_the_domain_reaches_the_whole():
    posed = pose(kink, single_region=False)
    part = two_regions()
    c = row("neg", "for x in (-inf, 0), f(x) == -x",
            domain={"x": bound(-INF, 0.0, False, False)})
    q = Query("domain.refuses", ("refuses some",), "raises", None,
              universal=False)
    reading = evidence_from_premises(
        kink, posed, premises_of([c], posed, part),
        regions=part.regions,
        checker=lambda p, qs: tuple(Outcome(FOLLOWS) for _ in qs),
        queries=(q,))
    (e,) = reading.evidence
    assert e.group_id == "domain.refuses" and e.region is None
    assert e.kind == WITNESS and "row neg (" in e.source


def test_exclusions_from_a_binding_on_refused_input_are_not_read():
    posed = pose(kink, single_region=False)
    part = Partition(
        regions=(PathRegion("path1", 1.0, 0.0, "x >= 0", X >= 0),
                 PathRegion(REMAINDER, 0.0, 0.0, "", sympy.false)),
        refused=(Refused(X < 0, "ValueError", 0.5),),
        axes=(Axis("x", "doubles"),))
    c = row("raises", "for x in (-inf, 0), raises(f(x), ValueError)",
            domain={"x": bound(-INF, 0.0, False, False)})
    (p,) = premises_of([c], posed, part)
    assert p.meets_refused and not p.whole
    reading = evidence_from_premises(
        kink, posed, (p,), regions=part.regions,
        checker=stand_in(ruled_out={"character.direction[x]": "up"}),
        queries=answer_queries(posed))
    assert reading.evidence == ()
    assert any("refused input" in n for n in reading.notes)


def test_a_sampled_premise_settles_as_draws_with_its_n():
    sampled = row("pos", "f(x) == 3*x + 1", verdict="holds", n=200,
                  meta={"mathema.sampling": "x~U(-10,10), seed=1, n=200"})
    s = _line_score([sampled],
                    stand_in({"mapping.bounded_below": "no"}))
    g = group_with(s, "mapping.bounded_below")
    (e,) = [e for e in g.evidence if "row pos (" in e.source]
    assert e.kind == DRAWS and e.n == 200
    assert len(g.group.allowed) == 2
    assert g.figure.open == pytest.approx(binary_entropy_bits(1 / 202))


def test_a_premise_implying_nothing_changes_nothing_and_is_not_asked():
    posed = pose(line)
    vague = row("vague", "f(x) == f(x)")
    s = score_claims(line, posed, Reading(), [vague], checker=stand_in(),
                     queries=answer_queries(posed))
    base = score_posed(posed, Reading())
    assert s.figure == base.figure
    assert unmoved(s, [vague]) == [Unmoved("vague", "not asked")]


def test_a_falsified_claim_is_read_as_a_witness_where_it_maps():
    posed = pose(line)
    broken = row("monotonic_decreasing[x]", "d(f(x), x) <= 0",
                 verdict="falsified", counterexample="x = 1")
    unknown = row("loose", "f(x) <= 5", verdict="unknown")
    s = score_claims(line, posed, Reading(), [broken, unknown],
                     checker=stand_in(), queries=answer_queries(posed))
    g = group_with(s, "character.direction[x]")
    assert [e.kind for e in g.evidence
            if "row monotonic_decreasing[x] (" in e.source] == [WITNESS]
    assert marginal(s, "character.direction[x]")["down"] == 0.0


def test_every_premise_evidence_item_names_its_claim():
    s = _line_score([row("ident", "f(x) == 3*x + 1")],
                    stand_in(LINE_ANSWERS))
    named = [e for g in s.groups for e in g.evidence]
    assert named and all("premise, row ident (" in e.source for e in named)


# The engine, through a claim resting on the premise


def _verified(fn, text):
    from mathema.claims import check_conjectures, claim
    (p,) = check_conjectures(fn, [claim(text, name="given")])
    return p


def _outcomes(fn, text):
    posed = pose(fn)
    p = _verified(fn, text)
    assert p.verdict == "proven", p.note
    (premise,) = premises_of([p], posed, None)
    got = {a.query.property: a.outcome
           for a in asked(fn, posed, (premise,))
           if a.query.claim is not None}
    return posed, premise, got


def _own_fact(outcome):
    return outcome.verdict == UNDECIDED and outcome.note == OWN_FACT


def with_vat(net: float, rate: float) -> float:
    return net * (1 + rate)


def capped(x: float) -> float:
    return min(x, 100.0)


def checked_sqrt(x: float) -> float:
    if x < 0:
        raise ValueError("negative")
    return math.sqrt(x)


def test_the_vat_identity_on_its_box_adds_nothing_the_code_decides_alone():
    _, premise, got = _outcomes(
        with_vat, "for net in [0, 1000], rate in [0, 1], "
                  "f(net, rate) == net * (1 + rate)")
    assert not premise.whole
    for p in ("net", "rate"):
        for prop in ("monotonic_increasing", "monotonic_decreasing",
                     "affine", "convex", "concave"):
            assert _own_fact(got[f"{prop}[{p}]"]), prop
        assert got[f"is_representation_safe[{p}]"].verdict == UNDECIDED
    assert _own_fact(got["commutative"])
    assert _own_fact(got["is_deterministic"])
    assert got["is_numerically_stable"].verdict == UNDECIDED


def test_the_vat_identity_on_a_box_brings_no_witness_the_code_holds_alone():
    posed = pose(with_vat)
    p = _verified(with_vat, "for net in [0, 1000], rate in [0, 1], "
                            "f(net, rate) == net * (1 + rate)")
    premises = premises_of([p], posed, None)
    reading = evidence_from_premises(with_vat, posed, premises)
    assert not reading.evidence
    own = {(g.id, e.kind) for g in score_function(with_vat).groups
           for e in g.evidence}
    assert ("character.order", WITNESS) in own
    assert any("character.direction[net]" in g and k == WITNESS
               for g, k in own)


def test_a_bound_claim_leaves_applied_twice_and_mirroring_to_the_code():
    _, premise, got = _outcomes(capped, "f(x) <= 100")
    assert premise.whole
    assert _own_fact(got["idempotent"])
    assert _own_fact(got["monotonic_decreasing[x]"])
    assert _own_fact(got["even"]) and _own_fact(got["odd"])
    for shape in ("monotonic_increasing[x]", "affine[x]", "convex[x]",
                  "concave[x]"):
        assert got[shape].verdict == UNDECIDED
    assert not any(q.startswith("bounded") for q in got)


def test_a_raises_claim_settles_refusal_and_nothing_else():
    posed = pose(checked_sqrt)
    p = _verified(checked_sqrt,
                  "for x in (-inf, 0), raises(f(x), ValueError)")
    assert p.verdict == "proven"
    got = {a.query.property: a.outcome
           for a in asked(checked_sqrt, posed,
                          premises_of([p], posed, None))
           if a.query.claim is not None}
    assert _own_fact(got["raises[x]"])
    s = score_function(checked_sqrt, claims=[p])
    moved = [(g.id, e.kind) for g in s.groups for e in g.evidence
             if "row given (" in e.source]
    assert moved == [("domain.refuses", WITNESS)]


def test_score_function_with_no_claims_is_unchanged():
    assert score_function(capped).figure == score_function(
        capped, claims=()).figure
