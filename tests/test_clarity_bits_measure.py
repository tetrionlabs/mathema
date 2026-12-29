# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The bits measure: entropy, likelihoods, posterior, and the gated and
region roll-ups, checked against worked figures and invariants."""
from __future__ import annotations

import itertools
import math
import random

import pytest

from mathema.scores.clarity.measure import (
    ContradictoryEvidence, binary_entropy_bits, shapley_shares,
    weighted_children, declaration_likelihood,
    declared_factor, draws_factor, draws_indicator, draws_likelihood,
    entropy_bits, evidence_in_region, gate_figure, gated_rollup,
    group_figure, guard_likelihood, holds_after_draws, open_bits,
    points_likelihood, policy_run_likelihood, pool_draws, pooled_clarity,
    posed_bits, posterior, proof_likelihood, region_rollup,
    regional_figure, settled_bits, total, witness_likelihood,
    with_remainder,
)
from mathema.scores.clarity.types import (
    DECLARATION, DRAWS, GUARD, POINTS, POLICY_RUN, PROOF, REMAINDER,
    WITNESS, Evidence, Figure, Gate, Group, Question, Region, Rules, single,
)

ROUND = 1e-12

HOLDS = Question("holds", "mapping", "region", ("holds", "fails"))
HOLDS_G = single(HOLDS)
LIKENESS = Question("likeness", "domain", "function", Rules().likenesses)
LIKENESS_G = single(LIKENESS)
POLICY = Question("policy", "domain", "function",
                  ("propagates", "drops", "raises", "converts",
                   "introduces", "mixed"))
POLICY_G = single(POLICY)


def draws(group, holds, n, region=None, prop="T"):
    return Evidence(group.id, DRAWS, draws_indicator(group, holds), n=n,
                    region=region, property_id=prop)


def holds_draws(n, region=None):
    return draws(HOLDS_G, [("holds",)], n, region)


# Section 2: entropy and the draws figures


def test_entropy_of_a_uniform_distribution_is_log2_of_its_size():
    for k in range(1, 20):
        assert entropy_bits([1 / k] * k) == pytest.approx(math.log2(k))


def test_entropy_of_a_certain_answer_is_zero():
    assert entropy_bits([0.0, 1.0, 0.0]) == 0.0


@pytest.mark.parametrize("n, share", [(1, 0.08), (10, 0.59), (100, 0.92),
                                      (1000, 0.989)])
def test_settled_share_of_one_bit_after_n_passing_draws(n, share):
    s = settled_bits(HOLDS_G, [holds_draws(n)])
    digits = 3 if share == 0.989 else 2
    assert round(s / posed_bits(HOLDS_G), digits) == share


@pytest.mark.parametrize("n", [0, 1, 2, 5, 10, 99, 1000, 10**6])
def test_holds_after_n_draws_is_n_plus_1_over_n_plus_2(n):
    p = posterior(HOLDS_G, [holds_draws(n)])
    assert p[0] == pytest.approx((n + 1) / (n + 2), rel=1e-15)
    assert holds_after_draws(n) == pytest.approx((n + 1) / (n + 2),
                                                 rel=1e-15)
    assert open_bits(HOLDS_G, [holds_draws(n)]) == pytest.approx(
        binary_entropy_bits(1 / (n + 2)), rel=1e-12)


@pytest.mark.parametrize("p", [0.0, 0.01, 0.2, 0.5, 0.7, 0.99, 1.0])
@pytest.mark.parametrize("n", [0, 1, 7, 100])
def test_holds_after_draws_with_prior_mass_p(p, n):
    want = p * (n + 1) / (p * (n + 1) + 1 - p)
    assert holds_after_draws(n, p) == pytest.approx(want, abs=1e-15)
    # The same figure from the posterior: a prior of mass p on "holds"
    # is a likelihood p : (1 - p) on a uniform prior.
    if 0.0 < p < 1.0:
        prior = Evidence(HOLDS_G.id, PROOF, (p, 1 - p))
        post = posterior(HOLDS_G, [prior, holds_draws(n)])
        assert post[0] == pytest.approx(want, rel=1e-12)


def test_n_passes_have_probability_one_over_n_plus_one_when_t_is_uniform():
    for n in (0, 1, 3, 10):
        steps = 200000
        integral = sum((1 - (i + 0.5) / steps) ** n
                       for i in range(steps)) / steps
        assert integral == pytest.approx(draws_factor(n), rel=1e-6)


def test_draws_for_one_property_and_region_are_pooled_into_one_n():
    split = [holds_draws(3), holds_draws(7)]
    assert posterior(HOLDS_G, split) == posterior(HOLDS_G, [holds_draws(10)])
    pooled = pool_draws(split)
    assert len(pooled) == 1 and pooled[0].n == 10
    # Multiplied as separate items they would give 1/(4*8), not 1/11.
    assert posterior(HOLDS_G, split)[1] == pytest.approx(1 / 12)


def test_draws_over_different_properties_are_not_pooled():
    two_props = [holds_draws(3),
                 draws(HOLDS_G, [("holds",)], 7, prop="U")]
    assert len(pool_draws(two_props, per_region=True)) == 2
    assert len(pool_draws(two_props)) == 2


def test_draws_on_one_property_disagreeing_on_where_it_holds_are_refused():
    with pytest.raises(ValueError):
        pool_draws([holds_draws(1),
                    draws(HOLDS_G, [("fails",)], 1)])


# Section 2: the other likelihoods


def test_declared_likeness_has_half_and_each_other_a_tenth():
    # Six likenesses, r = 1/2: the factor off the declared one is
    # (1 - r) / (r (k - 1)) = 1/5, leaving 1/2 and 1/10 on each other,
    # open 1/2 + 5 (1/10) log2 10 = 1 + (1/2) log2 5.
    lik = declaration_likelihood(LIKENESS_G, ("number",))
    assert lik == pytest.approx((1.0, 0.2, 0.2, 0.2, 0.2, 0.2))
    e = Evidence(LIKENESS_G.id, DECLARATION, lik)
    p = posterior(LIKENESS_G, [e])
    assert p == pytest.approx((1 / 2,) + (1 / 10,) * 5)
    assert open_bits(LIKENESS_G, [e]) == pytest.approx(1 + math.log2(5) / 2)
    assert round(open_bits(LIKENESS_G, [e]), 3) == 2.161
    assert posed_bits(LIKENESS_G) == pytest.approx(math.log2(6))
    assert round(posed_bits(LIKENESS_G), 3) == 2.585
    share = settled_bits(LIKENESS_G, [e]) / posed_bits(LIKENESS_G)
    assert round(share, 3) == 0.164


@pytest.mark.parametrize("size", [2, 3, 5, 6, 33])
@pytest.mark.parametrize("r", [0.1, 0.5, 0.9])
def test_a_declaration_leaves_posterior_r_on_the_named_answer(size, r):
    g = Group("g", ("q",), tuple((str(i),) for i in range(size)))
    e = Evidence("g", DECLARATION,
                 declaration_likelihood(g, ("0",), Rules(r_declared=r)))
    p = posterior(g, [e])
    assert p[0] == pytest.approx(r)
    assert p[1] == pytest.approx((1 - r) / (size - 1))


def test_a_declaration_on_a_group_of_one_answer_settles_nothing():
    g = Group("g", ("q",), (("only",),))
    assert declared_factor(1) == 1.0
    e = Evidence("g", DECLARATION, declaration_likelihood(g, ("only",)))
    assert posterior(g, [e]) == (1.0,)


def test_policy_run_settles_1_58_of_2_58_bits_and_draws_the_last_bit():
    run = Evidence(POLICY_G.id, POLICY_RUN,
                   policy_run_likelihood(POLICY_G,
                                         [("propagates",), ("drops",)]))
    assert run.likelihood == (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert round(posed_bits(POLICY_G), 2) == 2.58
    assert open_bits(POLICY_G, [run]) == pytest.approx(1.0)
    assert round(settled_bits(POLICY_G, [run]), 2) == 1.58
    for n in (1, 10, 100, 1000):
        d = draws(POLICY_G, [("propagates",)], n)
        post = posterior(POLICY_G, [run, d])
        assert post[0] == pytest.approx((n + 1) / (n + 2))
        assert settled_bits(POLICY_G, [run, d]) == pytest.approx(
            math.log2(6) - binary_entropy_bits(1 / (n + 2)))
    last = settled_bits(POLICY_G, [run, draws(POLICY_G, [("propagates",)],
                                              1000)])
    assert math.log2(6) - last < 0.012


def test_proof_guard_witness_and_points_shapes():
    g = POLICY_G
    s = [("raises",), ("mixed",)]
    assert proof_likelihood(g, s) == (0, 0, 1, 0, 0, 1)
    assert guard_likelihood(g, s) == proof_likelihood(g, s)
    assert witness_likelihood(g, s) == (1, 1, 0, 1, 1, 0)
    assert points_likelihood(g, s) == witness_likelihood(g, s)


def test_a_proof_settles_the_group_when_s_is_one_answer():
    e = Evidence(LIKENESS_G.id, PROOF, proof_likelihood(LIKENESS_G, [("text",)]))
    assert settled_bits(LIKENESS_G, [e]) == pytest.approx(math.log2(6))
    assert open_bits(LIKENESS_G, [e]) == 0.0


def test_a_refutation_counts_as_known():
    e = Evidence(HOLDS_G.id, WITNESS,
                 witness_likelihood(HOLDS_G, [("holds",)]))
    assert settled_bits(HOLDS_G, [e]) == pytest.approx(1.0)


def test_draws_on_many_answers_follow_the_rule_switch():
    on = draws_likelihood(LIKENESS_G, [("number",)], 3)
    assert on == (1.0, 0.25, 0.25, 0.25, 0.25, 0.25)
    off = draws_likelihood(LIKENESS_G, [("number",)], 3,
                           Rules(draws_many_answers=False))
    assert off == (1.0,) * 6
    two = draws_likelihood(HOLDS_G, [("holds",)], 3,
                           Rules(draws_many_answers=False))
    assert two == (1.0, 0.25)


def test_evidence_ruling_out_every_answer_is_refused():
    a = Evidence(HOLDS_G.id, PROOF, proof_likelihood(HOLDS_G, [("holds",)]))
    b = Evidence(HOLDS_G.id, WITNESS,
                 witness_likelihood(HOLDS_G, [("holds",)]))
    with pytest.raises(ContradictoryEvidence):
        posterior(HOLDS_G, [a, b])


def test_evidence_about_another_group_is_ignored():
    other = Evidence(LIKENESS_G.id, PROOF, proof_likelihood(LIKENESS_G, [("text",)]))
    assert posterior(HOLDS_G, [other]) == (0.5, 0.5)


def test_adding_evidence_can_lower_settled_and_it_is_not_clamped():
    g = Group("g", ("q",), (("a",), ("b",), ("c",)))
    declared = Evidence("g", DECLARATION, declaration_likelihood(g, ("a",)))
    before = settled_bits(g, [declared])
    assert posterior(g, [declared]) == pytest.approx((0.5, 0.25, 0.25))
    one_draw = draws(g, [("b",), ("c",)], 1)
    after = settled_bits(g, [declared, one_draw])
    assert posterior(g, [declared, one_draw]) == pytest.approx((1 / 3,) * 3)
    assert before == pytest.approx(math.log2(3) - 1.5)
    assert after == pytest.approx(0.0, abs=ROUND)
    assert after < before


# 0 <= settled <= posed under random evidence


def _random_group(rng):
    size = rng.randint(1, 9)
    return Group("g", ("q",), tuple((str(i),) for i in range(size)))


def _random_item(rng, g, truth, masks):
    kind = rng.choice([PROOF, WITNESS, POLICY_RUN, POINTS, DRAWS,
                       DECLARATION, GUARD, "soft"])
    others = [a for a in g.allowed if a != truth]
    some = rng.sample(others, rng.randint(0, len(others)))
    if kind in (PROOF, GUARD, POLICY_RUN):
        return Evidence(g.id, kind, proof_likelihood(g, some + [truth]))
    if kind in (WITNESS, POINTS):
        return Evidence(g.id, kind, witness_likelihood(g, some))
    if kind == DRAWS:
        prop = rng.choice("TUV")
        if prop not in masks:
            holds = rng.sample(list(g.allowed), rng.randint(0, g.size))
            masks[prop] = draws_indicator(g, holds)
        return Evidence(g.id, DRAWS, masks[prop], n=rng.randint(0, 5000),
                        property_id=prop)
    if kind == DECLARATION:
        return Evidence(g.id, kind,
                        declaration_likelihood(g, rng.choice(g.allowed)))
    return Evidence(g.id, PROOF,
                    tuple(rng.uniform(1e-6, 1.0) for _ in g.allowed))


def test_settled_lies_between_zero_and_posed_under_random_evidence():
    rng = random.Random(20261207)
    for _ in range(3000):
        g = _random_group(rng)
        truth = rng.choice(g.allowed)
        masks: dict = {}
        items = [_random_item(rng, g, truth, masks)
                 for _ in range(rng.randint(0, 8))]
        posed = posed_bits(g)
        settled = settled_bits(g, items)
        assert -ROUND <= settled <= posed + ROUND


def test_gated_settled_lies_between_zero_and_posed_under_random_evidence():
    rng = random.Random(7)
    for _ in range(500):
        parent = _random_group(rng)
        truth = rng.choice(parent.allowed)
        masks: dict = {}
        items = [_random_item(rng, parent, truth, masks)
                 for _ in range(rng.randint(0, 6))]
        children = []
        for _ in parent.allowed:
            c = _random_group(rng)
            ct = rng.choice(c.allowed)
            cm: dict = {}
            children.append(group_figure(
                c, [_random_item(rng, c, ct, cm)
                    for _ in range(rng.randint(0, 4))]))
        f = gated_rollup(posterior(parent, items), children)
        assert -ROUND <= f.settled <= f.posed + ROUND


# Section 3: gated questions


def _likeness_children():
    # The figure of the groups posed under each likeness, nothing settled.
    return {"number": Figure(3.0, 3.0), "flag": Figure(0.0, 0.0),
            "text": Figure(1.0, 1.0),
            "sequence": Figure(2.0, 2.0), "mapping": Figure(2.0, 2.0),
            "other": Figure(0.0, 0.0)}


def test_gated_with_no_evidence_weighs_each_likeness_by_one_sixth():
    c = _likeness_children()
    f = gated_rollup(posterior(LIKENESS_G, []), [c[k] for k in LIKENESS.answers])
    assert f.posed == pytest.approx(math.log2(6) + (3 + 0 + 1 + 2 + 2) / 6)
    assert f.open == pytest.approx(f.posed)
    assert f.settled == pytest.approx(0.0, abs=ROUND)


def test_gated_open_is_the_joint_entropy_by_the_chain_rule():
    # Child posteriors under each likeness, and the parent posterior after a
    # declaration; the gated open equals H over (likeness, child answer).
    parent = posterior(LIKENESS_G, [Evidence(
        LIKENESS_G.id, DECLARATION, declaration_likelihood(LIKENESS_G, ("text",)))])
    child_post = [(0.5, 0.5), (1.0,), (0.9, 0.1), (1.0,), (0.25, 0.25, 0.5),
                  (1.0,)]
    children = [Figure(math.log2(len(q)), entropy_bits(q))
                for q in child_post]
    joint = [pk * q for pk, qs in zip(parent, child_post) for q in qs]
    f = gated_rollup(parent, children)
    assert f.open == pytest.approx(entropy_bits(joint))


def test_declared_likeness_children_weigh_one_half_and_one_tenth():
    decl = Evidence(LIKENESS_G.id, DECLARATION,
                    declaration_likelihood(LIKENESS_G, ("number",)))
    c = _likeness_children()
    gate = Gate.of(LIKENESS_G.id, {(k,): (k,) for k in LIKENESS.answers})
    f = gate_figure(gate, LIKENESS_G, [decl], c)
    want_posed = math.log2(6) + c["number"].posed / 2 + sum(
        c[k].posed / 10 for k in LIKENESS.answers if k != "number")
    want_open = 1 + math.log2(5) / 2 + c["number"].open / 2 + sum(
        c[k].open / 10 for k in LIKENESS.answers if k != "number")
    assert f.posed == pytest.approx(want_posed)
    assert f.open == pytest.approx(want_open)
    assert 0.0 <= f.settled <= f.posed
    assert f.settled == pytest.approx(math.log2(6) - 1 - math.log2(5) / 2)


def test_when_the_likeness_settles_only_its_children_remain():
    proof = Evidence(LIKENESS_G.id, PROOF,
                     proof_likelihood(LIKENESS_G, [("sequence",)]))
    c = _likeness_children()
    gate = Gate.of(LIKENESS_G.id, {(k,): (k,) for k in LIKENESS.answers})
    f = gate_figure(gate, LIKENESS_G, [proof], c)
    assert f.posed == pytest.approx(math.log2(6) + c["sequence"].posed)
    assert f.open == pytest.approx(c["sequence"].open)


def test_an_answer_with_no_children_poses_nothing_beyond_the_parent():
    gate = Gate.of(LIKENESS_G.id, {("number",): ("number",)})
    f = gate_figure(gate, LIKENESS_G, [], {"number": Figure(5.0, 5.0)})
    assert f.posed == pytest.approx(math.log2(6) + 5 / 6)


# Section 4: regions


def _mapping_evidence():
    return [holds_draws(10, "r1"), holds_draws(100, "r2"),
            Evidence(HOLDS_G.id, WITNESS,
                     witness_likelihood(HOLDS_G, [("holds",)]),
                     region="r3")]


def _regions():
    return with_remainder([Region("r1", 0.2), Region("r2", 0.5),
                           Region("r3", 0.1)])


def test_region_weights_with_the_remainder_sum_to_one():
    rs = _regions()
    assert rs[-1].id == REMAINDER
    assert rs[-1].weight == pytest.approx(0.2)
    assert math.fsum(r.weight for r in rs) == pytest.approx(1.0, abs=1e-15)


def test_region_weights_past_one_are_refused():
    with pytest.raises(ValueError):
        with_remainder([Region("a", 0.7), Region("b", 0.4)])
    with pytest.raises(ValueError):
        region_rollup([(Region("a", 0.7), Figure(1, 1))])


def test_region_rollup_weights_each_region_figure():
    f = regional_figure(HOLDS_G, _regions(), _mapping_evidence())
    want_open = (0.2 * binary_entropy_bits(1 / 12)
                 + 0.5 * binary_entropy_bits(1 / 102) + 0.1 * 0.0
                 + 0.2 * 1.0)
    assert f.posed == pytest.approx(1.0)
    assert f.open == pytest.approx(want_open)


def test_nothing_located_reaches_the_remainder_but_a_proof_does():
    proof = Evidence(HOLDS_G.id, PROOF,
                     proof_likelihood(HOLDS_G, [("fails",)]))
    items = _mapping_evidence() + [proof]
    assert evidence_in_region(items, REMAINDER) == (proof,)
    f = regional_figure(HOLDS_G, _regions(), items)
    assert f.open == pytest.approx(0.0)
    with pytest.raises(ValueError):
        evidence_in_region([holds_draws(1, REMAINDER)], "r1")


def test_splitting_a_region_with_the_same_answers_changes_nothing():
    base = regional_figure(HOLDS_G, _regions(), _mapping_evidence())
    split = with_remainder([Region("r1a", 0.05), Region("r1b", 0.15),
                            Region("r2", 0.5), Region("r3", 0.1)])
    ev = [holds_draws(10, "r1a"), holds_draws(10, "r1b"),
          holds_draws(100, "r2"),
          Evidence(HOLDS_G.id, WITNESS,
                   witness_likelihood(HOLDS_G, [("holds",)]),
                   region="r3")]
    after = regional_figure(HOLDS_G, split, ev)
    assert after.posed == pytest.approx(base.posed, abs=1e-15)
    assert after.settled == pytest.approx(base.settled, abs=1e-15)


def test_a_zero_weight_region_changes_nothing():
    base = regional_figure(HOLDS_G, _regions(), _mapping_evidence())
    rs = with_remainder([Region("r1", 0.2), Region("r2", 0.5),
                         Region("r3", 0.1), Region("dead", 0.0)])
    ev = _mapping_evidence() + [Evidence(
        HOLDS_G.id, PROOF, proof_likelihood(HOLDS_G, [("fails",)]),
        region="dead")]
    after = regional_figure(HOLDS_G, rs, ev)
    assert after.posed == base.posed
    assert after.open == base.open


# Section 1: pooled clarity


def test_pooled_clarity_leaves_out_nothing_posed_and_pools_bits():
    figs = [Figure(2.0, 1.0), Figure(0.0, 0.0), Figure(6.0, 1.0)]
    assert pooled_clarity(figs) == pytest.approx(6.0 / 8.0)
    assert pooled_clarity([Figure(0.0, 0.0)]) is None
    assert total(figs) == Figure(8.0, 2.0)


# Records


def test_groups_and_questions_refuse_malformed_answer_sets():
    with pytest.raises(ValueError):
        Question("q", "a", "s", ())
    with pytest.raises(ValueError):
        Group("g", ("a", "b"), (("x",),))
    with pytest.raises(ValueError):
        Group("g", ("a",), (("x",), ("x",)))
    with pytest.raises(ValueError):
        Evidence("g", "hunch", (1.0,))
    with pytest.raises(ValueError):
        Rules(r_declared=1.0)


def test_a_joint_group_counts_its_allowed_tuples():
    tuples = tuple(t for t in itertools.product("ab", "xyz")
                   if t != ("b", "z"))
    g = Group("j", ("p", "q"), tuples)
    assert posed_bits(g) == pytest.approx(math.log2(5))
    e = Evidence("j", PROOF, proof_likelihood(g, [("a", "x"), ("b", "y")]))
    assert open_bits(g, [e]) == pytest.approx(1.0)


@pytest.mark.parametrize("p", [[float("nan")], [0.5, float("nan")],
                               [-0.1, 1.1], [float("inf")]])
def test_entropy_refuses_an_entry_that_is_not_a_probability(p):
    with pytest.raises(ValueError):
        entropy_bits(p)


def test_binary_entropy_of_nan_is_refused():
    with pytest.raises(ValueError):
        binary_entropy_bits(float("nan"))


# Declarations inside a joint group

SHAPE = Question("shape", "mapping", "function", ("a", "b"))


def _marginal(group, post, question, answer):
    at = group.question_ids.index(question.id)
    return math.fsum(p for t, p in zip(group.allowed, post)
                     if t[at] == answer)


@pytest.mark.parametrize("declared", LIKENESS.answers)
def test_a_declared_likeness_in_a_joint_group_spread_evenly_has_marginal_r(
        declared):
    g = Group("j", ("likeness", "shape"),
              tuple(itertools.product(LIKENESS.answers, SHAPE.answers)))
    lik = declaration_likelihood(g, declared, question=LIKENESS)
    assert all(0.0 <= v <= 1.0 for v in lik)
    post = posterior(g, [Evidence("j", DECLARATION, lik)])
    assert _marginal(g, post, LIKENESS, declared) == pytest.approx(0.5)


def test_a_declared_likeness_in_a_joint_group_spread_unevenly():
    # (number, b) is not allowed: number has prior marginal 1/11, each
    # other likeness 2/11. With L = 1 on number and 1/5 elsewhere the
    # posterior on number is (1/11) / (1/11 + (10/11) / 5) = 1/3.
    tuples = tuple(t for t in itertools.product(LIKENESS.answers, SHAPE.answers)
                   if t != ("number", "b"))
    g = Group("j", ("likeness", "shape"), tuples)
    post = posterior(g, [Evidence(
        "j", DECLARATION, declaration_likelihood(g, "number", question=LIKENESS))])
    assert _marginal(g, post, LIKENESS, "number") == pytest.approx(1 / 3)
    post = posterior(g, [Evidence(
        "j", DECLARATION, declaration_likelihood(g, "text", question=LIKENESS))])
    assert _marginal(g, post, LIKENESS, "text") == pytest.approx(
        (2 / 11) / (2 / 11 + (9 / 11) / 5))


def test_k_counts_only_the_answers_that_occur_in_the_allowed_set():
    # Only number and text occur, so k = 2 and the factor off d is 1.
    g = Group("j", ("likeness", "shape"),
              (("number", "a"), ("text", "a"), ("text", "b")))
    lik = declaration_likelihood(g, "number", question=LIKENESS)
    assert lik == (1.0, 1.0, 1.0)


def test_a_question_with_one_answer_present_gets_factor_one():
    g = Group("j", ("likeness", "shape"), (("number", "a"), ("number", "b")))
    assert declaration_likelihood(g, "number", question=LIKENESS) == (1.0, 1.0)


def test_a_joint_group_needs_the_question_named():
    g = Group("j", ("likeness", "shape"),
              tuple(itertools.product(LIKENESS.answers, SHAPE.answers)))
    with pytest.raises(ValueError):
        declaration_likelihood(g, ("number", "a"))


def test_every_built_likelihood_lies_in_the_unit_interval():
    for r in (0.1, 0.5, 0.9):
        lik = declaration_likelihood(LIKENESS_G, ("text",), Rules(r_declared=r))
        assert all(0.0 <= v <= 1.0 for v in lik)


# Draws pool across regions for a whole-function group


def test_whole_function_draws_pool_across_regions():
    ev = [holds_draws(3, "r1"), holds_draws(7, "r2")]
    assert len(pool_draws(ev)) == 1
    assert pool_draws(ev)[0].n == 10
    assert pool_draws(ev)[0].region is None
    assert posterior(HOLDS_G, ev) == posterior(HOLDS_G, [holds_draws(10)])


def test_region_scoped_draws_pool_per_region():
    ev = [holds_draws(3, "r1"), holds_draws(7, "r2")]
    assert len(pool_draws(ev, per_region=True)) == 2
    assert posterior(HOLDS_G, ev, per_region=True)[1] == pytest.approx(
        (1 / 4) * (1 / 8) / (1 + (1 / 4) * (1 / 8)))


def test_contradictory_evidence_is_named_in_the_posterior_docstring():
    assert "ContradictoryEvidence" in posterior.__doc__


# Shapley shares across aspects

ASPECT_OF = {"likeness": "domain", "shape": "mapping", "dir": "character"}


def _sum(shares):
    return total(shares.values())


def test_shapley_shares_sum_to_the_group_figure():
    tuples = tuple(t for t in itertools.product(LIKENESS.answers, SHAPE.answers)
                   if t != ("number", "b"))
    g = Group("j", ("likeness", "shape"), tuples)
    post = posterior(g, [Evidence(
        "j", DECLARATION, declaration_likelihood(g, "text", question=LIKENESS))])
    shares = shapley_shares(g, ASPECT_OF, post)
    assert set(shares) == {"domain", "mapping"}
    whole = _sum(shares)
    assert whole.posed == pytest.approx(posed_bits(g))
    assert whole.open == pytest.approx(entropy_bits(post))


def test_a_group_in_one_aspect_gives_that_aspect_everything():
    g = Group("j", ("likeness", "shape"),
              tuple(itertools.product(LIKENESS.answers, SHAPE.answers)))
    one = {"likeness": "domain", "shape": "domain"}
    shares = shapley_shares(g, one)
    assert list(shares) == ["domain"]
    assert shares["domain"].posed == pytest.approx(posed_bits(g))
    assert shares["domain"].open == pytest.approx(posed_bits(g))


def test_two_independent_questions_in_two_aspects_get_their_own_bits():
    g = Group("j", ("likeness", "shape"),
              tuple(itertools.product(LIKENESS.answers, SHAPE.answers)))
    proof = Evidence("j", PROOF, tuple(
        1.0 if t[1] == "a" else 0.0 for t in g.allowed))
    shares = shapley_shares(g, ASPECT_OF, posterior(g, [proof]))
    assert shares["domain"].posed == pytest.approx(math.log2(6))
    assert shares["mapping"].posed == pytest.approx(1.0)
    assert shares["domain"].open == pytest.approx(math.log2(6))
    assert shares["mapping"].open == pytest.approx(0.0, abs=ROUND)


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


def test_posed_shares_are_never_negative_under_random_allowed_sets():
    rng = random.Random(61)
    for _ in range(2000):
        g = _random_joint(rng)
        aspects = {q: rng.choice(["domain", "mapping", "character"])
                   for q in g.question_ids}
        shares = shapley_shares(g, aspects, _random_posterior(rng, g))
        for f in shares.values():
            assert f.posed >= -ROUND
            assert f.open >= -ROUND
        whole = _sum(shares)
        assert whole.posed == pytest.approx(posed_bits(g), abs=1e-9)


def negative_settled_share_search(seed=2026, cases=5000):
    """The first seeded random case with a negative settled share, as
    (group, aspects, posterior, shares), or None."""
    rng = random.Random(seed)
    for _ in range(cases):
        g = _random_joint(rng)
        aspects = dict(ASPECT_OF)
        post = _random_posterior(rng, g)
        shares = shapley_shares(g, aspects, post)
        if any(f.settled < -1e-9 for f in shares.values()):
            return g, aspects, post, shares
    return None


def test_the_seeded_search_finds_no_negative_settled_share():
    assert negative_settled_share_search() is None


def test_the_settled_question_with_more_answers_shares_its_relative_entropy():
    # The domain question has two answers, the mapping question four,
    # and the domain answer 1 allows only one mapping answer. Evidence
    # leaves (0, 0) and (1, 0) equally likely: the mapping question is
    # settled and the domain question is wholly open. The domain
    # marginal (1/2, 1/2) against its prior (4/5, 1/5) holds
    # log2 5 - 2 bits of relative entropy, the mapping marginal
    # log2 5 - 1, and the pair log2 5 - 1, so the domain settled share
    # is (log2 5 - 2) / 2 = 0.16 bits; its open share is 1 bit, all of
    # the open domain question.
    g = Group("j", ("likeness", "shape"),
              (("0", "0"), ("0", "1"), ("0", "2"), ("0", "3"), ("1", "0")))
    shares = shapley_shares(g, ASPECT_OF, (0.5, 0.0, 0.0, 0.0, 0.5))
    assert shares["domain"].open == pytest.approx(1.0)
    assert shares["domain"].settled == pytest.approx((math.log2(5) - 2) / 2)
    assert shares["domain"].posed == pytest.approx(1.0 + (math.log2(5) - 2) / 2)
    assert shares["mapping"].open == pytest.approx(0.0, abs=ROUND)
    assert _sum(shares).settled == pytest.approx(math.log2(5) - 1)


# Children weighted without a parent term


def test_weighted_children_is_the_weighted_sum_of_child_figures():
    f = weighted_children([0.5, 0.25], [Figure(2.0, 1.0), Figure(4.0, 4.0)])
    assert f == Figure(2.0, 1.5)


@pytest.mark.parametrize("weights", [[-0.1, 0.5], [0.6, 0.6]])
def test_weighted_children_refuses_bad_weights(weights):
    with pytest.raises(ValueError):
        weighted_children(weights, [Figure(1, 1), Figure(1, 1)])


def test_weighted_children_refuses_a_length_mismatch():
    with pytest.raises(ValueError):
        weighted_children([0.5], [Figure(1, 1), Figure(1, 1)])


def test_two_parents_with_children_under_pairs_equal_the_joint_entropy():
    # Parents K1 (3 answers) and K2 (2 answers) uniform and independent;
    # under each pair (i, j) a child with its own posterior. The parents'
    # own figures plus the children weighted by p_i q_j give the entropy
    # of (K1, K2, child) enumerated outright.
    p = (1 / 3,) * 3
    q = (0.5, 0.5)
    child_post = {(0, 0): (0.5, 0.5), (0, 1): (1.0,), (1, 0): (0.9, 0.1),
                  (1, 1): (0.25,) * 4, (2, 0): (1.0,), (2, 1): (0.2, 0.8)}
    pairs = sorted(child_post)
    weights = [p[i] * q[j] for i, j in pairs]
    children = [Figure(math.log2(len(child_post[k])),
                       entropy_bits(child_post[k])) for k in pairs]
    k1 = Figure(math.log2(3), entropy_bits(p))
    k2 = Figure(math.log2(2), entropy_bits(q))
    f = k1 + k2 + weighted_children(weights, children)
    joint = [p[i] * q[j] * c for (i, j) in pairs for c in child_post[(i, j)]]
    assert f.open == pytest.approx(entropy_bits(joint))
    assert f.posed == pytest.approx(
        math.log2(6) + sum(w * c.posed for w, c in zip(weights, children)))


def test_a_shared_parent_counts_its_bits_once():
    parent = posterior(LIKENESS_G, [Evidence(
        LIKENESS_G.id, DECLARATION, declaration_likelihood(LIKENESS_G, ("text",)))])
    first = [Figure(1.0, 0.5)] * 6
    second = [Figure(2.0, 2.0)] * 6
    both = gated_rollup(parent, first) + weighted_children(parent, second)
    assert both.posed == pytest.approx(math.log2(6) + 1.0 + 2.0)
    assert both.open == pytest.approx(entropy_bits(parent) + 0.5 + 2.0)
    twice = gated_rollup(parent, first) + gated_rollup(parent, second)
    assert twice.posed - both.posed == pytest.approx(math.log2(6))
    assert twice.open - both.open == pytest.approx(entropy_bits(parent))


# Rules for region weights


def test_integers_default_to_magnitude_bands():
    assert Rules().integer_measure == "magnitude_bands"
    assert Rules(integer_measure="int64_count").integer_measure == \
        "int64_count"


def test_an_unknown_integer_measure_is_refused():
    with pytest.raises(ValueError):
        Rules(integer_measure="float64_count")


def test_rules_carry_no_non_numeric_share():
    assert not hasattr(Rules(), "non_numeric_share")
