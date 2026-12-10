# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Clarity in bits for a function and for a codebase: evidence read
from the engine and the annotations, rolled up to a score.

The hand-worked tests pose small functions and supply their evidence
directly, so no engine runs. A function of no parameters with no calls
poses five whole-function bits (refuses 1, can be no value 1, pieces 2,
accurate 1), the likeness of its result (log2 6, with the two bounds under
"number"), and the opening Effects question (log2 3, with the seven
effect families counted jointly, 127 tuples, and determinism under
"reads only" and "writes").

The engine-backed tests assert only what the engine returns today for
the example shop codebase in `tests/fixtures/clarity_bits_shop.py`.
"""
import enum
import functools
import importlib.util
import math
import pathlib
import sys
from typing import Literal

import pytest

from mathema.scores.clarity.evidence import (
    ENGINE_ROWS, Location, generated_draws, read_annotations, read_effects,
    read_rows,
)
from mathema.scores.clarity.measure import (
    binary_entropy_bits, declaration_likelihood, draws_indicator,
    proof_likelihood, witness_likelihood,
)
from mathema.scores.clarity.questions import TYPES, pose
from mathema.scores.clarity.score import (
    CLAIM, DERIVED, FunctionScore, origin, pool, profile, score_function,
    score_posed, unmoved,
)
from mathema.scores.clarity.types import (
    DECLARATION, DRAWS, GUARD, POLICY_RUN, PROOF, WITNESS, ZERO, Evidence,
)

L3, L5, L6, L127 = (math.log2(3), math.log2(5), math.log2(6),
                    math.log2(127))
DECLARED_OPEN = 1 + L5 / 2
"""Open bits of a likeness question after a declaration: 1/2 on the named
likeness, 1/10 on each of the five others."""


def nothing() -> float:
    return 0.0


def half():
    return 0.5


def third() -> float:
    return 1 / 3


def add(a, b):
    return a + b


def pick(mode: Literal["a", "b"]) -> int:
    return 1 if mode == "a" else 2


class Size(enum.Enum):
    SMALL = 1
    LARGE = 2


def width(size: Size, scale: float) -> float:
    return scale if size is Size.SMALL else 2 * scale


def _posed_no_parameters(p_number: float, p_touching: float) -> float:
    """Posed bits of a function of no parameters and no calls, with the
    posterior mass of a "number" result and of touching anything
    outside."""
    return (5 + L6 + p_number * 2
            + L3 + p_touching * (L127 + 1))


NOTHING_KNOWN = _posed_no_parameters(1 / 6, 2 / 3)


def _on(posed, qid):
    return posed.group_of(qid)


# Hand-worked scores, evidence supplied directly


def test_a_proof_that_nothing_is_written_settles_log2_3_less_one_bit():
    posed = pose(nothing)
    g = _on(posed, "effects.opening")
    ev = [Evidence(g.id, PROOF, proof_likelihood(
        g, [("nothing outside",), ("reads only",)]), source="hand")]
    s = score_posed(posed, ev)
    # posterior 1/2, 1/2, 0 on the opening question: open 1 bit of
    # log2 3, and the effect questions under it weigh 1/2, not 2/3
    assert s.posed == pytest.approx(_posed_no_parameters(1 / 6, 1 / 2))
    assert s.settled == pytest.approx(L3 - 1)
    assert s.clarity == pytest.approx((L3 - 1) / s.posed)


def test_ten_passing_draws_on_accuracy_settle_one_bit_less_hb_of_one_twelfth():
    posed = pose(half)
    g = _on(posed, "execution.accurate")
    ev = [Evidence(g.id, DRAWS, draws_indicator(g, [("stable",)]), n=10,
                   source="hand", property_id="stable")]
    s = score_posed(posed, ev)
    assert s.posed == pytest.approx(NOTHING_KNOWN)
    assert s.settled == pytest.approx(1 - binary_entropy_bits(1 / 12))
    assert s.settled == pytest.approx(0.5862, abs=1e-4)


def test_a_declared_result_likeness_settles_log2_6_less_2_161_bits():
    posed = pose(third)
    g = _on(posed, "mapping.result_likeness")
    ev = [Evidence(g.id, DECLARATION,
                   declaration_likelihood(g, ("number",)), source="hand")]
    s = score_posed(posed, ev)
    # posterior 1/2 on number and 1/10 on each other likeness: open
    # 1 + (1/2) log2 5 of log2 6, and the two bounds under number weigh 1/2
    assert s.posed == pytest.approx(_posed_no_parameters(1 / 2, 2 / 3))
    assert s.open == pytest.approx(
        DECLARED_OPEN + 1 + 5 + L3 + (2 / 3) * (L127 + 1))
    assert s.settled == pytest.approx(L6 - DECLARED_OPEN)


def test_the_return_annotation_is_read_as_the_same_declaration():
    posed = pose(third)
    reading = read_annotations(third, posed)
    assert [e.kind for e in reading.evidence] == [DECLARATION]
    assert score_posed(posed, reading).settled == pytest.approx(
        L6 - DECLARED_OPEN)
    assert "annotation, result declared number" in reading.evidence[0].source


# Pooling and the zero point


def test_a_function_with_nothing_known_scores_zero():
    for fn in (nothing, add, pick):
        s = score_posed(pose(fn), ())
        assert s.posed > 0
        assert s.settled == pytest.approx(0.0, abs=1e-12)
        assert s.clarity == pytest.approx(0.0, abs=1e-12)


def test_pooled_figure_is_sum_of_settled_over_sum_of_posed():
    a = score_posed(pose(nothing), [])
    posed = pose(half)
    g = _on(posed, "execution.accurate")
    b = score_posed(posed, [Evidence(g.id, PROOF, proof_likelihood(
        g, [("stable",)]), source="hand")])
    pooled = pool([a, b])
    assert pooled.figure.posed == pytest.approx(a.posed + b.posed)
    assert pooled.figure.settled == pytest.approx(a.settled + b.settled)
    assert pooled.clarity == pytest.approx(
        (a.settled + b.settled) / (a.posed + b.posed))
    assert pooled.clarity == pytest.approx(1 / (2 * NOTHING_KNOWN))


def test_a_function_posing_nothing_is_left_out_of_the_pool():
    a = score_posed(pose(half), [])
    empty = FunctionScore("empty", "draft-1", ZERO, (), (), (), ())
    pooled = pool([a, empty])
    assert pooled.left_out == ("empty",)
    assert pooled.figure == a.figure
    assert empty.clarity is None
    assert pool([empty]).clarity is None


# Aspect shares


def _shares_sum(s):
    summed = ZERO
    for _, f in s.aspects:
        summed = summed + f
    return summed


def test_aspect_shares_sum_to_the_function_figure_across_joint_groups():
    posed = pose(add)
    ev = []
    for p in ("a", "b"):
        likeness = _on(posed, f"domain.likeness[{p}]")
        ev.append(Evidence(likeness.id, PROOF, proof_likelihood(
            likeness, [("number",)]), source="hand"))
        g = posed.group_of(f"character.direction[{p}]",
                           {likeness.id: "number"})
        at = g.question_ids.index(f"character.direction[{p}]")
        ev.append(Evidence(g.id, PROOF, tuple(
            1.0 if t[at] == "up" else 0.0 for t in g.allowed),
            source="hand"))
    s = score_posed(posed, ev)
    joint = [g for g in s.groups if len(g.question_ids) > 1 and g.weight]
    assert joint, "the character questions form a joint group"
    summed = _shares_sum(s)
    assert summed.posed == pytest.approx(s.posed)
    assert summed.open == pytest.approx(s.open)
    assert 0 < s.clarity < 1


def test_each_group_weighs_the_posterior_mass_it_is_posed_under():
    posed = pose(add)
    s = score_posed(posed, ())
    weights = {g.id: g.weight for g in s.groups}
    assert weights["domain.likeness[a]"] == 1.0
    # form in a is posed under the likeness of a and of the result both
    # number, 1/6 each
    assert weights["mapping.form[a]"] == pytest.approx(1 / 36)
    assert weights["effects.determinism"] == pytest.approx(2 / 3)


# Reading engine records without the engine


class Row:
    def __init__(self, name, verdict, route="probe", n=0, note="",
                 counterexample=None, meta=None, statement=""):
        self.name, self.verdict, self.route, self.n = name, verdict, route, n
        self.note, self.counterexample = note, counterexample
        self.meta = meta or {}
        self.statement = statement


def test_generated_draws_leave_out_corners_and_forced_points():
    corners = Row("x", "holds", n=44, note=(
        "the float64 computation of x ran at 44 points: every corner and "
        "40 interior points; unbounded directions"))
    drawn = Row("x", "holds", n=127, meta={
        "mathema.sampling": "amount~U(-10,10), seed=20260718, n=127"})
    lap = Row("x", "holds", n=125, meta={
        "mathema.sampling": "amounts~Seq(len∈[1,8]; degenerate lap "
                            "first), seed=20260718, n=125"})
    crit = Row("x", "holds", n=60, meta={
        "mathema.sampling": "x~U(0,1)⊕crit{0.5}, seed=1, n=60"})
    bare = Row("x", "holds", "probe:algorithmic", n=128)
    assert generated_draws(corners) == 40
    assert generated_draws(drawn) == 127
    assert generated_draws(lap) is None
    assert generated_draws(crit) is None
    assert generated_draws(bare) is None


def test_a_row_without_separated_draws_is_points_and_named_in_the_notes():
    posed = pose(half)
    r = read_rows(posed, [Row("is_numerically_stable", "holds",
                              "probe:algorithmic", n=128)])
    assert r.evidence == ()
    assert any("is_numerically_stable" in n and "points" in n
               for n in r.notes)


def test_rows_read_by_verdict_with_their_source():
    posed = pose(add)
    where = Location("shop.py", 7)
    r = read_rows(posed, [
        Row("monotonic_increasing[a]", "proven", "derive"),
        Row("monotonic_decreasing[a]", "falsified", "probe:algorithmic",
            n=1, counterexample="a = 0 -> 1, a = 1 -> 2"),
        Row("commutative", "falsified", "derive"),
        Row("commutative[float]", "holds", n=44, note=(
            "ran at 44 points: every corner and 40 interior points")),
        Row("is_deterministic", "unknown", "examine"),
        Row("is_state_safe", "skipped", "examine"),
    ], where)
    kinds = sorted({(e.kind, e.source.split(",")[1].strip())
                    for e in r.evidence})
    assert kinds == [
        (PROOF, "row commutative (falsified"),
        (PROOF, "row monotonic_increasing[a] (proven)"),
        (WITNESS, "row monotonic_decreasing[a] (falsified"),
    ]
    assert all(e.source.startswith("engine ") and "shop.py:7" in e.source
               for e in r.evidence)
    order = _on(posed, "character.order")
    (refuted,) = [e for e in r.evidence if e.group_id == order.id]
    assert refuted.likelihood == (0.0, 1.0)


def total_with(amounts: list[float], vat: float) -> float:
    return sum(amounts) * (1 + vat)


def test_a_row_naming_no_parameter_takes_the_one_its_statement_moves():
    posed = pose(total_with)
    r = read_rows(posed, [
        Row("permutation_invariant", "falsified", counterexample="x",
            statement="let g = mathema.f.reverse_seq, "
                      "f(amounts, vat) = f(g(amounts), vat)"),
        Row("scale_equivariant", "proven", "derive",
            statement="let g = mathema.f.scale_seq, let c be [-5.0, 5.0], "
                      "c*f(amounts, vat) = f(g(amounts, c), vat)"),
    ])
    assert [e.group_id for e in r.evidence] == [
        "character.list_order[amounts]"]
    assert r.evidence[0].kind == WITNESS
    assert any("scale_equivariant" in n and "no posed question" in n
               for n in r.notes)


def test_executed_missing_inputs_are_policy_runs_leaving_two_answers():
    posed = pose(add)
    meta = {"mathema.missing": {
        "admitted": {"a": {"absent": False, "missing": ["nan"]}},
        "behaviour": {"a": {"nan": "propagates"}}}}
    r = read_rows(posed, [Row("anything", "holds", meta=meta)])
    (run,) = r.evidence
    assert run.kind == POLICY_RUN
    assert run.group_id == "domain.missing[a]"
    left = {a for a, v in zip(
        (t[0] for t in posed.group(run.group_id).allowed), run.likelihood)
        if v}
    assert left == {"propagates", "mixed"}


def test_a_literal_or_enum_annotation_fixes_a_finite_set():
    r = read_annotations(pick, pose(pick))
    assert r.finite_sets == (("mode", ("'a'", "'b'")),)
    (likeness_of_mode, result) = r.evidence
    assert "declared text, a finite set of 2" in likeness_of_mode.source
    r = read_annotations(width, pose(width))
    assert r.finite_sets == (("size", ("Size.SMALL", "Size.LARGE")),)


def test_every_table_row_names_answers_of_its_question():
    for row in ENGINE_ROWS:
        answers = TYPES[row.stem].answers
        assert set(row.holds) < set(answers), row.row


def test_profile_is_plain_data():
    import json
    posed = pose(half)
    g = _on(posed, "execution.accurate")
    s = score_posed(posed, [Evidence(g.id, DRAWS, draws_indicator(
        g, [("stable",)]), n=3, source="hand", property_id="p")])
    data = profile(s)
    assert json.loads(json.dumps(data)) == data
    assert data["clarity"] == pytest.approx(s.clarity)
    assert sum(a["posed"] for a in data["aspects"].values()) \
        == pytest.approx(s.posed)
    (moved,) = [x for x in data["groups"] if x["evidence"]]
    assert moved["evidence"][0]["n"] == 3
    pooled = profile(pool([s]))
    assert pooled["figure"]["posed"] == pytest.approx(s.posed)


# Engine-backed: the example shop codebase

_SHOP = pathlib.Path(__file__).parent / "fixtures" / "clarity_bits_shop.py"


@functools.lru_cache(maxsize=None)
def _shop():
    spec = importlib.util.spec_from_file_location("clarity_bits_shop", _SHOP)
    module = importlib.util.module_from_spec(spec)
    sys.modules["clarity_bits_shop"] = module
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def _scored(name):
    return score_function(getattr(_shop(), name))


SHOP_NAMES = [f.__name__ for f in _shop().FUNCTIONS]


@pytest.mark.parametrize("name", SHOP_NAMES)
def test_clarity_lies_in_the_unit_interval_for_every_shop_function(name):
    s = _scored(name)
    assert s.posed > 0
    assert -1e-9 <= s.settled <= s.posed + 1e-9
    assert 0.0 <= s.clarity <= 1.0
    summed = _shares_sum(s)
    assert summed.posed == pytest.approx(s.posed)
    assert summed.settled == pytest.approx(s.settled)


def _kinds(s, gid):
    (g,) = [g for g in s.groups if g.id == gid]
    return sorted((e.kind, e.source.split(",")[1].strip())
                  for e in g.evidence)


def test_line_total_reads_examined_effects_declared_likenesses_and_a_policy_run():
    s = _scored("line_total")
    assert _kinds(s, "effects.opening") == [
        (PROOF, "no effect site stated"),
        (PROOF, "row is_state_safe (proven)")]
    assert _kinds(s, "effects.determinism") == [
        (PROOF, "row is_deterministic (proven)")]
    assert _kinds(s, "domain.likeness[qty]") == [
        (DECLARATION, "parameter qty declared number")]
    (run,) = [e for g in s.groups if g.id == "domain.missing[qty]"
              for e in g.evidence]
    assert run.kind == POLICY_RUN and "nan=propagates" in run.source
    direction = [g for g in s.groups
                 if "character.direction[qty]" in g.question_ids]
    assert (WITNESS, "row monotonic_increasing[qty] (falsified")  \
        in [(e.kind, e.source.split(",")[1].strip())
            for g in direction for e in g.evidence]


def test_the_empty_input_is_one_value_so_its_run_settles_the_question():
    sub = _scored("subtotal")
    assert _kinds(sub, "domain.empty[amounts]")[0][0] == GUARD
    avg = _scored("average_line")
    assert _kinds(avg, "domain.empty[amounts]") == [
        (WITNESS, "row is_empty_safe[amounts] (falsified")]


def test_every_member_of_a_literal_run_is_a_guard_on_refusal():
    s = score_function(pick)
    assert _kinds(s, "domain.refuses") == [
        (GUARD, "row is_language_defined[mode] (holds")]
    assert s.finite_sets == (("mode", ("'a'", "'b'")),)


# Effects stated by examining the source


def _opening_left(posed, evidence):
    from mathema.scores.clarity.measure import posterior
    g = _on(posed, "effects.opening")
    post = posterior(g, [e for e in evidence if e.group_id == g.id])
    return {a[0] for a, p in zip(g.allowed, post) if p > 0}


def test_a_stated_write_leaves_only_writes():
    posed = pose(half)
    r = read_effects(posed, {
        "line": "calls print(), which writes to standard output",
        "sites": ["calls print(), which writes to standard output"],
        "writes": ["calls print(), which writes to standard output"]})
    assert [e.kind for e in r.evidence] == [WITNESS]
    assert _opening_left(posed, r.evidence) == {"writes"}
    assert "calls print()" in r.evidence[0].source


def test_a_stated_read_rules_out_nothing_outside():
    posed = pose(half)
    r = read_effects(posed, {"line": "reads os.environ",
                             "sites": ["reads os.environ"], "writes": []})
    assert _opening_left(posed, r.evidence) == {"reads only", "writes"}


_QUIET = {"line": "no side effects", "sites": [], "writes": []}


def test_safe_deterministic_and_no_sites_prove_nothing_outside():
    posed = pose(half)
    rows = [Row("is_state_safe", "proven", "examine"),
            Row("is_deterministic", "proven", "examine")]
    r = read_effects(posed, _QUIET, rows=rows)
    assert [e.kind for e in r.evidence] == [PROOF]
    assert _opening_left(posed, r.evidence) == {"nothing outside"}


def test_nothing_outside_needs_all_three_proven():
    posed = pose(half)
    for rows in ([Row("is_state_safe", "proven", "examine")],
                 [Row("is_state_safe", "proven", "examine"),
                  Row("is_deterministic", "holds", "probe", n=50)],
                 [Row("is_state_safe", "unknown", "examine"),
                  Row("is_deterministic", "proven", "examine")]):
        assert read_effects(posed, _QUIET, rows=rows).evidence == ()
    rows = [Row("is_state_safe", "proven", "examine"),
            Row("is_deterministic", "proven", "examine")]
    stated = {"line": "reads os.environ", "sites": ["reads os.environ"],
              "writes": []}
    assert _opening_left(posed, read_effects(posed, stated, rows=rows)
                         .evidence) == {"reads only", "writes"}
    assert read_effects(posed, None, rows=rows).evidence == ()


def test_no_side_effects_stated_gives_nothing():
    posed = pose(half)
    for said in ({"line": "no side effects", "sites": [], "writes": []},
                 {"line": "no side effects with default values",
                  "sites": [], "writes": []}, None):
        assert read_effects(posed, said).evidence == ()


_EFFECTS = (pathlib.Path(__file__).parent / "fixtures"
            / "clarity_bits_effects.py")


@functools.lru_cache(maxsize=None)
def _effects_module():
    spec = importlib.util.spec_from_file_location("clarity_bits_effects",
                                                  _EFFECTS)
    module = importlib.util.module_from_spec(spec)
    sys.modules["clarity_bits_effects"] = module
    spec.loader.exec_module(module)
    return module


def _opening_posterior(name):
    s = score_function(getattr(_effects_module(), name))
    (g,) = [g for g in s.groups if g.id == "effects.opening"]
    from mathema.scores.clarity.measure import posterior
    posed = pose(getattr(_effects_module(), name))
    post = posterior(posed.group("effects.opening"), g.evidence)
    return dict(zip((a[0] for a in posed.group("effects.opening").allowed),
                    post))


def test_pure_and_constant_reading_functions_settle_nothing_outside():
    for name in ("pure", "reads_constant"):
        assert _opening_posterior(name) == pytest.approx(
            {"nothing outside": 1.0, "reads only": 0.0, "writes": 0.0})


def test_reading_the_environment_settles_reads_only():
    assert _opening_posterior("reads_env") == pytest.approx(
        {"nothing outside": 0.0, "reads only": 1.0, "writes": 0.0})


def test_appending_to_a_module_list_or_printing_settles_writes():
    for name in ("appends", "prints"):
        assert _opening_posterior(name) == pytest.approx(
            {"nothing outside": 0.0, "reads only": 0.0, "writes": 1.0})


# Derived or claimable


def test_a_likeness_from_a_proven_guard_is_derived_and_a_check_is_a_claim():
    posed = pose(third)
    likeness = _on(posed, "mapping.result_likeness")
    acc = _on(posed, "execution.accurate")
    guard = Evidence(likeness.id, GUARD,
                     proof_likelihood(likeness, [("number",)]),
                     source="engine derive, row excluded_outside_domain")
    proof = Evidence(acc.id, PROOF, proof_likelihood(acc, [("stable",)]),
                     source="engine derive, row is_numerically_stable")
    declared = Evidence(likeness.id, DECLARATION,
                        declaration_likelihood(likeness, ("number",)),
                        source="annotation, result declared number")
    assert origin(guard) == DERIVED
    assert origin(proof) == CLAIM
    assert origin(declared) == CLAIM
    data = profile(score_posed(posed, [guard, proof]))
    by = {g["id"]: g for g in data["groups"]}
    assert by["mapping.result_likeness"]["settled_by"] == [DERIVED]
    assert by["execution.accurate"]["settled_by"] == [CLAIM]
    assert by["mapping.no_value"]["settled_by"] == []
    assert by["execution.accurate"]["evidence"][0]["origin"] == CLAIM


# Held rows that moved nothing


def _unmoved_score(rows):
    posed = pose(add)
    reading = read_rows(posed, rows)
    return score_posed(posed, reading), unmoved(score_posed(posed, reading),
                                                rows)


def test_unmoved_rows_each_get_one_reason():
    rows = [
        Row("associative", "proven", "derive"),
        Row("is_numerically_stable", "holds", "probe:algorithmic", n=32),
        Row("commutative", "proven", "derive"),
        Row("commutative", "proven", "examine"),
        Row("monotonic_increasing[a]", "proven", "derive"),
        Row("affine[b]", "proven", "derive"),
        Row("is_deterministic", "proven", "examine"),
    ]
    _, out = _unmoved_score(rows)
    reasons = {(u.row, u.reason) for u in out}
    assert ("associative", "not asked") in reasons
    assert ("is_numerically_stable", "points only") in reasons
    assert ("affine[b]", "under an open likeness") in reasons
    (form,) = [u for u in out if u.row == "affine[b]"]
    assert form.weight == pytest.approx(1 / 36)
    (mono,) = [u for u in out if u.row == "monotonic_increasing[a]"]
    assert mono.reason == "under an open likeness"
    assert mono.weight == pytest.approx(1 / 6)
    assert not any(u.row == "commutative" for u in out)


def test_a_row_saying_what_another_already_settled_is_already_settled():
    posed = pose(add)
    rows = [Row("commutative", "proven", "derive"),
            Row("commutative_twin", "proven", "derive")]
    reading = read_rows(posed, rows[:1])
    g = _on(posed, "character.order")
    twin = Evidence(g.id, PROOF, proof_likelihood(g, [("does not matter",)]),
                    source="engine derive, row commutative_twin (proven)")
    s = score_posed(posed, reading.evidence + (twin,))
    (u,) = [u for u in unmoved(s, rows) if u.row == "commutative_twin"]
    assert u.reason == "already settled"


def test_a_row_moving_less_than_a_hundredth_of_a_bit_is_nearly_settled():
    posed = pose(half)
    g = _on(posed, "execution.accurate")
    big = Evidence(g.id, DRAWS, draws_indicator(g, [("stable",)]), n=100000,
                   source="engine probe, row a (holds", property_id="a")
    small = Evidence(g.id, PROOF, (1.0, 0.999),
                     source="engine probe, row b (holds", property_id="b")
    s = score_posed(posed, [big, small])
    (u,) = [u for u in unmoved(s, [Row("b", "holds")]) if u.row == "b"]
    assert u.reason == "nearly settled"
    assert u.moved < 0.01


def test_a_row_about_a_question_its_parent_rules_out_is_not_asked():
    posed = pose(half)
    rows = [Row("is_state_safe", "proven", "examine"),
            Row("is_deterministic", "proven", "examine")]
    r = read_rows(posed, rows) + read_effects(posed, _QUIET, rows=rows)
    s = score_posed(posed, r)
    (u,) = [u for u in unmoved(s, rows) if u.row == "is_deterministic"]
    assert u.reason == "not asked"
    assert u.weight == 0.0


# Six likenesses: flag among them


def switch(on: bool) -> float:
    return 1.0 if on else 0.0


def maybe_switch(on: bool | None) -> float:
    return 1.0 if on else 0.0


def test_six_likenesses_with_flag():
    from mathema.scores.clarity.types import Rules
    assert Rules().likenesses == ("number", "flag", "text", "sequence",
                                  "mapping", "other")


def test_a_bool_annotation_declares_a_flag_with_its_finite_set():
    r = read_annotations(switch, pose(switch))
    assert r.finite_sets == (("on", ("True", "False")),)
    assert "parameter on declared flag" in r.evidence[0].source
    r = read_annotations(maybe_switch, pose(maybe_switch))
    assert r.finite_sets == (("on", ("True", "False", "None")),)
    assert "parameter on declared flag" in r.evidence[0].source


def test_under_flag_only_the_absent_policy_is_posed_per_parameter():
    posed = pose(switch)
    flag = {"domain.likeness[on]": "flag"}
    per_parameter = {q for gid in posed.posed_under(flag)
                     for q in posed.group(gid).question_ids
                     if q.endswith("[on]")}
    assert per_parameter == {"domain.likeness[on]", "domain.absent[on]"}


def test_a_declared_likeness_leaves_2_161_of_2_585_bits():
    posed = pose(third)
    g = _on(posed, "mapping.result_likeness")
    ev = [Evidence(g.id, DECLARATION, declaration_likelihood(g, ("number",)),
                   source="hand")]
    s = score_posed(posed, ev)
    (r,) = [x for x in s.groups if x.id == "mapping.result_likeness"]
    assert r.figure.posed == pytest.approx(math.log2(6))
    assert r.figure.open == pytest.approx(1 + math.log2(5) / 2)
    assert r.figure.open == pytest.approx(2.161, abs=5e-4)
    assert r.figure.settled / r.figure.posed == pytest.approx(0.164,
                                                              abs=5e-4)
    weights = {x.id: x.weight for x in s.groups}
    assert weights["mapping.bounded_below"] == pytest.approx(1 / 2)


def test_uniform_likeness_weights_are_one_sixth_and_one_thirty_sixth():
    s = score_posed(pose(add), ())
    weights = {g.id: g.weight for g in s.groups}
    assert weights["execution.representable[a]"] == pytest.approx(1 / 6)
    assert weights["mapping.form[a]"] == pytest.approx(1 / 36)


# The likeness guard


def test_a_proven_likeness_guard_is_a_derived_proof_of_the_declared_likeness():
    posed = pose(add)
    r = read_rows(posed, [Row("excluded_outside_likeness[a]", "proven",
                              "derive")], likenesses={"a": "number"})
    (g,) = r.evidence
    assert g.kind == GUARD and g.group_id == "domain.likeness[a]"
    group = posed.group("domain.likeness[a]")
    assert dict(zip((t[0] for t in group.allowed), g.likelihood)) == {
        "number": 1.0, "flag": 0.0, "text": 0.0, "sequence": 0.0,
        "mapping": 0.0, "other": 0.0}
    assert origin(g) == DERIVED
    data = profile(score_posed(posed, r))
    (row,) = [x for x in data["groups"] if x["id"] == "domain.likeness[a]"]
    assert row["settled_by"] == [DERIVED]


def test_a_likeness_guard_needs_a_proof_and_a_declared_likeness():
    posed = pose(add)
    assert read_rows(posed, [Row("excluded_outside_likeness[a]", "proven",
                                 "derive")]).evidence == ()
    for verdict in ("holds", "falsified", "unknown"):
        r = read_rows(posed, [Row("excluded_outside_likeness[a]", verdict,
                                  "probe", n=50, counterexample="a = 'x'")],
                      likenesses={"a": "number"})
        assert r.evidence == ()


# Mapping per region


def band(x: float) -> float:
    if x < 0.0:
        return 0.0
    return x


def greet(name: str) -> str:
    if name == "":
        return "nobody"
    return name


def run_down(n: float) -> float:
    # never ends for n >= 2**53, where n - 1 == n
    while n > 0:
        n -= 1
    return n


def _two(w1=0.5, w2=0.5):
    from mathema.scores.clarity.measure import with_remainder
    from mathema.scores.clarity.types import Region
    return with_remainder([Region("r1", w1), Region("r2", w2)])


def _bound_evidence(posed, region=None, kind=WITNESS):
    g = posed.group("mapping.bounded_below")
    lik = (witness_likelihood(g, [("yes",)]) if kind == WITNESS
           else proof_likelihood(g, [("yes",)]))
    return Evidence(g.id, kind, lik, region=region,
                    source="engine probe, row bounded_lower (falsified, "
                           "witness)" if kind == WITNESS else
                    "engine derive, row bounded_lower (proven)")


def _settled_bounds(s):
    (g,) = [g for g in s.groups if g.id == "mapping.bounded_below"]
    return g


def test_a_located_witness_reaches_only_its_region():
    posed = pose(band, single_region=False)
    s = score_posed(posed, [_bound_evidence(posed, "r2")],
                    regions=_two(0.25, 0.75))
    g = _settled_bounds(s)
    assert g.regional
    assert g.figure.posed == pytest.approx(1.0)
    assert g.figure.open == pytest.approx(0.25)
    assert sum(r.weight for r in s.regions) == pytest.approx(1.0)


def test_a_domain_proof_reaches_every_region_and_an_unlocated_witness_none():
    posed = pose(band, single_region=False)
    proof = _bound_evidence(posed, kind=PROOF)
    s = score_posed(posed, [proof], regions=_two())
    assert _settled_bounds(s).figure.open == pytest.approx(0.0)
    s = score_posed(posed, [_bound_evidence(posed)], regions=_two())
    assert _settled_bounds(s).figure.open == pytest.approx(1.0)
    assert any("not located" in n for n in s.notes)


def test_unlocated_draws_reach_no_region():
    posed = pose(band, single_region=False)
    g = posed.group("mapping.bounded_below")
    draws = Evidence(g.id, DRAWS, draws_indicator(g, [("yes",)]), n=100,
                     source="engine probe, row bounded_lower (holds",
                     property_id="bounded_lower")
    s = score_posed(posed, [draws], regions=_two())
    assert _settled_bounds(s).figure.open == pytest.approx(1.0)


def test_splitting_a_region_with_the_same_answers_changes_nothing():
    from mathema.scores.clarity.measure import with_remainder
    from mathema.scores.clarity.types import Region
    posed = pose(band, single_region=False)
    whole = score_posed(posed, [_bound_evidence(posed, "r1")],
                        regions=_two(0.4, 0.6))
    split = score_posed(
        posed, [_bound_evidence(posed, "r1a"), _bound_evidence(posed, "r1b")],
        regions=with_remainder([Region("r1a", 0.1), Region("r1b", 0.3),
                                Region("r2", 0.6)]))
    assert split.figure.posed == pytest.approx(whole.figure.posed)
    assert split.figure.open == pytest.approx(whole.figure.open)
    shares = {a: f.settled for a, f in split.aspects}
    assert sum(shares.values()) == pytest.approx(split.settled)


def test_a_two_band_function_scores_mapping_per_region():
    s = score_function(band)
    returning = [r for r in s.regions if r.id != "remainder"]
    assert len(returning) == 2
    assert sum(r.weight for r in s.regions) == pytest.approx(1.0)
    regional = {g.id for g in s.groups if g.regional}
    assert {"mapping.bounded_below", "mapping.bounded_above",
            "mapping.no_value", "mapping.form[x]"} <= regional
    assert not any(g.regional for g in s.groups
                   if g.id.startswith(("domain.", "character.")))


def test_a_function_branching_on_text_stays_whole():
    s = score_function(greet)
    assert s.regions == ()
    assert any("whole function" in n and "name" in n for n in s.notes)


def test_a_loop_function_is_all_remainder_and_stays_whole():
    s = score_function(run_down, check_seconds=5)
    assert s.regions == ()
    assert any("whole function" in n and "remainder" in n for n in s.notes)



# Effects reachable only away from the defaults


def test_effects_away_from_the_defaults_prove_nothing_about_nothing_outside():
    posed = pose(half)
    rows = [Row("is_state_safe", "proven", "examine"),
            Row("is_deterministic", "proven", "examine")]
    said = {"line": "no side effects with default values", "sites": [],
            "writes": []}
    assert read_effects(posed, said, rows=rows).evidence == ()


@pytest.mark.parametrize("name", ["prints_when_asked",
                                  "reads_env_when_asked",
                                  "appends_when_asked"])
def test_a_flagged_effect_never_settles_nothing_outside(name):
    s = score_function(getattr(_effects_module(), name))
    (g,) = [g for g in s.groups if g.id == "effects.opening"]
    assert not any("no effect site stated" in e.source for e in g.evidence)
    assert _opening_posterior(name)["nothing outside"] < 1.0



def test_a_check_that_does_not_finish_is_cut_at_its_cap():
    import time
    started = time.monotonic()
    s = score_function(run_down, check_seconds=3)
    assert time.monotonic() - started < 30
    assert any("did not finish within 3 s" in n for n in s.notes)
    assert all(e.source.startswith("annotation") for g in s.groups
               for e in g.evidence)



# A record that covers default arguments only


_DEFAULTS_ONLY = "no side effects with default values"


def test_effects_rows_on_defaults_only_say_nothing_and_are_noted():
    posed = pose(half)
    rows = [Row("is_state_safe", "proven", "examine"),
            Row("is_deterministic", "proven", "examine")]
    r = read_rows(posed, rows, effects_line=_DEFAULTS_ONLY)
    assert [e for e in r.evidence if e.group_id in
            ("effects.opening", "effects.determinism")] == []
    assert any("default arguments only" in n for n in r.notes)
    r = read_rows(posed, rows, effects_line="no side effects")
    assert {e.group_id for e in r.evidence} == {"effects.opening",
                                                "effects.determinism"}


def test_a_falsified_determinism_row_still_counts_on_defaults_only():
    posed = pose(half)
    rows = [Row("is_deterministic", "falsified", "examine",
                counterexample="f reads os.environ")]
    r = read_rows(posed, rows, effects_line=_DEFAULTS_ONLY)
    assert [e.kind for e in r.evidence] == [WITNESS]


@pytest.mark.parametrize("name", ["prints_when_asked",
                                  "reads_env_when_asked",
                                  "appends_when_asked"])
def test_a_flagged_effect_leaves_the_opening_at_its_prior(name):
    assert _opening_posterior(name) == pytest.approx(
        {"nothing outside": 1 / 3, "reads only": 1 / 3, "writes": 1 / 3})


# The likeness guard's admitted set


def test_a_guard_admitting_one_likeness_settles_it():
    posed = pose(add)
    row = Row("excluded_outside_likeness[a]", "proven", "derive",
              meta={"mathema.likeness": {"admits": ["number"]}})
    (g,) = read_rows(posed, [row], likenesses={"a": "number"}).evidence
    left = {t[0] for t, v in zip(posed.group(g.group_id).allowed,
                                 g.likelihood) if v}
    assert left == {"number"}


def test_a_guard_admitting_two_likenesses_leaves_two_answers():
    posed = pose(add)
    row = Row("excluded_outside_likeness[a]", "proven", "derive",
              meta={"mathema.likeness": {"admits": ["number", "sequence"]}})
    r = read_rows(posed, [row], likenesses={"a": "number"})
    (g,) = r.evidence
    left = {t[0] for t, v in zip(posed.group(g.group_id).allowed,
                                 g.likelihood) if v}
    assert left == {"number", "sequence"}
    s = score_posed(posed, r)
    (kind,) = [x for x in s.groups if x.id == "domain.likeness[a]"]
    assert kind.figure.open == pytest.approx(1.0)


def test_a_guard_with_no_admitted_set_falls_back_to_the_declared_likeness():
    posed = pose(add)
    row = Row("excluded_outside_likeness[a]", "proven", "derive")
    (g,) = read_rows(posed, [row], likenesses={"a": "text"}).evidence
    left = {t[0] for t, v in zip(posed.group(g.group_id).allowed,
                                 g.likelihood) if v}
    assert left == {"text"}
