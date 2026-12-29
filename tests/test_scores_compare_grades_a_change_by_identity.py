# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""How compare reads a change from two measurements: every function is
new, removed, moved, edited, affected, claims changed or untouched by
its form, what it depends on and its claims; claims a change made block
fail; clarity of an edited function is reported against the base; each
score is compared only when both sides measured it under the same
definition and settings, and reported; floors and a goal are reported.
No score changes the exit code."""
from __future__ import annotations

import json

import pytest

from mathema.scores.compare import Policy, classify, compare
from mathema.scores.measurement import Settings
from tests._scores_measurements import (
    calls,
    claim,
    measurement,
    reads,
    regressed,
    retired,
    row,
)

A, B, C, D = ("py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb", "py:cccccccccccc",
              "py:dddddddddddd")


def _compare(base, head, policy=Policy()):
    return compare(base, head, policy, base_tree=base.identity.tree)


# --- classification ------------------------------------------------------


def test_every_function_is_classified_by_its_form_and_what_it_depends_on():
    base = measurement({
        "m.same": row(A),
        "m.edited": row(B),
        "m.gone": row(C),
        "m.caller": row(A, depends=[calls("m.edited", B)]),
        "m.reader": row(D, depends=[reads("K", 1)]),
    })
    head = measurement({
        "m.same": row(A),
        "m.edited": row(C),
        "m.fresh": row("py:eeeeeeeeeeee"),
        "m.caller": row(A, depends=[calls("m.edited", C)]),
        "m.reader": row(D, depends=[reads("K", 1)]),
    })
    kinds = {k: c.kind for k, c in classify(base, head).items()}
    assert kinds == {"m.same": "untouched", "m.edited": "edited", "m.gone": "removed",
                     "m.fresh": "new", "m.caller": "affected", "m.reader": "untouched"}


def test_a_moved_function_is_neither_removed_nor_new():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")])})
    head = measurement({"pkg.util.f": row(A, claims=[claim("c", "proven")])})
    got = classify(base, head)
    assert set(got) == {"pkg.util.f"}
    assert (got["pkg.util.f"].kind, got["pkg.util.f"].base_key) == ("moved", "m.f")
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.key, r.kind, r.base_key) == ("pkg.util.f", "moved", "m.f")
    assert v.exit == 0


def test_a_moved_function_keeps_its_base_claims_so_only_a_new_block_fails():
    base = measurement({"m.f": row(A, claims=[claim("c", "unknown")])})
    head = measurement({"n.f": row(A, claims=[claim("c", "unknown"),
                                               claim("d", "falsified")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert [(c.name, c.grade, c.fails) for c in r.claims] == [
        ("d", "newly falsified", True)]
    assert v.debt.carried == 1 and v.exit == 1


def test_two_functions_of_one_form_moving_at_once_are_not_paired_by_guess():
    base = measurement({"m.f": row(A), "m.g": row(A)})
    head = measurement({"n.f": row(A), "n.g": row(A)})
    kinds = {k: c.kind for k, c in classify(base, head).items()}
    assert kinds == {"m.f": "removed", "m.g": "removed", "n.f": "new", "n.g": "new"}


def test_a_form_with_an_old_unnamespaced_spelling_is_the_same_form():
    base = measurement({"m.f": row("aaaaaaaaaaaa")})
    head = measurement({"m.f": row(A)})
    assert classify(base, head)["m.f"].kind == "untouched"


def test_an_affected_function_names_each_dependency_that_differs():
    base = measurement({"m.f": row(A, depends=[calls("m.g", B), reads("K", 1)])})
    head = measurement({"m.f": row(A, depends=[calls("m.g", C), reads("K", [1, 2]),
                                               reads("J", 0)])})
    r = classify(base, head)["m.f"]
    assert r.kind == "affected"
    assert r.reasons == ("m.g changed form",
                         "constant K changed from 1 to [1, 2]",
                         "now depends on constant J")


# --- refusal -------------------------------------------------------------


def test_a_not_current_function_the_change_did_not_touch_does_not_stop_the_comparison():
    base = measurement({"m.f": row(A), "m.g": row(B)})
    head = measurement({"m.f": row(A, state="not current", why=["engine"]),
                        "m.g": row(C)})
    v = _compare(base, head)
    assert v.exit == 0


def test_every_function_compare_would_grade_and_is_not_current_is_named_at_once():
    base = measurement({"m.f": row(A), "m.g": row(B)})
    head = measurement({"m.f": row(C, state="not current", why=["code", "claims"]),
                        "m.g": row(D, state="could not import", reason="SyntaxError: x"),
                        "m.h": row(A, state="not current", why=["code"])})
    v = _compare(base, head)
    assert (v.result, v.exit) == ("could not run", 2)
    assert [r.split(" ")[0] for r in v.reasons] == ["m.f", "m.h"]


CRASH = ("m.f: internal error while verifying it: TypeError: replace() should be "
         "called on dataclass instances; its record was left exactly as it was")


@pytest.mark.parametrize("state", ["not current", "unrecorded"])
def test_a_graded_function_verify_failed_on_is_named_as_such_and_refused(state):
    base = measurement({"m.f": row(A), "m.g": row(B)})
    head = measurement({"m.f": row(C, state=state, why=["code"], verify_failed=CRASH),
                        "m.g": row(D, state="not current", why=["code"])})
    v = _compare(base, head)
    assert (v.result, v.exit) == ("could not run", 2)
    failed, stale = v.reasons
    assert failed.startswith("m.f: verify failed here: ")
    assert CRASH in failed
    assert "verify failed here" not in stale and stale.startswith("m.g is not current")


def test_an_untouched_function_verify_failed_on_does_not_stop_the_comparison():
    base = measurement({"m.f": row(A), "m.g": row(B)})
    head = measurement({"m.f": row(A, state="not current", verify_failed=CRASH),
                        "m.g": row(B)})
    assert _compare(base, head).exit == 0


def test_a_function_that_could_not_import_is_a_finding_and_its_claims_are_not_read():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")])})
    head = measurement({"m.f": row(A, depends=[reads("K", 2)], state="could not import",
                                   reason="ImportError: cannot import name 'k'",
                                   claims=[claim("c", "falsified")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.fails, r.claims, r.clarity) == ("affected", True, (), None)
    assert v.reasons == ("m.f could not import: ImportError: cannot import name 'k'",)


def test_a_function_that_could_not_import_and_the_change_did_not_touch_is_not_a_finding():
    base = measurement({"m.f": row(A)})
    head = measurement({"m.f": row(A, state="could not import", reason="ImportError: x")})
    assert _compare(base, head).exit == 0


# --- claims --------------------------------------------------------------


def test_a_claim_already_blocking_the_same_way_on_the_base_is_carried_not_failed():
    base = measurement({"m.f": row(A, claims=[claim("c", "falsified")])})
    head = measurement({"m.f": row(B, claims=[claim("c", "falsified")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert r.claims == () and v.debt.carried == 1 and v.exit == 0


def test_a_refutation_nothing_reproduced_blocks_as_an_unknown_and_says_so():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")])})
    head = measurement({"m.f": row(B, claims=[claim("c", "unknown",
                                                    refutation="not reproduced")])})
    v = _compare(base, head)
    (r,) = v.functions
    (c,) = r.claims
    assert (c.grade, c.refutation, c.fails) == ("new unknown, refutation not reproduced",
                                                "not reproduced", True)


def test_an_accepted_risk_and_a_suggestion_never_block():
    base = measurement({"m.f": row(A)})
    head = measurement({"m.f": row(B, claims=[claim("a", "accepted risk"),
                                               claim("s", "suggestion")])})
    assert _compare(base, head).exit == 0


def test_a_new_failing_transition_blocks_and_a_warning_one_does_not():
    base = measurement({"m.f": row(A, claims=[claim("p", "proven"),
                                               claim("q", "proven")])})
    head = measurement({"m.f": row(B, claims=[
        claim("p", "holds", transitions=[regressed("proven", "holds", action="warn")]),
        claim("q", "holds", transitions=[regressed("proven", "holds", action="fail")])])})
    v = _compare(base, head)
    (r,) = v.functions
    assert [(c.name, c.fails) for c in r.claims] == [("q", True)]


def test_a_blocking_claim_on_a_new_function_fails():
    base = measurement({})
    head = measurement({"m.f": row(A, claims=[claim("c", "falsified",
                                                    refutation="corroborated")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert r.kind == "new" and [c.grade for c in r.claims] == ["newly falsified"]
    assert v.exit == 1


def test_claims_on_untouched_functions_are_debt_that_does_not_block():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven"), claim("u", "proven")])})
    head = measurement({"m.f": row(A, claims=[
        claim("c", "falsified", transitions=[regressed("proven", "falsified")]),
        claim("u", "unknown")])})
    v = _compare(base, head)
    assert v.exit == 0 and v.functions == ()
    d = v.debt
    assert (d.untouched_falsified, d.untouched_unknown, d.untouched_transitions,
            d.untouched_newly_blocking) == (1, 1, 1, 2)


# --- claims changed --------------------------------------------------------


def test_a_claim_added_or_restated_on_unchanged_code_is_graded_like_an_edit():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven", statement="f(x) >= 0")])})
    head = measurement({"m.f": row(A, claims=[
        claim("c", "falsified", statement="f(x) > 0"),
        claim("d", "unknown", statement="f(0) == 0")])})
    assert classify(base, head)["m.f"].kind == "claims changed"
    v = _compare(base, head)
    (r,) = v.functions
    assert r.kind == "claims changed"
    assert [(c.name, c.base, c.grade, c.fails) for c in r.claims] == [
        ("c", None, "newly falsified", True), ("d", None, "new unknown", True)]
    assert (v.result, v.exit) == ("fails", 1)


def test_a_claim_removed_from_unchanged_code_without_a_retirement_fails():
    base = measurement({"m.f": row(A, claims=[claim("c", "falsified"), claim("d", "proven")])})
    head = measurement({"m.f": row(A, claims=[claim("d", "proven")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.claims, r.claims_removed, r.fails) == ("claims changed", (), ("c",), True)
    assert (v.result, v.exit) == ("fails", 1)
    assert any(s.startswith("m.f: claim c removed") for s in v.reasons)


@pytest.mark.parametrize("section", ["historical", "superseded", "discoveries"])
def test_a_claim_removed_and_retired_by_an_acceptance_passes(section):
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")])})
    head = measurement({"m.f": row(A, retirements=[retired(section, "c")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.claims_removed, r.retirements_dropped) == ("claims changed", (), ())
    assert (v.result, v.exit) == ("passes", 0)


def test_a_retirement_row_no_acceptance_wrote_retires_nothing():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")])})
    head = measurement({"m.f": row(A, retirements=[
        retired("historical", "c", accepted=False)])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.claims_removed, v.exit) == (("c",), 1)


def test_a_retirement_row_the_base_already_had_does_not_retire_a_claim_removed_now():
    earlier = retired("superseded", "c")
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")], retirements=[earlier])})
    head = measurement({"m.f": row(A, retirements=[earlier])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.claims_removed, v.exit) == (("c",), 1)


def test_a_retirement_row_dropped_from_the_head_is_a_claims_change_that_fails():
    base = measurement({"m.f": row(A, claims=[claim("d", "proven")],
                                   retirements=[retired("historical", "c"),
                                                retired("discoveries", "e")])})
    head = measurement({"m.f": row(A, claims=[claim("d", "proven")],
                                   retirements=[retired("discoveries", "e")])})
    assert classify(base, head)["m.f"].kind == "claims changed"
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.claims_removed, r.retirements_dropped, r.fails) == (
        "claims changed", (), ("historical:c",), True)
    assert (v.result, v.exit) == ("fails", 1)
    assert any(s.startswith("m.f: retirement row historical:c dropped") for s in v.reasons)


def test_a_retirement_row_added_with_the_claims_unchanged_passes():
    base = measurement({"m.f": row(A, claims=[claim("d", "proven")])})
    head = measurement({"m.f": row(A, claims=[claim("d", "proven")],
                                   retirements=[retired("historical", "c")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.fails, v.exit) == ("claims changed", False, 0)


def test_a_claim_removed_from_an_edited_or_moved_function_fails_too():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")]),
                        "m.g": row(B, claims=[claim("k", "proven")])})
    head = measurement({"m.f": row(C), "n.g": row(B)})
    v = _compare(base, head)
    got = {r.key: (r.kind, r.claims_removed) for r in v.functions}
    assert got == {"m.f": ("edited", ("c",)), "n.g": ("moved", ("k",))}
    assert v.exit == 1


def test_a_removed_function_takes_its_claims_with_it_and_is_not_a_finding():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")],
                                   retirements=[retired("historical", "b")])})
    head = measurement({})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.claims_removed, r.retirements_dropped, r.fails) == (
        "removed", (), (), False)
    assert v.exit == 0


def test_a_claim_removed_from_an_affected_function_fails_unless_an_acceptance_retires_it():
    base = measurement({"m.f": row(A, depends=[reads("K", 1)],
                                   claims=[claim("c", "proven"), claim("d", "proven")])})
    gone = measurement({"m.f": row(A, depends=[reads("K", 2)],
                                   claims=[claim("d", "proven")])})
    v = _compare(base, gone)
    (r,) = v.functions
    assert (r.kind, r.claims_removed, v.exit) == ("affected", ("c",), 1)
    retired_now = measurement({"m.f": row(A, depends=[reads("K", 2)],
                                          claims=[claim("d", "proven")],
                                          retirements=[retired("historical", "c")])})
    v = _compare(base, retired_now)
    (r,) = v.functions
    assert (r.kind, r.claims_removed, v.exit) == ("affected", (), 0)


def test_a_moved_function_keeps_its_claims_under_its_new_key_and_removes_none():
    claims = [claim("c", "proven"), claim("d", "unknown")]
    base = measurement({"m.f": row(A, claims=claims)})
    head = measurement({"pkg.util.f": row(A, claims=claims)})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.key, r.kind, r.base_key) == ("pkg.util.f", "moved", "m.f")
    assert (r.claims_removed, r.retirements_dropped, r.claims) == ((), (), ())
    assert v.debt.carried == 1
    assert (v.result, v.exit, v.reasons) == ("passes", 0, ())


def test_a_deleted_function_is_listed_with_its_claim_count_and_does_not_fail():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven"),
                                              claim("d", "falsified")]),
                        "m.g": row(B),
                        "m.h": row(C)})
    head = measurement({"m.h": row(C)})
    v = _compare(base, head)
    got = {r.key: (r.kind, r.claim_count, r.fails) for r in v.functions}
    assert got == {"m.f": ("removed", 2, False), "m.g": ("removed", 0, False)}
    assert (v.result, v.exit, v.reasons) == ("passes", 0, ())
    doc = json.loads(json.dumps(v.to_dict()))
    assert {f["key"]: f["claim_count"] for f in doc["functions"]} == {"m.f": 2, "m.g": 0}


def test_a_verdict_that_moved_under_an_unchanged_claim_and_unchanged_code_is_debt():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven"), claim("d", "proven")])})
    head = measurement({"m.f": row(A, claims=[
        claim("c", "falsified", transitions=[regressed("proven", "falsified")]),
        claim("d", "proven"), claim("e", "proven")])})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.kind, r.claims, v.exit) == ("claims changed", (), 0)
    assert (v.debt.untouched_falsified, v.debt.untouched_newly_blocking) == (1, 1)


# --- clarity -------------------------------------------------------------


def test_lower_clarity_on_an_edited_function_is_reported_and_never_fails():
    base = measurement({"m.f": row(A, clarity=0.5)})
    head = measurement({"m.f": row(B, clarity=0.4)})
    v = _compare(base, head)
    (r,) = v.functions
    assert (r.clarity.base, r.clarity.head, r.clarity.grade) == (0.5, 0.4, "lower")
    assert r.clarity.difference == pytest.approx(-0.1)
    assert (r.fails, v.exit) == (False, 0)


@pytest.mark.parametrize("base_row, head_row, grade", [
    (row(A, clarity=0.5), row(B, clarity=0.5), "same"),
    (row(A, clarity=0.5), row(B, clarity=0.6), "higher"),
    (row(A, clarity=0.5), row(B, clarity=None, clarity_state="not measured"),
     "not measured on the head"),
    (row(A, clarity=None, clarity_state="not measured"), row(B, clarity=0.1),
     "not measured on the base"),
])
def test_clarity_is_graded_only_where_both_sides_measured_it(base_row, head_row, grade):
    v = _compare(measurement({"m.f": base_row}), measurement({"m.f": head_row}))
    assert v.functions[0].clarity.grade == grade and v.exit == 0


def test_clarity_under_a_changed_definition_is_not_compared_per_function():
    base = measurement({"m.f": row(A, clarity=0.5)})
    head = measurement({"m.f": row(B, clarity=0.1)}, definitions={"clarity": "2"})
    v = _compare(base, head)
    assert v.functions[0].clarity.grade == "definition changed, not compared"
    assert v.exit == 0


def test_a_new_function_s_clarity_is_reported_without_a_grade_against_the_base():
    v = _compare(measurement({}), measurement({"m.f": row(A, clarity=0.3)}))
    c = v.functions[0].clarity
    assert (c.base, c.head, c.grade) == (None, 0.3, "new function")


# --- scores --------------------------------------------------------------


def test_a_definition_change_leaves_that_score_and_overall_not_compared_only():
    base = measurement({}, scores={"intent": 0.5, "overall": 0.3})
    head = measurement({}, definitions={"intent": "2"},
                       scores={"intent": 0.2, "overall": 0.1})
    v = _compare(base, head)
    assert v.not_compared == ("intent", "overall")
    assert v.scores["intent"].why == "definition changed (1 on the base, 2 on the head)"
    assert v.scores["overall"].why == "an input's definition or settings changed: intent"
    assert v.scores["coverage"].compared and v.scores["clarity"].compared
    assert v.exit == 0


def test_changed_settings_leave_that_score_not_compared_only():
    base = measurement({})
    head = measurement({}, settings={"intent": Settings({"function budget": 40})},
                       scores={"overall": 0.1})
    v = _compare(base, head)
    assert v.not_compared == ("intent", "overall")
    assert v.scores["intent"].why == (
        "settings changed (defaults on the base, function budget: 40 on the head)")
    assert v.exit == 0


def test_a_score_whose_definition_or_settings_differ_asks_for_the_base_re_scored():
    base = measurement({}, settings={"intent": Settings({"function budget": 40})})
    head = measurement({}, definitions={"clarity": "2"})
    v = _compare(base, head)
    assert v.rescore == ("intent", "clarity")
    doc = v.to_dict()
    assert doc["rescore"] == {
        name: "base needs re-scoring under the head's definition"
        for name in ("intent", "clarity")}


def test_a_base_re_scored_under_the_head_s_definitions_compares_normally():
    head = measurement({"m.f": row(B, clarity=0.4)}, definitions={"intent": "2"},
                       scores={"intent": 0.4, "overall": 0.15})
    before = measurement({"m.f": row(A, clarity=0.5)}, scores={"intent": 0.5})
    assert _compare(before, head).rescore == ("intent",)
    rescored = measurement({"m.f": row(A, clarity=0.5)}, definitions={"intent": "2"},
                           scores={"intent": 0.45, "overall": 0.18})
    v = _compare(rescored, head)
    assert (v.rescore, v.not_compared, v.exit) == ((), (), 0)
    assert v.scores["intent"].grade == "lower"
    assert v.scores["intent"].difference == pytest.approx(-0.05)
    assert v.scores["overall"].grade == "lower"


def test_overall_falling_below_the_base_is_reported_and_does_not_fail():
    base = measurement({}, scores={"overall": 0.3})
    fell = _compare(base, measurement({}, scores={"overall": 0.29}))
    assert (fell.result, fell.exit, fell.reasons) == ("passes", 0, ())
    assert fell.scores["overall"].grade == "lower"
    assert fell.scores["overall"].difference == pytest.approx(-0.01)
    for value, grade in ((0.3, "same"), (0.31, "higher")):
        got = _compare(base, measurement({}, scores={"overall": value}))
        assert got.scores["overall"].grade == grade and got.exit == 0


def test_an_overall_tag_in_a_measurement_is_not_read():
    base = measurement({}, scores={"overall": 0.3})
    head = measurement({}, definitions={"overall": "2"}, scores={"overall": 0.1})
    v = _compare(base, head)
    assert v.not_compared == () and v.rescore == () and v.exit == 0
    assert v.scores["overall"].grade == "lower"


def test_a_score_not_measured_on_the_base_is_not_compared_and_says_why():
    base = measurement({}, scores={"coverage": None, "overall": None})
    v = _compare(base, measurement({}))
    assert v.scores["coverage"].why == "not measured on the base: no run evidence"
    assert set(v.not_compared) == {"coverage", "overall"}
    assert v.rescore == ()


def test_a_floor_is_reported_met_or_not_and_never_fails_a_change():
    head = measurement({}, scores={"intent": 0.5})
    met = _compare(measurement({}), head, Policy(floors={"intent": 0.5}))
    assert (met.scores["intent"].floor, met.scores["intent"].under_floor) == (0.5, False)
    under = _compare(measurement({}), head, Policy(floors={"intent": 0.6}))
    assert under.scores["intent"].under_floor is True
    assert (under.exit, under.reasons) == (0, ())
    assert under.scores["coverage"].under_floor is None


def test_a_floor_is_reported_where_the_score_is_not_compared_and_unknown_where_unmeasured():
    head = measurement({}, definitions={"intent": "2"}, scores={"intent": 0.5})
    v = _compare(measurement({}), head, Policy(floors={"intent": 0.6}))
    assert v.scores["intent"].under_floor is True and "intent" in v.not_compared
    head = measurement({}, scores={"coverage": None, "overall": None})
    v = _compare(measurement({}), head, Policy(floors={"coverage": 0.1}))
    assert v.scores["coverage"].under_floor is None and v.exit == 0


def test_a_goal_is_reported_reached_or_not_and_never_fails_a_change():
    base = measurement({}, scores={"overall": 0.2})
    short = _compare(base, measurement({}, scores={"overall": 0.2}), Policy(goal=0.5))
    assert (short.goal.reached, short.goal.goal, short.goal.overall) == (False, 0.5, 0.2)
    assert short.exit == 0
    met = _compare(base, measurement({}, scores={"overall": 0.6}), Policy(goal=0.5))
    assert met.goal.reached is True
    assert _compare(base, base).goal is None


def test_a_policy_naming_an_unknown_score_or_a_value_out_of_range_is_refused():
    with pytest.raises(ValueError, match="speed"):
        Policy(floors={"speed": 0.1})
    with pytest.raises(ValueError, match="1.5"):
        Policy(goal=1.5)


# --- the verdict as a document --------------------------------------------


def test_the_verdict_is_a_json_document_with_result_exit_rows_scores_and_debt():
    base = measurement({"m.f": row(A, claims=[claim("c", "proven")]), "m.g": row(B)})
    head = measurement({"m.f": row(C, claims=[claim("c", "falsified")]), "m.g": row(B)},
                       scores={"overall": 0.1})
    doc = json.loads(json.dumps(_compare(base, head).to_dict()))
    assert (doc["result"], doc["exit"]) == ("fails", 1)
    assert [f["key"] for f in doc["functions"]] == ["m.f"]
    (f,) = doc["functions"]
    assert f["kind"] == "edited" and f["claims"][0]["grade"] == "newly falsified"
    assert (f["claims_removed"], f["retirements_dropped"]) == ([], [])
    assert doc["scores"]["overall"]["grade"] == "lower"
    assert doc["not_compared"] == [] and doc["rescore"] == {}
    assert set(doc["debt"]) == {"untouched_falsified", "untouched_unknown",
                                "untouched_transitions", "untouched_newly_blocking",
                                "carried"}
