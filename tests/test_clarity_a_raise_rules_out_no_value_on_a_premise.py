# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim resting on a premise and falsified where the function raises
or gives no value shows only that no value is returned there. On a
question about the values the function returns (a bound, idempotence,
direction and the other Mapping and Character questions) it rules
nothing out, and a note names it. A resting claim falsified at a value
the function returned still rules its answer out, and on a question
about refusal (the empty input) a raise rules out as it always did.

The engine's rows are stand-ins with the counterexample text and record
keys the engine writes; the checker's reading of them is
`premises._outcome`."""
from types import SimpleNamespace

from mathema.scores.clarity.premises import (
    PROVEN, RULED_OUT, Asked, Premise, Query, _outcome, read_asked,
)
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import WITNESS


def bump(x):
    return x + 1


def row(name, counterexample, meta=None, sketch=""):
    return SimpleNamespace(name=name, verdict="falsified", route="probe",
                           n=1, note="", counterexample=counterexample,
                           meta=meta or {}, sketch=sketch)


PROBE_RAISE = ("x = 1: raised TypeError, narrow the claim's domain to where "
               "every call returns, or state the raising region as its own "
               "raises(...) claim")
DERIVE_GUARD = ("f(x) raises ZeroDivisionError inside the declared domain "
                "(guard Eq(x, 0) holds at x = 0), so the claim has no value "
                "there, narrow the claim's domain to where every call "
                "returns, or state the raising region as its own "
                "raises(...) claim")
PREMISE = Premise("given", "for x in [0, 1], f(x) >= 1", PROVEN)
CLAIM = SimpleNamespace(name="stand-in")


def _read(question_id, holds, prop, outcome):
    posed = pose(bump)
    q = Query(question_id, holds, prop, CLAIM)
    return read_asked(posed, [Asked(PREMISE, q, outcome)])


def test_a_raise_is_still_ruled_out_and_names_what_f_gave():
    raised = _outcome(row("bounded_lower", PROBE_RAISE))
    assert raised.verdict == RULED_OUT
    assert raised.no_value == "TypeError"
    guard = _outcome(row("idempotent", "x = 0", sketch=DERIVE_GUARD))
    assert guard.no_value == "ZeroDivisionError"
    returned = _outcome(row("bounded_lower",
                            "x = -0.9771991569863019: -0.9771991569863019 "
                            "vs 0"))
    assert returned.verdict == RULED_OUT and returned.no_value is None


def test_a_raise_rules_out_nothing_on_a_bound_or_idempotence():
    for qid, prop, r in (
            ("mapping.bounded_below", "bounded_lower",
             row("bounded_lower", PROBE_RAISE)),
            ("character.applied_twice[x]", "idempotent",
             row("idempotent", "x = 0", sketch=DERIVE_GUARD)),
            ("mapping.bounded_above", "bounded_upper",
             row("bounded_upper", "x = []",
                 meta={"mathema.empty_input": "is_empty_safe[x]",
                       "mathema.witness_executed": True}))):
        reading = _read(qid, ("yes",), prop, _outcome(r))
        assert reading.evidence == (), qid
        assert any(prop in n and "no value" in n for n in reading.notes), qid


def test_a_returned_value_still_rules_out_on_a_bound():
    reading = _read("mapping.bounded_below", ("yes",), "bounded_lower",
                    _outcome(row("bounded_lower",
                                 "x = -0.9771991569863019: "
                                 "-0.9771991569863019 vs 0")))
    assert reading.evidence
    assert {e.kind for e in reading.evidence} == {WITNESS}


def test_a_raise_still_rules_out_the_empty_input_being_safe():
    reading = _read("domain.empty[x]", ("safe",), "is_empty_safe[x]",
                    _outcome(row("is_empty_safe[x]", "x = []")))
    assert {e.kind for e in reading.evidence} == {WITNESS}
