# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A refutation whose witness is a raise at an input of each parameter's
own likeness (the likeness its annotation declares, or a proven likeness
guard admits) shows the function refuses some input of its declared
likeness: a witness against "accepts all" on `domain.refuses`. A raise
at an input of another likeness, at a parameter that declares none, or
drawn under an assumed shape settles nothing there, and a value the
function returned says nothing about refusal.

The rows are stand-ins with the counterexample text and record keys the
engine writes; one test runs the engine on a float parameter indexed as
a sequence."""
from mathema.authoring import claims
from mathema.conjecture import claim
from mathema.scores.clarity.evidence import read_rows
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.score import score_function
from mathema.scores.clarity.types import WITNESS


def first_float(x: float):
    return x[0]


def first(x):
    return x[0]


def average(amounts: list[float]) -> float:
    return sum(amounts) / len(amounts)


class Row:
    def __init__(self, name, verdict, route="probe", n=0, note="",
                 counterexample=None, meta=None, statement="", sketch=""):
        self.name, self.verdict, self.route, self.n = name, verdict, route, n
        self.note, self.counterexample = note, counterexample
        self.meta = meta or {}
        self.statement = statement
        self.sketch = sketch


def probe_raise(at, exc="TypeError"):
    return (f"{at}: raised {exc}, narrow the claim's domain to where every "
            f"call returns, or state the raising region as its own "
            f"raises(...) claim")


def _refuses(reading):
    return [e for e in reading.evidence if e.group_id == "domain.refuses"]


def _accepts_all_ruled_out(posed, item):
    g = posed.group("domain.refuses")
    at = g.question_ids.index("domain.refuses")
    return all(v == 0.0 for t, v in zip(g.allowed, item.likelihood)
               if t[at] == "accepts all")


def test_a_raise_at_a_float_given_to_a_float_parameter_refuses_some_input():
    posed = pose(first_float)
    r = read_rows(posed, [Row("bounded_lower", "falsified", n=1,
                              counterexample=probe_raise("x = 1"),
                              meta={"mathema.counterexample_args": [1.0]})],
                  likenesses={"x": "number"})
    (item,) = _refuses(r)
    assert item.kind == WITNESS
    assert _accepts_all_ruled_out(posed, item)
    assert not [e for e in r.evidence
                if e.group_id == "mapping.bounded_below"]


def test_a_raise_read_from_the_counterexample_text_or_the_derive_sketch():
    posed = pose(first_float)
    shape = Row("affine[x]", "falsified", "probe:algorithmic", n=1,
                counterexample=("x = -8.767334983247743: f raised TypeError, "
                                "no value; narrow the claim's domain to "
                                "where every call returns a value"),
                meta={"mathema.witness_executed": True})
    guard = Row("idempotent", "falsified", "derive", counterexample="x = 0",
                sketch=("f(x) raises ZeroDivisionError inside the declared "
                        "domain (guard Eq(x, 0) holds at x = 0), so the "
                        "claim has no value there"))
    for row in (shape, guard):
        r = read_rows(posed, [row], likenesses={"x": "number"})
        assert [e.kind for e in _refuses(r)] == [WITNESS], row.name


def test_a_raise_at_an_input_of_another_likeness_settles_nothing():
    posed = pose(first_float)
    r = read_rows(posed, [Row("bounded_lower", "falsified", n=1,
                              counterexample=probe_raise("x = 'a'"),
                              meta={"mathema.counterexample_args": ["a"]})],
                  likenesses={"x": "number"})
    assert _refuses(r) == []


def test_a_raise_at_a_parameter_declaring_no_likeness_settles_nothing():
    posed = pose(first)
    r = read_rows(posed, [Row("bounded_lower", "falsified", n=1,
                              counterexample=probe_raise("x = 1"),
                              meta={"mathema.counterexample_args": [1.0]})])
    assert _refuses(r) == []


def test_a_likeness_a_proven_guard_admits_is_the_parameter_s_own():
    posed = pose(first)
    r = read_rows(posed, [
        Row("excluded_outside_likeness[x]", "proven", "derive",
            meta={"mathema.likeness": {"admits": ["number"]}}),
        Row("bounded_lower", "falsified", n=1,
            counterexample=probe_raise("x = 1"),
            meta={"mathema.counterexample_args": [1.0]})])
    assert [e.kind for e in _refuses(r)] == [WITNESS]


def test_a_raise_drawn_under_an_assumed_shape_settles_nothing():
    posed = pose(first_float)
    r = read_rows(posed, [Row(
        "bounded_lower", "falsified", n=1,
        counterexample=probe_raise("x = 1"),
        meta={"mathema.counterexample_args": [1.0],
              "mathema.assumed_shape": {"x": "float"},
              "mathema.drawn_shapes": {"x": {
                  "source": "assumed", "shape": "any",
                  "detail": "nothing establishes its shape"}}})],
        likenesses={"x": "number"})
    assert _refuses(r) == []


def test_a_raise_at_the_empty_list_of_a_list_parameter_refuses_some_input():
    posed = pose(average)
    r = read_rows(posed, [Row(
        "bounded_lower", "falsified", n=106, counterexample="amounts = []",
        note=("is_empty_safe[amounts] is falsified: f(amounts) raises "
              "ZeroDivisionError at amounts = [] with no emptiness guard in "
              "the body: the empty input is stumbled into, not handled"),
        meta={"mathema.empty_input": "is_empty_safe[amounts]",
              "mathema.witness_executed": True})],
        likenesses={"amounts": "sequence"})
    assert [e.kind for e in _refuses(r)] == [WITNESS]


def test_a_returned_value_says_nothing_about_refusal():
    posed = pose(first_float)
    r = read_rows(posed, [Row("bounded_lower", "falsified", n=1,
                              counterexample="x = -2.0: -2.0 vs 0",
                              meta={"mathema.counterexample_args": [-2.0]})],
                  likenesses={"x": "number"})
    assert _refuses(r) == []


@claims(claim("f(x) >= -1e12", name="bounded_lower", route="probe"))
def first_of_float(x: float):
    return x[0]


def test_the_engine_s_raise_on_a_float_parameter_refuses_some_input():
    score = score_function(first_of_float)
    (group,) = [g for g in score.groups if g.id == "domain.refuses"]
    assert any(e.kind == WITNESS for e in group.evidence)
    assert group.figure.settled > 0
