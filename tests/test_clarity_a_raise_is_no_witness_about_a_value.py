# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsified row whose witness is a raise, or a call with no value,
shows that the function gives no value at that input. It says nothing
about the value the function returns where it does return, so on a
value question (a bound, the form, direction, curvature, mirroring,
idempotence and the other Mapping and Character rows, and accuracy) it
is no evidence, and a note names the row. A witness that is a returned
value stays a witness, and on a question about refusal (the empty
input, representability, the language being defined) a raise stays the
witness it always was.

The rows are stand-ins written with the counterexample text and the
record keys the engine writes for each kind of raise."""
from mathema.scores.clarity.evidence import read_rows
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import WITNESS


def bump(x):
    return x + 1


class Row:
    def __init__(self, name, verdict, route="probe", n=0, note="",
                 counterexample=None, meta=None, statement="", sketch=""):
        self.name, self.verdict, self.route, self.n = name, verdict, route, n
        self.note, self.counterexample = note, counterexample
        self.meta = meta or {}
        self.statement = statement
        self.sketch = sketch


PROBE_RAISE = ("x = 1: raised TypeError, narrow the claim's domain to where "
               "every call returns, or state the raising region as its own "
               "raises(...) claim")
SHAPE_PROBE_RAISE = ("x = -8.767334983247743: f raised TypeError, no value; "
                     "narrow the claim's domain to where every call returns "
                     "a value")
DERIVE_GUARD = ("f(x) raises ZeroDivisionError inside the declared domain "
                "(guard Eq(x, 0) holds at x = 0), so the claim has no value "
                "there, narrow the claim's domain to where every call "
                "returns, or state the raising region as its own "
                "raises(...) claim")
EMPTY_LINE = {
    "mathema.empty_input": "is_empty_safe[x]",
    "mathema.mathematics": {"verdict": "holds", "route": "probe",
                            "note": "", "n": 128},
    "mathema.witness_executed": True,
}


def _groups(reading):
    return sorted({e.group_id for e in reading.evidence})


def test_a_probe_raise_gives_no_evidence_on_a_bound():
    posed = pose(bump)
    r = read_rows(posed, [Row("bounded_lower", "falsified", n=1,
                              counterexample=PROBE_RAISE,
                              meta={"mathema.counterexample_args": [1.0]})])
    assert r.evidence == ()
    assert any("bounded_lower" in n and "TypeError" in n for n in r.notes)


def test_a_shape_probe_raise_gives_no_evidence_on_form_direction_or_curvature():
    posed = pose(bump)
    rows = [Row(name, "falsified", "probe:algorithmic", n=1,
                counterexample=SHAPE_PROBE_RAISE,
                meta={"mathema.witness_executed": True})
            for name in ("affine[x]", "monotonic_increasing[x]",
                         "monotonic_decreasing[x]", "convex[x]",
                         "concave[x]")]
    r = read_rows(posed, rows)
    assert r.evidence == ()
    assert len([n for n in r.notes if "TypeError" in n]) == 5


def test_a_claim_falsified_by_its_empty_input_line_gives_no_value_evidence():
    posed = pose(bump)
    r = read_rows(posed, [Row(
        "bounded_lower", "falsified", n=128, counterexample="x = []",
        note=("is_empty_safe[x] is falsified: f(x) raises IndexError at "
              "x = [] with no emptiness guard in the body: the empty "
              "input is stumbled into, not handled"),
        meta=dict(EMPTY_LINE))])
    assert r.evidence == ()
    assert any("bounded_lower" in n and "empty" in n for n in r.notes)


def test_a_derive_witness_where_f_raises_gives_no_evidence_on_idempotence():
    posed = pose(bump)
    r = read_rows(posed, [
        Row("idempotent", "falsified", "derive", counterexample="x = 0",
            sketch=DERIVE_GUARD,
            meta={"mathema.corroboration": "reproduced"}),
        Row("bounded_upper", "falsified", "derive", counterexample="x = 0",
            meta={"mathema.witness_certified": "x = 0 is inside",
                  "mathema.witness_point": {"x": "0"},
                  "mathema.witness_raises": "ZeroDivisionError"}),
    ])
    assert r.evidence == ()
    assert any("idempotent" in n and "ZeroDivisionError" in n
               for n in r.notes)
    assert any("bounded_upper" in n and "ZeroDivisionError" in n
               for n in r.notes)


def test_a_returned_value_stays_a_witness_on_a_value_question():
    posed = pose(bump)
    r = read_rows(posed, [
        Row("bounded_lower", "falsified", n=1,
            counterexample="x = -0.9771991569863019: -0.9771991569863019 "
                           "vs 0",
            meta={"mathema.counterexample_args": [-0.9771991569863019]}),
        Row("idempotent", "falsified", n=1,
            counterexample="x = -1e+06: -999998.0 vs -999999.0",
            meta={"mathema.counterexample_args": [-1000000.0],
                  "mathema.drawn_shapes": {"x": {
                      "source": "body use", "shape": "number",
                      "detail": "the body puts it under arithmetic"}}}),
        Row("monotonic_decreasing[x]", "falsified", "probe:algorithmic",
            n=1, counterexample=(
                "x = -8.767334983247743 -> -7.767334983247743, "
                "x = -2.7255878198803085 -> -1.7255878198803085 (not "
                "decreasing)"),
            meta={"mathema.witness_executed": True}),
    ])
    assert {e.kind for e in r.evidence} == {WITNESS}
    assert "mapping.bounded_below" in _groups(r)
    assert "character.applied_twice[x]" in _groups(r)
    assert not any("raise" in n for n in r.notes)


def test_a_raise_stays_a_witness_on_a_question_about_refusal():
    posed = pose(bump)
    r = read_rows(posed, [
        Row("is_empty_safe[x]", "falsified", "probe:algorithmic", n=1,
            counterexample="x = []",
            note=("f(x) raises IndexError at x = [] with no emptiness "
                  "guard in the body: the empty input is stumbled into, "
                  "not handled")),
        Row("is_representation_safe[x]", "falsified", "probe:algorithmic",
            n=1, counterexample=("x = 0 (the int spelling) is admitted by "
                                 "the declared domain but the call raised "
                                 "TypeError"),
            meta={"mathema.witness_executed": True}),
    ])
    assert {e.kind for e in r.evidence} == {WITNESS}
    assert _groups(r) == ["domain.empty[x]", "execution.representable[x]"]
