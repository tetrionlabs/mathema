# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A value claim over sequences is a statement about non-empty inputs.
When only its empty-input line falsifies it, the engine keeps the
claim's own finding over non-empty inputs in
`meta["mathema.mathematics"]` (`verdict`, `route`, `note`, `n`), and
that finding is read on the claim's value question by the usual rules:
a holds over n generated draws as draws (1 - Hb(1/(n+2)) bits on a
yes-or-no question), a proven one as a proof, a falsified one as a
witness only when its witness is a value the function returned. The
empty input stays the empty-input question's own.

The rows are stand-ins carrying the record keys exactly as the engine
writes them for `first(x) = x[0]`."""
import pytest

from mathema.scores.clarity.evidence import read_rows
from mathema.scores.clarity.measure import binary_entropy_bits
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.score import score_posed
from mathema.scores.clarity.types import DRAWS, PROOF, WITNESS


def first(x):
    return x[0]


class Row:
    def __init__(self, name, verdict, route="probe", n=0, note="",
                 counterexample=None, meta=None, statement="", sketch=""):
        self.name, self.verdict, self.route, self.n = name, verdict, route, n
        self.note, self.counterexample = note, counterexample
        self.meta = meta or {}
        self.statement = statement
        self.sketch = sketch


SAMPLING = ("x~Seq(len∈[1,8]; shape∈{U,const,sorted,rev,+0,extreme}[p=.3]), "
            "seed=20260718, n=128")
EMPTY_NOTE = ("is_empty_safe[x] is falsified: f(x) raises IndexError at "
              "x = [] with no emptiness guard in the body: the empty input "
              "is stumbled into, not handled")


def by_empty_line(mathematics, sampling=SAMPLING):
    return Row("bounded_lower", "falsified", n=128, counterexample="x = []",
               note=EMPTY_NOTE,
               meta={"mathema.sampling": sampling,
                     "mathema.empty_input": "is_empty_safe[x]",
                     "mathema.mathematics": mathematics,
                     "mathema.witness_executed": True})


def _on_bound(reading):
    return [e for e in reading.evidence
            if e.group_id == "mapping.bounded_below"]


def test_a_holds_over_non_empty_draws_earns_its_draws():
    posed = pose(first)
    r = read_rows(posed, [by_empty_line(
        {"verdict": "holds", "route": "probe", "note": "", "n": 128})])
    (item,) = _on_bound(r)
    assert item.kind == DRAWS and item.n == 128
    (group,) = [g for g in score_posed(posed, r).groups
                if g.id == "mapping.bounded_below"]
    assert group.figure.settled == pytest.approx(
        1 - binary_entropy_bits(1 / 130))


def test_a_proven_non_empty_finding_is_a_proof():
    posed = pose(first)
    r = read_rows(posed, [by_empty_line(
        {"verdict": "proven", "route": "derive", "note": "", "n": 0})])
    assert [e.kind for e in _on_bound(r)] == [PROOF]


def test_non_empty_points_with_forced_shapes_are_points_as_before():
    posed = pose(first)
    r = read_rows(posed, [by_empty_line(
        {"verdict": "holds", "route": "probe", "note": "", "n": 106},
        sampling=("x~Seq(len∈[1,8]; degenerate lap first), "
                  "seed=20260718, n=106"))])
    assert _on_bound(r) == []


def test_a_falsified_non_empty_finding_is_a_witness_only_at_a_returned_value():
    posed = pose(first)
    returned = by_empty_line({"verdict": "falsified", "route": "probe",
                              "note": "", "n": 3,
                              "counterexample": "x = [-5.0]: -5.0 vs 0"})
    assert [e.kind for e in _on_bound(read_rows(posed, [returned]))] == [
        WITNESS]
    raised = by_empty_line({"verdict": "falsified", "route": "probe",
                            "note": "", "n": 3,
                            "counterexample": "x = [1]: raised TypeError, "
                                              "narrow the claim's domain"})
    assert _on_bound(read_rows(posed, [raised])) == []
    bare = by_empty_line({"verdict": "falsified", "route": "probe",
                          "note": "", "n": 3})
    assert _on_bound(read_rows(posed, [bare])) == []
