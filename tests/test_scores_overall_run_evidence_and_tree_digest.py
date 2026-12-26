# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The parts of a measurement that need no project: overall from the
three scores, the run-evidence document core reads, and the digest of
the measured source files.

Overall is the share of the frame the triangle of coverage, intent and
clarity covers, `(ab + bc + ca) / 3` on the fractions; it is measured
only when all three are, a lower bound when one of them is, and not
current when one of them is not current. The run evidence reads its
stamp, its coverage and its test rows and refuses another schema. The
tree digest moves with any byte or path of a measured file and with
nothing else."""
from __future__ import annotations

import pytest

from mathema.scores.measure import tree_digest
from mathema.scores.measurement import Score
from mathema.scores.overall import area, overall
from mathema.scores.run_evidence import SCHEMA, RunEvidence, RunEvidenceError


def m(v: float) -> Score:
    return Score(v, "measured")


def test_overall_is_the_triangle_area_of_the_three_fractions():
    assert area(1.0, 1.0, 1.0) == 1.0
    assert area(0.5, 0.5, 0.5) == pytest.approx(0.25)
    assert area(1.0, 1.0, 0.0) == pytest.approx(1 / 3)
    got = overall(m(0.6), m(0.5), m(0.2))
    assert (got.state, got.value) == ("measured", pytest.approx((0.3 + 0.1 + 0.12) / 3))


def test_overall_matches_the_badge_triangle_on_whole_percentages():
    from mathema.badges import triangle_area
    for a, b, c in [(62, 48, 21), (100, 100, 0), (38, 17, 26), (7, 93, 50)]:
        assert round(100 * area(a / 100, b / 100, c / 100)) == triangle_area(a, b, c)


def test_overall_is_not_measured_when_an_input_is_not_and_says_which():
    got = overall(Score(None, "not measured", "no report"), m(0.5), m(0.2))
    assert (got.state, got.value) == ("not measured", None)
    assert got.reason == "coverage not measured"


def test_overall_is_a_lower_bound_when_coverage_is_one():
    got = overall(Score(0.4, "at least", "claims alone"), m(0.5), m(0.5))
    assert (got.state, got.value) == ("at least", pytest.approx(area(0.4, 0.5, 0.5)))
    assert got.reason == "coverage is only a lower bound"


def test_overall_is_not_current_when_an_input_is_not_current():
    got = overall(m(0.4), m(0.5), Score(None, "not current"))
    assert (got.state, got.value) == ("not current", None)


_EVIDENCE = {
    "schema": "run-evidence/1",
    "stamp": {"tree": "sha256:abc", "tests": "t1", "config": "c1",
              "environment": "e1", "command": "pytest", "commit": None},
    "coverage": {"pkg/mod.py": {"executed": [3, 4, 9]}},
    "tests": [{"nodeid": "tests/test_a.py::test_x", "outcome": "passed"}],
}


def test_the_run_evidence_reads_its_stamp_coverage_and_tests():
    ev = RunEvidence.from_dict(_EVIDENCE)
    assert SCHEMA == "run-evidence/1"
    assert ev.stamp.tree == "sha256:abc" and ev.stamp.command == "pytest"
    assert ev.stamp.commit is None
    assert ev.coverage == {"pkg/mod.py": frozenset({3, 4, 9})}
    assert ev.tests[0]["nodeid"] == "tests/test_a.py::test_x"
    assert RunEvidence.from_dict(ev.to_dict()) == ev
    assert ev.digest() == RunEvidence.from_dict(dict(_EVIDENCE)).digest()
    assert ev.digest().startswith("sha256:")


def test_the_run_evidence_reads_absolute_paths_under_a_root(tmp_path):
    ev = RunEvidence.from_dict(_EVIDENCE)
    assert ev.executed(str(tmp_path)) == {
        str(tmp_path / "pkg" / "mod.py"): {3, 4, 9}}


@pytest.mark.parametrize("doc", [
    {**_EVIDENCE, "schema": "run-evidence/2"},
    {**_EVIDENCE, "coverage": {"pkg/mod.py": {"executed": "3"}}},
    {**_EVIDENCE, "stamp": "nope"},
    [],
])
def test_a_run_evidence_document_that_breaks_its_schema_is_refused(doc):
    with pytest.raises(RunEvidenceError):
        RunEvidence.from_dict(doc)


def test_the_tree_digest_moves_with_a_byte_or_a_path_and_nothing_else():
    files = {"pkg/a.py": b"x = 1\n", "pkg/b.py": b"def f():\n    return 2\n"}
    same = tree_digest(dict(reversed(list(files.items()))))
    assert tree_digest(files) == same
    assert tree_digest(files).startswith("sha256:")
    assert tree_digest({**files, "pkg/a.py": b"x = 2\n"}) != same
    assert tree_digest({"pkg/c.py": files["pkg/a.py"], "pkg/b.py": files["pkg/b.py"]}) != same
    assert tree_digest({**files, "pkg/c.py": b""}) != same
