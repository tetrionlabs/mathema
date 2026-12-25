# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Evidence that rules out every answer of a group is a fault, not a
reading. The group is left open with a note naming its evidence, the
function's score names the group (`FunctionScore.contradicted`), and a
measurement reads the function's clarity as not measured, naming the
group. The codebase leaves it out of its pooled clarity and counts it."""
import pytest
from mathema.scores import measure
from mathema.scores.clarity import score as clarity
from mathema.scores.clarity.evidence import on_question
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import PROOF

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def twice_squared(x: float) -> float:
    """Twice x squared."""
    return 2.0 * x * x


def _contradicted():
    posed = pose(twice_squared)
    evidence = (on_question(posed, "domain.refuses", PROOF,
                            ("refuses some",), "proof one")
                + on_question(posed, "domain.refuses", PROOF,
                              ("accepts all",), "proof two"))
    return clarity.score_posed(posed, evidence)


def test_the_score_names_the_group_and_keeps_the_note():
    fs = _contradicted()
    assert fs.contradicted == ("domain.refuses",)
    assert any(n.startswith("evidence on domain.refuses rules out every "
                            "answer") for n in fs.notes)


def test_a_function_with_contradictory_evidence_reads_not_measured(
        monkeypatch):
    fs = _contradicted()
    monkeypatch.setattr(clarity, "score_function", lambda fn, **kw: fs)
    score, profile, ok = measure._clarity(twice_squared, [])
    assert score.state == "not measured"
    assert score.reason == "contradictory evidence on domain.refuses"
    assert profile is not None and profile.posed == pytest.approx(fs.posed)
