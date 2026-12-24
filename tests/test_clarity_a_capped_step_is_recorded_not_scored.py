# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A step of the clarity reading that stops at its wall-clock cap is
recorded, not scored.

When the engine's check of a function stops at its cap, its evidence is
missing from the figure. The function's clarity names the step
(`FunctionScore.capped`), the measurement reads that function's clarity
as not measured with the reason, and the codebase's clarity is not
measured either (or, read as a lower bound, at least the pooled
figure), the way coverage and overall already read a step that stopped.
A comparison names a side whose reading stopped at the cap instead of
grading the function lower.
"""
from __future__ import annotations

from dataclasses import replace

import mathema
import pytest
from mathema.scores import measure
from mathema.scores.clarity.score import score_function
from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Score
from tests._scores_measurements import measurement, row

CAP = 600

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def twice_squared(x: float) -> float:
    """Twice x squared."""
    return 2.0 * x * x


@pytest.fixture
def check_times_out(monkeypatch):
    def timed_out(*args, **kwargs):
        raise TimeoutError("the check did not finish")
    monkeypatch.setattr(mathema, "check", timed_out)


def test_the_function_score_names_the_step_that_stopped(check_times_out):
    fs = score_function(twice_squared, check_seconds=CAP)
    assert "engine check" in fs.capped


def test_a_function_whose_reading_stopped_is_not_measured(check_times_out):
    score, profile, ok = measure._clarity(twice_squared, [])
    assert score.state == "not measured"
    assert "wall-clock cap" in score.reason and "engine check" in score.reason
    assert profile is not None and profile.posed > 0.0


def test_the_codebase_clarity_and_overall_are_not_measured(check_times_out, tmp_path):
    (tmp_path / "shapes.py").write_text(
        "def twice_squared(x: float) -> float:\n"
        "    \"\"\"Twice x squared.\"\"\"\n"
        "    return 2.0 * x * x\n")
    m = measure.measure(str(tmp_path), targets=["shapes"], ignore_current=True,
                        cache=False)
    clarity = m.scores["clarity"]
    assert clarity.state == "not measured" and "wall-clock cap" in clarity.reason
    assert m.scores["overall"].state == "not measured"


def test_read_as_a_lower_bound_the_codebase_clarity_is_at_least_the_pooled_figure():
    pooled = Score(0.3, "measured")
    assert measure._capped_pooled(pooled, 0) == pooled
    bound = measure._capped_pooled(pooled, 2, "at least")
    assert (bound.state, bound.value) == ("at least", 0.3)
    assert "2 functions" in bound.reason


def test_a_comparison_names_a_side_that_stopped_at_the_cap():
    capped = Score(None, "not measured",
                   f"{measure.CAPPED_REASON}: engine check")
    base = measurement({"m.f": row("f(x) = x", clarity=0.5)})
    head_row = row("f(x) = 2*x", clarity=0.5)
    head = measurement({"m.f": replace(head_row, scores={**head_row.scores,
                                                         "clarity": capped})})
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    (r,) = v.functions
    assert r.clarity.grade.startswith(f"{measure.CAPPED_REASON} on the head")
    assert "engine check" in r.clarity.grade
