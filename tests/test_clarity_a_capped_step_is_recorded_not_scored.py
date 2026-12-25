# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A step of the clarity reading that stops at its wall-clock cap is
recorded, not scored.

When the engine's check of a function stops at its cap, its evidence is
missing from the figure. The function's clarity names the step
(`FunctionScore.capped`), the measurement reads that function's clarity
as not measured with the reason, and the codebase's clarity pools the
functions that read measured only, saying how many of the functions it
counts were left out and why.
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


@pytest.fixture
def check_times_out_on_twice_squared(monkeypatch):
    real = mathema.check

    def check(fn, *args, **kwargs):
        if getattr(fn, "__name__", "") == "twice_squared":
            raise TimeoutError("the check did not finish")
        return real(fn, *args, **kwargs)
    monkeypatch.setattr(mathema, "check", check)


def test_the_codebase_clarity_pools_only_the_measured_functions(
        check_times_out_on_twice_squared, tmp_path):
    (tmp_path / "shapes.py").write_text(
        "def twice_squared(x: float) -> float:\n"
        "    \"\"\"Twice x squared.\"\"\"\n"
        "    return 2.0 * x * x\n\n\n"
        "def plus_one(x: float) -> float:\n"
        "    \"\"\"One more than x.\"\"\"\n"
        "    return x + 1.0\n")
    m = measure.measure(str(tmp_path), targets=["shapes"], ignore_current=True,
                        cache=False)
    capped = m.functions["shapes.twice_squared"].scores["clarity"]
    assert capped.state == "not measured"
    plus_one = m.functions["shapes.plus_one"]
    assert plus_one.scores["clarity"].state == "measured"
    clarity = m.scores["clarity"]
    assert clarity.state == "measured"
    assert clarity.value == pytest.approx(
        plus_one.clarity.settled / plus_one.clarity.posed)
    assert "measured over 1 of 2 functions" in clarity.reason
    assert "1 capped" in clarity.reason


def test_the_codebase_clarity_pools_measured_profiles_and_counts_the_rest():
    from mathema.scores.measurement import Clarity
    one = Clarity(posed=4.0, settled=1.0, aspects={})
    two = Clarity(posed=6.0, settled=3.0, aspects={})
    assert measure._pooled([one, two]) == Score(0.4, "measured")
    got = measure._pooled([one, two], ["capped", "capped",
                                       "with contradictory evidence"])
    assert (got.state, got.value) == ("measured", 0.4)
    assert got.reason == ("measured over 2 of 5 functions; 2 capped, "
                          "1 with contradictory evidence")
    none = measure._pooled([], ["capped"])
    assert none.state == "not measured"
    assert none.reason == "measured over 0 of 1 function; 1 capped"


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
