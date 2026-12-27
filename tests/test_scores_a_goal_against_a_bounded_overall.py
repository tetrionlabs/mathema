# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The goal against an overall that is only a lower bound is read on the
interval the bound leaves: reached when the lower bound meets the goal,
not reached only when the upper bound is below it, and undecided when
the goal lies within the interval. The upper bound is overall with each
input that is only a lower bound at 1. An exact overall is read as it
is. The goal is advisory: it never changes the result or the exit
code."""
from __future__ import annotations

import dataclasses

import pytest

from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Score
from mathema.scores.overall import overall
from tests._scores_measurements import measurement


def _head(coverage: Score, intent: Score, clarity: Score):
    scores = {"coverage": coverage, "intent": intent, "clarity": clarity,
              "overall": overall(coverage, intent, clarity)}
    return dataclasses.replace(measurement({}), scores=scores)


def _goal(head, goal: float):
    v = compare(measurement({}), head, Policy(goal=goal), base_tree="tree-base")
    assert (v.result, v.exit, v.reasons) == ("passes", 0, ())
    return v.goal


AT_LEAST = _head(Score(0.2, "at least", "from claims alone"),
                 Score(1.0, "measured"), Score(1.0, "measured"))


def test_the_overall_of_the_case_is_at_least_seven_fifteenths():
    o = AT_LEAST.scores["overall"]
    assert o.state == "at least" and o.value == pytest.approx(7 / 15)


def test_a_goal_inside_the_interval_is_undecided():
    g = _goal(AT_LEAST, 0.8)
    assert g.reached is None
    assert g.upper == pytest.approx(1.0)
    assert g.why is not None


def test_a_lower_bound_meeting_the_goal_reaches_it():
    assert _goal(AT_LEAST, 0.4).reached is True
    assert _goal(AT_LEAST, AT_LEAST.scores["overall"].value).reached is True


def test_an_upper_bound_below_the_goal_does_not_reach_it():
    head = _head(Score(0.2, "at least", "from claims alone"),
                 Score(0.5, "measured"), Score(0.5, "measured"))
    g = _goal(head, 0.8)
    assert g.upper == pytest.approx(1.25 / 3)
    assert g.reached is False


def test_an_upper_bound_equal_to_the_goal_is_undecided():
    head = _head(Score(0.2, "at least", "from claims alone"),
                 Score(0.5, "measured"), Score(0.5, "measured"))
    assert _goal(head, 1.25 / 3).reached is None


@pytest.mark.parametrize("goal, reached", [(0.6, False), (0.5, True), (0.4, True)],
                         ids=["below", "equal", "above"])
def test_an_exact_overall_is_read_as_it_is(goal, reached):
    head = _head(Score(0.5, "measured"), Score(0.5, "measured"), Score(0.5, "measured"))
    assert head.scores["overall"].value == pytest.approx(0.25)
    g = _goal(head, goal * 0.5)
    assert g.reached is reached
    assert g.upper == g.overall


def test_the_undecided_goal_is_in_the_verdict_document():
    v = compare(measurement({}), AT_LEAST, Policy(goal=0.8), base_tree="tree-base")
    doc = v.to_dict()["goal"]
    assert doc["reached"] is None and doc["state"] == "at least"
    assert doc["upper"] == pytest.approx(1.0) and doc["why"]
