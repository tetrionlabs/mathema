# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A score that is only a lower bound has the state `at least`: it
carries its number and says why it is only a bound, it reads back from
its document as the same value, and compare does not compare it,
saying it is a lower bound on that side."""
from __future__ import annotations

import pytest

from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import MeasurementError, Score
from tests._scores_measurements import measurement, row


def test_a_lower_bound_carries_its_number_and_its_reason():
    s = Score(0.25, "at least", "from claims alone")
    assert Score.from_dict(s.to_dict()) == s
    assert not s.measured


@pytest.mark.parametrize("value,reason", [(None, "x"), (0.3, None)])
def test_a_lower_bound_without_a_number_or_a_reason_is_refused(value, reason):
    with pytest.raises(MeasurementError):
        Score(value, "at least", reason)


def test_compare_reports_a_lower_bound_as_not_compared():
    base = measurement({"calc.f": row("py:aaaaaaaaaaaa")})
    head = measurement({"calc.f": row("py:aaaaaaaaaaaa")})
    head = type(head)(head.identity, head.population,
                      {**head.scores,
                       "coverage": Score(0.25, "at least", "from claims alone")},
                      head.functions)
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    graded = v.scores["coverage"]
    assert not graded.compared
    assert graded.why == "only a lower bound on the head: from claims alone"
    assert "coverage" in v.not_compared
