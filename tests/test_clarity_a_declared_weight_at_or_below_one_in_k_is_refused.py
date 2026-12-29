# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An unchecked declaration of weight r leaves posterior r on the answer
it names, from a uniform prior over the k answers of its question present
in the group. At r = 1/k it says nothing, and below it it counts against
its own answer. Reading a declaration into a group with r at or below 1/k
is refused, naming r and k; `Rules` and the general measure still take
any r between 0 and 1."""
import pytest
from mathema.scores.clarity.evidence import declared_on, read_annotations
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import Rules


def area(side: float) -> float:
    """The area of a square of the given side."""
    return side * side


@pytest.mark.parametrize("r", [0.1, 1 / 6])
def test_a_declaration_at_or_below_one_in_six_is_refused(r):
    with pytest.raises(ValueError, match=r"r_declared = .* k = 6"):
        read_annotations(area, pose(area), Rules(r_declared=r))


def test_the_refusal_names_the_question_declared_about():
    with pytest.raises(ValueError, match=r"domain\.likeness\[side\]"):
        declared_on(pose(area), "domain.likeness[side]", "number", "test",
                    Rules(r_declared=0.1))


def test_rules_still_take_a_low_weight():
    assert Rules(r_declared=0.1).r_declared == 0.1


def test_a_weight_above_one_in_six_and_the_default_are_read():
    for r in (0.17, 0.5):
        reading = read_annotations(area, pose(area), Rules(r_declared=r))
        assert reading.evidence
