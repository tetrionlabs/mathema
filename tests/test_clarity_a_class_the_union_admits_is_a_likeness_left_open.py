# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A likeness guard on `x: float | Unset` admits a number or an instance
of `Unset`. An instance of a class of no likeness of its own is of the
likeness "other", so the guard leaves two of the six likenesses open,
one bit, and never settles the likeness as a number alone.
"""
import math

import pytest
from mathema import enforce_domain
from mathema.scores.clarity.evidence import _admits
from mathema.scores.clarity.score import score_function

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

CAP = 600


class Unset:
    """A sentinel class of no likeness of its own."""


_UNSET = Unset()


@enforce_domain()
def half_or_default(x: float | Unset = _UNSET) -> float:
    """Half of x, or a half when x is not given."""
    return 0.5


class _Row:
    def __init__(self, admits):
        self.meta = {"mathema.likeness": {"admits": admits}}


def test_an_instance_of_a_class_is_admitted_as_other():
    assert set(_admits(_Row(["instance of Unset", "number"]))) == {"number", "other"}


def test_a_union_with_a_class_leaves_number_and_other_open():
    fs = score_function(half_or_default, check_seconds=CAP)
    group = {g.id: g for g in fs.groups}["domain.likeness[x]"]
    assert group.figure.open == pytest.approx(1.0, abs=1e-6)
    assert group.figure.settled == pytest.approx(math.log2(6) - 1.0, abs=1e-6)
