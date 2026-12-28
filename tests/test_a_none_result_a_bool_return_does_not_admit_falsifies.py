# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A None or nan result at a named missing value that the return
annotation does not admit falsifies the claim, also where the relation
itself cannot be compared at the ordinary points (a `bool` beside a
number)."""
import math
from typing import Optional

import pytest

from mathema.conjecture import check_conjectures, claim


def none_under_bool(x: Optional[float]) -> bool:
    if x is None:
        return None  # type: ignore[return-value]
    return True


def nan_under_bool(x: Optional[float]) -> bool:
    if x is None:
        return math.nan  # type: ignore[return-value]
    return True


@pytest.mark.parametrize("fn", [none_under_bool, nan_under_bool])
@pytest.mark.parametrize("spelling", ["{0, 1, None}", "[0, 1] | {None}"])
def test_a_result_the_bool_return_does_not_admit_falsifies(fn, spelling):
    (row,) = check_conjectures(fn, [claim(f"for x in {spelling}, f(x) >= 0")])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.counterexample == "x = None", row.counterexample
    assert "return type bool does not admit" in (row.note or ""), row.note
