# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A listed missing value of a method is run through the call the claim
writes: a method bound to an instance or a class already holds its
receiver, so `f(x, y)` passes only `x` and `y`. A raise the method makes
at every point is then the claimed raise, never a TypeError of a call
that passed the receiver again."""
from typing import Optional

import pytest

from mathema.conjecture import check_conjectures, claim

_CLAIM = "for x in [-5, -1], y in {1, None}, raises(f(x, y), ValueError)"
_KEYWORD = "for x in [-5, -1], y in {1, None}, raises(f(x, y=y), ValueError)"


class _Holder:
    def method(self, x, y):
        if x < 0:
            raise ValueError("n")
        return x


class _Methods:
    @classmethod
    def of_the_class(cls, x, y):
        if x < 0:
            raise ValueError("n")
        return x


def _row(fn, text):
    (row,) = check_conjectures(fn, [claim(text, route="derive")])
    return row


@pytest.mark.parametrize("fn,text", [
    (_Holder().method, _CLAIM),
    (_Holder().method, _KEYWORD),
    (_Methods.of_the_class, _CLAIM),
], ids=["bound method", "bound method, keyword", "class method"])
def test_a_method_raising_at_every_point_is_not_falsified_by_its_receiver(fn, text):
    row = _row(fn, text)
    assert row.verdict != "falsified", (row.verdict, row.note)
    assert "TypeError" not in (row.note or ""), row.note



class _Undecided:
    def none_under_bool(self, x: Optional[float]) -> bool:
        if x is None:
            return None  # type: ignore[return-value]
        return True


def test_a_method_result_its_return_type_does_not_admit_falsifies_at_the_listed_value():
    (row,) = check_conjectures(_Undecided().none_under_bool, [claim(
        "for x in {0, 1, None}, f(x) >= 0")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample == "x = None", row.counterexample
