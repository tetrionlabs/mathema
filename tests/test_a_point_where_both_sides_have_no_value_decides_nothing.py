# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A point where both sides of the claim have no value, at an infinity
the claim names (`inf + -inf` on each side), is no counterexample: the
claim is undecided there, and the point is named. The claim is
falsified only where one side has a value and the two differ."""
import mathema
from mathema.conjecture import check_conjectures, claim

LAW = "for x in {1, inf}, y in {-inf, 2}, f(x, y) == x + y"


def add(x: float, y: float) -> float:
    return x + y


def add_but_not_at_one(x: float, y: float) -> float:
    return x + y if x != 1 else 0.0


def test_a_point_with_no_value_on_either_side_is_undecided_and_named():
    for row in (check_conjectures(add, [claim(LAW)])[0],
                mathema.check(add, claims=[LAW]).probes[0]):
        assert row.verdict == "unknown", (row.verdict, row.counterexample)
        assert "x = inf, y = -inf" in (row.note or ""), row.note


def test_a_point_where_one_side_has_a_value_falsifies():
    row = check_conjectures(add_but_not_at_one, [claim(LAW)])[0]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert (row.counterexample or "").startswith("x = 1"), row.counterexample
