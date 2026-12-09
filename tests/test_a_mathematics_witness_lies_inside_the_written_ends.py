# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A witness on the mathematics line lies inside the domain's ends as
written: the double 0.1 lies past the written end 1/10, so a function
that changes only from there is not falsified on that line, while one
wrong at a point inside is falsified at that point."""
from fractions import Fraction

from mathema.conjecture import check_conjectures, claim

LAW = "for x in [0, 1/10], f(x) == 0"


def step(x: float) -> float:
    return 1.0 if x >= 0.1 else 0.0


def step_inside(x: float) -> float:
    return 1.0 if (x >= 0.1 or 0.0499 < x < 0.0501) else 0.0


def test_a_change_past_the_written_end_does_not_falsify_the_mathematics():
    row = check_conjectures(step, [claim(LAW)])[0]
    assert row.verdict != "falsified", (row.verdict, row.counterexample)


def test_a_failure_inside_the_written_ends_falsifies_with_an_inside_witness():
    row = check_conjectures(step_inside, [claim(LAW)])[0]
    assert row.verdict == "falsified", (row.verdict, row.note)
    x = float(row.counterexample.split("=", 1)[1].split()[0].rstrip(":,"))
    assert Fraction(x) <= Fraction(1, 10), row.counterexample
