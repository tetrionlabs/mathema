# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A witness on the mathematics line lies inside the domain's ends as
written: the double 0.1 lies past the written end 1/10, so no executed
draw there witnesses the mathematics, while a point inside does.

The mathematics line compares exactly over the numbers as written
(ruling, 2026-10-01): a function's literal `0.1` is 1/10 there, so
`step` changes at x = 1/10, a point inside `[0, 1/10]`, and its claim is
false there. That witness prints as `x = 0.1`, the text that reads back
as 1/10."""
from fractions import Fraction

from mathema.conjecture import check_conjectures, claim

LAW = "for x in [0, 1/10], f(x) == 0"


def step(x: float) -> float:
    return 1.0 if x >= 0.1 else 0.0


def step_inside(x: float) -> float:
    return 1.0 if (x >= 0.1 or 0.0499 < x < 0.0501) else 0.0


def test_a_change_at_the_written_end_falsifies_the_mathematics_there():
    row = check_conjectures(step, [claim(LAW)])[0]
    assert row.verdict == "falsified", (row.verdict, row.counterexample)
    x = row.counterexample.split("=", 1)[1].split()[0].rstrip(":,")
    assert Fraction(x) == Fraction(1, 10), row.counterexample


def test_a_failure_inside_the_written_ends_falsifies_with_an_inside_witness():
    row = check_conjectures(step_inside, [claim(LAW)])[0]
    assert row.verdict == "falsified", (row.verdict, row.note)
    x = float(row.counterexample.split("=", 1)[1].split()[0].rstrip(":,"))
    assert Fraction(x) <= Fraction(1, 10), row.counterexample


def minus_a_tenth(x: float) -> float:
    return x - 0.1


def test_a_failure_at_the_written_end_itself_falsifies():
    # minus_a_tenth(1/10) is 0 read as written, and so is minus_a_tenth(0.1)
    import mathema
    law = "for x in [0, 1/10], f(x) < 0"
    rows = [check_conjectures(minus_a_tenth, [claim(law)])[0],
            mathema.check(minus_a_tenth, claims=[law]).probes[0]]
    for row in rows:
        assert row.verdict == "falsified", (row.verdict, row.note)
        x = row.counterexample.split("=", 1)[1].split()[0].rstrip(":,")
        assert Fraction(x) == Fraction(1, 10), row.counterexample
