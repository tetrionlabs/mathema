# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A set binding a parameter that takes one value (a number, a string,
a bool) may not list a tuple: the function would receive the tuple
whole, which is outside its type, so the claim is refused rather than
decided by comparing a tuple with a number."""
import pytest

from mathema.conjecture import check_conjectures, claim


def ident(x: float) -> float:
    i = 0
    while i < 1:
        i += 1
    return x


def first(xs: tuple) -> int:
    return len(xs)


@pytest.mark.parametrize("law", [
    "for x in {(0, 1), 5}, f(x) > 0",
    "for x in {(-1, 1), 5}, f(x) > -2",
])
def test_a_tuple_bound_to_a_number_is_refused(law):
    (p,) = check_conjectures(ident, [claim(law)])
    assert p.verdict.startswith("skipped"), (p.verdict, p.route, p.sketch)
    assert "tuple" in (p.note or ""), p.note


def test_a_tuple_bound_to_a_tuple_parameter_is_kept():
    (p,) = check_conjectures(first, [claim("for xs in {(), (1,)}, f(xs) <= 1")], float_companions=False)
    assert not p.verdict.startswith("skipped"), (p.verdict, p.note)
