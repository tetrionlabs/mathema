# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Three tiers for a finite sweep. Where the exact evaluation reads
every point, or the outcome is a raise of the named exception, the
claim is proven on the exact route `derive:brute_force`. Where some
point has no exact reading and the float64 computation meets the
relation with zero miss there, the claim is proven on
`derive:brute_force:within_float64`: true of the float64 computation,
and never labelled exact, whatever the result's type. Where some point
met the relation only within the float allowance (a nonzero delta in
its `mathema.sweep_precision` record), the claim holds on that route.
Each body but one runs a `while` loop so derive cannot read it and the
sweep decides the claim."""
import math

import pytest

from mathema.conjecture import check_conjectures, claim

EPS = 1e-16


def _spin():
    i = 0
    while i < 3:
        i += 1


def text_length(x: float) -> int:
    _spin()
    return len(str(x))


def is_positive_text(x: float) -> bool:
    _spin()
    return not str(x).startswith("-")


def raises_text_joined(x: float) -> float:
    _spin()
    if x < 0:
        raise ValueError("negative: " + f"{x}")
    return x * 0.5


def drifting(n: int) -> float:
    return math.exp(EPS * n)


def _row(fn, text):
    (row,) = check_conjectures(fn, [claim(text)])
    return row


def exact_half(x: float) -> float:
    _spin()
    return x * 0.5


def drifting_unread(n: int) -> float:
    _spin()
    return math.exp(EPS * n)


@pytest.mark.parametrize("fn, text", [
    (exact_half, "for x in {1, 2, 3}, f(x) == x / 2"),
    (raises_text_joined, "for x in {-1.0, -2.0}, raises(f(x), ValueError)"),
], ids=["exact evaluation", "raise"])
def test_an_exactly_read_claim_is_proven_on_the_exact_route(fn, text):
    row = _row(fn, text)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force", (row.route, row.note)


@pytest.mark.parametrize("fn, text", [
    (text_length, "for x in {0.5, 1.5, 2.5}, f(x) == 3"),
    (is_positive_text, "for x in {0.5, 1.5, 2.5}, f(x) == True"),
    (drifting_unread, "f(1) == 1"),
], ids=["integer", "boolean", "float with zero miss"])
def test_a_zero_miss_with_no_exact_reading_is_proven_within_float64(fn, text):
    row = _row(fn, text)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", (row.route, row.note)


def test_a_point_met_only_within_the_allowance_holds():
    row = _row(drifting, "for n in {1, 2, 3}, f(n) == 1")
    assert row.verdict == "holds", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    assert drifting(2) != 1
