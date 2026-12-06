# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A sweep run in float64 holds, rather than proves, only where some
point met the claim's relation within the float allowance and not
exactly (a nonzero delta in its `mathema.sweep_precision` record). A
sweep whose every point met the relation exactly is proven on the exact
route `derive:brute_force`, whatever could not be read exactly on the
way: an integer, a text length, a boolean or a raise of the named
exception. Where exact and float agree, the exact value decides.
Each body runs a `while` loop so derive cannot read it and the sweep
decides the claim."""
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


@pytest.mark.parametrize("fn, text", [
    (text_length, "for x in {0.5, 1.5, 2.5}, f(x) == 3"),
    (is_positive_text, "for x in {0.5, 1.5, 2.5}, f(x) == True"),
    (raises_text_joined, "for x in {-1.0, -2.0}, raises(f(x), ValueError)"),
], ids=["integer", "boolean", "raise"])
def test_an_exact_claim_on_a_float64_sweep_stays_proven(fn, text):
    row = _row(fn, text)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force", (row.route, row.note)


def test_a_point_met_only_within_the_allowance_holds():
    row = _row(drifting, "for n in {1, 2, 3}, f(n) == 1")
    assert row.verdict == "holds", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    assert drifting(2) != 1
