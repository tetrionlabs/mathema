# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A raises claim over a named missing value is run at every value of
the other parameters when each is finite, and at each of their own named
values: a value f returns at one of them falsifies the claim, in a set
or a union. A None a type clause admits is run the same way and
reported on its policy row. A true raises claim over `{0, None}` or
`{None}` is proven, with the class raised a subclass of the one claimed
or the class itself."""
from typing import Optional

import pytest

import mathema
from mathema.conjecture import check_conjectures, claim


def two_rare(x: Optional[float], y: float) -> float:
    if x is None:
        if y == 0.123456:
            return 1.0
        raise ValueError("none")
    raise ValueError("value")


def always(x: Optional[float]) -> float:
    if x is None:
        raise ValueError("x is required")
    raise ValueError("never")


def lookup(x: Optional[float]) -> float:
    if x is None:
        raise KeyError("x is required")
    raise LookupError("never")


def test_a_value_at_one_point_of_a_none_a_type_clause_admits_is_on_the_policy_row():
    text = ("for x in [0, 1] : float|absent, y in {0, 0.123456, 1}, "
            "raises(f(x, y), ValueError)")
    rows = {p.name: p for p in mathema.check(two_rare, claims=[claim(text, name="c")]).probes}
    assert rows["c"].verdict != "falsified", (rows["c"].verdict, rows["c"].note)
    assert "returns 1.0" in (rows["absent[x]"].note or ""), rows["absent[x]"].note


@pytest.mark.parametrize("spelling", ["{1, None}", "[0, 1] | {None}"])
def test_a_value_at_one_point_of_a_finite_other_falsifies(spelling):
    text = f"for x in {spelling}, y in {{0, 0.123456, 1}}, raises(f(x, y), ValueError)"
    rec = mathema.check(two_rare, claims=[claim(text, name="c")])
    rows = {p.name: p for p in rec.probes}
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].note)
    assert rows["c"].counterexample.startswith("x = None, y = 0.123456"), \
        rows["c"].counterexample


@pytest.mark.parametrize("text, fn", [
    ("for x in {0, None}, raises(f(x), ValueError)", always),
    ("for x in {None}, raises(f(x), ValueError)", always),
    ("for x in {0, None}, raises(f(x), Exception)", always),
    ("for x in {0, None}, raises(f(x), LookupError)", lookup),
    ("for x in {None}, raises(f(x), LookupError)", lookup),
])
def test_a_true_raises_claim_over_a_named_none_is_proven(text, fn):
    (row,) = check_conjectures(fn, [claim(text)])
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
