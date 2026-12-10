# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A missing value a type clause admits (`: float|nan`, `: float|absent`)
belongs to the missing-value policy, not to the mathematics of the
claim. What f does there is run and reported on the policy row
(`at nan: returns 0.0`), and never falsifies the value claim. A premise
that names the value itself (`assuming x == None`) makes it a point of
the claim, which that point then decides."""
import math
from typing import Optional

import mathema


def nan_returns(x: float) -> float:
    if math.isnan(x):
        return 0.0
    if x < 0:
        raise ValueError("neg")
    return x


def none_returns(x: Optional[float]) -> float:
    if x is None:
        return 0.0
    if x < 0:
        raise ValueError("neg")
    return x


def square_or_zero(x: float) -> float:
    if x != x:
        return 0.0
    return x * x


def one_at_none(x: Optional[float]) -> float:
    if x is None:
        return 1.0
    return 0.0


def _rows(fn, text):
    rows = mathema.check(fn, [text]).probes
    return rows[0], {r.name: r for r in rows}


def test_a_raise_claim_holds_and_the_nan_behaviour_is_on_the_policy_row():
    row, rows = _rows(nan_returns, "for x in [-5, -1] : float|nan, raises(f(x), ValueError)")
    assert row.verdict == "holds", (row.verdict, row.note)
    assert "at nan: returns 0.0" in (rows["missing[x]"].note or ""), rows["missing[x]"].note


def test_a_raise_claim_is_proven_and_the_none_behaviour_is_on_the_policy_row():
    row, rows = _rows(none_returns,
                      "for x in [-5, -1] : float|absent, raises(f(x), ValueError)")
    assert row.verdict == "proven", (row.verdict, row.note)
    assert "at None: returns 0.0" in (rows["absent[x]"].note or ""), rows["absent[x]"].note


def test_a_value_claim_is_proven_and_the_nan_behaviour_is_on_the_policy_row():
    row, rows = _rows(square_or_zero, "for x in [1, 2] : float|nan, f(x) >= 1")
    assert row.verdict == "proven", (row.verdict, row.note)
    assert "at nan: returns 0.0" in (rows["missing[x]"].note or ""), rows["missing[x]"].note


def test_a_value_claim_is_not_falsified_where_f_breaks_it_at_an_admitted_none():
    row, rows = _rows(one_at_none, "for x in [0, 1] : float|absent, f(x) == 0")
    assert row.verdict == "proven", (row.verdict, row.note)
    assert "at None: returns 1.0" in (rows["absent[x]"].note or ""), rows["absent[x]"].note


def test_a_premise_naming_none_makes_it_the_claims_own_point():
    row, _rows_by_name = _rows(
        one_at_none, "for x in [0, 1] : float|absent, assuming x == None, f(x) == 0")
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample == "x = None", row.counterexample


def raises_by_y(x: float, y: float) -> float:
    if y > 0.5:
        raise ValueError("y")
    if x != x:
        raise KeyError("nan")
    return 1.0


def test_a_raise_that_a_present_value_also_raises_is_said_as_such():
    row, rows = _rows(raises_by_y, "for x in [0, 1] : float|nan, y in {0.7}, "
                                   "raises(f(x, y), ValueError)")
    assert row.verdict == "proven", (row.verdict, row.note)
    note = rows["missing[x]"].note or ""
    assert "at nan: raises ValueError, as it does with a value present" in note, note
