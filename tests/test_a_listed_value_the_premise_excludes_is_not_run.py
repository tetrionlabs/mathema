# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A listed missing value is a point of the claim only where the claim's
premises admit it. With `assuming x != None`, the None that
`x in {1, 2, None}` lists is no point of the claim, so what f does there
neither falsifies the claim nor leaves it short of a proof, on every
route and for a claim that cannot be evaluated at a point (a raises
claim) as for a value claim."""
from typing import Optional

import pytest

from mathema.conjecture import check_conjectures, claim


def f(x, k):
    if x is None:
        return 0
    return x + k


def r(x, k):
    if x is None:
        return 0.0
    if x > 0:
        raise ValueError("pos")
    return x


_FINITE = "for x in {1, 2, None}, k in {1, 2}, assuming x != None, f(x, k) >= 2"
_INTERVAL = "for x in {1, 2, None}, k in [1, 2], assuming x != None, f(x, k) >= 2"
_RAISES_FINITE = ("for x in {1, 2, None}, k in {1, 2}, assuming x != None, "
                  "raises(f(x, k), ValueError)")
_RAISES_INTERVAL = ("for x in {1, 2, None}, k in [0, 1], assuming x != None, "
                    "raises(f(x, k), ValueError)")


def _row(fn, text, route):
    (row,) = check_conjectures(fn, [claim(text, route=route)], float_companions=False)
    return row


@pytest.mark.parametrize("text", [_FINITE, _INTERVAL], ids=["finite", "interval"])
@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_value_claim_is_proven_with_the_excluded_value_left_alone(text, route):
    row = _row(f, text, route)
    assert row.verdict == "proven", (row.verdict, row.route, row.note, row.sketch)


@pytest.mark.parametrize("text", [_FINITE, _INTERVAL], ids=["finite", "interval"])
def test_a_value_claim_on_the_probe_route_is_not_falsified_there(text):
    row = _row(f, text, "probe")
    assert row.verdict in ("holds", "proven"), (row.verdict, row.route, row.note)


@pytest.mark.parametrize("text", [_RAISES_FINITE, _RAISES_INTERVAL],
                         ids=["finite", "interval"])
@pytest.mark.parametrize("route", ["derive", "probe", "best"])
def test_a_raises_claim_is_not_falsified_at_the_excluded_value(text, route):
    row = _row(r, text, route)
    assert row.verdict != "falsified", (row.verdict, row.route, row.counterexample,
                                        row.note)
    assert "None" not in (row.counterexample or ""), row.counterexample


def none_under_bool(x: Optional[float]) -> bool:
    if x is None:
        return None  # type: ignore[return-value]
    return True


@pytest.mark.parametrize("spelling", ["{0, 1, None}", "[0, 1] | {None}"])
def test_a_result_the_return_type_does_not_admit_is_not_judged_where_excluded(spelling):
    (row,) = check_conjectures(none_under_bool, [claim(
        f"for x in {spelling}, assuming x != None, f(x) >= 0")])
    assert row.verdict != "falsified", (row.verdict, row.counterexample, row.note)


_OR_VALUE = "for x in {1, 2, None}, k in %s, assuming x != None or k > 5, f(x, k) >= 2"
_OR_RAISES = ("for x in {1, 2, None}, k in %s, assuming x != None or k > 5, "
              "raises(f(x, k), ValueError)")


@pytest.mark.parametrize("route", ["derive", "probe", "best"])
@pytest.mark.parametrize("fn, text", [(f, _OR_VALUE), (r, _OR_RAISES)], ids=["value", "raises"])
def test_a_premise_joined_by_or_is_read_at_the_listed_value(fn, text, route):
    excluded = _row(fn, text % "{1, 2}", route)
    assert excluded.verdict != "falsified", (excluded.verdict, excluded.counterexample)
    admitted = _row(fn, text % "{1, 6}", route)
    assert admitted.verdict == "falsified", (admitted.verdict, admitted.note)
    assert (admitted.counterexample or "").startswith("x = None, k = 6"), \
        admitted.counterexample
