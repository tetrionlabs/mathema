# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Each named missing value of each parameter is judged with the other
parameters at their ordinary values and at their own named values. A
raise behind x's guard at x = None leaves x = None to x's policy row,
and y = None is still judged on its own: f(0.5, None) = -1 falsifies,
whichever route decides the claim. The note names the parameter whose
value raised."""
from typing import Optional

import pytest

import mathema
from mathema.conjecture import check_conjectures, claim


def f(x: Optional[float], y: Optional[float]) -> float:
    if x is None:
        raise ValueError("n")
    if y is None:
        return -1.0
    return x * x + y * y


def g(x: Optional[int], y: Optional[int]) -> int:
    if x is None:
        raise ValueError("n")
    if y is None:
        return -1
    return x * x + y * y


def right(x: Optional[float], y: Optional[float]) -> float:
    if x is None:
        raise ValueError("n")
    if y is None:
        return 0.0
    return x * x + y * y


FLOAT_TEXTS = [
    "for x in [0, 1] | {None}, y in [0, 1] | {None}, f(x, y) >= 0",
    "for x in [0, 1] : float|absent, y in [0, 1] | {None}, f(x, y) >= 0",
    "for x in {0.5, None}, y in [0, 1] | {None}, f(x, y) >= 0",
]
INT_TEXT = "for x in Z | {None}, y in Z | {None}, f(x, y) >= 0"


def _route(route):
    return {"route": route} if route else {}


@pytest.mark.parametrize("route", [None, "probe"])
@pytest.mark.parametrize("text", FLOAT_TEXTS)
def test_a_wrong_value_at_y_none_falsifies(text, route):
    (row,) = check_conjectures(f, [claim(text, **_route(route))])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "y = None" in (row.counterexample or ""), row.counterexample
    assert "x = None" not in (row.counterexample or ""), row.counterexample


@pytest.mark.parametrize("route", [None, "probe"])
def test_a_wrong_value_at_a_none_a_type_clause_admits_is_on_the_policy_row(route):
    text = "for x in [0, 1] : float|absent, y in [0, 1] : float|absent, f(x, y) >= 0"
    rows = {r.name: r for r in mathema.check(
        f, claims=[claim(text, name="c", **_route(route))]).probes}
    assert rows["c"].verdict != "falsified", (rows["c"].verdict, rows["c"].note)
    assert "at None: raises ValueError" in (rows["absent[x]"].note or ""), \
        rows["absent[x]"].note
    assert "at None: returns -1.0" in (rows["absent[y]"].note or ""), rows["absent[y]"].note


@pytest.mark.parametrize("route", [None, "probe", "derive"])
def test_the_integer_twin_falsifies_on_every_route(route):
    (row,) = check_conjectures(g, [claim(INT_TEXT, **_route(route))])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "y = None" in (row.counterexample or ""), row.counterexample


def test_the_mathematics_row_is_not_proven_over_a_wrong_named_value():
    rec = mathema.check(f, claims=[claim(FLOAT_TEXTS[0], name="c")])
    rows = {p.name: p for p in rec.probes}
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].note)


@pytest.mark.parametrize("route", [None, "probe"])
def test_the_raise_is_named_for_the_parameter_that_raised(route):
    rec = mathema.check(right, claims=[claim(FLOAT_TEXTS[0], name="c", **_route(route))])
    rows = {p.name: p for p in rec.probes}
    main = rows["c"]
    assert main.verdict in ("holds", "proven"), (main.verdict, main.note)
    note = main.note or ""
    assert "x = None raises ValueError" in note, note
    assert "y = None raised" not in note, note
