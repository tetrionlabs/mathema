# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim that states None as a value f gives (`f(x) == None`) declares
that absence, as a return type of `Optional[...]` does: a None f returns
from present inputs is then the value claimed, whether or not the return
type is annotated, and whatever the route that decides the claim (the
claim's own call, a sweep of a finite set, the probe, the float64 line
under a proven claim). A function that returns a value where the claim
says None still fails it.

The declaration is the claim's compared side being None. A None passed
as an argument (`f(x, None)`) is an input, and declares nothing about
what f returns: a claim that does not state None as a side keeps the
rule that a None the return type does not declare is no value.
"""
from __future__ import annotations

import pytest

import mathema
from mathema.claims import check_conjectures, claim


def none_plain(x):
    return None


def none_float(x: float) -> float:
    return None


def zero(x: float) -> float:
    return 0.0


def pair(x, y):
    return None


_LAWS = ["f(1) == None",
         "for x in {0, 1}, f(x) == None",
         "for x in [0, 1], f(x) == None"]

_ROUTES = [None, "derive", "probe"]


def _row(fn, law, route=None):
    kw = {} if route is None else {"route": route}
    (p,) = check_conjectures(fn, [claim(law, **kw)], float_companions=False)
    return p


@pytest.mark.parametrize("fn", [none_plain, none_float])
@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("law", _LAWS)
def test_a_none_the_claim_states_is_the_value_claimed(fn, law, route):
    p = _row(fn, law, route)
    assert p.verdict in ("proven", "holds"), (p.verdict, p.route,
                                              p.counterexample)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("law", _LAWS)
def test_a_value_where_the_claim_states_none_still_fails(law, route):
    p = _row(zero, law, route)
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "0 vs None" in (p.counterexample or ""), p.counterexample


@pytest.mark.parametrize("fn", [none_plain, none_float])
def test_the_float_line_under_a_proven_claim_holds(fn):
    rec = mathema.check(fn, claims=[claim("for x in [0, 1], f(x) == None",
                                          name="c")])
    rows = {p.name: p for p in rec.probes}
    assert rows["c"].verdict == "proven", rows["c"].verdict
    assert rows["c[float]"].verdict == "holds", (
        rows["c[float]"].verdict, rows["c[float]"].counterexample)


@pytest.mark.parametrize("law, route", [
    ("f(1, None) == f(1, 1)", None),
    ("f(1, None) == f(1, 1)", "probe"),
    ("for x in {0, 1}, f(x, None) == f(x, 1)", "probe"),
])
def test_a_none_passed_as_an_argument_declares_nothing(law, route):
    p = _row(pair, law, route)
    assert p.verdict == "falsified", (p.verdict, p.route)
    assert "f returned None from present inputs" in (p.counterexample or ""), \
        p.counterexample


def test_a_claim_that_states_no_none_keeps_the_rule():
    p = _row(none_float, "for x in {0, 1}, f(x) == f(x)", "probe")
    assert p.verdict == "falsified", (p.verdict, p.route)
    assert "f returned None from present inputs" in (p.counterexample or ""), \
        p.counterexample
