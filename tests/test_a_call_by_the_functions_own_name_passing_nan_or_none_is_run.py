# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim may call the function under test by its own name (`g(nan,
0.5)` in a claim about `g`) as well as by `f`. A call that passes nan as
written, or the literal None, is the same call under either spelling:
derive never reads that value as a real number, and the call is run, so
a function that answers differently there is falsified at that point.
Issue #124."""
import math

import pytest

from mathema.conjecture import check_conjectures, claim


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


def g(x, y):
    if x != x and 0.25 < y < 0.75:
        return 1.0
    return 0.0


def h(x, y):
    if x is None and 0.25 < y < 0.75:
        return 1.0
    return 0.0


@pytest.mark.parametrize("call", [
    "f(nan, 0.5)", "g(nan, 0.5)",
    "f(inf - inf, 0.5)", "g(inf - inf, 0.5)",
    "f(x=nan, y=0.5)", "g(x=nan, y=0.5)",
])
def test_a_call_passing_nan_is_run_under_either_spelling(call):
    p = _row(g, f"for x in {{1}}, {call} == 0")
    assert p.verdict == "falsified", (p.verdict, p.route, p.sketch, p.note)
    assert "x = nan" in (p.counterexample or ""), p.counterexample


@pytest.mark.parametrize("call", [
    "f(None, 0.5)", "h(None, 0.5)", "f(x=None, y=0.5)", "h(x=None, y=0.5)",
])
def test_a_call_passing_none_is_run_under_either_spelling(call):
    p = _row(h, f"for x in {{1}}, {call} == 0")
    assert p.verdict == "falsified", (p.verdict, p.route, p.sketch, p.note)
    assert "x = None" in (p.counterexample or ""), p.counterexample


@pytest.mark.parametrize("call", [
    "f(float('nan'), 0.5)", "g(float('nan'), 0.5)",
    "f(math.nan, 0.5)", "g(math.nan, 0.5)",
])
def test_a_nan_spelled_through_a_name_the_claim_does_not_run_is_never_proven(call):
    p = _row(g, f"for x in {{1}}, {call} == 0")
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch, p.note)
    assert p.verdict != "holds", (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("text", [
    "for x in {1}, g(nan, 0.5) == 1",
    "for x in {1}, g(nan, 0.9) == 0",
    "for x in [0, 1], g(x, nan) == 0",
])
def test_a_true_claim_by_the_own_name_passing_nan_is_not_falsified(text):
    p = _row(g, text)
    assert p.verdict in ("proven", "holds"), (p.verdict, p.sketch, p.note)


def test_a_true_claim_by_the_own_name_passing_none_is_not_falsified():
    p = _row(h, "for x in {1}, h(None, 0.5) == 1")
    assert p.verdict in ("proven", "holds"), (p.verdict, p.sketch, p.note)


@pytest.mark.parametrize("fn, text, shown", [
    (h, "for x in {1, None}, y in [0, 1], f(x, y) == 0", "x = None"),
    (h, "for x in {1, None}, y in [0, 1], h(x, y) == 0", "x = None"),
    (g, "for x in {1, nan}, y in [0, 1], f(x, y) == 0", "x = nan"),
    (g, "for x in {1, nan}, y in [0, 1], g(x, y) == 0", "x = nan"),
])
def test_a_missing_value_the_domain_lists_is_run_under_either_spelling(fn, text, shown):
    p = _row(fn, text)
    assert p.verdict == "falsified", (p.verdict, p.route, p.sketch, p.note)
    assert shown in (p.counterexample or ""), p.counterexample


# --- an infinity passed as written ------------------------------------------

def one_at_inf(x, y):
    if x == math.inf and 0.25 < y < 0.75:
        return 1.0
    return 0.0


@pytest.mark.parametrize("call", [
    "f(inf, 0.5)", "one_at_inf(inf, 0.5)", "f(x=inf, y=0.5)",
    "one_at_inf(x=inf, y=0.5)", "f(oo, 0.5)", "f(float('inf'), 0.5)",
])
def test_a_call_passing_inf_is_never_proven_where_it_fails(call):
    p = _row(one_at_inf, f"for x in {{1}}, {call} == 0")
    assert p.verdict in ("falsified", "unknown"), (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("call", ["f(inf, 0.5)", "one_at_inf(inf, 0.5)"])
def test_a_call_passing_inf_is_run(call):
    p = _row(one_at_inf, f"for x in {{1}}, {call} == 0")
    assert p.verdict == "falsified", (p.verdict, p.route, p.sketch, p.note)
    assert "x = inf" in (p.counterexample or ""), p.counterexample


@pytest.mark.parametrize("text", [
    "for x in {1}, f(inf, 0.5) == 1",
    "for x in {1}, one_at_inf(inf, 0.9) == 0",
    "for y in [0, 1], f(-inf, y) == 0",
])
def test_a_true_claim_passing_inf_is_not_falsified(text):
    p = _row(one_at_inf, text)
    assert p.verdict in ("proven", "holds"), (p.verdict, p.sketch, p.note)


# --- an infinity reached through a call or a product --------------------------

def cancels(x: float, y: float) -> float:
    return (x - x) + y


@pytest.mark.parametrize("arg", [
    "abs(-inf)", "max(inf, 0)", "min(inf, 1e309)", "pi*inf", "inf % 2", "y*inf",
])
def test_an_infinity_reached_through_a_call_or_product_is_never_proven(arg):
    p = _row(cancels, f"for y in [0, 1], f({arg}, y) == y")
    assert p.verdict not in ("proven", "holds"), (p.verdict, p.route, p.note)


def test_an_infinity_in_a_product_by_the_own_name_is_never_proven():
    p = _row(cancels, "for y in [0, 1], cancels(y*inf, y) == y")
    assert p.verdict not in ("proven", "holds"), (p.verdict, p.route, p.note)


@pytest.mark.parametrize("arg", ["1e309", "1e308*10", "-1e309"])
def test_a_literal_a_float_holds_as_an_infinity_never_holds_where_the_call_fails(arg):
    p = _row(cancels, f"for y in [0, 1], f({arg}, y) == y")
    assert p.verdict in ("falsified", "unknown"), (p.verdict, p.route, p.note)


def overflows_at_large_x(x: float, y: float) -> float:
    return x * x / x - x + y


@pytest.mark.parametrize("arg", ["min(inf, 1e200)", "max(-inf, 1e200)"])
def test_a_finite_argument_reached_through_an_infinity_is_not_falsified(arg):
    p = _row(overflows_at_large_x, f"for y in [0, 1], f({arg}, y) == y")
    assert p.verdict in ("proven", "holds"), (p.verdict, p.route, p.counterexample, p.note)


def test_a_witness_names_an_argument_reached_through_an_infinity():
    p = _row(cancels, "for y in [0, 1], f(abs(-inf), y) == y")
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "x = inf" in (p.counterexample or ""), p.counterexample
