# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A point where a premise has a part mathema cannot read is not a point
outside the premise. A premise joined by `or` whose alternative calls a
helper, or the function under test by its own name, is read with that
call made, on a finite set and on an interval, with real arguments and
with `None` passed as written, so a claim false at a point the premise
admits is falsified, never proven over the points that remain. A
premise calling a name bound nowhere leaves the claim undecided, with
the premise named. A true claim of the same shape is still proven."""
import pytest

from mathema.conjecture import check_conjectures, claim


def g(x):
    return x + 1


def k(x):
    return x


def h(x, y=None):
    if y is None:
        return x
    return -x


def _row(fn, statement: str):
    rows = check_conjectures(fn, [claim(statement)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and k(x) <= 2), "
    "f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and k(x) <= 2), "
    "g(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or k(x) <= 2, f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and g(x) <= 3), "
    "f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and g(x) <= 3), "
    "g(x) != 3",
    "for x in [0, 10], assuming x <= 1 or (x >= 2 and k(x) <= 2.5), "
    "f(x) <= 3",
    "for x in [0, 10], assuming x <= 1 or (x >= 2 and g(x) <= 3.5), "
    "g(x) <= 3",
])
def test_a_claim_false_where_an_or_premise_holds_is_falsified(statement):
    row = _row(g, statement)
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming x <= 0 or (x >= 2 and k(x) <= 2), "
    "f(x, None) != 2",
    "for x in {0, 1, 2, 3}, assuming x <= 0 or (x >= 2 and k(x) <= 2), "
    "h(x, None) != 2",
    "for x in {0, 1, 2, 3}, assuming x <= 0 or (x >= 2 and h(x, None) <= 2), "
    "f(x, None) != 2",
    "for x in {0, 1, 2, 3}, assuming x <= 0 or h(x, None) >= 2, "
    "f(x, None) != 2",
])
def test_a_claim_passing_none_false_where_an_or_premise_holds_is_falsified(
        statement):
    row = _row(h, statement)
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and nosuch(x) <= 2), "
    "f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or nosuch(x) <= 2, f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x >= 2 and nosuch(x) <= 2, f(x) != 4",
])
def test_a_premise_calling_a_name_bound_nowhere_decides_nothing(statement):
    row = _row(g, statement)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    assert "nosuch" in (row.note or ""), row.note


@pytest.mark.parametrize("call", ["f", "g"])
def test_a_true_claim_resting_on_an_or_premise_is_proven(call):
    row = _row(g, "for x in {0, 1, 2, 3}, assuming x <= 1 or "
                  f"(x >= 2 and k(x) <= 2), {call}(x) != 4")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
