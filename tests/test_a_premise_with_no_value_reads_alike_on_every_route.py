# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A premise with no value at a point neither admits nor excludes it on
every route: derive's witness there, a symbolic or solver proof over the
region where the premise has a value, and a float-only failure all leave
the claim unknown where the claim fails there, never proven, holds or
falsified. `and` and `or` read a part with no value three ways: `A or B`
is true where either part is true, `A and B` false where either part is
false, and has no value otherwise, whatever the order of the parts."""
import pytest

from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import _smt

#: a case decided through derive's solver, which needs the optional z3
_NEEDS_Z3 = pytest.mark.skipif(not _smt.available(),
                               reason="needs the optional z3 dependency")


def g(x):
    return x + 1


def kr(x):
    if x == 2:
        raise ValueError("no value at 2")
    return x


def kr2(x):
    if x >= 2:
        raise ValueError("no value from 2")
    return x


def kband(x):
    if 1.5 < x < 1.6:
        raise ValueError("no value inside (1.5, 1.6)")
    return x


def _row(statement: str):
    rows = check_conjectures(g, [claim(statement)], float_companions=False)
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming kr(x) <= 9 or x >= 0, f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x >= 0 or kr(x) <= 9, f(x) != 3",
])
def test_an_or_with_a_true_part_admits_where_another_has_no_value(statement):
    row = _row(statement)
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = 2" in (row.counterexample or ""), row.counterexample


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming kr(x) <= 9 and x != 2, f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x != 2 and kr(x) <= 9, f(x) != 3",
])
def test_an_and_with_a_false_part_excludes_where_another_has_no_value(
        statement):
    row = _row(statement)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("statement, part", [
    ("for x in {0, 1, 2, 3}, assuming (x <= 1 or kr(x) <= 9) and x != 3, "
     "f(x) != 3", "kr(x)"),
    pytest.param("for x in [0, 3], assuming kband(x) <= 9, f(x) != 2.55",
                 "kband(x)", marks=_NEEDS_Z3),
    ("for x in {-1, 0, 1}, assuming sqrt(x) >= 0, f(x) >= 1", "sqrt(x)"),
    ("for x in [-1, 1], assuming sqrt(x) > 1/2, f(x) > 1", "sqrt(x)"),
    ("for x in [-1, 1], assuming sqrt(x) >= 0, f(x) >= 1", "sqrt(x)"),
    ("for x in [-1, 1], assuming 1/x > 1, f(x) > 1", "1/x"),
    ("for x in [0, 3], assuming kr2(x) <= 5, f(x) < 3", "kr2(x)"),
])
def test_a_claim_failing_where_its_premise_has_no_value_is_unknown(
        statement, part):
    row = _row(statement)
    assert row.verdict == "unknown", (row.verdict, row.route,
                                      row.counterexample, row.note)
    assert row.counterexample is None, row.counterexample
    assert part.replace(" ", "") in (row.note or "").replace(" ", ""), row.note


@pytest.mark.parametrize("statement", [
    "for x in [-1, 1], assuming sqrt(x) > 1/2, f(x) > -1",
    "for x in [0, 3], assuming kband(x) <= 9, f(x) < 4.5",
])
def test_a_claim_holding_where_its_premise_has_no_value_holds(statement):
    row = _row(statement)
    assert row.verdict in ("proven", "holds"), (row.verdict, row.route,
                                                row.note)


@pytest.mark.parametrize("statement", [
    pytest.param("for x in [0, 1], assuming sqrt(x) > 1/2, f(x) > 1",
                 marks=_NEEDS_Z3),
    "for x in {0, 1}, assuming sqrt(x) >= 0, f(x) >= 1",
])
def test_a_premise_with_a_value_everywhere_still_proves(statement):
    row = _row(statement)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
