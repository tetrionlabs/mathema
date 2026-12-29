# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A premise with no value at a point (a function it calls raises
there, its own arithmetic divides by zero, or it reads a name bound
nowhere) neither admits nor excludes the point; a name nothing
declares at all is misspecified. Where the claim holds
there the point passes; where it fails, or cannot be read, the point
is undecided: never a counterexample, and the claim reads unknown
naming the premise part, never proven or holds over the points that
remain."""
from dataclasses import dataclass

import pytest

from mathema.conjecture import check_conjectures, claim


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


def _row(statement: str):
    rows = check_conjectures(g, [claim(statement)], float_companions=False)
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("statement, part", [
    ("for x in {0, 1, 2, 3}, assuming kr(x) <= 2, f(x) != 3", "kr(x)"),
    ("for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and kr(x) <= 2), "
     "f(x) != 3", "kr(x)"),
    ("for x in {0, 1, 2, 3}, assuming x != 2 or kr(x) <= 2, f(x) != 3",
     "kr(x)"),
    ("for x in {0, 1, 2, 3}, assuming 1/(x-2) > -10, f(x) != 3", "-10"),
    ("for x in [0, 3], assuming x <= 1 or kr2(x) <= 5, f(x) < 3", "kr2(x)"),
    ("for x in [0, 3], assuming kr2(x) <= 5, f(x) < 3.5", "kr2(x)"),
    ("for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and missing.lim <= 2), "
     "f(x) != 3", "missing"),
])
def test_a_claim_failing_where_its_premise_has_no_value_is_unknown(
        statement, part):
    row = _row(statement)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    assert row.counterexample is None, row.counterexample
    assert part in (row.note or ""), row.note


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming x <= 1 or x == 2 and nope.attr <= 2, "
    "f(x) != 3",
    "for x in [0, 3], assuming x <= 1 or (x >= 2 and nope.attr <= 2), "
    "f(x) < 3",
])
def test_a_name_nothing_declares_in_an_or_premise_is_misspecified(statement):
    row = _row(statement)
    assert row.verdict == "skipped:misspecified", (row.verdict, row.note)
    assert "nope" in (row.note or ""), row.note


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming kr(x) <= 2, f(x) != 99",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and kr(x) <= 2), "
    "f(x) != 99",
    "for x in {0, 1, 2, 3}, assuming x != 2 or kr(x) <= 2, f(x) != 99",
    "for x in {0, 1, 2, 3}, assuming 1/(x-2) > -10, f(x) != 99",
])
def test_a_claim_holding_where_its_premise_has_no_value_is_proven(statement):
    row = _row(statement)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("statement", [
    "for x in [0, 3], assuming x <= 1 or kr2(x) <= 5, f(x) < 99",
    "for x in [0, 3], assuming kr2(x) <= 5, f(x) < 99",
])
def test_an_interval_claim_holding_where_its_premise_has_no_value_holds(
        statement):
    row = _row(statement)
    assert row.verdict in ("proven", "holds"), (row.verdict, row.route,
                                                row.note)


def test_a_claim_false_where_its_premise_holds_is_still_falsified():
    row = _row("for x in {0, 1, 2, 3}, assuming kr(x) <= 3, f(x) != 4")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = 3" in (row.counterexample or ""), row.counterexample


@dataclass
class _Link:
    lhs: str
    relation: str
    rhs: str

    def text(self) -> str:
        return f"{self.lhs} {self.relation} {self.rhs}"


def test_a_premise_link_spelled_as_f_keeps_its_type():
    from mathema.conjecture import _premise_link_as_f
    link = _premise_link_as_f(_Link("g(x)", "<=", "2"), frozenset({"g"}))
    assert isinstance(link, _Link)
    assert link.text() == "f(x) <= 2"
