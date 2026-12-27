# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A premise is read as written, term by term. Every root, logarithm,
division and fractional power in it must have a value over the whole
domain for derive to read the premise as total, whatever the term
simplifies to (`sqrt(x)**2` is not `x` where `x` is negative). A name
nothing declares is misspecified inside an `or` premise as it is alone.
A comparison that cannot apply to its values (a complex power against a
number) is not false: where the claim fails there the claim is
falsified, and the note says how to exclude the point; where the claim
holds there the point passes."""
import pytest

from mathema.conjecture import check_conjectures, claim

K = 5


def g(x):
    return x + 1


def _row(statement: str):
    rows = check_conjectures(g, [claim(statement)], float_companions=False)
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("statement", [
    "for x in [-1, 1], assuming sqrt(x)**2 >= 0, f(x) >= 1",
    "for x in {-1, 0, 1}, assuming sqrt(x)**2 >= 0, f(x) >= 1",
    "for x in [-1, 1], assuming sqrt(x)*sqrt(x) > 0.25, f(x) > 1",
    "for x in [-1, 1], assuming exp(log(x)) > 0.25, f(x) > 1",
    "for x in [-1, 1], assuming x/x >= 1, f(x) != 1",
])
def test_a_premise_that_simplifies_to_a_total_one_still_has_no_value(
        statement):
    row = _row(statement)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("statement", [
    "for x in {0, 1, 2, 3}, assuming QQ <= 2 or x <= 1, f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming x <= 1 or (x >= 2 and QQ <= 2), "
    "f(x) != 3",
    "for x in {0, 1, 2, 3}, assuming K <= 2 or x <= 1, f(x) != 3",
])
def test_an_undeclared_name_in_an_or_premise_is_misspecified(statement):
    row = _row(statement)
    assert row.verdict == "skipped:misspecified", (row.verdict, row.note)


def test_a_comparison_that_cannot_apply_falsifies_where_the_claim_fails():
    row = _row("for x in {-1, 0, 1}, assuming x**0.5 >= 0, f(x) >= 1")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = -1" in (row.counterexample or ""), row.counterexample
    words = f"{row.counterexample} {row.sketch} {row.note}"
    assert "assuming x >= 0" in words, words
    assert "complex" in words, words


def test_a_comparison_that_cannot_apply_passes_where_the_claim_holds():
    row = _row("for x in {-1, 0, 1}, assuming x**0.5 >= 0, f(x) >= 0")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


def test_a_complex_power_and_a_raising_root_read_differently():
    # at x = -1, x**0.5 is a complex value its comparison cannot apply
    # to, so the claim judges the point and fails there; sqrt(-1) raises,
    # so the premise has no value there and the point is undecided
    power = _row("for x in {-1, 0, 1}, assuming x**0.5 >= 0, f(x) >= 1")
    assert power.verdict == "falsified", (power.verdict, power.note)
    assert "x = -1" in (power.counterexample or ""), power.counterexample
    words = f"{power.counterexample} {power.sketch} {power.note}"
    assert "assuming x >= 0" in words or "complex" in words, words
    root = _row("for x in {-1, 0, 1}, assuming sqrt(x) >= 0, f(x) >= 1")
    assert root.verdict == "unknown", (root.verdict, root.note)


def opt(x):
    return None if x < 0 else x


@pytest.mark.parametrize("statement", [
    "for x in [-1, 1], assuming x**0.5 >= 0, f(x) > 0",
    "for x in [-1, 1], assuming opt(x) >= 0, f(x) > 0",
])
def test_a_falsification_on_an_interval_names_the_fix(statement):
    row = _row(statement)
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "treat the value as complex" in (row.note or ""), row.note


@pytest.mark.parametrize("power", ["1/3", "2/3"])
def test_a_fraction_exponent_names_its_base_kept_nonnegative(power):
    row = _row(f"for x in {{-1, 0, 1}}, assuming x**({power}) >= 0, "
               f"f(x) >= 1")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    words = f"{row.counterexample} {row.sketch} {row.note}"
    assert "assuming x >= 0" in words, words
