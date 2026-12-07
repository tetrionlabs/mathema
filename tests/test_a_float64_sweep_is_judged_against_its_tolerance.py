# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A sweep that tries every point of a finite domain decides each point
with no exact reading by its float64 computation, against a tolerance
t. For `==`, the orderings and `!=`, t is float64's own precision at
the point. For `~=`, t is the larger of ε (the declared tolerance, else
1e-9) and that precision. Every point within t proves the claim on
`derive:brute_force:within_float64`, naming the tolerance used. A
point of a claim with no `~=` that misses by more than float64's
precision leaves the claim unknown, even inside mathema's default
computation allowance: the result names the largest miss and its
point, and offers `~=` with an ε that covers it. Sampling proves
nothing: a claim the probe decides is never proven.

Each body reads its factor from a module constant, which has no exact
reading, and runs a `while` loop so derive cannot read it."""
import re

import pytest

from mathema.conjecture import check_conjectures, claim

#: 0.1 read from outside the body: 3 * TENTH misses 3/10 by one ulp
TENTH = 0.1
#: a factor off by a relative 1e-11: thousands of ulps, inside the
#: default allowance's relative 1e-7
OFF_TENTH = 0.1 * (1 + 1e-11)
#: one, read from outside the body
ONE = 1.0


def _spin():
    i = 0
    while i < 3:
        i += 1


def tenth(x: float) -> float:
    _spin()
    return x * TENTH


def off_tenth(x: float) -> float:
    _spin()
    return x * OFF_TENTH


def big_tenth(x: float) -> float:
    # values near 1e9, where float64's precision is far coarser than
    # the default ε of 1e-9
    _spin()
    return x * TENTH * ONE


def _row(fn, text, **kw):
    (row,) = check_conjectures(fn, [claim(text, **kw)])
    return row


def _tolerance(row) -> dict:
    return (row.meta or {}).get("mathema.sweep_precision", {}).get("tolerance") or {}


def test_a_miss_within_float64s_precision_is_proven_naming_the_tolerance():
    row = _row(tenth, "for x in {1, 3}, f(x) == x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "float64 precision", row.meta
    assert 0 < used.get("value", 0) < 1e-15, used
    assert "tolerance" in row.note and "float64's precision" in row.note, row.note


@pytest.mark.parametrize("text", [
    "for x in {1, 3, 7}, f(x) == x / 10",
    "for x in {1, 3, 7}, f(x) <= x / 10",
], ids=["equality", "ordering"])
def test_a_miss_beyond_float64s_precision_is_unknown_and_offers_approx(text):
    row = _row(off_tenth, text)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    found = row.meta["mathema.sweep_precision"]
    assert found["at"] == "x = 7", found
    assert 6e-12 < found["largest_delta"] < 8e-12, found
    offered = re.search(r"~= with ε = ([0-9.e+-]+)", row.note)
    assert offered, row.note
    assert float(offered.group(1)) >= found["largest_delta"], row.note
    assert "x = 7" in row.note, row.note


def test_approx_takes_its_default_epsilon_where_that_is_larger():
    row = _row(off_tenth, "for x in {1, 3, 7}, f(x) ~= x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "epsilon", row.meta
    assert used.get("value") == 1e-9, used


def test_approx_takes_float64s_precision_where_that_is_larger():
    # near 1e9 float64's precision is about 1e-7, above the default ε
    row = _row(big_tenth, "for x in {1e10, 3e10}, f(x) ~= x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "float64 precision", row.meta
    assert used.get("value") > 1e-9, used


def test_a_declared_epsilon_is_the_tolerance_of_approx():
    row = _row(off_tenth, "for x in {1, 3, 7}, f(x) ~= x / 10", tolerance=1e-10)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    used = _tolerance(row)
    assert used.get("source") == "epsilon", row.meta
    assert used.get("value") == 1e-10, used


@pytest.mark.parametrize("fn, text", [
    (tenth, "for x in [0, 1], f(x) == x / 10"),
    (off_tenth, "for x in [0, 1], f(x) ~= x / 10"),
    (tenth, "for x in [0, 1], f(x) <= x"),
], ids=["equality", "approx", "ordering"])
def test_a_claim_the_probe_decides_is_never_proven(fn, text):
    row = _row(fn, text)
    assert (row.route or "").startswith("probe"), (row.route, row.note)
    assert row.verdict != "proven", (row.verdict, row.route, row.note)
