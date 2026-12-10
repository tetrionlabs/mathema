# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A value claim whose domain lists a missing value beside values that
are not one finite sweep (`[0, 1] | absent`, `{1, None}` with another
variable over an interval) is run at that missing value, each other
variable taking a few values of its binding: its members, or an
interval's ends and midpoint. A failure there falsifies the claim with
the point as the witness; a claim that holds there keeps its reading."""
import pytest

from mathema.conjecture import check_conjectures, claim


def none_in_band(x, y):
    if x is None and 0.25 < y < 0.75:
        return 1.0
    return 0.0


def zero(x, y):
    return 0.0


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("text, point", [
    ("for x in [0, 1] | absent, f(x, 0.5) == 0", "x = None"),
    ("for x in [0, 1] | absent, y in [0, 1], f(x, y) == 0",
     "x = None, y = 0.5"),
    ("for x in {1, None}, y in [0, 1], f(x, y) == 0", "x = None, y = 0.5"),
])
def test_a_failure_at_a_listed_missing_value_falsifies(text, point):
    p = _row(none_in_band, text)
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert point in (p.counterexample or ""), p.counterexample


@pytest.mark.parametrize("text", [
    "for x in [0, 1] | absent, f(x, 0.5) == 0",
    "for x in {1, None}, y in [0, 1], f(x, y) == 0",
])
def test_a_claim_that_holds_at_the_listed_missing_value_is_not_falsified(
        text):
    p = _row(zero, text)
    assert p.verdict in ("proven", "holds"), \
        (p.verdict, p.route, p.counterexample, p.note)


def test_a_domain_that_lists_no_missing_value_is_read_as_before():
    p = _row(none_in_band, "for x in [0, 1], f(x, 0.5) == 0")
    assert p.verdict in ("proven", "holds"), \
        (p.verdict, p.route, p.counterexample, p.note)
