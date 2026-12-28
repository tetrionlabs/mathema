# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A point a domain segment excludes (`for x in [0, 4], x != 2`) splits
the domain there, as the premise `assuming x != 2` does: derive proves
each side on its own interval, by interval evaluation over that side,
so `1/(x - 2) != 0` is proven without any assumption query. A claim
that fails at a point of either side is never proven, and the claim
over the whole interval, the excluded point kept, reads as before."""
import pytest
import sympy

from mathema.claims import check_conjectures, claim


def recip_gap(x):
    return 1.0 / (x - 2.0)


def ratio_gap(x):
    return (x - 1.0) / (x - 2.0)


def _derive(fn, statement):
    (p,) = check_conjectures(fn, [claim(statement, route="derive")])
    return p


@pytest.mark.parametrize("fn, statement", [
    (recip_gap, "for x in [0, 4], x != 2, f(x) != 0"),
    (ratio_gap, "for x in [0, 4], x != 2, f(x) != 1"),
])
def test_a_claim_true_on_both_sides_of_the_excluded_point_is_proven_piecewise(
        fn, statement):
    p = _derive(fn, statement)
    assert p.verdict == "proven", (statement, p.verdict, p.sketch)
    assert p.sketch.startswith("proven piecewise, split at x = 2"), p.sketch


@pytest.mark.parametrize("fn, statement", [
    (recip_gap, "for x in [0, 4], x != 2, f(x) != 0"),
    (ratio_gap, "for x in [0, 4], x != 2, f(x) != 1"),
])
def test_the_piecewise_proof_needs_no_assumption_query(fn, statement,
                                                       monkeypatch):
    monkeypatch.setattr(sympy, "ask", lambda *a, **k: None)
    p = _derive(fn, statement)
    assert p.verdict == "proven", (statement, p.verdict, p.sketch)
    assert p.sketch.startswith("proven piecewise, split at x = 2"), p.sketch


@pytest.mark.parametrize("fn, statement", [
    # 1/(x - 2) = 1 at x = 3
    (recip_gap, "for x in [0, 4], x != 2, f(x) != 1"),
    # 1/(x - 2) = -1 at x = 1
    (recip_gap, "for x in [0, 4], x != 2, f(x) > 0"),
    # (x - 1)/(x - 2) = 0 at x = 1
    (ratio_gap, "for x in [0, 4], x != 2, f(x) != 0"),
])
def test_a_claim_that_fails_beside_the_excluded_point_is_not_proven(
        fn, statement):
    p = _derive(fn, statement)
    assert p.verdict in ("falsified", "unknown"), (statement, p.verdict,
                                                   p.sketch)


def test_the_claim_over_the_whole_interval_keeps_its_verdict():
    p = _derive(recip_gap, "for x in [0, 4], f(x) != 0")
    assert (p.verdict, p.counterexample) == ("falsified", "x = 2")
