# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim side with no float value at a point is read exactly before the
point is judged. When that exact reading hits the fast wall-clock cap it
says nothing about the side's value: the point is undecided, never a
counterexample, and the row says the reading hit the cap. A reading that
finishes keeps its verdict, a side with no real value still falsifies,
and a claim false where its side has a value is still falsified."""
import math

import pytest

import mathema.conjecture as C
from mathema._timeout import _EXPIRED, FAST_TIMEOUT_SECONDS, _WallClockExpired
from mathema.conjecture import check_conjectures, claim


def summed(x):
    return math.fsum([x])


def opaque_identity(x):
    return math.fsum([x])


def _row(fn, text, route="best"):
    rows = check_conjectures(fn, [claim(text, route=route)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.fixture
def capped(monkeypatch):
    """The exact reading of a claim side runs past the fast cap: the cap's
    own expiry is raised inside `_with_timeout`, which turns it into the
    TimeoutError a cap that fires gives."""
    reads = []

    def expires(*args, **kwargs):
        reads.append(args)
        raise _WallClockExpired(_EXPIRED)

    monkeypatch.setattr(C, "_claim_side_has_exact_value", expires)
    return reads


@pytest.fixture
def finished(monkeypatch):
    """The exact reading of a claim side runs to its end, counted."""
    reads = []
    real = C._claim_side_has_exact_value

    def counted(*args, **kwargs):
        reads.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(C, "_claim_side_has_exact_value", counted)
    return reads


UNDERFLOWS = [
    (summed, "for x in R, log(exp(f(x))) == f(x)", "best"),
    (summed, "for x in R, exp(f(x)) / exp(f(x)) == 1", "derive"),
    (opaque_identity, "for x in R, log(exp(f(x)) * 2) == f(x) + log(2)", "best"),
    (summed, "for x in R, log(exp(f(x))) == f(x)", "derive"),
    (summed, "for x in R, 1 / exp(f(x)) > 0", "derive"),
]

CAP_WORDS = f"hit the {FAST_TIMEOUT_SECONDS}s wall-clock cap"


@pytest.mark.parametrize("fn, text, route", UNDERFLOWS)
def test_a_reading_that_hits_the_cap_leaves_the_point_undecided(
        capped, fn, text, route):
    p = _row(fn, text, route)
    assert capped, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert p.counterexample is None, p.counterexample
    note = p.note or ""
    assert "the claim's own side could not be evaluated at" in note, note
    assert f"and reading it exactly {CAP_WORDS}" in note, note
    assert "read exactly it has a value" not in note, note


@pytest.mark.parametrize("fn, text, route", UNDERFLOWS)
def test_a_reading_that_finishes_keeps_its_verdict(finished, fn, text, route):
    p = _row(fn, text, route)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert "read exactly it has a value" in (p.note or ""), p.note
    assert CAP_WORDS not in (p.note or ""), p.note


@pytest.mark.parametrize("text", [
    "for x in [-2, -1], log(f(x)) == log(f(x))",
    "for x in [-2, -1], sqrt(f(x)) * sqrt(f(x)) == f(x)",
])
def test_a_side_with_no_real_value_read_to_the_end_still_falsifies(
        finished, text):
    p = _row(summed, text)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "has no real value here" in (p.counterexample or ""), \
        p.counterexample


@pytest.mark.parametrize("text", [
    "for x in [-2, -1], log(f(x)) == log(f(x))",
    "for x in [-2, -1], sqrt(f(x)) * sqrt(f(x)) == f(x)",
])
def test_a_side_whose_reading_hits_the_cap_is_neither_falsified_nor_shown(
        capped, text):
    p = _row(summed, text)
    assert capped, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert CAP_WORDS in (p.note or ""), p.note


@pytest.mark.parametrize("route", ["best", "derive"])
def test_a_claim_false_where_its_side_has_a_value_is_still_falsified(
        capped, route):
    p = _row(summed, "for x in R, log(exp(f(x))) == f(x) + 1", route)
    assert p.verdict == "falsified", (p.verdict, p.note)
