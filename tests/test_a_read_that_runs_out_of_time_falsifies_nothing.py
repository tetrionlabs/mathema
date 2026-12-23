# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim side with no float value at a point is read exactly before the
point is judged. When that exact reading hits the fast wall-clock cap it
says nothing about the side's value: the point is undecided, never a
counterexample, and is not counted among the checked points. After one
reading hits the cap, no later draw's side is read exactly: such draws
are undecided too, while a counterexample found another way still
falsifies. The row says a reading hit the cap and where. A reading that
finishes keeps its verdict, a side with no real value still falsifies,
and a claim false where its side has a value is still falsified."""
import math
import sys
import time

import pytest

import mathema._timeout as T
import mathema.conjecture as C
from mathema._timeout import _EXPIRED, FAST_TIMEOUT_SECONDS, _WallClockExpired
from mathema.conjecture import check_conjectures, claim


def summed(x):
    return math.fsum([x])


def opaque_identity(x):
    return math.fsum([x])


def negated(x):
    return -math.fsum([x])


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
CAP_NOTE = (f"reading the claim's own side exactly hit the "
            f"{FAST_TIMEOUT_SECONDS}s wall-clock cap at x = ")
NO_LATER_READ = "and no later draw's side was read exactly"


@pytest.mark.parametrize("fn, text, route", UNDERFLOWS)
def test_a_reading_that_hits_the_cap_leaves_the_point_undecided(
        capped, fn, text, route):
    p = _row(fn, text, route)
    assert len(capped) == 1, "no side is read exactly after the cap"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert p.counterexample is None, p.counterexample
    note = p.note or ""
    assert "the claim's own side could not be evaluated at" in note, note
    assert CAP_NOTE in note and NO_LATER_READ in note, note
    assert "read exactly it has a value" not in note, note


@pytest.mark.parametrize("fn, text, route", UNDERFLOWS)
def test_a_reading_that_finishes_keeps_its_verdict(finished, fn, text, route):
    p = _row(fn, text, route)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert "read exactly it has a value" in (p.note or ""), p.note
    assert CAP_WORDS not in (p.note or ""), p.note


@pytest.mark.parametrize("fn, text", sorted(
    {(fn, text) for fn, text, _route in UNDERFLOWS},
    key=lambda case: (case[0].__name__, case[1])))
def test_a_capped_point_is_not_counted_among_the_checked(
        monkeypatch, fn, text):
    """On the probe route a row's `n` counts the checked points."""
    route = "probe"
    real = C._claim_side_has_exact_value
    read_through = _row(fn, text, route)
    assert read_through.n > 0

    def expires(*args, **kwargs):
        raise _WallClockExpired(_EXPIRED)

    monkeypatch.setattr(C, "_claim_side_has_exact_value", expires)
    capped = _row(fn, text, route)
    monkeypatch.setattr(C, "_claim_side_has_exact_value", real)
    assert capped.n == read_through.n, (capped.n, read_through.n)


def test_the_cap_is_named_when_an_earlier_point_was_undecided_another_way(
        capped):
    p = _row(negated, "for x in R, log(exp(f(x)) * 2) == f(x) + log(2)")
    assert len(capped) == 1
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    note = p.note or ""
    assert "first at x = -1e+06: the claim's own side raised OverflowError" \
        in note, note
    assert CAP_NOTE + "1e+06" in note, note


@pytest.mark.parametrize("route", ["probe", "best", "derive"])
def test_a_counterexample_after_a_capped_reading_still_falsifies(
        capped, route):
    p = _row(summed, "for x in [-1000, 10], log(exp(f(x))) <= f(x) - (f(x) > 5)",
             route)
    assert len(capped) == 1, "no side is read exactly after the cap"
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert (p.counterexample or "").startswith("x = 9.9"), p.counterexample
    assert CAP_NOTE in (p.note or ""), p.note


def test_a_reading_the_timer_stops_leaves_the_point_undecided(monkeypatch):
    """A side reading that runs for seconds, under a cap shortened to a
    fifth of a second for that reading alone: the real timer stops it."""
    reads = []
    real_cap = T._with_timeout

    def slow(*args, **kwargs):
        reads.append(args)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(0.05)
        return True

    def short_for_the_side_reading(func, seconds=5):
        if sys._getframe(1).f_code.co_name == "_claim_side_valued_exactly":
            seconds = 0.2
        return real_cap(func, seconds)

    monkeypatch.setattr(C, "_claim_side_has_exact_value", slow)
    monkeypatch.setattr(T, "_with_timeout", short_for_the_side_reading)
    started = time.monotonic()
    p = _row(summed, "for x in R, log(exp(f(x))) == f(x)", "probe")
    assert len(reads) == 1
    assert time.monotonic() - started < 60
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert CAP_NOTE in (p.note or ""), p.note
    assert "read exactly it has a value" not in (p.note or ""), p.note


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
    assert len(capped) == 1
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert CAP_NOTE in (p.note or ""), p.note


@pytest.mark.parametrize("route", ["best", "derive"])
def test_a_claim_false_where_its_side_has_a_value_is_still_falsified(
        capped, route):
    p = _row(summed, "for x in R, log(exp(f(x))) == f(x) + 1", route)
    assert p.verdict == "falsified", (p.verdict, p.note)
