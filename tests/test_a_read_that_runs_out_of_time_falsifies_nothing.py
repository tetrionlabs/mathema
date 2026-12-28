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
and a claim false where its side has a value is still falsified.

A side the exact reader cannot read (an np.float32 or a Fraction the
function returns) leaves the point undecided in the same way, and the
row says the side has no exact reading; later draws are still read
exactly."""
import math
import re
import sys
import time
from fractions import Fraction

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


def as_float32(x):
    import numpy as np
    return np.float32(x)


def _needs(fn):
    """The numpy cases run only where numpy is installed."""
    if fn is as_float32:
        pytest.importorskip("numpy")


def less_one(x):
    return x - 1


def as_fraction(x):
    return Fraction(x)


def _undecided_draws(note):
    found = re.search(r"could not be evaluated at (\d+) draw", note or "")
    return int(found.group(1)) if found else None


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
    assert _undecided_draws(read_through.note) is not None, read_through.note
    assert _undecided_draws(capped.note) == _undecided_draws(
        read_through.note), (capped.note, read_through.note)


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


# --- a side the exact reader cannot read --------------------------------------

UNREAD = [
    (fn, text)
    for fn in (as_float32, as_fraction)
    for text in ("for x in [-1000, 1000], 1 / exp(f(x)) > 0",
                 "for x in [-1000, 1000], log(exp(f(x)) * 2) == f(x) + log(2)")
]
NO_EXACT_READING = "and it has no exact reading"


@pytest.mark.parametrize("fn, text", UNREAD)
def test_a_side_with_no_exact_reading_leaves_the_point_undecided(
        finished, fn, text):
    _needs(fn)
    p = _row(fn, text)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert p.counterexample is None, p.counterexample
    note = p.note or ""
    assert NO_EXACT_READING in note, note
    assert "_No" not in note and CAP_WORDS not in note, note


@pytest.mark.parametrize("fn, text", UNREAD)
def test_a_side_with_no_exact_reading_does_not_stop_later_readings(
        finished, fn, text):
    _needs(fn)
    _row(fn, text, "probe")
    assert len(finished) > 1, len(finished)


@pytest.mark.parametrize("fn, text", UNREAD)
def test_a_point_with_no_exact_reading_is_not_counted_among_the_checked(
        monkeypatch, fn, text):
    _needs(fn)
    unread = _row(fn, text, "probe")
    monkeypatch.setattr(C, "_claim_side_has_exact_value",
                        lambda *args, **kwargs: True)
    valued = _row(fn, text, "probe")
    assert _undecided_draws(valued.note) is not None, valued.note
    assert unread.n == valued.n, (unread.n, valued.n)
    assert _undecided_draws(unread.note) == _undecided_draws(valued.note), \
        (unread.note, valued.note)


@pytest.mark.parametrize("fn, shown", [(as_float32, "np.float32("),
                                       (as_fraction, "Fraction(")])
def test_a_real_mismatch_beside_a_side_with_no_exact_reading_still_falsifies(
        fn, shown):
    _needs(fn)
    p = _row(fn, "for x in [-800, -700], log(exp(f(x))) == f(x)")
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert f" vs {shown}" in (p.counterexample or ""), p.counterexample
    assert "has no real value here" not in (p.counterexample or "")
    assert "the claim's own side has no exact reading at x = " in (p.note or ""), \
        p.note


@pytest.mark.parametrize("fn", [as_float32, as_fraction])
def test_a_side_with_no_exact_reading_never_holds(fn):
    _needs(fn)
    p = _row(fn, "for x in [-1000, 1000], log(exp(f(x))) == f(x) + 1")
    assert p.verdict == "falsified", (p.verdict, p.note)


def test_the_unread_and_capped_draws_are_named_once():
    words = C._unread_side_words("x = 1", "x = 2", "x = 3: other", 3)
    assert words == ("the claim's own side has no exact reading at x = 1, "
                     "and reading the claim's own side exactly hit the 3s "
                     "wall-clock cap at x = 2, and no later draw's side was "
                     "read exactly")
    assert "; " not in words
    named = C._unread_side_words("x = 1", None, "x = 1: no exact reading", 3)
    assert named == ""
    assert C._unread_side_words(None, None, None, 3) == ""


# --- a side with no value that the exact reader sees -----------------------------

@pytest.mark.parametrize("text, raised", [
    ("for x in [1, 1], f(x) / f(x) == 1", "ZeroDivisionError"),
    ("for x in [1, 1], f(x) / (2 * f(x)) == 0.5", "ZeroDivisionError"),
    ("for x in [1, 1], 1 / f(x) > 0", "ZeroDivisionError"),
    ("for x in [1, 1], f(x) ** -1 == 1", "ZeroDivisionError"),
    ("for x in [1, 1], log(f(x)) == 0", "no real value"),
    ("for x in [0, 0], log(f(x)) <= 0", "no real value"),
    ("for x in [0, 0], sqrt(f(x)) >= 0", "no real value"),
    ("for x in [0.999, 1.001], 1 / f(x) != 0", "ZeroDivisionError"),
])
def test_a_side_the_exact_reader_shows_has_no_value_falsifies(
        finished, text, raised):
    (p,) = check_conjectures(less_one, [claim(text, route="probe")])
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert raised in (p.counterexample or ""), p.counterexample
    assert NO_EXACT_READING not in (p.note or ""), p.note


ARG_OF_ZERO = [
    "for x in [-800, -750], arg(0 * f(x)) + 1 / exp(f(x)) > 0",
    "for x in [-800, -750], arg(f(x) - f(x)) + 1 / exp(f(x)) > 0",
    "for x in [-800, -750], arg(0 * f(x)) + log(exp(f(x))) <= f(x) + 1",
]


@pytest.mark.parametrize("route", ["probe", "best"])
@pytest.mark.parametrize("text", ARG_OF_ZERO)
def test_a_function_with_no_exact_reading_at_a_point_falsifies_nothing(
        finished, text, route):
    """`arg(0)` is 0 in floats and has no exact reading here: the side
    is not shown to have no value."""
    p = _row(summed, text, route)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert NO_EXACT_READING in (p.note or ""), p.note


@pytest.mark.parametrize("route", ["probe", "best"])
def test_a_function_with_no_exact_reading_holds_where_the_floats_decide(
        route):
    p = _row(summed, "for x in [-10, 10], arg(0 * f(x)) + 1 / exp(f(x)) > 0",
             route)
    assert p.verdict == "holds", (p.verdict, p.counterexample, p.note)


@pytest.mark.parametrize("route", ["probe", "best"])
def test_an_exact_zero_over_zero_inside_a_side_still_falsifies(
        finished, route):
    p = _row(summed, "for x in [-800, -750], "
                     "(f(x) - f(x)) / (f(x) - f(x)) + 1 / exp(f(x)) > 0", route)
    assert finished, "the claim never reached the exact reading"
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert NO_EXACT_READING not in (p.note or ""), p.note
