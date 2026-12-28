# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`abs`, `math.fabs` and the other builtins the raise reading and the
float reading read are the originals only: the objects the interpreter
defines, as they were when mathema was imported. A module that assigns
over one (`builtins.abs = ...`, `math.fabs = ...`) has a function of its
own there, which nothing reads as the builtin.

A claim whose call passes nan as written names that point: the probe
runs the call there and judges what it does against the claim, so a
raise of the claimed type holds and a raise of another type falsifies.
A float reading that declines leaves the claim to that probe."""
import builtins
import math
import sys

import pytest

from mathema.conjecture import check_conjectures, claim

_REAL_ABS = builtins.abs


def _fake_abs(v):
    return _REAL_ABS(v) if v == v else 1.0


def _raising_abs(v):
    if sys._getframe(1).f_globals.get("__name__") == __name__:
        raise KeyError("patched")
    return _REAL_ABS(v)


def abs_at_least_zero(y):
    if abs(y) >= 0:
        return 0
    raise ValueError("n")


def fabs_at_least_zero(y):
    if math.fabs(y) >= 0:
        return 0
    raise ValueError("n")


def raises_with_abs(x, y):
    if x < 0:
        raise ValueError(abs(y))
    return x


def hugec(x, y):
    if y * x == 0:
        return 0
    raise ValueError("n")


def biglit(x, y):
    if y * 10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 == 0:  # noqa: E501
        return 0
    raise ValueError("n")


def _row(fn, text, route):
    (row,) = check_conjectures(fn, [claim(text, route=route)])
    return row


@pytest.mark.parametrize("route", ["derive", "best"])
def test_an_abs_assigned_over_the_builtin_is_not_read_as_abs(monkeypatch, route):
    monkeypatch.setattr(builtins, "abs", _fake_abs)
    assert abs_at_least_zero(math.nan) == 0
    row = _row(abs_at_least_zero, "raises(f(nan), ValueError)", route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_fabs_assigned_over_math_fabs_is_not_read_as_fabs(monkeypatch, route):
    monkeypatch.setattr(math, "fabs", _fake_abs)
    assert fabs_at_least_zero(math.nan) == 0
    row = _row(fabs_at_least_zero, "raises(f(nan), ValueError)", route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


@pytest.mark.parametrize("route", ["derive", "best"])
def test_the_raise_reading_does_not_take_a_replaced_abs_as_unable_to_raise(monkeypatch, route):
    monkeypatch.setattr(builtins, "abs", _raising_abs)
    with pytest.raises(KeyError):
        raises_with_abs(-1, 7.25)
    row = _row(raises_with_abs, "for x in [-5, -1], raises(f(x, 7.25), ValueError)", route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


def test_a_float_end_just_past_ten_to_the_300_keeps_its_proof():
    assert all(type(_raised(hugec, x)) is ValueError for x in (0.0, 1.0, 1e300))
    row = _row(hugec, "for x in [0, 1e300], raises(f(x, nan), ValueError)", "derive")
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)


def _raised(fn, x):
    try:
        fn(x, math.nan)
    except Exception as error:
        return error
    return None


@pytest.mark.parametrize("fn,text", [
    (hugec, "raises(f(10**400, nan), ValueError)"),
    (biglit, "raises(f(1, nan), ValueError)"),
])
def test_a_declined_float_reading_leaves_the_claim_to_the_probe(fn, text):
    rows = check_conjectures(fn, [claim("raises(f(1, 2), ValueError)", route="best"),
                                  claim(text, route="best")])
    row = rows[1]
    assert row.verdict == "falsified", (row.verdict, row.counterexample, row.note)
    assert "OverflowError" in f"{row.counterexample} {row.note}", (row.counterexample, row.note)


def test_a_raise_of_the_claimed_type_at_a_written_nan_holds():
    assert type(_raised(lambda x, y: fabs_at_least_zero(y), 0)) is ValueError
    row = _row(fabs_at_least_zero, "raises(f(nan), ValueError)", "best")
    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert "no value to compare" not in (row.note or ""), row.note
