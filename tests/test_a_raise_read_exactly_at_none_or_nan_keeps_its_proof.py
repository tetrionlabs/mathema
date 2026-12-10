# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `raises` claim whose call passes `None` or nan as written is proven
when the raise reading reads the path to the raise with the parameter
holding exactly that value. Where the function returns at that value,
or the raise itself fails on it, the claim is false and is never
proven: the call is run instead."""
import pytest

from mathema.conjecture import check_conjectures, claim


def raises_whatever_y(x, y):
    if x < 0:
        raise ValueError("n")
    return x


def returns_on_none(x, y):
    if y is None:
        return 0
    if x < 0:
        raise ValueError("n")
    return x


def returns_on_nan(x, y):
    if y != y:
        return 0
    if x < 0:
        raise ValueError("n")
    return x


def raises_with_y_plus_one(x, y):
    if x < 0:
        raise ValueError(y + 1)
    return x


def _row(fn, text, route):
    (row,) = check_conjectures(fn, [claim(text, route=route)])
    return row


@pytest.mark.parametrize("value", ["None", "nan"])
def test_a_raise_that_never_reads_the_value_is_proven(value):
    row = _row(raises_whatever_y,
               f"for x in [-5, -1], raises(f(x, {value}), ValueError)", "derive")
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)


def test_a_raise_that_adds_to_nan_is_proven():
    row = _row(raises_with_y_plus_one,
               "for x in [-5, -1], raises(f(x, nan), ValueError)", "derive")
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)


@pytest.mark.parametrize("route", ["derive", "best"])
@pytest.mark.parametrize("fn,value", [
    (returns_on_none, "None"),
    (returns_on_nan, "nan"),
    (returns_on_nan, "float('nan')"),
    (raises_with_y_plus_one, "None"),
])
def test_a_false_twin_is_never_proven(fn, value, route):
    row = _row(fn, f"for x in [-5, -1], raises(f(x, {value}), ValueError)", route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)
