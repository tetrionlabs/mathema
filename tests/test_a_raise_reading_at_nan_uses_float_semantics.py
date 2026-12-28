# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `raises` claim whose call passes nan (or an infinity) as written is
read with float semantics, not real algebra. A value computed from nan
by `+`, `-`, `*`, `abs` or `math.fabs` is nan; every ordered comparison
and `==` with nan is false, and `!=` is true. So `y - y == 0`,
`y * 0 == 0`, `abs(y) >= 0` and `y <= y`, identities over the reals,
are false at nan, and a path to a raise behind one of them is not
taken. A test the float semantics does not settle (a power, `max`, an
infinity) is left undecided, never settled by a real identity."""
import math

import pytest

from mathema.conjecture import check_conjectures, claim


def t_abs(x, y):
    if abs(y) >= 0:
        raise ValueError("n")
    return 0


def t_sq(x, y):
    if y * y >= 0:
        raise ValueError("n")
    return 0


def t_sub(x, y):
    if y - y == 0:
        raise ValueError("n")
    return 0


def t_self(x, y):
    if y <= y:
        raise ValueError("n")
    return 0


def t_guarded(x, y):
    if x < 0 and y * 0 == 0:
        raise ValueError("neg")
    return x


def t_scale(x, y):
    w = y * 0
    if x + w < 0:
        raise ValueError("neg")
    return x


def t_cancel(x, y):
    total = x + y - y
    if total < 0:
        raise ValueError("n")
    return total


def t_zero(x, y):
    if x + 0 * y < 0:
        raise ValueError("n")
    return x


def t_pow(x, y):
    if x < 0 and y ** 2 >= 0:
        raise ValueError("n")
    return x


def t_either(x, y):
    if y >= 0 or y < 0:
        raise ValueError("n")
    return x


def t_max(x, y):
    if max(y, 0) >= 0:
        raise ValueError("n")
    return x


def t_fabs(x, y):
    if math.fabs(y) >= 0:
        raise ValueError("n")
    return x


def _zero_times(v):
    if v * 0 == 0:
        raise ValueError("n")
    return v


def t_callee(x, y):
    _zero_times(y)
    return x


def t_ternary(x, y):
    z = 1 if y * 0 == 0 else -1
    if z > 0:
        raise ValueError("n")
    return x


def t_mul(x, y):
    if x < 0 or y * 0 == 0:
        raise ValueError("n")
    return 0


def t_or(x, y):
    if x < 0 or abs(y) >= 0:
        raise ValueError("n")
    return 0


def t_not_equal(x, y):
    if y != y:
        raise ValueError("n")
    return 0


def t_not_less(x, y):
    if not (y < 0):
        raise ValueError("n")
    return 0


def t_never_reads(x, y):
    if x < 0:
        raise ValueError("n")
    return x


def _row(fn, text, route):
    (row,) = check_conjectures(fn, [claim(text, route=route)])
    return row


def _raised(fn, x, y):
    try:
        fn(x, y)
    except ValueError:
        return True
    return False


_FALSE_AT_NAN = [t_abs, t_sq, t_sub, t_self, t_guarded, t_scale, t_cancel, t_zero,
                 t_pow, t_either, t_max, t_fabs, t_callee, t_ternary]
_CALLS = ["for x in [-5, -1], raises(f(x, nan), ValueError)",
          "for x in [-5, -1], raises(f(x, inf - inf), ValueError)",
          "raises(f(-1, nan), ValueError)"]


@pytest.mark.parametrize("route", ["derive", "best"])
@pytest.mark.parametrize("text", _CALLS)
@pytest.mark.parametrize("fn", _FALSE_AT_NAN, ids=[f.__name__ for f in _FALSE_AT_NAN])
def test_a_path_test_true_over_the_reals_and_false_at_nan_is_not_proven(fn, text, route):
    assert not _raised(fn, -1, math.nan)
    row = _row(fn, text, route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


_FALSE_AT_INF = [t_sub, t_guarded, t_scale, t_cancel, t_zero, t_callee]


@pytest.mark.parametrize("route", ["derive", "best"])
@pytest.mark.parametrize("fn", _FALSE_AT_INF, ids=[f.__name__ for f in _FALSE_AT_INF])
def test_a_path_test_false_at_an_infinity_is_not_proven(fn, route):
    assert not _raised(fn, -1, math.inf)
    row = _row(fn, "for x in [-5, -1], raises(f(x, inf), ValueError)", route)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


_TRUE_AT_NAN = [t_mul, t_or, t_not_equal, t_not_less, t_never_reads]


@pytest.mark.parametrize("text", _CALLS)
@pytest.mark.parametrize("fn", _TRUE_AT_NAN, ids=[f.__name__ for f in _TRUE_AT_NAN])
def test_a_path_test_float_semantics_settles_true_is_proven(fn, text):
    assert all(_raised(fn, x, math.nan) for x in (-5, -3, -1))
    row = _row(fn, text, "derive")
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)
