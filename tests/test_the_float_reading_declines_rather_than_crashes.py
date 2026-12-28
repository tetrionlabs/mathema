# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The float reading of a call passing nan declines rather than fails:
an int too large for a float, in the call or in the body, is no number
nan absorbs (`nan * 10**400` raises OverflowError), and the claim is
left unread with every other claim of the batch kept. A local some
other statement binds or deletes (an import, a `def`, a `class`, a
match capture, `del`) keeps no definition, and a name `abs` or `math`
that a closure or the module binds otherwise is not the built-in."""
import ast
import inspect
import math
import textwrap

import pytest

from mathema.conjecture import check_conjectures, claim
from mathema.symbolic._float_reading import FloatReading, float_reading


def hugec(x, y):
    if y * x == 0:
        return 0
    raise ValueError("n")


def biglit(x, y):
    if y * 10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 == 0:  # noqa: E501
        return 0
    raise ValueError("n")


@pytest.mark.parametrize("route", ["derive", "best"])
@pytest.mark.parametrize("fn,text", [
    (hugec, "raises(f(10**400, nan), ValueError)"),
    (biglit, "raises(f(1, nan), ValueError)"),
])
def test_an_int_too_large_for_a_float_is_declined_and_the_batch_is_kept(fn, text, route):
    rows = check_conjectures(fn, [claim("raises(f(1, 2), ValueError)", route=route),
                                  claim(text, route=route)])
    assert len(rows) == 2
    assert rows[1].verdict != "proven", (rows[1].verdict, rows[1].sketch, rows[1].note)


def b_import(x, y):
    z = y * 0
    if x < 0:
        import os as z
    if z != z:
        raise ValueError("n")
    return 0


def b_from(x, y):
    z = y * 0
    if x < 0:
        from os import path as z
    if z != z:
        raise ValueError("n")
    return 0


def b_def(x, y):
    z = y * 0
    if x < 0:
        def z():
            return 0
    if z != z:
        raise ValueError("n")
    return 0


def b_class(x, y):
    z = y * 0
    if x < 0:
        class z:
            pass
    if z != z:
        raise ValueError("n")
    return 0


def b_match(x, y):
    z = y * 0
    match x:
        case z:
            pass
    if z != z:
        raise ValueError("n")
    return 0


def b_del(x, y):
    z = y * 0
    del z
    if z != z:  # noqa: F821
        raise ValueError("n")
    return 0


def _tree(fn) -> ast.FunctionDef:
    return ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]


@pytest.mark.parametrize("fn", [b_import, b_from, b_def, b_class, b_match, b_del],
                         ids=lambda f: f.__name__)
def test_a_local_another_statement_binds_keeps_no_definition(fn):
    reading = float_reading(fn, _tree(fn), ["x", "y"], {"y": math.nan}, {"x": (-5, -1)})
    assert not isinstance(reading, FloatReading) or "z" not in reading.definitions, reading


def _closing_over_abs():
    def abs(v):
        return 0

    def g(x, y):
        if abs(y) == 0:
            raise ValueError("n")
        return x
    return g


def _closing_over_math():
    class math:
        @staticmethod
        def fabs(v):
            return 0

    def g(x, y):
        if math.fabs(y) == 0:
            raise ValueError("n")
        return x
    return g


closure_abs = _closing_over_abs()
closure_math = _closing_over_math()


@pytest.mark.parametrize("fn", [closure_abs, closure_math], ids=["abs", "math"])
def test_a_closure_name_is_not_taken_for_the_builtin(fn):
    reading = float_reading(fn, _tree(fn), ["x", "y"], {"y": math.nan}, {"x": (-5, -1)})
    if isinstance(reading, FloatReading):
        assert "abs" not in reading.abs_names and "math" not in reading.math_names, reading


@pytest.mark.parametrize("fn", [closure_abs, closure_math], ids=["abs", "math"])
def test_a_raise_through_a_closure_name_is_not_falsified(fn):
    with pytest.raises(ValueError):
        fn(-1, math.nan)
    (row,) = check_conjectures(fn, [claim("for x in [-5, -1], raises(f(x, nan), ValueError)",
                                          route="derive")])
    assert row.verdict != "falsified", (row.verdict, row.sketch, row.note)
