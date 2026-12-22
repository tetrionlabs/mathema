# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `~=` comparison sampled on a quadrature-backed form reads a
tolerance with a kind (`{rel: ...}`, `{abs: ...}`, `{ulp: ...}`) as
that kind's allowance at each pair, widened by the quadrature margin,
exactly as it reads a plain number: two sides that agree hold, and two
sides farther apart than the allowance and the margin are falsified."""
import sympy

from mathema._tolerance import ToleranceKind
from mathema.compiled import compile_form, numeric_check


def _quad_pair(offset):
    x = sympy.Symbol("x", real=True)
    t = sympy.Symbol("t", real=True)
    lhs = compile_form(sympy.Integral(sympy.exp(-t ** 2 + sympy.sin(t)),
                                      (t, 0, x)))
    rhs = compile_form(sympy.Integral(sympy.exp(-t ** 2 + sympy.sin(t)),
                                      (t, 0, x)) + offset)
    assert lhs is not None and lhs.backend == "quad"
    assert rhs is not None and rhs.backend == "quad"
    return lhs, rhs


def test_a_kinded_tolerance_holds_two_agreeing_quadrature_sides():
    lhs, rhs = _quad_pair(0)
    for kind in (ToleranceKind("rel", 1e-6), ToleranceKind("abs", 1e-9),
                 ToleranceKind("rel", 1e-9, floor=1e-12)):
        verdict, checked, _ = numeric_check(lhs, rhs, "~=", {"x": (0.5, 2.0)},
                                            tolerance=kind, trials=12)
        assert verdict == "holds" and checked >= 6, (kind, verdict, checked)


def test_a_kinded_tolerance_falsifies_quadrature_sides_past_its_allowance():
    lhs, rhs = _quad_pair(sympy.Rational(1, 2))
    verdict, _, cx = numeric_check(lhs, rhs, "~=", {"x": (0.5, 2.0)},
                                   tolerance=ToleranceKind("rel", 1e-6),
                                   trials=12)
    assert verdict == "falsified" and cx
