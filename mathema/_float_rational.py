# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The exact rational a float holds, read the same whatever mpmath's
working precision is."""
from __future__ import annotations

import math


def exact_rational(value):
    """`value` as a sympy number: a finite float as its numerator over its
    denominator, read from the float itself; an infinity, a nan or
    anything else as `sympy.Rational` reads it."""
    import sympy

    if isinstance(value, float) and math.isfinite(value):
        return sympy.Rational(*value.as_integer_ratio())
    return sympy.Rational(value)
