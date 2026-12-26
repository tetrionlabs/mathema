# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The stable, public registry of mathema-internal functions a claim's
`funcs={}` binding can reference by dotted path (`mathema.f.reverse_seq`,
for instance). A claim built with a live callable in `funcs` only works
for an in-process, one-off adjudication; a claim meant to survive
`declare()`/`entry_claims()`'s round trip through the declared-schema
dict shape (spec.py) needs a name that's still resolvable later, in a
different process, the same way a spec key resolves back to a live
function. Names here are the stable half of that contract, kept
here, not as private, module-local closures, precisely so a persisted
reference to one never breaks under an unrelated internal refactor.

Every function here is a plain, named, side-effect-free transform or
predicate over ordinary Python values, no closures over a claim's own
`fn`, since a closure can't survive being written to and read back from
YAML.
"""
from __future__ import annotations


def reverse_seq(xs):
    """The sequence in reverse order."""
    return list(reversed(xs))


def scale_seq(xs, c):
    """Every element of the sequence multiplied by `c`."""
    return [v * c for v in xs]


def shift_seq(xs, c):
    """Every element of the sequence with `c` added."""
    return [v + c for v in xs]


def concat_seq(xs, ys):
    """The two sequences joined, first then second."""
    return list(xs) + list(ys)


def sort_seq(xs):
    """The sequence in ascending order."""
    return sorted(xs)


def _is_nonfinite(out) -> bool:
    """True when a value is a silent non-finite number (nan/inf), a
    Python or numpy scalar (a complex one with a non-finite component)
    or a numpy array; False for a genuinely
    non-numeric value, which is not this predicate's concern. An int,
    a Fraction and a finite Decimal are exact and finite whatever their
    size, a list or array of them too."""
    import math
    from decimal import Decimal
    from fractions import Fraction
    if isinstance(out, (bool, int, Fraction)):
        # an int or a Fraction is exact and finite at any size
        return False
    if isinstance(out, Decimal):
        return not out.is_finite()
    if isinstance(out, float):
        return math.isnan(out) or math.isinf(out)
    if isinstance(out, complex):
        # a NaN or an infinity in either component
        import cmath
        return not cmath.isfinite(out)
    try:
        import numpy as np
    except ImportError:
        return False
    try:
        arr = np.asarray(out)
        if arr.dtype.kind != "c":
            arr = arr.astype(float)
    except OverflowError:
        # a number too large for a float among the entries: each entry
        # read by itself
        held = np.asarray(out, dtype=object)
        if held.ndim == 0:
            return False
        return any(_is_nonfinite(v) for v in held.flat)
    except (TypeError, ValueError):
        return False
    return not bool(np.isfinite(arr).all())


def finite_no_error(fn, *args):
    """1 if calling `fn(*args)` raises none of `ZeroDivisionError`,
    `OverflowError` or `FloatingPointError` and returns a finite result
    (no `NaN`/infinite value, a numpy scalar or array included,
    checking every element when the result is a list or tuple), 0
    otherwise. Any other exception propagates to the caller, where the
    probe route reads it as a raise at that point."""
    from ._exits import call
    try:
        r = call(fn, *args)
    except (ZeroDivisionError, OverflowError, FloatingPointError):
        return 0
    vals = r if isinstance(r, (list, tuple)) else [r]
    if any(_is_nonfinite(v) for v in vals):
        return 0
    return 1


def exact_value(fn, *args):
    """The exact value of `fn`'s mathematics at `args`, each float read
    as the exact binary number it is, as a sympy number evaluated to 40
    digits; None when the body does not lift to a closed form or the
    value is not a finite real."""
    import sympy

    from .analysis import effective_facts
    from .symbolic import lift
    from ._float_rational import exact_rational as _exact_rational
    try:
        facts = effective_facts(fn)
        lifted = lift(fn, facts)
    except Exception:
        return None
    if lifted is None or isinstance(lifted.expr, tuple) \
            or len(args) != len(facts.params):
        return None
    subs = {}
    for name, value in zip(facts.params, args):
        sym = lifted.params.get(name)
        if sym is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        subs[sym] = _exact_rational(value) if isinstance(value, float) \
            else sympy.Integer(value)
    try:
        exact = sympy.N(lifted.expr.subs(subs), 40)
    except Exception:
        return None
    if not (exact.is_real and exact.is_finite):
        return None
    return exact


def accurate(fn, *args, tolerance=None):
    """1 if the float result of `fn(*args)` agrees with the exact value
    of its mathematics (`exact_value`) within `tolerance` (by default
    1e-9 plus 1e-7 times the exact value's magnitude), 0 otherwise.

    Raises:
        ValueError: no comparison is possible at this point: the call
            raises or returns a non-finite value, or there is no exact
            value to compare with.
    """
    from ._exits import call
    out = call(fn, *args)
    if _is_nonfinite(out) or isinstance(out, bool) \
            or not isinstance(out, (int, float)):
        raise ValueError("no finite float result to compare")
    exact = exact_value(fn, *args)
    if exact is None:
        raise ValueError("no exact value to compare with")
    allowed = (1e-9 + 1e-7 * abs(float(exact))) if tolerance is None \
        else tolerance
    return 1 if abs(out - exact) <= allowed else 0
