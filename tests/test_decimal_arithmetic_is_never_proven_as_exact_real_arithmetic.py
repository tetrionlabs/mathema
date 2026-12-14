# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `Decimal` operation rounds its result to the decimal context's
precision, so `x / 3 * 3 - x` is -1E-28 at `Decimal(1)` in the default
context, and a `Decimal` NaN is a value of the type with no real
reading. The symbolic reading of a body reads each operation as exact
real arithmetic, which a computation in `Decimal` is not: a claim about
one is never proven by that reading. A `Fraction` computes exactly, and
a body that computes on floats in a module that also uses `Decimal`
keeps its reading."""
from decimal import Decimal
from fractions import Fraction

from mathema.conjecture import check_conjectures, claim

THREE = Decimal(3)


def thirds(x: Decimal) -> Decimal:
    return x / 3 * 3 - x


def thirds_built(x: int):
    return Decimal(x) / 3 * 3 - x


def thirds_of_constant(x):
    return x / THREE * THREE - x


def thirds_of_default(x, three=Decimal(3)):
    return x / three * three - x


def thirds_through(x: Decimal) -> Decimal:
    return thirds(x)


def fraction_thirds(x: Fraction) -> Fraction:
    return x / 3 * 3 - x


def float_square(x: float) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def _verdict(fn, law):
    (p,) = check_conjectures(fn, [claim(law)])
    return p


def _not_proven(p):
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch, p.note)


def test_a_claim_over_a_decimal_parameter_is_not_proven_exactly():
    _not_proven(_verdict(thirds, "f(x) == 0"))


def test_a_claim_over_a_decimal_parameter_in_a_domain_is_not_proven_exactly():
    _not_proven(_verdict(thirds, "for x in [-10, 10], f(x) == 0"))


def test_a_body_that_builds_a_decimal_is_not_proven_exactly():
    _not_proven(_verdict(thirds_built, "for x in [-10, 10], f(x) == 0"))


def test_a_body_that_reads_a_decimal_constant_is_not_proven_exactly():
    _not_proven(_verdict(thirds_of_constant, "for x in [1, 10], f(x) == 0"))


def test_a_body_that_reads_a_decimal_default_is_not_proven_exactly():
    _not_proven(_verdict(thirds_of_default, "for x in [1, 10], f(x) == 0"))


def test_a_body_that_calls_a_decimal_function_is_not_proven_exactly():
    _not_proven(_verdict(thirds_through, "f(x) == 0"))


def test_a_claim_over_a_decimal_parameter_on_the_derive_route_is_unknown():
    (p,) = check_conjectures(thirds, [claim("f(x) == 0", route="derive")])
    assert p.verdict == "unknown", (p.verdict, p.route, p.note)
    assert "computes in Decimal" in (p.note or ""), p.note


def test_the_record_says_why_derive_left_a_decimal_claim_to_the_probe():
    p = _verdict(thirds, "f(x) == 0")
    assert "computes in Decimal" in (p.note or ""), (p.verdict, p.note)


def test_a_finite_sweep_of_a_decimal_division_is_not_proven():
    # 1/3 * 3 rounds to 0.9999999999999999999999999999 in the default
    # context, so the sweep reads no exact point
    _not_proven(_verdict(thirds_built, "for x in {1, 2, 4}, f(x) == 0"))


def test_a_fraction_computation_is_still_proven_exactly():
    p = _verdict(fraction_thirds, "f(x) == 0")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)


def test_a_float_body_beside_decimal_code_keeps_its_proof():
    p = _verdict(float_square, "f(x) == 1")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)
