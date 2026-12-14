# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A parameter annotated `Fraction`, `Decimal` or `datetime.date` is
drawn from the values that annotation admits, inside the interval a
claim binds it to as well as with no domain at all.

Inside an interval the draws reach a `Fraction` whose denominator is no
power of two, a `Decimal` of more digits than a double holds and the
`Decimal` negative zero, each only where the interval's ends admit it.
A `date` parameter is also drawn as a `datetime`, the subclass every
`date` annotation admits, so a claim a `datetime` breaks is falsified
with one. A `Fraction` or `Decimal` parameter is read as exactly that
class, and the row records it as an assumption. The annotation is read
through an alias, a string, a `NewType` and a `TypeVar` bound alike."""
import datetime
import re
from decimal import Decimal
from fractions import Fraction
from typing import NewType, TypeVar, Union

import pytest

from mathema.conjecture import check_conjectures, claim

# ---- the hard values inside a bound interval ----------------------------


def pow2_den(x: Fraction):
    d = x.denominator
    return 1 if d & (d - 1) == 0 else 0


def float_exact(x: Fraction):
    return 1 if Fraction(float(x)) == x else 0


def dec_negzero(x: Decimal):
    return 1 if x.is_signed() == (x < 0) else 0


def dec_digits(x: Decimal):
    return 1 if len(x.as_tuple().digits) <= 60 else 0


INSIDE = [("pow2_den", "for x in [0, 1], f(x) == 1", 0, 1),
          ("pow2_den", "for x in [-1000000000, 1000000000], f(x) == 1",
           -10 ** 9, 10 ** 9),
          ("float_exact", "for x in [0, 1], f(x) == 1", 0, 1),
          ("dec_negzero", "for x in [-1, 1], f(x) == 1", -1, 1),
          ("dec_digits", "for x in [0, 10], f(x) == 1", 0, 10)]

_WITNESS = re.compile(r"x = (Fraction\([^)]*\)|Decimal\('[^']*'\)"
                      r"|datetime\.datetime\([^)]*\)|datetime\.date\([^)]*\))")


def _witness(row):
    """The value the counterexample gives x, read back from its text."""
    found = _WITNESS.search(row.counterexample or "")
    assert found, row.counterexample
    return eval(found.group(1), {"Fraction": Fraction, "Decimal": Decimal,
                                 "datetime": datetime})


@pytest.mark.parametrize("name,text,lo,hi", INSIDE)
def test_a_claim_bound_to_an_interval_is_falsified_by_a_hard_value_inside_it(
        name, text, lo, hi):
    fn = globals()[name]
    (row,) = check_conjectures(fn, [claim(text, route="probe")])
    assert row.verdict == "falsified", (name, text, row.verdict, row.note)
    witness = _witness(row)
    assert isinstance(witness, fn.__annotations__["x"]), row.counterexample
    assert lo <= witness <= hi, row.counterexample


def not_zero(x: Fraction):
    return 1 if x != 0 else 0


def not_signed(x: Decimal):
    return 0 if x.is_signed() else 1


@pytest.mark.parametrize("name,text", [
    ("not_zero", "for x in (0, 1], f(x) == 1"),
    ("not_signed", "for x in (0, 1], f(x) == 1")])
def test_a_hard_value_outside_an_open_end_is_never_drawn(name, text):
    (row,) = check_conjectures(globals()[name], [claim(text, route="probe")])
    assert row.verdict == "holds", (name, row.verdict, row.counterexample)


# ---- a date parameter is drawn as a datetime too -----------------------


def iso_len(x: datetime.date):
    return 1 if len(x.isoformat()) == 10 else 0


def date_diff(x: datetime.date):
    try:
        return 1 if (x - datetime.date(1, 1, 1)).days >= 0 else 0
    except TypeError:
        return 0


def date_eq_self_date(x: datetime.date):
    return 1 if datetime.date(x.year, x.month, x.day) == x else 0


@pytest.mark.parametrize("name", ["iso_len", "date_diff", "date_eq_self_date"])
def test_a_claim_a_datetime_breaks_is_falsified_by_a_datetime(name):
    (row,) = check_conjectures(globals()[name], [claim("f(x) == 1", route="probe")])
    assert row.verdict == "falsified", (name, row.verdict, row.note)
    assert isinstance(_witness(row), datetime.datetime), row.counterexample


# ---- a Fraction or Decimal parameter is read as exactly its class ------


def exact_fraction(x: Fraction):
    return 1 if type(x) is Fraction else 0


def exact_decimal(x: Decimal):
    return 1 if x.__class__ is Decimal else 0


@pytest.mark.parametrize("name,cls", [("exact_fraction", "Fraction"),
                                      ("exact_decimal", "Decimal")])
def test_a_fraction_or_decimal_parameter_is_assumed_to_be_exactly_its_class(
        name, cls):
    (row,) = check_conjectures(globals()[name], [claim("f(x) == 1", route="probe")])
    assert row.verdict == "holds", (name, row.verdict, row.note)
    assumed = ((row.meta or {}).get("mathema.assumptions") or {}).get(
        "annotations") or []
    assert f"x is exactly a {cls}, as annotated" in assumed, row.meta
    assert f"x is exactly a {cls}" in (row.note or ""), row.note


# ---- Decimal arithmetic on the probe route -----------------------------


def thirds(x: Decimal):
    return x / 3 * 3 - x


def test_decimal_division_by_three_is_falsified_by_a_decimal_on_the_probe_route():
    (row,) = check_conjectures(thirds, [claim("f(x) == 0", route="probe")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert isinstance(_witness(row), Decimal), row.counterexample


# ---- the annotation is read through its spellings ----------------------

Money = NewType("Money", Decimal)
Ratio = TypeVar("Ratio", bound=Fraction)
Exact = Union[Decimal, None]


def through_newtype(x: Money):
    return 1 if x.is_signed() == (x < 0) else 0


def through_typevar(x: Ratio):
    d = x.denominator
    return 1 if d & (d - 1) == 0 else 0


def through_string(x: "Decimal"):
    return 1 if len(x.as_tuple().digits) <= 60 else 0


def through_alias(x: Exact):
    return 1 if x is not None and x.is_signed() == (x < 0) else 0


@pytest.mark.parametrize("name,cls", [("through_newtype", Decimal),
                                      ("through_typevar", Fraction),
                                      ("through_string", Decimal),
                                      ("through_alias", Decimal)])
def test_an_annotation_is_read_through_a_newtype_typevar_string_or_alias(name, cls):
    (row,) = check_conjectures(globals()[name], [claim("f(x) == 1", route="probe")])
    assert row.verdict == "falsified", (name, row.verdict, row.note)
    # `Exact` admits None as well
    if not (name == "through_alias" and (row.counterexample or "").startswith(
            "x = None")):
        assert isinstance(_witness(row), cls), row.counterexample
