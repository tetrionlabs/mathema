# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A parameter is drawn as the type its annotation names: a body that
indexes it does not turn a parameter annotated with a number type
(`SupportsFloat`, `Union[int, float]`, through an alias or not,
`Fraction`, `Decimal`) into a list. Each call of such a body raises, so
no claim about it holds.

A counterexample is a value of the parameter's annotated type: a
`Fraction`, `Decimal` or `date` parameter is drawn as one, and a
parameter of a type mathema cannot draw is never falsified by a value of
another type."""
import datetime
import typing
import uuid
from decimal import Decimal
from fractions import Fraction
from typing import Optional, SupportsFloat, SupportsIndex, Union

import pytest

from mathema.analysis import analyze_source
from mathema.conjecture import check_conjectures, claim

Number = Union[int, float]


def supports_float(x: SupportsFloat):
    return x[0]


def supports_index(x: SupportsIndex):
    return x[0]


def union_alias(x: Number):
    return x[0]


def union_written(x: Union[int, float]):
    return x[0]


def optional_union(x: Union[int, float, None]):
    return x[0]


def fraction(x: Fraction):
    return x[0]


def decimal_value(x: Decimal):
    return x[0]


def a_date(x: datetime.date):
    return x[0]


def a_list(x: list):
    return x[0]


INDEXED_NUMBERS = ["supports_float", "supports_index", "union_alias", "union_written",
                   "optional_union", "fraction", "decimal_value", "a_date"]


@pytest.mark.parametrize("name", INDEXED_NUMBERS)
def test_an_indexed_parameter_annotated_with_a_non_container_is_not_a_sequence(name):
    fn = globals()[name]
    assert analyze_source(fn).param_kinds["x"] not in ("sequence", "vec", "dict"), name
    (row,) = check_conjectures(fn, [claim("f(x) == f(x)", route="probe")])
    assert row.verdict not in ("holds", "proven"), (name, row.verdict, row.note)


def test_an_indexed_list_is_still_drawn_as_a_sequence():
    assert analyze_source(a_list).param_kinds["x"] == "sequence"
    (row,) = check_conjectures(a_list, [claim("f(x) == f(x)", route="probe")])
    assert row.verdict == "holds", row.note


# ---- a witness is a value of the parameter's annotated type ------------

def tenth_or_first(x: Fraction):
    try:
        return x[0] * 0
    except TypeError:
        return x / 10 * 10 - x


def is_a_fraction(x: Fraction):
    try:
        y = x / 10
    except TypeError:
        return 1
    return 0 if isinstance(x, Fraction) and y * 10 == x else 1


def is_a_decimal(x: Decimal):
    try:
        return x[0] * 0
    except TypeError:
        return 0 if isinstance(x, Decimal) else 1


def a_year(x: datetime.date):
    return 0 if x.year >= 1 else 1


def a_uuid(x: uuid.UUID):
    return 0 if isinstance(x, uuid.UUID) else 1


@pytest.mark.parametrize("name", ["tenth_or_first", "is_a_fraction", "is_a_decimal",
                                  "a_year"])
def test_a_parameter_of_a_number_or_date_type_is_drawn_as_that_type(name):
    (row,) = check_conjectures(globals()[name], [claim("f(x) == 0", route="probe")])
    assert row.verdict in ("holds", "proven"), (name, row.verdict, row.note,
                                                row.counterexample)


def test_a_type_mathema_cannot_draw_is_never_falsified_by_another_type():
    (row,) = check_conjectures(a_uuid, [claim("f(x) == 0", route="probe")])
    assert row.verdict != "falsified", (row.verdict, row.counterexample)


@pytest.mark.parametrize("name", INDEXED_NUMBERS)
def test_a_falsifying_witness_is_of_the_annotated_type(name):
    fn = globals()[name]
    (row,) = check_conjectures(fn, [claim("f(x) == f(x)", route="probe")])
    if row.verdict == "falsified":
        hint = fn.__annotations__["x"]
        members = getattr(hint, "__args__", None) or (hint,)
        from mathema.runtime_types import as_scalar_type, scalar_type_parameters
        witness = (row.meta or {}).get("mathema.counterexample_args")
        assert witness, row.counterexample
        # the drawn value as the call received it
        realised = scalar_type_parameters(fn).get("x")
        received = as_scalar_type(witness[0], realised) if realised else witness[0]
        assert any(m is type(None) or isinstance(received, m) for m in members
                   if isinstance(m, type)) or members == (SupportsFloat,) \
            or members == (SupportsIndex,), (name, witness, row.counterexample)


# ---- typed draws reach the hard values of each type --------------------

def pow2_den(x: Fraction):
    d = x.denominator
    return 1 if d & (d - 1) == 0 else 0


def float_exact(x: Fraction):
    return 1 if Fraction(float(x)) == x else 0


def small_den(x: Fraction):
    return 1 if x.denominator < 2 ** 60 else 0


def non_negative(x: Fraction):
    return 1 if x >= 0 else 0


def dec_self_eq(x: Decimal):
    return 1 if x == x else 0


def dec_finite(x: Decimal):
    return 1 if x.is_finite() else 0


def dec_negzero(x: Decimal):
    return 1 if x.is_signed() == (x < 0) else 0


def dec_short(x: Decimal):
    return 1 if len(x.as_tuple().digits) <= 60 else 0


def dec_exp(x: Decimal):
    return 1 if x.as_tuple().exponent >= -1100 else 0


def date_next(x: datetime.date):
    try:
        return 1 if x + datetime.timedelta(days=1) > x else 0
    except OverflowError:
        return 0


def date_prev(x: datetime.date):
    try:
        return 1 if x - datetime.timedelta(days=1) < x else 0
    except OverflowError:
        return 0


def date_year(x: datetime.date):
    return 1 if x.year < 9999 else 0


def not_a_leap_day(x: datetime.date):
    return 0 if (x.month, x.day) == (2, 29) else 1


def opt_frac(x: Optional[Fraction]):
    return 1 if x is not None and x.denominator & (x.denominator - 1) == 0 else 0


HARD_VALUES = ["pow2_den", "float_exact", "small_den", "non_negative", "dec_self_eq",
               "dec_finite", "dec_negzero", "dec_short", "dec_exp", "date_next",
               "date_prev", "date_year", "not_a_leap_day", "opt_frac"]


@pytest.mark.parametrize("name", HARD_VALUES)
def test_a_typed_draw_reaches_the_hard_values_of_its_type(name):
    fn = globals()[name]
    (row,) = check_conjectures(fn, [claim("f(x) == 1", route="probe")])
    assert row.verdict == "falsified", (name, row.verdict, row.note)
    hint = typing.get_type_hints(fn)["x"]
    members = [m for m in typing.get_args(hint) or (hint,)]
    shown = row.counterexample or ""
    assert any(m.__name__ in shown or (m is type(None) and "None" in shown)
               for m in members), (name, shown)


def exact_date(x: datetime.date):
    return 1 if type(x) is datetime.date else 0


def exact_fraction(x: Fraction):
    return 1 if type(x) is Fraction else 0


@pytest.mark.parametrize("name", ["exact_date", "exact_fraction"])
def test_a_claim_a_subclass_could_break_is_not_held_on_draws(name):
    (row,) = check_conjectures(globals()[name], [claim("f(x) == 1", route="probe")])
    assert row.verdict not in ("holds", "proven"), (name, row.verdict)
    assert "subclass" in (row.note or ""), row.note


def test_a_subclass_the_project_defines_keeps_the_claim_from_holding():
    import gc

    class LaterDate(datetime.date):
        pass
    try:
        (row,) = check_conjectures(a_year, [claim("f(x) == 0", route="probe")])
        assert row.verdict == "unknown" and "LaterDate" in (row.note or ""), row.note
    finally:
        del LaterDate
        gc.collect()
