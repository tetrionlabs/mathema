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
import uuid
from decimal import Decimal
from fractions import Fraction
from typing import SupportsFloat, SupportsIndex, Union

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
