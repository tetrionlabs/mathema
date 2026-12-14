# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A typed parameter's hard values are drawn beside the probe's own
points, never in their place: a closed end, a midpoint and a point the
analysis found each reach the call as the number they are, so a claim
false there is falsified with a value of the annotated type.

A protocol or abstract class a container satisfies (`SupportsFloat`,
`SupportsAbs`, `Hashable`, `Sized`) admits a container draw. Each
parameter's annotation is read on its own, so one that cannot be
resolved leaves the others typed. A claim held on draws that never
reached every type a parameter's annotation admits reads unknown. A
witness is stored as the value the call received, so it replays."""
import datetime
from decimal import Decimal
from fractions import Fraction
from typing import (Hashable, SupportsAbs, SupportsFloat, Sized, TypeVar,
                    Union)

import pytest

from mathema.conjecture import check_conjectures, claim

# ---- the probe's own points reach the call -------------------------------


def below_ten_f(x: Fraction):
    return 1 if x < 10 else 0


def below_ten_d(x: Decimal):
    return 1 if x < 10 else 0


def not_a_half_f(x: Fraction):
    return 1 if x != Fraction(1, 2) else 0


def not_a_half_d(x: Decimal):
    return 1 if x != Decimal("0.5") else 0


def not_three_tenths(x: Fraction):
    return 1 if x * 10 != 3 else 0


POINTS = [("below_ten_f", "for x in [0, 10], f(x) == 1", Fraction),
          ("below_ten_d", "for x in [0, 10], f(x) == 1", Decimal),
          ("not_a_half_f", "for x in [0, 1], f(x) == 1", Fraction),
          ("not_a_half_d", "for x in [0, 1], f(x) == 1", Decimal),
          ("not_three_tenths", "for x in [0, 1], f(x) == 1", Fraction)]


@pytest.mark.parametrize("name,text,cls", POINTS)
def test_an_end_a_midpoint_or_a_found_point_still_falsifies(name, text, cls):
    fn = globals()[name]
    (row,) = check_conjectures(fn, [claim(text)])
    assert row.verdict == "falsified", (name, row.verdict, row.note)
    stored = (row.meta or {}).get("mathema.counterexample_args")
    if stored is not None:
        from mathema.conjecture import _restored_value
        (x,) = [_restored_value(v) for v in stored]
    else:
        # a point the analysis found and the call reproduced, named as
        # the number written
        x = cls(row.counterexample.split(" = ", 1)[1].split(":")[0].strip())
    assert isinstance(x, cls), (row.counterexample, stored)
    assert fn(x) == 0, x


def few_digits(x: Decimal):
    return 1 if x.as_tuple().exponent != -1 else 0


def test_a_decimal_draw_inside_an_interval_reaches_a_short_decimal():
    (row,) = check_conjectures(few_digits, [claim("for x in [0.11, 0.39], f(x) == 1")])
    assert row.verdict == "falsified", (row.verdict, row.note)


# ---- a protocol a container satisfies admits a container draw ------------


def float_len(x: SupportsFloat):
    try:
        return len(x) < 3
    except TypeError:
        return True


def abs_len(x: SupportsAbs):
    try:
        return len(x) < 3
    except TypeError:
        return True


def hashable_len(key: Hashable):
    try:
        return len(key) < 3
    except TypeError:
        return True


def sized_len(xs: Sized):
    return len(xs) < 3


@pytest.mark.parametrize("name,call", [("float_len", "f(x)"), ("abs_len", "f(x)"),
                                       ("hashable_len", "f(key)"),
                                       ("sized_len", "f(xs)")])
def test_a_protocol_a_container_satisfies_is_drawn_as_one(name, call):
    (row,) = check_conjectures(globals()[name], [claim(f"{call} == True")])
    assert row.verdict == "falsified", (name, row.verdict, row.note)


def first_of_a_number(x: Union[int, float]):
    return x[0]


def test_an_annotated_parameter_is_never_said_to_have_nothing_saying_what_it_is():
    (row,) = check_conjectures(first_of_a_number, [claim("f(x) == f(x)")])
    assert "nothing says what x is" not in (row.note or ""), row.note


# ---- each annotation is read on its own ----------------------------------


def exact_through_float(x: Fraction, w: "Widget | None" = None):  # noqa: F821
    return 1 if Fraction(float(x)) == x else 0


def has_a_denominator(x: Fraction, w: "Widget | None" = None):  # noqa: F821
    return x.denominator


def test_an_unresolved_annotation_leaves_the_others_typed():
    (row,) = check_conjectures(exact_through_float,
                               [claim("for x in [0, 1], f(x, w) == 1")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "Fraction(" in (row.counterexample or ""), row.counterexample


def test_a_value_of_another_type_never_falsifies_beside_an_unresolved_annotation():
    (row,) = check_conjectures(has_a_denominator,
                               [claim("for x in [0, 1], f(x, w) >= 1")])
    assert row.verdict != "falsified", (row.verdict, row.counterexample)


# ---- a claim held on draws of part of the annotated type -----------------


class MyFrac(Fraction):
    pass


Pair = TypeVar("Pair", Fraction, Decimal)


def exact_u(x: Union[Fraction, Decimal]):
    return 1 if Fraction(float(x)) == x else 0


def exact_or_float(x: Fraction | float):
    return 1 if Fraction(float(x)) == x else 0


def exact_or_int(x: Union[Fraction, int]):
    return 1 if Fraction(float(x)) == x else 0


def exact_tv(x: Pair):
    return 1 if Fraction(float(x)) == x else 0


def exact_sub(x: MyFrac):
    return 1 if Fraction(float(x)) == x else 0


def iso_or_text(x: Union[datetime.date, None, str]):
    if not isinstance(x, datetime.date):
        return 1
    return 1 if len(x.isoformat()) == 10 else 0


@pytest.mark.parametrize("name", ["exact_u", "exact_or_float", "exact_or_int",
                                  "exact_tv", "exact_sub", "iso_or_text"])
def test_a_claim_held_on_draws_of_part_of_its_type_is_not_held(name):
    text = "f(x) == 1" if name == "iso_or_text" else "for x in [0, 1], f(x) == 1"
    (row,) = check_conjectures(globals()[name], [claim(text)])
    assert row.verdict not in ("holds", "proven"), (name, row.verdict)
    assert row.verdict == "unknown", (name, row.verdict, row.counterexample)


# ---- the premise is on rows that drew ------------------------------------


def nothing_left(x: Fraction):
    return x - x


def test_a_proof_that_drew_nothing_records_no_premise():
    (row,) = check_conjectures(nothing_left, [claim("f(x) == 0")])
    assert row.verdict == "proven" and row.route == "derive", (row.verdict, row.route)
    assumed = ((row.meta or {}).get("mathema.assumptions") or {}).get(
        "annotations") or []
    assert not any("exactly a Fraction" in a for a in assumed), row.meta
    assert "exactly a Fraction" not in (row.note or ""), row.note


# ---- date draws inside an interval, containers of dates ------------------


def iso_ten(x: datetime.date):
    return 1 if len(x.isoformat()) == 10 else 0


def test_a_date_bound_to_an_interval_is_drawn_as_a_datetime_too():
    (row,) = check_conjectures(iso_ten, [claim("for x in [0, 1000000], f(x) == 1")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "datetime.datetime(" in (row.counterexample or ""), row.counterexample


def all_iso_ten(ds: list[datetime.date]):
    return 1 if all(len(d.isoformat()) == 10 for d in ds) else 0


def test_a_list_of_dates_is_never_falsified_by_a_list_of_numbers():
    (row,) = check_conjectures(all_iso_ten, [claim("f(ds) == 1")])
    assert not (row.verdict == "falsified"
                and "ds = [0" in (row.counterexample or "")), row.counterexample


# ---- a witness replays as the value the call received --------------------


def dyadic(x: Fraction):
    d = x.denominator
    return 1 if d & (d - 1) == 0 else 0


def signed_as_ordered(x: Decimal):
    return 1 if x.is_signed() == (x < 0) else 0


def year_digits(x: datetime.date):
    return 1 if len(x.isoformat()) == 10 else 0


@pytest.mark.parametrize("name,text,cls", [
    ("dyadic", "for x in [0, 1], f(x) == 1", Fraction),
    ("signed_as_ordered", "for x in [-1, 1], f(x) == 1", Decimal),
    ("year_digits", "f(x) == 1", datetime.date)])
def test_a_witness_is_stored_as_the_value_the_call_received(name, text, cls):
    from mathema.conjecture import _restored_value, _yaml_safe_args
    fn = globals()[name]
    (row,) = check_conjectures(fn, [claim(text)])
    assert row.verdict == "falsified", (name, row.verdict, row.note)
    stored = row.meta["mathema.counterexample_args"]
    import yaml
    stored = yaml.safe_load(yaml.safe_dump(stored))
    (x,) = [_restored_value(v) for v in stored]
    assert isinstance(x, cls), stored
    assert _yaml_safe_args([x]) == row.meta["mathema.counterexample_args"]
    assert fn(x) == 0, x
