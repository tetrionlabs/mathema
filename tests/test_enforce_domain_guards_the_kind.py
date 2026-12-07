# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` refuses, before the body runs, an
argument whose outer kind is not the one its annotation declares: a
number, text, a sequence or a mapping. Only the outer kind is read
(`list[float]` is a sequence, whatever its elements), None and absence
are refused unless the annotation or a default of None admits them, and
a bool counts as a number. `kinds=False` turns the guard off. An annotation of no such kind is left unchecked,
and a missing value such as NaN is judged by the domain as before. The
`excluded_outside_kind[p]` row is proven from the guard itself."""
import math
import typing
from collections import OrderedDict
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import pytest

import mathema
from mathema import enforce_domain
from mathema.authoring import DomainError
from mathema.domain import ABSENT

np = pytest.importorskip("numpy")

_CALLED: list = []


def _keep(value):
    _CALLED.append(value)
    return value


@enforce_domain(kinds=True)
def number(x: float):
    return _keep(x)


@enforce_domain(kinds=True)
def count(n: int):
    return _keep(n)


@enforce_domain(kinds=True)
def text(t: str):
    return _keep(t)


@enforce_domain(kinds=True)
def series(xs: list[float]):
    return _keep(xs)


@enforce_domain(kinds=True)
def table(d: dict):
    return _keep(d)


@enforce_domain(kinds=True)
def maybe(x: typing.Optional[float]):
    return _keep(x)


@enforce_domain(kinds=True)
def maybe_bar(x: float | None):
    return _keep(x)


@enforce_domain(kinds=True)
def defaulted(x: float = None):  # type: ignore[assignment]
    return _keep(x)


@enforce_domain(kinds=True)
def quoted(x: "float"):
    return _keep(x)


@enforce_domain({"x": (0.0, 1.0)}, kinds=True)
def ranged(x: float):
    return _keep(x)


@enforce_domain({"x": (0.0, 1.0)}, kinds=False)
def ranged_unguarded(x: float):
    return _keep(x)


_NAN = float("nan")

# what each parameter is given: refused (False) or let through (True)
_MATRIX = [
    (number, "a", False), (number, None, False), (number, [1], False),
    (number, True, True), (number, 2 ** 80, True), (number, 3, True),
    (number, b"a", False), (number, {1.0}, False), (number, _NAN, True),
    (text, "a", True), (text, None, False), (text, [1], False),
    (text, True, False), (text, 2 ** 80, False), (text, 3, False),
    (text, b"a", False), (text, {1.0}, False), (text, _NAN, True),
    (series, "a", False), (series, None, False), (series, [1], True),
    (series, True, False), (series, 2 ** 80, False), (series, 3, False),
    (series, b"a", False), (series, {1.0}, True), (series, _NAN, True),
    (table, "a", False), (table, None, False), (table, [1], False),
    (table, True, False), (table, 2 ** 80, False), (table, 3, False),
    (table, b"a", False), (table, {1.0}, False), (table, _NAN, True),
    (maybe, "a", False), (maybe, None, True), (maybe, [1], False),
    (maybe, True, True), (maybe, 2 ** 80, True), (maybe, 3, True),
    (maybe, b"a", False), (maybe, {1.0}, False), (maybe, _NAN, True),
]


def _id(case):
    fn, value, _ = case
    return f"{fn.__name__}-{value!r}"


@pytest.mark.parametrize("case", _MATRIX, ids=[_id(c) for c in _MATRIX])
def test_each_value_is_refused_or_let_through_by_its_outer_kind(case):
    fn, value, through = case
    _CALLED.clear()
    if through:
        fn(value)
        assert len(_CALLED) == 1
    else:
        with pytest.raises(DomainError):
            fn(value)
        assert _CALLED == []


@pytest.mark.parametrize("value", [Decimal("2.5"), Fraction(1, 3),
                                   np.float64(2.5), np.int64(3),
                                   np.float32(0.5), 1 + 0j])
def test_every_numeric_type_is_a_number(value):
    assert number(value) is value


def test_an_int_parameter_takes_any_number_since_only_the_kind_is_read():
    assert count(2.5) == 2.5
    with pytest.raises(DomainError):
        count("3")


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_a_bool_is_a_number(value):
    assert number(value) is value
    assert count(value) is value
    assert maybe(value) is value


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_a_bool_is_not_text_a_sequence_or_a_mapping(value):
    for fn in (text, series, table):
        with pytest.raises(DomainError):
            fn(value)


def test_a_bool_parameter_is_unchecked():
    @enforce_domain(kinds=True)
    def flag(b: bool):
        return b
    assert flag(True) is True
    assert flag("yes") == "yes"


@pytest.mark.parametrize("value", [(1.0, 2.0), np.array([1.0, 2.0]),
                                   [], ["a"], [None]])
def test_any_sequence_is_a_sequence_whatever_its_elements(value):
    assert series(value) is value


@pytest.mark.parametrize("value", [OrderedDict(a=1), MappingProxyType({"a": 1}),
                                   {}])
def test_any_mapping_is_a_mapping(value):
    assert table(value) is value


def test_a_mapping_is_not_a_sequence():
    with pytest.raises(DomainError):
        series({"a": 1.0})


def test_text_is_not_a_sequence():
    with pytest.raises(DomainError):
        series("ab")


@pytest.mark.parametrize("fn", [maybe, maybe_bar, defaulted])
def test_none_passes_where_the_annotation_or_default_admits_it(fn):
    assert fn(None) is None
    assert fn(2.5) == 2.5
    with pytest.raises(DomainError):
        fn("a")


def test_a_default_of_none_admits_an_omitted_argument():
    assert defaulted() is None


def test_the_absent_sentinel_is_refused_where_none_is():
    with pytest.raises(DomainError):
        number(ABSENT)
    assert maybe(ABSENT) is ABSENT


def test_a_string_annotation_is_read_like_the_type():
    assert quoted(1.5) == 1.5
    with pytest.raises(DomainError):
        quoted("a")


def test_a_keyword_argument_is_checked():
    with pytest.raises(DomainError):
        number(x="a")


@pytest.mark.parametrize("annotation", [typing.Any, object, bytes,
                                        typing.Union[int, str],
                                        typing.Union[list, int],
                                        typing.Literal["a", "b"]])
def test_an_annotation_of_no_guarded_kind_is_unchecked(annotation):
    def free(x):
        return x
    free.__annotations__ = {"x": annotation}
    guarded = enforce_domain(kinds=True)(free)
    for value in ("a", 3, None, [1], {"a": 1}):
        assert guarded(value) is value


def test_an_unannotated_parameter_is_unchecked():
    @enforce_domain(kinds=True)
    def free(x):
        return x
    for value in ("a", 3, None, [1]):
        assert free(value) is value


def _refusal(fn, value):
    with pytest.raises(DomainError) as e:
        fn(value)
    return str(e.value)


@pytest.mark.parametrize("fn, value, message", [
    (number, "a", "number(): x='a' is text; x takes a number"),
    (number, None, "number(): x=None is absent; x takes a number"),
    (text, 3, "text(): t=3 is a number; t takes text"),
    (text, True, "text(): t=True is a bool; t takes text"),
    (series, {"a": 1.0}, "series(): xs={'a': 1.0} is a mapping; xs takes a sequence"),
    (table, [1], "table(): d=[1] is a sequence; d takes a mapping"),
    (number, b"a", "number(): x=b'a' is bytes; x takes a number"),
])
def test_the_error_names_the_parameter_and_both_kinds(fn, value, message):
    assert _refusal(fn, value) == message


def test_a_range_is_still_enforced_beside_the_kind():
    assert ranged(0.5) == 0.5
    with pytest.raises(DomainError):
        ranged(1.5)
    with pytest.raises(DomainError):
        ranged("a")
    with pytest.raises(DomainError):
        ranged(None)


def test_nan_is_judged_as_it_was_without_the_guard():
    def outcome(fn):
        _CALLED.clear()
        try:
            out = fn(_NAN)
        except Exception as e:
            return type(e)
        return ("returned", math.isnan(out), len(_CALLED))
    assert outcome(ranged) == outcome(ranged_unguarded)
    assert math.isnan(number(_NAN))


def test_without_the_guard_the_kinds_pass_as_before():
    assert ranged_unguarded("a") == "a"
    assert ranged_unguarded(None) is None


def _row(fn, param):
    rec = mathema.check(fn)
    return next((p for p in rec.probes if p.name == f"excluded_outside_kind[{param}]"),
                None)


def test_the_kind_row_is_proven_from_the_guard():
    row = _row(number, "x")
    assert row is not None
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


def test_the_kind_row_is_proven_beside_a_range():
    row = _row(ranged, "x")
    assert row is not None and row.verdict == "proven", row


def test_there_is_no_kind_row_without_the_guard():
    row = _row(ranged_unguarded, "x")
    assert row is None or row.verdict == "unknown", row


def test_there_is_no_kind_row_for_an_unchecked_parameter():
    @enforce_domain(kinds=True)
    def free(x, y: typing.Any):
        return x
    assert _row(free, "x") is None
    assert _row(free, "y") is None


def test_a_hand_set_attribute_does_not_prove_the_kind():
    from mathema.conjecture import check_conjectures, claim

    def plain(x: float):
        return x
    plain.__mathema_enforced_kinds__ = {"x": "number"}
    rows = check_conjectures(plain, [claim("excluded_outside_kind(x)")])
    row = next(r for r in rows if r.name.startswith("excluded_outside_kind"))
    assert row.verdict != "proven", (row.verdict, row.note)


@enforce_domain()
def number_by_default(x: float):
    return _keep(x)


@enforce_domain(kinds=False)
def number_opted_out(x: float):
    return _keep(x)


def test_the_guard_is_on_by_default():
    with pytest.raises(DomainError):
        number_by_default("a")
    with pytest.raises(DomainError):
        number_by_default(None)
    assert number_by_default(2.5) == 2.5


def test_kinds_false_turns_the_guard_off():
    assert number_opted_out("a") == "a"
    assert number_opted_out(None) is None


def test_the_kind_row_is_proven_by_default_and_absent_when_opted_out():
    row = _row(number_by_default, "x")
    assert row is not None and row.verdict == "proven", row
    row = _row(number_opted_out, "x")
    assert row is None or row.verdict == "unknown", row
