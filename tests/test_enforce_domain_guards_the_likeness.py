# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` refuses, before the body runs, an argument whose
likeness is not one its parameter takes: a number, a flag, text, a
sequence or a mapping. The declared domain decides first (an interval
is a number, a space `[0, 1]^3` a sequence, a finite set the likenesses
of its members), then the annotation's outer type (`list[float]` is a
sequence whatever its elements), and a warning names a parameter whose
domain and annotation disagree. A parameter with no annotation takes
the likeness its domain holds. A number parameter takes one number, so
an array or a list is refused unless the parameter is declared
`for_each`. None and absence are refused unless the annotation or a
default of None admits them; a parameter with no annotation follows
its domain's own rule for them. A bool is not a number and a number is
not a flag. Anything else is left unchecked, `*args` and `**kwargs`
included; a missing value such as NaN is judged by the domain alone, as
it is with the guard off, and `enforce_likeness=False` turns the guard
off. The `excluded_outside_likeness[p]` row is proven from the guard
itself."""
import importlib.util
import math
import typing
import warnings
from collections import OrderedDict
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.analysis import LikenessWarning
from mathema.authoring import DomainError
from mathema.domain import ABSENT
from mathema.runtime_types import AbstractVec


needs_language = pytest.mark.skipif(
    importlib.util.find_spec("mathema_language") is None,
    reason="needs the mathema-language package")

np = pytest.importorskip("numpy")

_CALLED: list = []


def _keep(value):
    _CALLED.append(value)
    return value


@enforce_domain()
def number(x: float):
    return _keep(x)


@enforce_domain()
def count(n: int):
    return _keep(n)


@enforce_domain()
def flag(b: bool):
    return _keep(b)


@enforce_domain()
def maybe_flag(b: bool | None):
    return _keep(b)


@enforce_domain()
def text(t: str):
    return _keep(t)


@enforce_domain()
def series(xs: list[float]):
    return _keep(xs)


@enforce_domain()
def table(d: dict):
    return _keep(d)


@enforce_domain()
def maybe(x: typing.Optional[float]):
    return _keep(x)


@enforce_domain()
def maybe_bar(x: float | None):
    return _keep(x)


@enforce_domain()
def defaulted(x: float = None):  # type: ignore[assignment]
    return _keep(x)


@enforce_domain()
def quoted(x: "float"):
    return _keep(x)


@enforce_domain({"x": (0.0, 1.0)})
def ranged(x: float):
    return _keep(x)


@enforce_domain({"x": (0.0, 1.0)}, enforce_likeness=False)
def ranged_unguarded(x: float):
    return _keep(x)


with warnings.catch_warnings():
    warnings.simplefilter("ignore", LikenessWarning)

    @enforce_domain()
    @claims_decorator("for x in [0, 1]^3, f(x) >= 0")
    def total(x: float):
        return _keep(float(np.sum(list(x) if hasattr(x, "__iter__") else x)))


_NAN = float("nan")
_ARRAY = np.array([0.2, 0.4])
_VALUES = ["a", None, [1], True, 2 ** 80, 3, b"a", {1.0}, _NAN, _ARRAY,
           [0.2, 0.4, 0.6]]

# what each parameter is given: let through (True) or refused (False),
# in the order of _VALUES
_EXPECTED = {
    number: [False, False, False, False, True, True, False, False, True, False, False],
    count: [False, False, False, False, True, True, False, False, True, False, False],
    flag: [False, False, False, True, False, False, False, False, True, False, False],
    text: [True, False, False, False, False, False, False, False, True, False, False],
    series: [False, False, True, False, False, False, False, True, True, True, True],
    table: [False, False, False, False, False, False, False, False, True, False, False],
    maybe: [False, True, False, False, True, True, False, False, True, False, False],
    total: [False, False, False, False, False, False, False, False, True, False, True],
}
_MATRIX = [(fn, value, through) for fn, row in _EXPECTED.items()
           for value, through in zip(_VALUES, row)]


def _id(case):
    fn, value, _ = case
    return f"{fn.__name__}-{value!r}"


@pytest.mark.parametrize("case", _MATRIX, ids=[_id(c) for c in _MATRIX])
def test_each_value_is_refused_or_let_through_by_its_likeness(case):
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


def test_an_int_parameter_takes_any_number_since_only_the_likeness_is_read():
    assert count(2.5) == 2.5
    with pytest.raises(DomainError):
        count("3")


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_a_bool_is_not_a_number(value):
    for fn in (number, count, maybe, ranged):
        with pytest.raises(DomainError):
            fn(value)


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_a_bool_is_not_text_a_sequence_or_a_mapping(value):
    for fn in (text, series, table):
        with pytest.raises(DomainError):
            fn(value)


def test_a_bool_parameter_is_a_flag():
    assert flag(True) is True
    assert flag(False) is False
    for value in ("yes", [True], {"a": True}, None):
        with pytest.raises(DomainError):
            flag(value)


@pytest.mark.parametrize("value", [1, 0.0, np.int64(1)])
def test_a_number_is_not_a_flag(value):
    with pytest.raises(DomainError):
        flag(value)


def test_an_optional_flag_takes_none():
    assert maybe_flag(None) is None
    assert maybe_flag(True) is True
    with pytest.raises(DomainError):
        maybe_flag("yes")


@pytest.mark.parametrize("value", [np.array(0.5), np.array([0.2, 0.4]),
                                   np.array([[0.1, 0.2]]), (0.2, 0.4),
                                   [0.2, 0.4], AbstractVec((0.2, 0.4))])
def test_a_number_parameter_takes_one_number_and_no_collection(value):
    for fn in (number, count, ranged):
        with pytest.raises(DomainError):
            fn(value)


def test_a_series_is_a_collection_a_number_parameter_refuses():
    pd = pytest.importorskip("pandas")
    with pytest.raises(DomainError):
        number(pd.Series([0.2, 0.4]))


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
                                        typing.Union[int, typing.Any],
                                        typing.Union[list, typing.Literal["a"]],
                                        typing.Literal["a", "b"]])
def test_an_annotation_of_no_guarded_likeness_is_unchecked(annotation):
    def free(x):
        return x
    free.__annotations__ = {"x": annotation}
    guarded = enforce_domain()(free)
    for value in ("a", 3, None, [1], {"a": 1}):
        assert guarded(value) is value


def test_star_args_and_star_kwargs_are_unchecked():
    @enforce_domain()
    def spread(*xs: float, **named: float):
        return xs, named
    assert spread("a", None, k="b") == (("a", None), {"k": "b"})
    rows = {p.name for p in mathema.check(spread, claims=[]).probes}
    assert not {"excluded_outside_likeness[xs]",
                "excluded_outside_likeness[named]"} & rows


def test_an_unannotated_parameter_is_unchecked():
    @enforce_domain()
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
    (number, True, "number(): x=True is a flag; x takes a number"),
    (flag, 1, "flag(): b=1 is a number; b takes a flag"),
    (text, 3, "text(): t=3 is a number; t takes text"),
    (text, True, "text(): t=True is a flag; t takes text"),
    (flag, "yes", "flag(): b='yes' is text; b takes a flag"),
    (series, {"a": 1.0}, "series(): xs={'a': 1.0} is a mapping; xs takes a sequence"),
    (table, [1], "table(): d=[1] is a sequence; d takes a mapping"),
    (number, b"a", "number(): x=b'a' is bytes; x takes a number"),
    (number, [0.2, 0.4], "number(): x=[0.2, 0.4] is a sequence; x takes a number"),
    (number, np.array(0.5),
     "number(): x=array(0.5) is a 0-d array; x takes a number"),
])
def test_the_error_names_the_parameter_and_both_likenesses(fn, value, message):
    assert _refusal(fn, value) == message


class _Meters:
    """An object that converts to a float without being a number."""

    def __float__(self):
        return 2.0


def test_an_object_with_float_is_refused_by_its_type():
    assert _refusal(number, _Meters()).startswith("number(): x=<")
    assert _refusal(number, _Meters()).endswith(
        " is _Meters; x takes a number")


def test_a_timestamp_is_refused_by_its_type():
    pd = pytest.importorskip("pandas")
    assert _refusal(number, pd.Timestamp("2026-01-01")) == (
        "number(): x=Timestamp('2026-01-01 00:00:00') is Timestamp; "
        "x takes a number")


@pytest.mark.parametrize("fn", [number, count, flag, text, series, table])
@pytest.mark.parametrize("value", [np.timedelta64(1, "s"), np.timedelta64(3, "D")],
                         ids=["1s", "3D"])
def test_a_numpy_timedelta_is_refused_by_its_type(fn, value):
    assert _refusal(fn, value).split("; ")[0].endswith(" is timedelta64")


@pytest.mark.parametrize("fn", [number, count, flag, text, series, table])
@pytest.mark.parametrize("value", [np.timedelta64("NaT", "s"), np.datetime64("NaT")],
                         ids=["timedelta64 NaT", "datetime64 NaT"])
def test_a_numpy_nat_passes_as_a_missing_value(fn, value):
    assert fn(value) is value


def test_a_numpy_timedelta_element_is_refused_under_for_each():
    assert _refusal(squared, [0.5, np.timedelta64(1, "s")]).startswith(
        "squared(): x=[0.5, np.timedelta64(1,'s')] has element 1 "
        "(np.timedelta64(1,'s')), which is timedelta64; ")


@pytest.mark.parametrize("value, named", [
    (np.datetime64("2026-01-01"), "datetime64"),
    (np.ma.masked, "MaskedConstant"),
    (np.str_("a"), "text"),
])
def test_a_numpy_scalar_or_the_masked_constant_is_no_0_d_array(value, named):
    assert _refusal(number, value).endswith(f" is {named}; x takes a number")


def test_a_range_is_still_enforced_beside_the_likeness():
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


def test_without_the_guard_every_likeness_passes():
    assert ranged_unguarded("a") == "a"
    assert ranged_unguarded(None) is None


# the declared domain decides the likeness

def test_a_space_binding_makes_a_float_parameter_a_sequence():
    assert total([0.2, 0.3, 0.4]) == pytest.approx(0.9)
    assert total(np.array([0.2, 0.3, 0.4])) == pytest.approx(0.9)
    with pytest.raises(DomainError):
        total(0.5)
    with pytest.raises(DomainError):
        total([0.2, 1.4, 0.1])


def test_a_disagreeing_annotation_is_warned_once_at_decoration():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")

        @enforce_domain()
        @claims_decorator("for x in [0, 1]^3, f(x) >= 0")
        def spread(x: float):
            return float(np.sum(x))
        spread([0.1, 0.2, 0.3])
        spread([0.1, 0.2, 0.3])
    found = [w for w in seen if issubclass(w.category, LikenessWarning)]
    assert len(found) == 1
    message = str(found[0].message)
    assert "spread" in message and "x" in message
    assert "a number" in message and "a sequence" in message


def test_an_agreeing_domain_is_not_warned():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")

        @enforce_domain({"x": (0.0, 1.0)})
        def plain(x: float):
            return x

        @enforce_domain({"xs": (0.0, 1.0)})
        def weights(xs: list):
            return xs
    assert not [w for w in seen if issubclass(w.category, LikenessWarning)]
    assert weights([0.2, 0.4]) == [0.2, 0.4]
    with pytest.raises(DomainError):
        weights([0.2, 1.4])


def test_the_space_claim_is_not_contradicted_by_the_guard():
    from mathema.conjecture import check_conjectures, claim
    for route in ("best", "probe"):
        rows = check_conjectures(
            total, [claim("for x in [0, 1]^3, f(x) >= 0", route=route)])
        row = next(r for r in rows if r.name == "f_x_ge_0")
        assert row.verdict in ("proven", "holds"), (route, row.verdict,
                                                    row.counterexample)


def test_a_mixed_domain_admits_each_likeness_it_holds():
    @enforce_domain({"x": frozenset({0.5, 1.0, "auto"})})
    def step(x: float):
        return x
    assert step(0.5) == 0.5
    assert step("auto") == "auto"
    with pytest.raises(DomainError):
        step("manual")
    with pytest.raises(DomainError):
        step([0.5])
    with pytest.raises(DomainError):
        step(None)


def test_a_domain_listing_none_admits_it():
    @enforce_domain({"x": frozenset({0.5, None})})
    def step(x: float):
        return x
    assert step(None) is None


@needs_language
def test_a_language_domain_makes_a_parameter_text():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")

        @enforce_domain()
        @claims_decorator("for s in L[ascii], len(f(s)) >= 0")
        def echo(s):
            return s
    assert not [w for w in seen if issubclass(w.category, LikenessWarning)]
    assert echo("abc") == "abc"
    with pytest.raises(DomainError):
        echo(3)


# batch use is declared with for_each

@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def squared(x: float):
    return _keep(np.asarray(getattr(x, "values", x)) ** 2)


@enforce_domain(for_each=("x",))
def scaled(x: float, k: float):
    return _keep(np.asarray(x) * k)


@pytest.mark.parametrize("value", [0.5, np.float64(0.5), np.array(0.5),
                                   [0.2, 0.4], (0.2, 0.4), np.array([0.2, 0.4]),
                                   AbstractVec((0.2, 0.4)), []])
def test_a_for_each_parameter_takes_a_number_or_a_collection_of_numbers(value):
    squared(value)


@pytest.mark.parametrize("value", [[0.2, 1.4], np.array([0.2, 1.4]),
                                   AbstractVec((0.2, 1.4)), 1.4,
                                   ["a"], [[0.1, 0.2]], np.array([[0.1, 0.2]]),
                                   "ab", {"a": 0.5}, None, [None, 0.5]])
def test_a_for_each_parameter_refuses_anything_else_or_outside_the_range(value):
    with pytest.raises(DomainError):
        squared(value)


@pytest.mark.parametrize("value", [{0.2, 0.4}, frozenset({0.2}),
                                   np.array([[0.2, 0.4]]), range(2)],
                         ids=["set", "frozenset", "2-D array", "range"])
def test_a_for_each_parameter_refuses_a_set_a_2_d_array_or_a_range(value):
    with pytest.raises(DomainError):
        squared(value)


def test_a_for_each_parameter_refuses_a_generator():
    with pytest.raises(DomainError):
        squared(v for v in (0.2, 0.4))


def test_a_series_is_taken_by_a_for_each_parameter():
    pd = pytest.importorskip("pandas")
    squared(pd.Series([0.2, 0.4]))
    with pytest.raises(DomainError):
        squared(pd.Series([0.2, 1.4]))


def test_for_each_names_only_the_parameters_it_lists():
    assert list(scaled([1.0, 2.0], 2.0)) == [2.0, 4.0]
    with pytest.raises(DomainError):
        scaled([1.0, 2.0], [2.0])


def test_a_for_each_refusal_names_the_element():
    assert _refusal(squared, ["a"]) == (
        "squared(): x=['a'] has element 0 ('a'), which is text; "
        "x takes a number, or numbers for each")


def test_for_each_must_name_number_parameters():
    def f(x: float, t: str):
        return x
    with pytest.raises(DomainError):
        enforce_domain(for_each=("t",))(f)
    with pytest.raises(DomainError):
        enforce_domain(for_each=("y",))(f)


# the row

def _row(fn, param):
    rec = mathema.check(fn)
    return next((p for p in rec.probes
                 if p.name == f"excluded_outside_likeness[{param}]"), None)


def test_the_likeness_row_is_proven_from_the_guard():
    row = _row(number, "x")
    assert row is not None
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


def test_the_likeness_row_is_proven_beside_a_range():
    row = _row(ranged, "x")
    assert row is not None and row.verdict == "proven", row


def test_there_is_no_likeness_row_without_the_guard():
    row = _row(ranged_unguarded, "x")
    assert row is None or row.verdict == "unknown", row


def test_there_is_no_likeness_row_for_an_unchecked_parameter():
    @enforce_domain()
    def free(x, y: typing.Any):
        return x
    assert _row(free, "x") is None
    assert _row(free, "y") is None


def test_a_hand_set_attribute_does_not_prove_the_likeness():
    from mathema.conjecture import check_conjectures, claim

    def plain(x: float):
        return x
    plain.__mathema_enforced_likeness__ = {"x": frozenset({"number"})}
    rows = check_conjectures(plain, [claim("excluded_outside_likeness(x)")])
    row = next(r for r in rows if r.name.startswith("excluded_outside_likeness"))
    assert row.verdict != "proven", (row.verdict, row.note)


@enforce_domain(enforce_likeness=False)
def number_opted_out(x: float):
    return _keep(x)


def test_the_guard_is_on_by_default():
    with pytest.raises(DomainError):
        number("a")
    assert number(2.5) == 2.5


def test_enforce_likeness_false_turns_the_guard_off():
    assert number_opted_out("a") == "a"
    assert number_opted_out(None) is None
    assert number_opted_out([0.2, 0.4]) == [0.2, 0.4]


def test_the_likeness_row_is_absent_when_opted_out():
    row = _row(number_opted_out, "x")
    assert row is None or row.verdict == "unknown", row
