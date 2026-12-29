# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` holds a parameter annotated with a union to the
likenesses of its members: `x: float | str` takes a number or text and
refuses a sequence, a mapping or a flag, written as `typing.Union`, with
`|`, as a string, or inside `Optional`. A None member keeps its meaning
(None is admitted), and the likeness row's `admits` lists each member's
likeness. A class in a union (`float | Unset`, `float | bytes`) takes
an instance of the class, a subclass included, and the row names it
(`instance of Unset`). A union with `Any`, `object` or a `Literal`, or
with a class a string annotation names that cannot be resolved, leaves
the parameter unchecked, as does a class alone."""
import typing
import warnings

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.analysis import LikenessWarning
from mathema.authoring import DomainError


class Unset:
    """A user's own marker class."""


class _LaterUnset(Unset):
    """A subclass of the marker class."""


def _guarded(annotation):
    def f(x):
        return x
    f.__annotations__ = {"x": annotation}
    return enforce_domain()(f)


def _refusal(fn, value):
    with pytest.raises(DomainError) as e:
        fn(value)
    return str(e.value)


_NUMBER_OR_TEXT = [
    pytest.param(float | str, id="pep 604"),
    pytest.param(typing.Union[float, str], id="typing.Union"),
    pytest.param("float | str", id="string"),
    pytest.param("typing.Union[float, str]", id="string typing.Union"),
]

_OPTIONAL_NUMBER_OR_TEXT = [
    pytest.param(typing.Optional[float | str], id="Optional of pep 604"),
    pytest.param(typing.Optional[typing.Union[float, str]],
                 id="Optional of typing.Union"),
    pytest.param(float | str | None, id="pep 604 with None"),
    pytest.param("typing.Optional[float | str]", id="string Optional"),
    pytest.param("float | None | str", id="string None between"),
]


@pytest.mark.parametrize("annotation", _NUMBER_OR_TEXT + _OPTIONAL_NUMBER_OR_TEXT)
def test_a_union_takes_each_member_likeness(annotation):
    f = _guarded(annotation)
    assert f(0.5) == 0.5
    assert f(3) == 3
    assert f("auto") == "auto"


@pytest.mark.parametrize("annotation", _NUMBER_OR_TEXT + _OPTIONAL_NUMBER_OR_TEXT)
@pytest.mark.parametrize("value", [[1], (0.5,), {"a": 1}, True])
def test_a_union_refuses_another_likeness(annotation, value):
    with pytest.raises(DomainError, match=r" takes a number or text$"):
        _guarded(annotation)(value)


def test_the_union_refusal_names_both_likenesses():
    assert _refusal(_guarded(float | str), [1]) == (
        "f(): x=[1] is a sequence; x takes a number or text")


@pytest.mark.parametrize("annotation", _NUMBER_OR_TEXT)
def test_a_union_without_none_refuses_none(annotation):
    with pytest.raises(DomainError):
        _guarded(annotation)(None)


@pytest.mark.parametrize("annotation", _OPTIONAL_NUMBER_OR_TEXT)
def test_a_union_with_none_admits_none(annotation):
    assert _guarded(annotation)(None) is None


def test_a_union_of_two_number_types_takes_a_number():
    f = _guarded(int | float)
    assert f(2) == 2
    with pytest.raises(DomainError, match=r" takes a number$"):
        f("a")


def test_a_union_of_a_sequence_and_a_mapping():
    f = _guarded(typing.Union[list[float], dict])
    assert f([0.5]) == [0.5]
    assert f({"a": 1}) == {"a": 1}
    with pytest.raises(DomainError, match=r" takes a sequence or a mapping$"):
        f(0.5)


@pytest.mark.parametrize("annotation", [
    pytest.param(float | typing.Any, id="pep 604 Any"),
    pytest.param(typing.Union[float, typing.Any], id="typing.Union Any"),
    pytest.param("float | Any", id="string Any"),
    pytest.param(typing.Optional[typing.Union[str, typing.Any]], id="Optional Any"),
    pytest.param(typing.Any, id="bare Any"),
])
def test_any_in_a_union_leaves_the_parameter_unchecked(annotation):
    f = _guarded(annotation)
    for value in ("a", 3, None, [1], {"a": 1}, True):
        assert f(value) is value


@pytest.mark.parametrize("annotation", [
    pytest.param(float | typing.Literal["a"], id="Literal"),
    pytest.param(float | object, id="object"),
    pytest.param(typing.Union[float, object], id="typing.Union object"),
    pytest.param("float | NoSuchClass", id="unresolvable string"),
    pytest.param(Unset, id="class alone"),
    pytest.param(typing.Optional[Unset], id="Optional class alone"),
])
def test_a_member_of_no_guarded_likeness_leaves_the_parameter_unchecked(annotation):
    f = _guarded(annotation)
    for value in ("a", 3, None, [1], {"a": 1}, True):
        assert f(value) is value


def test_the_likeness_row_lists_each_member():
    @enforce_domain()
    def f(x: float | str | None):
        return x
    rows = {p.name: p for p in mathema.check(f, claims=[]).probes}
    row = rows["excluded_outside_likeness[x]"]
    assert row.verdict == "proven", row
    assert row.meta["mathema.likeness"]["admits"] == ["number", "text"]


def test_a_domain_holding_one_member_likeness_raises_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", LikenessWarning)

        @enforce_domain()
        @claims_decorator("for x in [0, 1], f(x) >= 0")
        def f(x: float | str):
            return x
    assert f(0.5) == 0.5
    with pytest.raises(DomainError, match=r" takes a number$"):
        f("a")


def test_a_domain_holding_no_member_likeness_warns():
    with pytest.warns(LikenessWarning) as seen:
        @enforce_domain()
        @claims_decorator("for x in [0, 1], f(x) >= 0")
        def f(x: str | bool):
            return x
    assert str(seen[0].message) == (
        "enforce_domain(): f()'s parameter x is annotated as a flag or text, "
        "but its declared domain holds a number; the guard takes what the "
        "domain holds")


# a class in a union is checked by isinstance

_NUMBER_OR_UNSET = [
    pytest.param(float | Unset, id="pep 604"),
    pytest.param(typing.Union[float, Unset], id="typing.Union"),
    pytest.param("float | Unset", id="string"),
    pytest.param(typing.Optional[float | Unset], id="Optional"),
]


@pytest.mark.parametrize("annotation", _NUMBER_OR_UNSET)
def test_a_class_in_a_union_takes_its_instances(annotation):
    f = _guarded(annotation)
    marker, later = Unset(), _LaterUnset()
    assert f(marker) is marker
    assert f(later) is later
    assert f(0.5) == 0.5


@pytest.mark.parametrize("annotation", _NUMBER_OR_UNSET)
@pytest.mark.parametrize("value", [[1], "a", True, {"a": 1}])
def test_a_class_in_a_union_refuses_the_rest(annotation, value):
    with pytest.raises(DomainError, match=r" takes a number or an instance of "
                                          r"Unset$"):
        _guarded(annotation)(value)


def test_the_class_refusal_names_the_class():
    assert _refusal(_guarded(float | Unset), [1]) == (
        "f(): x=[1] is a sequence; x takes a number or an instance of Unset")


def test_a_builtin_class_in_a_union_is_checked_by_isinstance():
    f = _guarded(float | bytes)
    assert f(b"a") == b"a"
    assert f(0.5) == 0.5
    with pytest.raises(DomainError, match=r" takes a number or an instance of "
                                          r"bytes$"):
        f("a")


def test_the_likeness_row_names_the_class():
    @enforce_domain()
    def f(x: float | Unset):
        return x
    rows = {p.name: p for p in mathema.check(f, claims=[]).probes}
    row = rows["excluded_outside_likeness[x]"]
    assert row.verdict == "proven", row
    assert row.meta["mathema.likeness"]["admits"] == ["instance of Unset", "number"]


_UNSET = Unset()


@pytest.mark.parametrize("bound", [(0, 1), frozenset({0.25, 0.5})],
                         ids=["interval", "finite set"])
def test_a_class_member_survives_a_domain(bound):
    @enforce_domain({"x": bound})
    def f(x: float | Unset = _UNSET):
        return x
    assert f() is _UNSET
    assert isinstance(f(_LaterUnset()), _LaterUnset)
    assert f(0.5) == 0.5
    with pytest.raises(DomainError, match="outside its declared domain"):
        f(5.0)
    with pytest.raises(DomainError, match="x takes a number or an instance of Unset"):
        f("a")


def test_a_class_member_survives_a_claim_domain():
    @enforce_domain()
    @claims_decorator("for x in [0, 1], f(x) != 2")
    def f(x: float | Unset = _UNSET):
        return x
    assert f() is _UNSET
    with pytest.raises(DomainError, match="outside its declared domain"):
        f(5.0)


def test_the_rows_name_the_class_member_under_a_domain():
    @enforce_domain({"x": (0, 1)})
    def f(x: float | Unset = _UNSET):
        return x
    rows = {p.name: p for p in mathema.check(f, claims=[]).probes}
    likeness = rows["excluded_outside_likeness[x]"]
    assert likeness.verdict == "proven", likeness
    assert "instance of Unset" in likeness.meta["mathema.likeness"]["admits"]
    assert rows["excluded_outside_domain[x]"].verdict == "proven"


@pytest.mark.parametrize("for_each", [False, True], ids=["one value", "for_each"])
def test_the_rows_say_the_class_member_is_let_through(for_each):
    @enforce_domain({"x": (0, 1)}, for_each=for_each)
    def f(x: float | Unset = _UNSET):
        return x
    rows = {p.name: p for p in mathema.check(f, claims=[]).probes}
    assert "an instance of Unset" in rows["excluded_outside_likeness[x]"].sketch
    domain = rows["excluded_outside_domain[x]"]
    assert domain.verdict == "proven", domain
    assert "an instance of Unset" in domain.sketch


def test_a_for_each_refusal_names_the_class_member():
    @enforce_domain({"x": (0, 1)}, for_each=True)
    def f(x: float | Unset = _UNSET):
        return x
    with pytest.raises(DomainError, match=r"x takes a number, or numbers for "
                                          r"each, or an instance of Unset$"):
        f("a")


@pytest.mark.parametrize("for_each", [False, True], ids=["one value", "for_each"])
def test_the_domain_row_states_what_it_excludes(for_each):
    @enforce_domain({"x": (0, 1)}, for_each=for_each)
    def f(x: float | Unset = _UNSET):
        return x
    row = {p.name: p for p in mathema.check(f, claims=[]).probes}[
        "excluded_outside_domain[x]"]
    assert row.verdict == "proven", row
    assert row.meta["mathema.excluded"] == {
        "domain": "[0, 1] ⊂ ℝ ∪ {absent, ∅}", "each_element": for_each,
        "let_through": ["instance of Unset"]}


def test_a_domain_row_with_no_class_member_lets_nothing_through():
    @enforce_domain({"x": (0, 1)})
    def f(x: float):
        return x
    row = {p.name: p for p in mathema.check(f, claims=[]).probes}[
        "excluded_outside_domain[x]"]
    assert row.meta["mathema.excluded"]["let_through"] == []
