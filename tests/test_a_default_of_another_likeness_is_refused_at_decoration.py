# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` refuses, when it decorates the function, a
parameter whose default is of a likeness its annotation does not admit
(`x: float = 'auto'`), with a `DomainError` that names the default, its
likeness, what the parameter takes and the widened annotation that
admits it (`x: float | str`). A union annotation admits the default
with no special case. A default of None, a missing value, or one the
annotation admits is taken as before, and a parameter the guard does
not check, or a guard turned off, refuses nothing at decoration."""
import pytest

from mathema import claims_decorator, enforce_domain
from mathema.authoring import DomainError
from mathema.domain import MISSING


class Unset:
    """A user's own marker for an argument not given."""

    def __repr__(self):
        return "UNSET"


_UNSET = Unset()
_OBJECT = object()


# the widened forms are admitted, called with and without the argument

def test_a_union_with_text_admits_a_text_default():
    @enforce_domain()
    def f(x: float | str = "auto"):
        return x
    assert f() == "auto"
    assert f(0.5) == 0.5
    assert f("fast") == "fast"


def test_a_union_with_a_user_class_admits_its_marker_default():
    @enforce_domain()
    def f(x: float | Unset = _UNSET):
        return x
    assert f() is _UNSET
    assert f(0.5) == 0.5


def test_the_widened_class_union_is_checked():
    @enforce_domain()
    def f(x: float | Unset = _UNSET):
        return x
    assert f() is _UNSET
    assert f(0.5) == 0.5
    for value in ([1], "a"):
        with pytest.raises(DomainError, match=r" takes a number or an instance "
                                              r"of Unset$"):
            f(value)


# a default of another likeness is refused at decoration

def _refusal(make):
    with pytest.raises(DomainError) as e:
        make()
    return str(e.value)


def test_a_text_default_of_a_number_parameter_is_refused():
    def make():
        @enforce_domain()
        def f(x: float = "auto"):  # type: ignore[assignment]
            return x
    assert _refusal(make) == (
        "enforce_domain(): f(): x's default 'auto' is text; x takes a "
        "number. Widen the annotation: x: float | str")


def test_an_object_default_names_its_type():
    def make():
        @enforce_domain()
        def f(x: float = _OBJECT):  # type: ignore[assignment]
            return x
    message = _refusal(make)
    assert message.startswith("enforce_domain(): f(): x's default <object ")
    assert message.endswith(" is object; x takes a number. Widen the "
                            "annotation: x: float | object")


def test_a_user_marker_default_names_its_class():
    def make():
        @enforce_domain()
        def f(x: float = _UNSET):  # type: ignore[assignment]
            return x
    assert _refusal(make) == (
        "enforce_domain(): f(): x's default UNSET is Unset; x takes a "
        "number. Widen the annotation: x: float | Unset")


def test_a_number_default_of_a_text_parameter_is_refused():
    def make():
        @enforce_domain()
        def f(s: str = 0.5):  # type: ignore[assignment]
            return s
    assert _refusal(make) == (
        "enforce_domain(): f(): s's default 0.5 is a number; s takes text. "
        "Widen the annotation: s: str | float")


def test_a_keyword_only_default_is_refused():
    def make():
        @enforce_domain()
        def f(y: float, *, x: float = "auto"):  # type: ignore[assignment]
            return x
    assert "x's default 'auto' is text" in _refusal(make)


def test_a_flag_default_of_a_number_parameter_is_refused():
    def make():
        @enforce_domain()
        def f(x: float = True):
            return x
    assert _refusal(make).endswith(
        "x's default True is a flag; x takes a number. Widen the "
        "annotation: x: float | bool")


# what decoration still takes

def test_a_none_default_is_taken_as_before():
    @enforce_domain()
    def f(x: float = None):  # type: ignore[assignment]
        return x
    assert f() is None
    assert f(0.5) == 0.5


@pytest.mark.parametrize("default", [float("nan"), MISSING], ids=["nan", "hole"])
def test_a_missing_default_is_taken(default):
    @enforce_domain()
    def f(x: float = default):
        return x
    assert f() is default


def test_a_default_of_the_likeness_is_taken():
    @enforce_domain()
    def f(x: float = 0.5, s: str = "a", xs: list[float] = (0.1,)):
        return x, s, xs
    assert f() == (0.5, "a", (0.1,))


def test_a_for_each_parameter_takes_a_collection_default():
    @enforce_domain(for_each=True)
    def f(x: float = (0.1, 0.2)):
        return x
    assert f() == (0.1, 0.2)


def test_the_guard_turned_off_refuses_no_default():
    @enforce_domain(enforce_likeness=False)
    def f(x: float = "auto"):  # type: ignore[assignment]
        return x
    assert f() == "auto"


def test_an_unchecked_parameter_refuses_no_default():
    @enforce_domain()
    def f(x=_OBJECT, y: object = "a"):
        return x, y
    assert f() == (_OBJECT, "a")


def test_a_default_the_domain_holds_is_taken():
    @enforce_domain({"x": frozenset({0.5, "auto"})})
    def f(x: float = "auto"):  # type: ignore[assignment]
        return x
    assert f() == "auto"


def test_the_widened_union_is_checked():
    @enforce_domain()
    def f(x: float | str = "auto"):
        return x
    assert f() == "auto"
    with pytest.raises(DomainError) as e:
        f([1])
    assert str(e.value) == "f(): x=[1] is a sequence; x takes a number or text"


# a default the declared domain refuses by likeness is refused at
# decoration, with the domain named

def test_a_default_the_domain_refuses_is_refused_at_decoration():
    def make():
        @enforce_domain()
        @claims_decorator("for x in [0, 1], f(x) >= 0")
        def f(x: float = "auto"):  # type: ignore[assignment]
            return x
    assert _refusal(make) == (
        "enforce_domain(): f(): x's default 'auto' is text; the domain "
        "[0.0, 1.0] takes a number. Add it to the domain or change the default")


@pytest.mark.parametrize("bound", ["[0, 1]", (0, 1)], ids=["text", "tuple"])
def test_an_explicit_domain_reads_as_written(bound):
    def make():
        @enforce_domain({"x": bound})
        def f(x: float = "auto"):  # type: ignore[assignment]
            return x
    assert _refusal(make) == (
        "enforce_domain(): f(): x's default 'auto' is text; the domain "
        "[0, 1] takes a number. Add it to the domain or change the default")


def test_the_domain_reads_without_its_missing_values():
    def make():
        @enforce_domain()
        @claims_decorator("for x in [0, 1] \\ {missing}, f(x) >= 0")
        def f(x: float = "auto"):  # type: ignore[assignment]
            return x
    assert "the domain [0.0, 1.0] takes a number" in _refusal(make)


def test_a_widened_annotation_does_not_lift_a_domain_refusal():
    def make():
        @enforce_domain()
        @claims_decorator("for x in [0, 1], f(x) >= 0")
        def f(x: float | str = "auto"):
            return x
    assert "x's default 'auto' is text; the domain " in _refusal(make)


def test_an_unannotated_default_the_domain_refuses_is_refused_at_decoration():
    def make():
        @enforce_domain({"x": (0.0, 1.0)})
        def f(x="auto"):
            return x
    message = _refusal(make)
    assert message.startswith("enforce_domain(): f(): x's default 'auto' is text; "
                              "the domain ")
    assert message.endswith(" takes a number. Add it to the domain or change "
                            "the default")


def test_a_default_added_to_the_domain_is_taken():
    @enforce_domain()
    @claims_decorator('for x in [0, 1] ∪ {"auto"}, f(x) != 2')
    def f(x: float = "auto"):  # type: ignore[assignment]
        return x
    assert f() == "auto"


def test_a_text_default_of_a_bounded_sequence_parameter_is_refused():
    def make():
        @enforce_domain({"x": (0, 1)})
        def f(x: list[float] = "abc"):  # type: ignore[assignment]
            return x
    assert _refusal(make) == (
        "enforce_domain(): f(): x's default 'abc' is text; x takes a "
        "sequence. Widen the annotation: x: list[float] | str")


@pytest.mark.parametrize("annotation", [float | str, "float | str"],
                         ids=["object", "string"])
def test_the_widened_union_reads_as_one_union(annotation):
    def make():
        def f(x=b"a"):
            return x
        f.__annotations__ = {"x": annotation}
        enforce_domain()(f)
    assert _refusal(make).endswith("Widen the annotation: x: float | str | bytes")
