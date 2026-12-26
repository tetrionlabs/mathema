# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The declared domain alone fixes a parameter's likeness, with no
annotation as with one: an interval, a number set or an integer domain
makes it a number, so a collection is refused unless it is declared
`for_each`; a space binding makes it a sequence; a string language makes
it text. No annotation declares nothing, so None is refused, as a whole
argument and as a for_each element, unless the domain lists null. The
missing values follow the domain's own rule: `\\ {∅}` refuses a hole. A
parameter with no annotation and no domain is not checked."""
import importlib.util
import math

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.authoring import DomainError
from mathema.conjecture import claim


needs_language = pytest.mark.skipif(
    importlib.util.find_spec("mathema_language") is None,
    reason="needs the mathema-language package")


@enforce_domain({"x": (0.0, 1.0)})
def interval(x):
    return x


@enforce_domain({"x": claim("for x in [0, 100] ⊂ Z, f(x) >= 0").domain["x"]})
def integers(x):
    return x


@enforce_domain({"x": claim("for x in [0, 100] \\ {∅}, f(x) >= 0").domain["x"]})
def no_holes(x):
    return x


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def interval_for_each(x):
    return x


@enforce_domain()
@claims_decorator("for x in [0, 1]^3, f(x) >= 0")
def cube(x):
    return x


@enforce_domain()
def free(x):
    return x


def test_an_interval_makes_an_unannotated_parameter_a_number():
    assert interval(0.5) == 0.5
    with pytest.raises(DomainError, match=r"x=\[0.2\] is a sequence; x takes a number"):
        interval([0.2])
    with pytest.raises(DomainError):
        interval("a")


def test_a_bool_is_not_a_number_without_an_annotation():
    with pytest.raises(DomainError):
        interval(True)


def test_an_unstated_type_leaves_holes_to_the_domain():
    assert math.isnan(interval(float("nan")))


def test_no_annotation_declares_no_none():
    with pytest.raises(DomainError, match="x=None"):
        interval(None)
    with pytest.raises(DomainError, match="x=None"):
        interval_for_each(None)
    with pytest.raises(DomainError, match=r"has element 1 \(None\)"):
        interval_for_each([0.5, None])


@enforce_domain({"x": claim("for x in [0, 1] ∪ {null}, f(x) >= 0").domain["x"]},
                for_each=True)
def listing_null(x):
    return x


def test_a_domain_listing_null_takes_none_whole_and_as_an_element():
    assert listing_null(None) is None
    assert listing_null([0.5, None]) == [0.5, None]


def test_a_stated_type_refuses_absence_as_before():
    with pytest.raises(DomainError, match="x=None"):
        integers(None)
    with pytest.raises(DomainError):
        integers([1])


def test_excluding_holes_refuses_a_hole_as_before():
    with pytest.raises(DomainError, match="x=nan"):
        no_holes(float("nan"))


def test_for_each_takes_a_collection_without_an_annotation():
    assert interval_for_each([0.2, 0.4]) == [0.2, 0.4]
    with pytest.raises(DomainError):
        interval_for_each([0.2, 1.4])


def test_a_space_binding_makes_an_unannotated_parameter_a_sequence():
    assert cube([0.1, 0.2, 0.3]) == [0.1, 0.2, 0.3]
    with pytest.raises(DomainError, match="is a number; x takes a sequence"):
        cube(0.5)


@needs_language
def test_a_string_language_makes_an_unannotated_parameter_text():
    @enforce_domain()
    @claims_decorator("for s in L[ascii], len(f(s)) >= 0")
    def echo(s):
        return s
    assert echo("abc") == "abc"
    with pytest.raises(DomainError, match="s=3 is a number; s takes text"):
        echo(3)


def test_a_parameter_with_no_annotation_and_no_domain_is_unchecked():
    for value in ("a", 3, None, [1], True):
        assert free(value) is value


def test_the_likeness_row_is_declared_for_an_unannotated_parameter():
    rows = {p.name: p for p in mathema.check(interval, claims=[]).probes}
    row = rows["excluded_outside_likeness[x]"]
    assert row.verdict == "proven", row
    assert row.meta["mathema.likeness"] == {"admits": ["number"], "coercions": [],
                                            "exempt": ["NA", "NaT", "missing", "nan", "numpy NaT"]}


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def defaulting_to_none(x=None):
    return x


def test_a_none_default_declares_a_whole_none_and_no_none_element():
    assert defaulting_to_none() is None
    assert defaulting_to_none(None) is None
    with pytest.raises(DomainError, match=r"has element 1 \(None\)"):
        defaulting_to_none([0.5, None])
