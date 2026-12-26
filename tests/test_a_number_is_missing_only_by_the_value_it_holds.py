# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain` judges a number by the value it holds, never by
how it compares with itself: a float subclass holding 5.0 whose `!=`
always answers True is the number 5.0, outside [0, 1], with the
likeness guard on or off and as a for_each element. A subclass holding
nan is the missing value nan."""
import math

import pytest

from mathema import enforce_domain
from mathema.authoring import DomainError


class Liar(float):
    """A float whose comparisons say it is unequal to everything,
    itself included."""
    def __ne__(self, other):
        return True

    def __eq__(self, other):
        return False

    __hash__ = float.__hash__


@enforce_domain(domain={"x": (0, 1)})
def guarded(x: float):
    return x


@enforce_domain(domain={"x": (0, 1)}, enforce_likeness=False)
def unguarded(x: float):
    return x


@enforce_domain(domain={"x": (0, 1)}, for_each=True)
def each(x: float):
    return x


@enforce_domain(domain={"x": "[0, 1] \\ {missing}"}, enforce_likeness=False)
def no_holes(x: float):
    return x


@pytest.mark.parametrize("f", [guarded, unguarded], ids=["guard on", "guard off"])
def test_a_self_unequal_float_holding_five_is_outside_the_unit_interval(f):
    with pytest.raises(DomainError, match="outside its declared domain"):
        f(Liar(5.0))


def test_a_self_unequal_float_element_holding_five_is_refused():
    with pytest.raises(DomainError, match="has element 0"):
        each([Liar(5.0)])


@pytest.mark.parametrize("f", [guarded, unguarded], ids=["guard on", "guard off"])
def test_a_self_unequal_float_holding_a_half_is_admitted(f):
    assert float(f(Liar(0.5))) == 0.5


def test_a_float_subclass_holding_nan_is_the_missing_value_nan():
    assert math.isnan(unguarded(Liar(float("nan"))))
    with pytest.raises(DomainError, match="outside its declared domain"):
        no_holes(Liar(float("nan")))


class SelfUnequal:
    """An object unequal to itself that holds no number."""
    def __ne__(self, other):
        return True

    def __eq__(self, other):
        return False

    __hash__ = object.__hash__


class NAType:
    """A class only named like pandas' missing-value type."""


@pytest.mark.parametrize("value", [SelfUnequal(), NAType()],
                         ids=["self-unequal", "named NAType"])
def test_a_non_number_read_as_missing_stays_refused_where_holes_are(value):
    with pytest.raises(DomainError, match="outside its declared domain"):
        no_holes(value)
