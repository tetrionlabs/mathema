# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `for_each` number parameter takes numbers element by element from
a list, a tuple, an `AbstractVec`, or a numpy or pandas array or Series.
An iterable it does not read element by element, a polars Series, a set
or a generator, is refused with a message that names the collections it
takes and says the given one is not taken element by element, so the
refusal never reads as a sequence of numbers refused by a parameter
that takes numbers for each."""
import pytest

from mathema import enforce_domain
from mathema.authoring import DomainError


@enforce_domain({"x": (0, 1)}, for_each=True)
def squared(x: float):
    return x * x


_TAKES = ("x takes a number, or numbers for each in a list, a tuple, an "
          "AbstractVec, or a numpy or pandas array or Series")


def _refusal(value):
    with pytest.raises(DomainError) as e:
        squared(value)
    return str(e.value)


def test_a_polars_series_is_refused_as_not_taken_element_by_element():
    pl = pytest.importorskip("polars")
    message = _refusal(pl.Series([0.2, 0.4]))
    assert message.endswith(
        f"is a sequence; {_TAKES}, and a polars Series is not taken "
        f"element by element"), message


@pytest.mark.parametrize("value, named", [
    ({0.2, 0.4}, "a set"),
    ((v for v in (0.2, 0.4)), "a generator"),
], ids=["set", "generator"])
def test_another_iterable_is_refused_by_name(value, named):
    message = _refusal(value)
    assert message.endswith(
        f"is a sequence; {_TAKES}, and {named} is not taken element by "
        f"element"), message


def test_a_number_parameter_without_for_each_keeps_its_refusal():
    @enforce_domain({"x": (0, 1)})
    def f(x: float):
        return x
    with pytest.raises(DomainError) as e:
        f({0.2})
    assert str(e.value) == "f(): x={0.2} is a sequence; x takes a number"
