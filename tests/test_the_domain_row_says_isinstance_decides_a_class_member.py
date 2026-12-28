# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The `excluded_outside_domain` row of a parameter whose union has a
class member says in its sketch that isinstance decides what is an
instance of the class, so a class whose `__instancecheck__` or
`__subclasshook__` accepts any value lets any value through. A row with
no class member says nothing of isinstance."""
import abc

import mathema
from mathema import enforce_domain


class Unset:
    """A user's own marker class."""


class Anything(abc.ABC):
    """An ABC whose `__subclasshook__` takes every class."""

    @classmethod
    def __subclasshook__(cls, other):
        return True


_UNSET = Unset()


def _domain_row(fn):
    return {p.name: p for p in mathema.check(fn, claims=[]).probes}[
        "excluded_outside_domain[x]"]


def test_the_sketch_says_isinstance_decides_the_class_member():
    @enforce_domain({"x": (0, 1)})
    def f(x: float | Unset = _UNSET):
        return x
    row = _domain_row(f)
    assert row.verdict == "proven", row
    assert row.sketch.endswith(
        "an instance of Unset, which the annotation's union admits, is let "
        "through; isinstance decides what is an instance of Unset, so a class "
        "whose __instancecheck__ or __subclasshook__ accepts any value lets "
        "any value through"), row.sketch


def test_a_permissive_subclasshook_lets_any_value_through():
    @enforce_domain({"x": (0, 1)})
    def f(x: float | Anything):
        return x
    assert f(5.0) == 5.0
    assert "isinstance decides what is an instance of Anything" in \
        _domain_row(f).sketch


def test_a_row_with_no_class_member_says_nothing_of_isinstance():
    @enforce_domain({"x": (0, 1)})
    def f(x: float):
        return x
    assert "isinstance" not in _domain_row(f).sketch
