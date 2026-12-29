# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` takes an instance of a class member of a union
annotation by isinstance, which raises `TypeError` for a
`typing.Protocol` not marked `@runtime_checkable`. Such a member is
refused when the function is decorated, with a `DomainError` that names
the parameter and the protocol and says to mark it runtime_checkable. A
runtime_checkable protocol is taken by isinstance like any other class,
and a guard turned off refuses nothing."""
import typing

import pytest

from mathema import enforce_domain
from mathema.authoring import DomainError


class Quoting(typing.Protocol):
    """A protocol isinstance cannot check."""

    def q(self): ...


@typing.runtime_checkable
class CheckedQuoting(typing.Protocol):
    """A protocol isinstance checks by its methods."""

    def q(self): ...


class Quoter:
    """A class that has the protocols' method."""

    def q(self):
        return 1


@pytest.mark.parametrize("bounds", [{}, {"x": (0, 1)}], ids=["no domain", "domain"])
def test_a_protocol_isinstance_cannot_check_is_refused_at_decoration(bounds):
    with pytest.raises(DomainError) as e:
        @enforce_domain(bounds)
        def f(x: float | Quoting):
            return x
    message = str(e.value)
    assert message.startswith("enforce_domain(): f(): x")
    assert "Quoting" in message
    assert "runtime_checkable" in message


def test_a_for_each_parameter_with_the_protocol_is_refused_at_decoration():
    with pytest.raises(DomainError, match="runtime_checkable"):
        @enforce_domain({"x": (0, 1)}, for_each=True)
        def f(x: float | Quoting):
            return x


def test_a_runtime_checkable_protocol_is_taken_by_isinstance():
    @enforce_domain({"x": (0, 1)})
    def f(x: float | CheckedQuoting):
        return x
    assert f(0.5) == 0.5
    quoter = Quoter()
    assert f(quoter) is quoter
    with pytest.raises(DomainError):
        f([0.5])


def test_the_guard_turned_off_refuses_no_protocol():
    @enforce_domain({"x": (0, 1)}, enforce_likeness=False)
    def f(x: float | Quoting):
        return x
    assert f(0.5) == 0.5
