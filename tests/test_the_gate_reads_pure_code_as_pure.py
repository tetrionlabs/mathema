# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Code whose every step examine can read as pure is called by a check:
a sympy function or value the effect table lists as pure, a method a
project class defines called on `self`, an enum member and its value,
and the callables of operator, bisect and heapq passed as they are. A
method whose source, or a subclass's override, writes is still refused."""
import bisect
import enum
import heapq
import operator

import pytest
import sympy
from sympy import cos, sin

from mathema._examine import call_refusal


def pythagoras(x: float):
    return sin(x) ** 2 + cos(x) ** 2


def bounded(a: bool, b: bool):
    return sympy.And(a, b)


def real(x: float):
    return x in sympy.S.Reals


def pieces(x: float):
    return sympy.Abs(x) + sympy.floor(x) + sympy.Max(x, 1) + sympy.exp(x) \
        + sympy.log(x)


class Account:
    def __init__(self, rate):
        self.rate = rate

    def _scale(self, x):
        return x * self.rate

    def total(self, xs):
        return sum(self._scale(x) for x in xs)


class Ledger:
    def _scale(self, x):
        with open("ledger.txt", "a") as fh:
            fh.write(str(x))
        return x

    def total(self, xs):
        return sum(self._scale(x) for x in xs)


class Base:
    def _scale(self, x):
        return x

    def total(self, xs):
        return sum(self._scale(x) for x in xs)


class Writing(Base):
    def _scale(self, x):
        with open("writing.txt", "a") as fh:
            fh.write(str(x))
        return x


class Side(enum.Enum):
    BUY = 1
    SELL = -1


def signed(q):
    return q * Side.BUY.value



@pytest.mark.parametrize("fn", [
    pythagoras, bounded, real, pieces, Account.total, signed, operator.add, operator.mul, bisect.bisect_left, heapq.heappush],
    ids=lambda fn: getattr(fn, "__qualname__", str(fn)))
def test_pure_code_is_admitted(fn):
    assert call_refusal(fn) is None


@pytest.mark.parametrize("fn", [Ledger.total, Base.total],
                         ids=["own method writes", "override writes"])
def test_a_method_that_writes_is_refused(fn):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert refusal["effect"] == "files.write", refusal
