# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Two kinds of function a check calls in its own process.

Each call of the function under test runs in a copy of the decimal
context with its flags cleared, restored when the call ends, so the
flags `Decimal` arithmetic sets, and a context it installs, do not
outlive the call: such a function changes no state kept between calls
and is called in the checking process. A method called on an argument
of unknown type is read, at each call, from the type of the value the
call is given: `text.upper()` with `text` drawn as a `str` reads
`str.upper`, which is pure, so the call is made in the checking process
too."""
import decimal
import os
from decimal import Decimal

import pytest
from mathema._examine import call_refusal
from mathema.conjecture import check_conjectures, claim


def third_back(x: int):
    return Decimal(x) / Decimal(3) * 3


def at_four_places(x: int):
    with decimal.localcontext() as context:
        context.prec = 4
        return +Decimal(x) / 7


def sets_the_context(x: int):
    decimal.setcontext(decimal.Context(prec=3))
    return Decimal(x) + 0


def louder(text):
    return text.upper().lower()


@pytest.fixture
def no_fork(monkeypatch):
    """Fails the test if a child process is started."""
    def refused(*args, **kwargs):
        raise AssertionError("a child process was started")
    monkeypatch.setattr(os, "fork", refused)


@pytest.mark.parametrize("fn", [third_back, at_four_places, sets_the_context],
                         ids=lambda fn: fn.__name__)
def test_decimal_context_state_is_no_refusal(fn):
    assert call_refusal(fn) is None


@pytest.mark.parametrize("fn", [third_back, at_four_places, sets_the_context],
                         ids=lambda fn: fn.__name__)
def test_a_call_leaves_the_decimal_context_as_it_was(fn, no_fork):
    with decimal.localcontext() as outer:
        outer.clear_flags()
        prec = outer.prec
        check_conjectures(fn, [claim("for x in [1, 9], f(x) == f(x)",
                                     route="probe")])
        assert decimal.getcontext() is outer
        assert outer.prec == prec
        assert not any(outer.flags.values()), outer.flags


def test_decimal_arithmetic_keeps_its_verdict(no_fork):
    (row,) = [p for p in check_conjectures(
        third_back, [claim("for x in {1, 3}, f(x) < x", name="t")])
        if p.name == "t"]

    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "x = 3" in (row.counterexample or ""), row.counterexample


def test_a_method_on_an_argument_is_read_from_the_drawn_type(no_fork):
    (row,) = [p for p in check_conjectures(
        louder, [claim('for text in {"Ab", "cD"}, f(text) == f(f(text))',
                       name="t", route="probe")]) if p.name == "t"]

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert not (row.meta or {}).get("mathema.not_called")
