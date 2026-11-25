# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Where the comparison cannot read part of a value, the row says so,
never that nothing changed. An exception is read by its arguments, its
cause and context and its `__dict__`, and a bytearray subclass by its
bytes, so a change of either is witnessed; an object that extends a
type whose state the comparison does not read (a numpy array subclass)
is compared by what can be read, and when that shows no change the row
says the comparison could not read the rest."""
import random

import numpy
import pytest

from mathema.conjecture import check_conjectures, claim

_STATE = "for x in [0, 1], not is_state_safe(f)"
_RESULTS = "for x in [0, 1], not is_deterministic(f)"
_CANNOT = "keeps state the comparison cannot read"
_NOTHING = ("nothing it holds changed", "the two results did not differ")

_err = ValueError("a")


def reassigns_the_arguments_of_an_exception(x):
    _err.args = (x, 2)
    return x


class Bytes(bytearray):
    pass


_bytes = Bytes(b"aa")


def writes_into_a_bytearray_subclass(x):
    _bytes[0] = 98
    return x


class Array(numpy.ndarray):
    pass


_array = numpy.zeros(3).view(Array)


def writes_into_an_array_subclass(x):
    _array[0] = x + 5
    return x


class Raised(Exception):
    pass


def returns_an_exception_of_a_draw(x):
    return ValueError(random.random())


def returns_an_exception_subclass_of_a_draw(x):
    return Raised(random.random())


def returns_an_array_subclass_of_a_draw(x):
    return numpy.full(2, random.random()).view(Array)


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("fn, text", [
    (reassigns_the_arguments_of_an_exception, _STATE),
    (writes_into_a_bytearray_subclass, _STATE),
    (returns_an_exception_of_a_draw, _RESULTS),
    (returns_an_exception_subclass_of_a_draw, _RESULTS),
])
def test_a_change_the_comparison_reads_is_witnessed(fn, text):
    p = _row(fn, text)
    assert p.verdict == "proven", (p.verdict, p.sketch, p.note)
    assert "proven by a witness" in p.sketch, p.sketch


@pytest.mark.parametrize("fn, text", [
    (writes_into_an_array_subclass, _STATE),
    (returns_an_array_subclass_of_a_draw, _RESULTS),
])
def test_state_left_unread_is_said_and_not_called_unchanged(fn, text):
    p = _row(fn, text)
    said = f"{p.sketch} {p.note}"
    assert p.verdict == "unknown", (p.verdict, p.sketch, p.note)
    assert _CANNOT in said, said
    assert not any(words in said for words in _NOTHING), said
