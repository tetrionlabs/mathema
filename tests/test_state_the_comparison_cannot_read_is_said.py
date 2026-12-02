# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Where the comparison cannot read part of a value, the row says so,
never that nothing changed. An exception is read by its arguments, its
cause and context and its `__dict__`, and a bytearray subclass by its
bytes, so a change of either is witnessed."""
import random

import pytest

from mathema.conjecture import check_conjectures, claim

_STATE = "for x in [0, 1], not is_state_safe(f)"
_RESULTS = "for x in [0, 1], not is_deterministic(f)"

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


class Raised(Exception):
    pass


def returns_an_exception_of_a_draw(x):
    return ValueError(random.random())


def returns_an_exception_subclass_of_a_draw(x):
    return Raised(random.random())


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
