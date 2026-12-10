# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""numpy values whose state the comparison does not read. A numpy array
of objects is not compared, and the row says why. An object that
extends a numpy array is compared by what can be read, and when that
shows no change the row says the comparison could not read the rest,
never that nothing changed."""
import random

import pytest

from mathema.conjecture import check_conjectures, claim

numpy = pytest.importorskip("numpy")

_STATE = "for x in [0, 1], not is_state_safe(f)"
_RESULTS = "for x in [0, 1], not is_deterministic(f)"
_CANNOT = "keeps state the comparison cannot read"
#: numpy 2.2 lists no reading of view's arguments, so a draw from the
#: shared generator is the reason given there
_DRAW = ("the source shows a line where returns_an_array_subclass_of_a_draw "
         "draws from the shared random generator (random.random), but no run "
         f"reached it: `{_RESULTS}` is not proven")
_NUMPY_2_2 = numpy.__version__.startswith("2.2.")
_NOTHING = ("nothing it holds changed", "the two results did not differ")

_objects = numpy.array([1, "a"], dtype=object)


def writes_into_an_array_of_objects(x):
    _objects[0] = x + 5.0
    return x


class Array(numpy.ndarray):
    pass


_array = numpy.zeros(3).view(Array)


def writes_into_an_array_subclass(x):
    _array[0] = x + 5
    return x


def returns_an_array_subclass_of_a_draw(x):
    return numpy.full(2, random.random()).view(Array)


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("fn, why", [
    (writes_into_an_array_of_objects, "it is a numpy array of objects"),
], ids=lambda v: getattr(v, "__name__", None))
def test_a_value_kept_as_state_the_comparison_cannot_read_is_unknown(fn,
                                                                     why):
    p = _row(fn, _STATE)
    assert p.verdict == "unknown", (p.verdict, p.sketch, p.note)
    assert why in (p.note or ""), p.note


@pytest.mark.parametrize("fn, text, reason", [
    (writes_into_an_array_subclass, _STATE, _CANNOT),
    (returns_an_array_subclass_of_a_draw, _RESULTS,
     _DRAW if _NUMPY_2_2 else _CANNOT),
])
def test_state_left_unread_is_said_and_not_called_unchanged(fn, text,
                                                           reason):
    p = _row(fn, text)
    said = f"{p.sketch} {p.note}"
    assert p.verdict == "unknown", (p.verdict, p.sketch, p.note)
    assert reason in said, said
    assert not any(words in said for words in _NOTHING), said
