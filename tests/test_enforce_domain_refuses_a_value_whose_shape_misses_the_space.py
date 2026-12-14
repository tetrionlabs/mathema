# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` over a space (`[0, 1]^3`, `[0, 1]^n`,
`[0, 1]^(2, 2)`) refuses a value whose shape does not fit the space, as
it refuses one with an element outside the element domain: a list of
the wrong length, a number where a vector is due, a matrix of the wrong
shape, with a row of another shape at any depth, or with an element
outside, or with an element that is not a number. A named axis admits
any length, none included, wherever it stands. Each refusal
is worded as `enforce_dimensions` words it, after the function's name. So
`excluded_outside_domain` proven by construction is true of every call."""
import pytest

import mathema
from mathema.conjecture import check_conjectures, claim


def _guarded(space):
    @mathema.enforce_domain()
    @mathema.claims_decorator(f"for x in {space}, f(x) == f(x)")
    def f(x):
        return x
    return f


CASES = [
    ("[0, 1]^3", [[0.5, 0.5, 0.5], (0.0, 1.0, 0.25)],
     [[1.0], [0.1] * 5, 0.5, [], [[0.5, 0.5, 0.5]], [2.0, 0.5, 0.5],
      [0.5, 0.5, {"a": 0.5}], [0.5, 0.5, "a"]]),
    ("[0, 1]^n", [[], [1.0], [0.5] * 7],
     [0.5, [[0.5], [0.5]], [0.5, 2.0], [0.5, [0.5]]]),
    ("[0, 1]^(2, 2)", [[[0.5, 0.5], [0.5, 0.5]]],
     [[0.5, 0.5, 0.5, 0.5], [[0.5, 0.5]], [[0.5, 0.5], [0.5, 2.0]], 0.5, [],
      [[0.5, 0.5], [0.5, [0.5]]], [[0.5, [0.5, 0.5]], [0.5, 0.5]]]),
    ("[0, 1]^(n, 2)", [[], [[0.5, 0.5]], [[0.5, 0.5]] * 3],
     [[[]], [[0.5]], [[0.5, 0.5], [0.5]]]),
    ("[0, 1]^(2, n)", [[[], []], [[0.5], [0.5]]],
     [[[0.5], [0.5, 0.5]], [], [[]]]),
]


@pytest.mark.parametrize("space,inside,outside", CASES, ids=[c[0] for c in CASES])
def test_a_value_whose_shape_misses_the_space_is_refused(space, inside, outside):
    f = _guarded(space)
    for value in inside:
        assert f(value) == value
    for value in outside:
        with pytest.raises(ValueError):
            f(value)


@pytest.mark.parametrize("space", [c[0] for c in CASES])
def test_exclusion_proven_by_construction_is_true_of_every_call(space):
    f = _guarded(space)
    (row,) = check_conjectures(f, [claim(f"for x in {space}, excluded_outside_domain(x)")])
    assert row.verdict == "proven", (row.verdict, row.sketch)


def test_a_refusal_is_worded_as_enforce_dimensions_words_it():
    f = _guarded("[0, 1]^3")
    with pytest.raises(ValueError) as short:
        f([0.5])
    assert str(short.value).startswith("f: x has length 1;"), str(short.value)
    assert "expects length 3" in str(short.value)
    with pytest.raises(ValueError) as outside:
        f([0.5, 0.5, 2.0])
    assert str(outside.value).startswith("f: x has element 2 (2.0) outside its declared "
                                         "domain"), str(outside.value)
    with pytest.raises(ValueError) as ragged:
        _guarded("[0, 1]^(2, 2)")([[0.5, 0.5], [0.5, [0.5]]])
    assert str(ragged.value).startswith("f: x "), str(ragged.value)


def test_a_none_default_over_a_space_is_refused():
    @mathema.enforce_domain()
    @mathema.claims_decorator("for x in [0, 1]^3, f(x) == f(x)")
    def g(x=None):
        return x
    for call in (lambda: g(), lambda: g(None)):
        with pytest.raises(ValueError):
            call()


def test_an_array_held_as_an_entry_is_not_a_number():
    np = pytest.importorskip("numpy")
    assert _guarded("[0, 1]^3")(np.array([0.5] * 3)) is not None
    for space, value in (("[0, 1]^3", [0.5, 0.5, np.array([0.5])]),
                         ("[0, 1]^(2, 2)", [[0.5, 0.5], [0.5, np.array([0.5])]]),
                         ("[0, 1]^(2, 2)", [[0.5, 0.5], [0.5, np.array(0.5)]])):
        with pytest.raises(ValueError):
            _guarded(space)(value)
