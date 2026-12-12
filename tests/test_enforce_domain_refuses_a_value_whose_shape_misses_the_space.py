# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain()` over a space (`[0, 1]^3`, `[0, 1]^n`,
`[0, 1]^(2, 2)`) refuses a value whose shape does not fit the space, as
it refuses one with an element outside the element domain: a list of
the wrong length, a number where a vector is due, an empty list for a
named axis, a matrix of the wrong shape or with an element outside. So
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
     [[1.0], [0.1] * 5, 0.5, [], [[0.5, 0.5, 0.5]], [2.0, 0.5, 0.5]]),
    ("[0, 1]^n", [[1.0], [0.5] * 7],
     [[], 0.5, [[0.5], [0.5]], [0.5, 2.0]]),
    ("[0, 1]^(2, 2)", [[[0.5, 0.5], [0.5, 0.5]]],
     [[0.5, 0.5, 0.5, 0.5], [[0.5, 0.5]], [[0.5, 0.5], [0.5, 2.0]], 0.5]),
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
