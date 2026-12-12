# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A space whose every axis is fixed (`[0, 1]^3`, `[0, 1]^(2,3)`) fixes
the shape `@enforce_domain` takes: a value of another length, or another
number of rows or columns, is refused before the body runs, so
`excluded_outside_domain` is proven and true. A space with a free length
(`R^n`) takes any length, as before. For a `for_each` parameter the
exclusion's sketch says it checks each element."""
import warnings

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.authoring import DomainError
from mathema.conjecture import check_conjectures, claim

np = pytest.importorskip("numpy")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    @enforce_domain()
    @claims_decorator("for x in [0, 1]^3, f(x) >= 0")
    def cube(x: float):
        return float(sum(x))

    @enforce_domain()
    @claims_decorator("for x in [0, 1]^(2,3), f(x) >= 0")
    def grid(x: float):
        return float(np.sum(x))

    @enforce_domain()
    @claims_decorator("for x in R^n, f(x) >= -1e300")
    def free(x: float):
        return float(sum(x))


def _refusal(fn, value):
    with pytest.raises(DomainError) as e:
        fn(value)
    return str(e.value)


def test_a_vector_of_another_length_is_refused():
    assert _refusal(cube, [1.0]) == \
        "cube(): x=[1.0] has length 1; x takes a sequence of length 3"
    with pytest.raises(DomainError):
        cube([0.1] * 5)
    with pytest.raises(DomainError):
        cube(np.array([0.1, 0.2]))


def test_a_vector_of_the_fixed_length_is_taken():
    assert cube([0.1, 0.2, 0.3]) == pytest.approx(0.6)
    assert cube(np.array([0.1, 0.2, 0.3])) == pytest.approx(0.6)


def test_a_matrix_of_other_rows_or_columns_is_refused():
    assert grid([[0.1] * 3] * 2) == pytest.approx(0.6)
    assert _refusal(grid, [[0.1] * 3] * 3) == (
        "grid(): x=[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]] "
        "is 3 by 3; x takes a 2 by 3 matrix")
    with pytest.raises(DomainError):
        grid([[0.1] * 2] * 2)
    with pytest.raises(DomainError):
        grid([0.1] * 6)


def test_a_free_length_takes_any_length_as_before():
    assert free([]) == 0.0
    assert free([0.1] * 7) == pytest.approx(0.7)


def test_the_exclusion_is_proven_and_true():
    row = next(r for r in check_conjectures(
        cube, [claim("for x in [0, 1]^3, excluded_outside_domain(x)")])
        if r.name.startswith("excluded_outside_domain"))
    assert row.verdict == "proven", (row.verdict, row.note)
    for outside in ([1.0], [0.1] * 5, [0.5, 1.5, 0.5], 0.5):
        with pytest.raises(DomainError):
            cube(outside)


def test_the_for_each_exclusion_says_it_checks_each_element():
    @enforce_domain({"x": (0.0, 1.0)}, for_each=True)
    def doubled(x: float):
        return 2.0 * np.asarray(x)
    rows = {p.name: p for p in mathema.check(doubled, claims=[]).probes}
    row = rows["excluded_outside_domain[x]"]
    assert row.verdict == "proven", row
    assert "each element of x" in row.sketch, row.sketch
