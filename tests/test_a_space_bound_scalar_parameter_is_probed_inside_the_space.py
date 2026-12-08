# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim that binds a parameter to a space (`for x in [0, 1]^3`) is
probed only at points of that space, whatever kind the parameter's
annotation states: on `x: float` every call is a vector of three numbers
in [0, 1] (or a missing value, which the domain admits in each slot),
the corners of the box included, and never a bare number."""
import pytest

from mathema.conjecture import check_conjectures, claim

np = pytest.importorskip("numpy")

_SEEN: list = []


def total(x: float):
    _SEEN.append(x)
    return float(np.sum(x))


def _probed():
    _SEEN.clear()
    rows = check_conjectures(
        total, [claim("for x in [0, 1]^3, f(x) >= 0", route="probe")])
    return next(r for r in rows if r.name == "f_x_ge_0"), list(_SEEN)


def test_every_probed_point_is_a_vector_inside_the_space():
    row, seen = _probed()
    assert seen, row
    outside = [x for x in seen
               if not hasattr(x, "__len__") or len(x) != 3
               or not all(v != v or 0 <= v <= 1 for v in x)]
    assert outside == [], outside[:5]


def test_the_corners_of_the_box_are_probed_as_vectors():
    _, seen = _probed()
    as_lists = [list(x) for x in seen if hasattr(x, "__len__")]
    assert [0.0, 0.0, 0.0] in as_lists
    assert [1.0, 1.0, 1.0] in as_lists


def test_the_claim_holds_over_the_space():
    row, _ = _probed()
    assert row.verdict == "holds", (row.verdict, row.counterexample)
