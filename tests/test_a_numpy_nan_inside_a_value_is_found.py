# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A NaN held as a numpy scalar is found wherever it sits in a list, a
tuple, a dict or an object array, and a claim over a value holding one
is decided as for a Python float NaN."""
from __future__ import annotations

import warnings

import pytest

from mathema.conjecture import check_conjectures, claim
from mathema.probing import holds_nan

np = pytest.importorskip("numpy")

NAN64 = np.float64("nan")
NAN128 = np.complex128(complex(float("nan"), 0.0))


@pytest.mark.parametrize("nan", [NAN64, NAN128], ids=["float64", "complex128"])
@pytest.mark.parametrize("hold", [
    lambda v: [1.0, v],
    lambda v: (1.0, v),
    lambda v: [[1.0], ((v,),)],
    lambda v: np.array([v, "a"], dtype=object),
], ids=["list", "tuple", "nested", "object array"])
def test_a_numpy_nan_is_found_where_it_sits(nan, hold):
    assert holds_nan(hold(nan)) is True


@pytest.mark.parametrize("nan", [NAN64, NAN128], ids=["float64", "complex128"])
@pytest.mark.parametrize("hold", [
    lambda v: {"a": 1.0, "b": v},
    lambda v: [[1.0], {"k": (v,)}],
], ids=["dict", "dict in a list"])
def test_a_numpy_nan_in_a_dict_is_read_as_a_python_nan_is(nan, hold):
    python_nan = complex(float("nan"), 0.0) if nan is NAN128 else float("nan")
    assert holds_nan(hold(nan)) is holds_nan(hold(python_nan))


def test_a_value_holding_no_nan_holds_none():
    assert holds_nan([np.float64(1.0), (np.complex128(1j),)]) is False
    assert holds_nan(np.array([np.float64(1.0), "a"], dtype=object)) is False


def numpy_nan_in_a_list(x: float) -> list:
    return [np.float64(x) / np.float64(0.0) * 0.0]


@pytest.mark.parametrize("text", [
    "for x in {1.0, 2.0}, f(x) == f(x)",
    "for x in {1.0, 2.0}, f(x) == [0.0]",
])
def test_a_claim_over_a_numpy_nan_in_a_list_is_falsified(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (row,) = check_conjectures(numpy_nan_in_a_list, [claim(text)])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
