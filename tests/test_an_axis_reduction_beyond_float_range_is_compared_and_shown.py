# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim word reduced along an axis (`sum(A, axis=0)`) whose result
lies beyond float range holds each entry exactly, in an array of one
type whatever order the entries come in: float when every entry is a
float, and the exact values otherwise, as a matrix word beyond float
range gives. A comparison reads it entry by entry, and a counterexample
shows each exact entry as a number. Issue #33."""
from fractions import Fraction

import pytest

from mathema import _linalg_eval
from mathema.conjecture import check_conjectures, claim

np = pytest.importorskip("numpy")

_BIG = [[1e308, 1.0], [1e308, 2.0]]


@pytest.mark.parametrize("rows", [_BIG, [list(reversed(r)) for r in _BIG]],
                         ids=["big first", "big last"])
@pytest.mark.parametrize("word", ["_sum", "_prod"])
def test_an_axis_reduction_holds_each_entry_exactly(rows, word):
    out = getattr(_linalg_eval, word)(np.array(rows), axis=0)
    assert out.dtype == object, out.dtype
    big = [v for v in out if isinstance(v, Fraction)]
    small = [v for v in out if isinstance(v, float)]
    assert len(big) == 1 and len(small) == 1, out
    assert big[0] > Fraction(10) ** 308


def test_an_axis_reduction_within_float_range_is_a_float_array():
    out = _linalg_eval._sum(np.arange(6.0).reshape(2, 3), axis=0)
    assert out.dtype == float and list(out) == [3.0, 5.0, 7.0]
    running = _linalg_eval._running(_linalg_eval._exact_sum, "cumsum")
    assert running(np.arange(6.0).reshape(2, 3), axis=1).tolist() == \
        np.cumsum(np.arange(6.0).reshape(2, 3), axis=1).tolist()


def column_halves(A: np.ndarray) -> np.ndarray:
    return A[0] / 2 + A[1] / 2


def test_a_claim_false_beyond_float_range_is_falsified_and_shown():
    (row, *_rest) = check_conjectures(column_halves, [claim(
        "for A in [1.6e308, 1.7e308]^(2,2), f(A) == sum(A, axis=0)")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "Fraction(" not in (row.counterexample or ""), row.counterexample
    assert "e+308" in (row.counterexample or ""), row.counterexample


def test_a_claim_true_beyond_float_range_is_not_falsified():
    (row, *_rest) = check_conjectures(column_halves, [claim(
        "for A in [1.6e308, 1.7e308]^(2,2), 2 * f(A) == sum(A, axis=0)")])
    assert row.verdict != "falsified", (row.verdict, row.counterexample)
