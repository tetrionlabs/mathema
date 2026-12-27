# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A drawn matrix is the same on every Python version.

The sums a matrix draw is built from are correctly rounded (`math.fsum`),
so the same stream gives the same entries on every version: the built-in
`sum` of floats rounds each partial sum on Python 3.10 and 3.11 and
compensates the rounding from 3.12, so the two can differ in the last
digit. A trace-zero draw shifts the diagonal by its exact mean, and a
positive-definite draw's `BᵀB` entries are exact sums of products.
"""
import math
import random

from mathema import matrices


def test_the_trace_zero_draw_shifts_by_the_correctly_rounded_mean():
    # a diagonal whose left-to-right float sum loses the 1.0
    m = [[1e16, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
         [0.0, 0.0, -1e16, 0.0], [0.0, 0.0, 0.0, 3.0]]
    draw = matrices.RANK_EDGE_EVERY // 2 - 1
    out = matrices.rank_edge(m, draw)
    shift = math.fsum([1e16, 1.0, -1e16, 3.0]) / 4
    diagonal = [m[i][i] - shift for i in range(4)]
    diagonal[-1] -= math.fsum(diagonal)
    assert [out[i][i] for i in range(4)] == diagonal


def test_a_positive_definite_draw_is_built_from_exact_sums():
    n = 4
    got = matrices._synth_positive_definite(n, random.Random(11))
    b = matrices._rand(n, random.Random(11))
    want = [[math.fsum(b[k][i] * b[k][j] for k in range(n)) + (n if i == j else 0)
             for j in range(n)] for i in range(n)]
    assert got == want
