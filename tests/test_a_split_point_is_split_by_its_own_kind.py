# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When derive splits a domain at the points of interest of a claim
(poles, zeros, stationary points, points the domain excludes), each
point keeps its own kind: a point where the expression is undefined,
or that the domain excludes, is left out of every piece, and every
other point is checked at the point with the relation itself, so a
claim that fails exactly there is never proven. A proof's sketch calls
a point undefined only where the function has no value there."""
import re

import pytest

from mathema.claims import check_conjectures, claim


def pole3_stat1(x):
    return (x - 1.0) ** 2 / (x - 3.0)


def cube_pole(x):
    return (x - 1.0) ** 2 * (x + 1.0) / (x - 3.0)


def two_zeros(x):
    return (x - 1.0) * (x - 2.0) / (x - 3.0)


def scaled(x, y):
    return y * (x - 1.0) ** 2 / (x - 3.0)


def two_poles(x):
    return 1.0 / ((x - 1.0) * (x - 3.0))


def recip(x):
    return 1.0 / (x - 2.0)


def _derive(fn, statement):
    (p,) = check_conjectures(fn, [claim(statement, route="derive")])
    return p


# each is false at x = 1, where the function is defined and zero
@pytest.mark.parametrize("fn, statement", [
    (pole3_stat1, "for x in [0, 2], f(x) != 0"),
    (pole3_stat1, "for x in [0, 2], x != 3, f(x) != 0"),
    (pole3_stat1, "for x in [0, 2], x != 7, f(x) != 0"),
    (pole3_stat1, "for x in [0, 4], x != 3, f(x) != 0"),
    (cube_pole, "for x in [0, 2], x != 7, f(x) != 0"),
    (pole3_stat1, "for x in [1, 2], f(x) != 0"),
    (pole3_stat1, "for x in [1, 2], x != 7, f(x) != 0"),
    (two_zeros, "for x in [0, 5/2], f(x) != 0"),
    (two_zeros, "for x in [0, 5/2], x != 7, f(x) != 0"),
    (scaled, "for x in [0, 2], y in [1, 2], f(x, y) != 0"),
    (scaled, "for x in [0, 2], x != 7, y in [1, 2], f(x, y) != 0"),
])
def test_a_claim_false_at_a_zero_beside_a_pole_is_not_proven(fn, statement):
    p = _derive(fn, statement)
    assert p.verdict in ("falsified", "unknown"), (statement, p.verdict, p.sketch)


@pytest.mark.parametrize("fn, statement", [
    (pole3_stat1, "for x in [0, 2], x != 1, f(x) != 0"),
    (pole3_stat1, "for x in [0, 4], x != 1, x != 3, f(x) != 0"),
])
def test_the_same_claim_with_the_zero_excluded_is_not_falsified(fn, statement):
    p = _derive(fn, statement)
    assert p.verdict in ("proven", "holds", "unknown"), (statement, p.verdict,
                                                          p.sketch)


def _named_undefined(sketch):
    return [float(v) for v in re.findall(r"undefined at x = ([-0-9./]+)", sketch)
            for v in [v] if "/" not in v] + [
        float(int(a)) / int(b) for a, b in
        re.findall(r"undefined at x = (-?\d+)/(\d+)", sketch)]


@pytest.mark.parametrize("fn, statement", [
    (two_poles, "for x in [0, 4], x != 1, x != 3, f(x) != 0"),
    (pole3_stat1, "for x in [0, 4], x != 1, x != 3, f(x) != 0"),
    (pole3_stat1, "for x in [0, 2], x != 1, f(x) != 0"),
    (recip, "for x in [0, 4], x != 2, f(x) != 0"),
])
def test_a_proof_calls_a_point_undefined_only_where_the_function_has_no_value(
        fn, statement):
    p = _derive(fn, statement)
    for point in _named_undefined(p.sketch or ""):
        with pytest.raises(ZeroDivisionError):
            fn(point)
