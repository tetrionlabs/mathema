# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An exhaustive sweep that cannot decide a point exactly is proven
within_float64 only when, at every such point, the float64 computation
satisfies the relation to within float64's own precision there: a miss
of at most 8 unit roundoffs (u = 2^-53) of the value compared against,
plus the function's relative condition number times the magnitude of
the value it returned at the point, where both can be read: a relative
input error u moves the result by about kappa u relative to the result,
so near a root the spread shrinks with the result. Where they cannot be
read, nothing is added, so a body that never computes with a large
input gets no credit for it. A larger miss rests on the default allowance alone and,
at a point with no exact reading, is not counted, so such a sweep
decides nothing (`unknown`), as on the probe route; inside a declared
tolerance it is evidence, `holds` on `derive:brute_force`, never a
proof; a miss past the allowance falsifies as before. The same holds for a ground claim at its own call.

Each body runs a `while` loop so derive cannot read it and the sweep
decides the claim."""
import math

import pytest

from mathema.conjecture import check_conjectures, claim

#: floats a body reads from outside: no exact reading
NUDGE = 2e-9
OFFSET = 5e-10
TENTH = 0.1
HALF = 0.5


def _spin():
    i = 0
    while i < 3:
        i += 1


def drift_global(x: float) -> float:
    _spin()
    return x + NUDGE


def offset_global(n: int) -> float:
    _spin()
    return n + OFFSET


def constant_global(xs: list) -> float:
    _spin()
    return OFFSET


def one_and_a_nudge(xs: list) -> float:
    _spin()
    return 1 + NUDGE


def tiny_global(x: float) -> float:
    # never computes with x
    _spin()
    return OFFSET


def minus_tiny_global(x: float) -> float:
    _spin()
    return -OFFSET


def below_global(x: float) -> float:
    _spin()
    return x - NUDGE


def tenth_cancelled(x: float) -> float:
    _spin()
    return (x + TENTH) - x - TENTH


def near_a_root(x: float) -> float:
    # exp(10) - exp(10) cancels to 0; the 5e-10 is the miss
    return math.exp(x) - math.exp(10.0) + 5e-10


#: an opaque function the claim binds: a table of values
_TABLE = {10: 0.0}


def tabled(x):
    return _TABLE.get(int(x), 0.0)


def tenths_global(x: float) -> float:
    # 3 * 0.1 * 10 is 3.0000000000000004 in float64: one rounding off
    _spin()
    return x * TENTH * 10


def halved_global(x: float) -> float:
    _spin()
    return x * HALF


def _check(fn, law):
    (p,) = check_conjectures(fn, [claim(law)])
    return p


@pytest.mark.parametrize("fn,law,verdict,said", [
    # f(1) is 1.000000002 in float64: a relative miss of 2e-9, past the
    # allowance's absolute 1e-9
    (drift_global, "for x in {1, 2}, f(x) == x", "unknown",
     "the float64 computation misses the relation by 2e-09"),
    # |f(1) - 1| is 2e-9 in float64, past ε = 1e-9
    (drift_global, "for x in {1, 2}, f(x) ~= x", "falsified",
     "read as abs(f(x) - x) <= ε, ε = 1e-9 (the default)"),
])
def test_a_miss_only_the_relative_allowance_admits_is_not_counted(fn, law,
                                                                  verdict, said):
    p = _check(fn, law)
    assert p.verdict == verdict, (p.verdict, p.route, p.sketch, p.note)
    assert said in (p.note or ""), \
        p.note


def test_a_ground_call_passing_only_the_relative_allowance_is_not_counted():
    # the call gives 1.000000002 in float64 against 1: past the absolute
    # 1e-9, inside only the relative part, and no exact reading
    p = _check(one_and_a_nudge, "f([]) == 1")
    assert p.verdict == "unknown", (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("fn,law", [
    # f(0) is 5e-10 in float64 against 0, at inputs of magnitude 0
    (offset_global, "for n in {0, 1, 2, 3}, f(n) == n"),
    (constant_global, "f([]) == 0"),
])
def test_a_miss_beyond_float64_precision_is_not_counted(fn, law):
    p = _check(fn, law)
    assert p.verdict == "unknown", (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("fn,law", [
    (offset_global, "for n in {0, 1, 2, 3}, f(n) == n"),
    (constant_global, "f([]) == 0"),
])
def test_a_miss_beyond_float64_inside_a_declared_tolerance_holds(fn, law):
    (p,) = check_conjectures(fn, [claim(law, tolerance=1e-9)])
    assert p.verdict == "proven", (p.verdict, p.route, p.sketch, p.note)
    assert p.route == "derive:brute_force:within_float64", p.route
    assert "mathema.sweep_inexact" in p.meta, p.meta
    assert "the tolerance used is the declared tolerance 1e-9" in p.sketch, \
        p.sketch


@pytest.mark.parametrize("fn,law,verdict,route,said", [
    (tenths_global, "for x in {1, 3, 7}, f(x) == x", "unknown",
     "derive:brute_force",
     "the float64 computation misses the relation by 8.9e-16"),
    (halved_global, "for x in {1, 3, 7}, f(x) == x / 2", "proven",
     "derive:brute_force:within_float64", "within float64's precision"),
    # |f(n) - n| is 5e-10 in float64, inside ε = 1e-9
    (offset_global, "for n in {0, 1, 2, 3}, f(n) ~= n", "proven",
     "derive:brute_force:within_float64", "within float64's precision"),
])
def test_a_miss_within_float64_precision_is_proven_within_float64(
        fn, law, verdict, route, said):
    p = _check(fn, law)
    assert p.verdict == verdict, (p.verdict, p.route, p.sketch, p.note)
    assert p.route == route, p.route
    assert said in p.sketch, p.sketch


def test_the_sketch_names_the_point_and_its_precision():
    (p,) = check_conjectures(offset_global, [claim(
        "for n in {1, 2, 3}, f(n) == n", tolerance=1e-9)])
    # 1 + 5e-10 misses 1 by 5e-10 in float64; 8 * 2^-53 * 1 = 8.9e-16
    assert "the largest delta was 5e-10 against an allowance of 1e-09" \
        in p.sketch, p.sketch
    assert ("against 8.9e-16, 8 unit roundoffs "
            "of 1, at n = 1)") in p.sketch, p.sketch


@pytest.mark.parametrize("fn,law", [
    # 5e-10 against 0: the body never computes with x = 10^6, so the
    # input's magnitude lends no precision; float64's precision at a
    # value of 0 is 0
    (tiny_global, "for x in {1000000}, f(x) == 0"),
    (minus_tiny_global, "for x in {1000000}, f(x) >= 0"),
    # 10^6 - 2e-9 misses x by 2e-9, about 17 units in the last place of
    # 10^6, past 8 unit roundoffs of 10^6 (8.9e-10)
    (below_global, "for x in {1000000}, f(x) >= x"),
    # (10^6 + 0.1) - 10^6 - 0.1 is 2.3e-11 in float64 against 0, and the
    # condition number that would credit the inputs' magnitude cannot
    # be read from this body
    (tenth_cancelled, "for x in {1000000}, f(x) == 0"),
])
def test_a_miss_the_values_compared_do_not_explain_is_not_proven(fn, law):
    # beyond float64's precision, inside only the default allowance, no
    # exact reading: not counted
    p = _check(fn, law)
    assert p.verdict == "unknown", (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("law", ["for x in {10}, f(x) == g(x)",
                                 "for x in {10}, f(x) <= g(x)"])
def test_a_condition_number_scales_the_value_not_the_inputs(law):
    # near the root the relative condition number is about 4e14, but
    # float64's precision there is 8 u * |f(10)| * (1 + kappa), about
    # 1.8e-11 for |f(10)| = 5e-10, far below the 5e-10 miss: no proof
    (p,) = check_conjectures(near_a_root, [claim(law, funcs={"g": tabled})])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)


def test_the_record_carries_float64_precision_at_the_point():
    # tenths_global: float64 7 * 0.1 * 10 is 7.000000000000001, the
    # largest miss (8.88e-16) against 8 * 2^-53 * 7 = 6.2e-15 at x = 7
    p = _check(tenths_global, "for x in {1, 3, 7}, f(x) == x")
    precision = p.meta["mathema.sweep_precision"]["precision"]
    assert precision["factor"] == 8, precision
    assert precision["magnitude"] == 7.0, precision
    assert abs(precision["bound"] - 8 * 2.0 ** -53 * 7) < 1e-30, precision
    assert precision["kappa"] is None and precision["returned"] is None, \
        precision


DRIFT = 1e-7


def drifted(x: float) -> float:
    return x + DRIFT


def by_text(x):
    return float(str(x))


@pytest.mark.parametrize("law", [
    "for x in {1, 2}, f(x) / 1e10 == g(x) / 1e10",
    "for x in {1, 2}, g(x) / 1e10 >= f(x) / 1e10",
])
def test_the_condition_number_term_is_not_credited_to_a_side_scaling_f(law):
    # f(x) / 1e10 misses g(x) / 1e10 by a relative 1e-7: the condition
    # number times |f(x)| is in f's units, 1e10 times the side's, and
    # credits it no precision
    (p,) = check_conjectures(drifted, [claim(law, funcs={"g": by_text})])
    assert not (p.verdict == "proven"
                and p.route == "derive:brute_force:within_float64"), \
        (p.verdict, p.route, p.sketch)


def squared_drift(x: float) -> float:
    return x * x + DRIFT


@pytest.mark.parametrize("law", [
    "for x in {10000000000, 20000000000}, f(x / 1e10) == g(x / 1e10) ** 2",
    "for x in {10000000000, 20000000000}, f(x / 1e10) <= g(x / 1e10) ** 2",
])
def test_the_condition_number_term_is_read_where_f_is_called(law):
    # f(1) = 1 + 1e-7 against g(1) ** 2 = 1: a relative miss of 1e-7, no
    # float64 rounding. f runs at x / 1e10, not at the point x = 1e10,
    # where the condition number and |f| are 1e20 times larger
    (p,) = check_conjectures(squared_drift, [claim(law, funcs={"g": by_text})])
    assert not (p.verdict == "proven"
                and p.route == "derive:brute_force:within_float64"), \
        (p.verdict, p.route, p.sketch)
