# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Regions of a function and their weights under the input measure."""
import math
from typing import Optional

import pytest
import sympy

from mathema.scores.clarity.regions import (
    FINITE_DOUBLES, MAX_ORDINAL, NoneCase, PathRegion, RegionRules,
    double_of_ordinal, double_ordinal, doubles_between, draw,
    integers_between, locate, magnitude_band_share, partition, refused_of,
    regions_of,
)
from mathema.scores.clarity.types import REMAINDER, Region, Rules

CALLS: list = []


def step(x: float) -> float:
    if x < 0.5:
        return 0.0
    return 1.0


def step_split(x: float) -> float:
    if x < 0.25:
        return 2.0
    if x < 0.5:
        return 0.0
    return 1.0


def step_with_a_point(x: float) -> float:
    if x == 7.0:
        return 7.0
    if x < 0.5:
        return 0.0
    return 1.0


def single_value(x: float) -> float:
    if x == 3.0:
        return 3.0
    return x * 2


def ten_values(x: float) -> float:
    if x == 1.0:
        return 1.0
    if x == 2.0:
        return 2.0
    if x == 3.0:
        return 3.0
    if x == 4.0:
        return 4.0
    if x == 5.0:
        return 5.0
    if x == 6.0:
        return 6.0
    if x == 7.0:
        return 7.0
    if x == 8.0:
        return 8.0
    if x == 9.0:
        return 9.0
    if x == 10.0:
        return 10.0
    return math.sin(x) * x


def impossible(x: float) -> float:
    if x > 1:
        if x < 0:
            return 5.0
        return 1.0
    return 0.0


def refuses_negative(x: float) -> float:
    if x < 0:
        raise ValueError("negative")
    return math.sqrt(x)


def divides(x: float, y: float) -> float:
    if x > 0:
        return x / y
    return y


def counts_down(n: int) -> int:
    s = 0
    while n > 0:
        if n % 2:
            s += 1
        n -= 1
    return s


def literal_tenth(x: float) -> float:
    if x == 0.1:
        return 1.0
    if x < 0.3:
        return 2.0
    return 3.0


def bands(x: float) -> float:
    if x < -1:
        return -1.0
    elif x <= 1:
        return 0.0
    elif x < 100:
        return 1.0
    else:
        return 2.0


def bands_falling_through(x: float) -> float:
    if x < -1:
        return -1.0
    elif x <= 1:
        return 0.0
    elif x < 100:
        return 1.0
    return 2.0


def stepped_count(n: int) -> int:
    if n >= 10:
        return 1
    return 0


def is_zero(n: int) -> int:
    if n == 0:
        return 1
    return 0


def is_one(n: int) -> int:
    if n == 1:
        return 1
    return 0


def is_two(n: int) -> int:
    if n == 2:
        return 1
    return 0


def is_five(n: int) -> int:
    if n == 5:
        return 1
    return 0


def is_int64_min(n: int) -> int:
    if n == -9223372036854775808:
        return 1
    return 0


def optional_scale(x: Optional[float] = None) -> float:
    if x > 1:
        return 1.0
    return 0.0


def labelled(s: str, x: float) -> float:
    if x > 1:
        return 1.0
    return 0.0


def sum_above(x: float, y: float) -> float:
    if x + y > 1:
        return 1.0
    return 0.0


def fractional_part_inverse(x: float) -> float:
    if x > 0:
        return 1.0 / (x - math.floor(x))
    return 0.0


def recorded(x: float) -> float:
    CALLS.append(x)
    if x > 0:
        return 1.0
    return 0.0


def _by_id(regions):
    return {r.id: r for r in regions}


def _returning(regions):
    return [r for r in regions if r.id != REMAINDER]


def _remainder(regions):
    (rem,) = [r for r in regions if r.id == REMAINDER]
    return rem


# Exact counts of doubles


def test_the_doubles_in_one_to_two_number_two_to_the_fifty_two():
    assert doubles_between(1.0, 2.0, hi_open=True) == 2 ** 52
    assert doubles_between(-2.0, -1.0, lo_open=True) == 2 ** 52
    assert doubles_between(0.5, 1.0, hi_open=True) == 2 ** 52


def test_half_of_the_finite_doubles_lie_in_minus_one_to_one():
    inside = doubles_between(-1.0, 1.0)
    assert inside == 2 * 0x3FF0000000000000 + 1
    assert inside / FINITE_DOUBLES == pytest.approx(0.5, abs=3e-4)


def test_the_finite_doubles_number_two_to_the_sixty_four_less_the_nans():
    assert FINITE_DOUBLES == 2 ** 64 - 2 ** 53 - 1
    assert doubles_between(-math.inf, math.inf) == FINITE_DOUBLES
    assert doubles_between(-sympy.oo, sympy.oo) == FINITE_DOUBLES


def test_zero_counts_once_whatever_its_sign():
    assert doubles_between(-0.0, 0.0) == 1
    assert doubles_between(0.0, -0.0) == 1
    assert doubles_between(0.0, 5e-324) == 2
    assert doubles_between(-5e-324, 5e-324) == 3
    assert doubles_between(0.0, 5e-324, lo_open=True) == 1
    assert doubles_between(-5e-324, 0.0, lo_open=True, hi_open=True) == 0
    assert double_ordinal(-0.0) == double_ordinal(0.0) == 0


def test_open_and_closed_ends_count_the_end_or_not():
    assert doubles_between(0.0, 1.0, True, True) == 0x3FF0000000000000 - 1
    assert doubles_between(1.0, 1.0) == 1
    assert doubles_between(1.0, 1.0, lo_open=True) == 0
    assert doubles_between(1.0, 1.0 + 2 ** -52) == 2


def test_an_end_that_is_not_a_double_counts_the_doubles_beside_it():
    third = sympy.Rational(1, 3)
    assert doubles_between(third, third) == 0
    assert doubles_between(sympy.Rational(1, 10), sympy.Rational(1, 10)) == 0
    assert doubles_between(0.1, 0.1) == 1
    below = doubles_between(0.0, third, hi_open=True)
    assert below == double_ordinal(1 / 3) + (1 if 1 / 3 < third else 0)
    root = sympy.sqrt(2)
    assert sympy.Rational(math.sqrt(2)) > root
    assert doubles_between(root, 2.0) == (
        double_ordinal(2.0) - double_ordinal(math.sqrt(2)) + 1)
    assert doubles_between(root, 2.0, lo_open=True) \
        == doubles_between(root, 2.0)


def test_nothing_lies_past_the_largest_double():
    assert doubles_between(sympy.Integer(2) ** 1024, sympy.oo) == 0
    assert doubles_between(1.7976931348623157e308, math.inf) == 1
    assert double_of_ordinal(MAX_ORDINAL) == 1.7976931348623157e308


def test_ordinals_round_trip():
    for x in (5e-324, 1.0, -1.0, 0.1, -3.5e300, 2.2250738585072014e-308):
        assert double_of_ordinal(double_ordinal(x)) == x
    assert double_ordinal(math.nextafter(1.0, 2.0)) \
        == double_ordinal(1.0) + 1


def test_integers_between_counts_the_64_bit_integers():
    assert integers_between(-sympy.oo, sympy.oo) == 2 ** 64
    assert integers_between(0.5, 2.5) == 2
    assert integers_between(0, 2, lo_open=True) == 2
    assert integers_between(10, sympy.oo) == 2 ** 63 - 10


# Weights


CASES = [
    (step, None), (step, {"x": (0, 1)}), (step_split, None),
    (single_value, None), (ten_values, None), (impossible, None),
    (refuses_negative, None), (refuses_negative, {"x": (-1, 3)}),
    (divides, None), (divides, {"x": (-1, 1), "y": (-1, 1)}),
    (counts_down, None), (literal_tenth, None), (bands, None),
    (bands, {"x": (-10, 10)}), (stepped_count, None),
    (optional_scale, None), (labelled, None), (is_five, None),
    (is_int64_min, None), (sum_above, None),
    (sum_above, {"x": (0, 1), "y": (0, 1)}), (fractional_part_inverse, None),
]


@pytest.mark.parametrize("fn,domain", CASES,
                         ids=[f"{f.__name__}-{bool(d)}" for f, d in CASES])
def test_weights_of_the_returning_regions_and_the_remainder_sum_to_one(
        fn, domain):
    regions = regions_of(fn, domain)
    assert regions[-1].id == REMAINDER
    assert math.fsum(r.weight for r in regions) == pytest.approx(1.0,
                                                                 abs=1e-12)
    assert all(0.0 <= r.weight <= 1.0 for r in regions)


def test_a_branch_on_one_value_weighs_one_float():
    regions = _by_id(regions_of(single_value))
    assert regions["path1"].weight == pytest.approx(1 / FINITE_DOUBLES,
                                                    rel=1e-15)
    assert regions["path1"].weight_error == 0.0
    assert regions["path2"].weight == pytest.approx(1.0, abs=1e-18)


def test_a_literal_is_compared_as_the_double_python_stores():
    regions = _by_id(regions_of(literal_tenth))
    assert regions["path1"].weight == pytest.approx(1 / FINITE_DOUBLES,
                                                    rel=1e-15)
    assert locate(tuple(regions.values()), {"x": 0.1}).id == "path1"
    assert locate(tuple(regions.values()), {"x": 0.3}).id == "path3"
    below = math.nextafter(0.3, 0.0)
    assert locate(tuple(regions.values()), {"x": below}).id == "path2"


@pytest.mark.parametrize("domain", [None, {"x": (0, 1)}, {"x": (-3, 2)},
                                    {"x": (0, None)}])
def test_splitting_a_region_leaves_the_sum_unchanged(domain):
    whole = _by_id(regions_of(step, domain))
    split = _by_id(regions_of(step_split, domain))
    assert split["path1"].weight + split["path2"].weight == pytest.approx(
        whole["path1"].weight, rel=1e-15)
    assert split["path3"].weight == whole["path2"].weight


def test_ten_single_value_branches_weigh_under_one_in_ten_to_the_fifteen():
    regions = regions_of(ten_values)
    ids = [f"path{k}" for k in range(1, 11)]
    weights = _by_id(regions)
    ten = math.fsum(weights[i].weight for i in ids)
    assert ten < 1e-15
    assert ten == pytest.approx(10 / FINITE_DOUBLES, rel=1e-12)
    assert weights["path11"].weight > 1 - 1e-15


def test_a_branch_of_measure_zero_changes_nothing_on_a_stated_domain():
    domain = {"x": (0, 1)}
    before = _by_id(regions_of(step, domain))
    after = _by_id(regions_of(step_with_a_point, domain))
    assert after["path1"].weight == 0.0
    assert after["path2"].weight == before["path1"].weight
    assert after["path3"].weight == before["path2"].weight


def test_a_stated_domain_weighs_by_length():
    regions = _by_id(regions_of(step, {"x": (0, 1)}))
    assert regions["path1"].weight == 0.5
    assert regions["path2"].weight == 0.5
    regions = _by_id(regions_of(step, {"x": sympy.Interval(-1, 1)}))
    assert regions["path1"].weight == 0.75


def test_a_half_bounded_domain_counts_the_doubles_inside_it():
    regions = _by_id(regions_of(step, {"x": (0, None)}))
    expected = doubles_between(0, 0.5, hi_open=True) \
        / doubles_between(0, math.inf)
    assert regions["path1"].weight == pytest.approx(expected, rel=1e-15)


def test_with_no_domain_a_parameter_takes_the_share_of_finite_doubles():
    regions = _by_id(regions_of(bands))
    assert regions["path2"].weight == pytest.approx(
        doubles_between(-1, 1) / FINITE_DOUBLES, rel=1e-15)
    assert regions["path3"].weight == pytest.approx(
        doubles_between(1, 100, lo_open=True, hi_open=True)
        / FINITE_DOUBLES, rel=1e-15)


def test_independent_parameters_multiply():
    regions = _by_id(regions_of(divides, {"x": (-1, 1), "y": (-1, 1)}))
    assert regions["path1"].weight == 0.5
    assert regions["path2"].weight == 0.5
    whole = _by_id(regions_of(divides))
    refused = refused_of(divides)
    (zero,) = refused
    assert zero.share == pytest.approx(
        doubles_between(0, math.inf, lo_open=True) / FINITE_DOUBLES
        / FINITE_DOUBLES, rel=1e-12)
    assert whole["path1"].weight == pytest.approx(
        (doubles_between(0, math.inf, lo_open=True) / FINITE_DOUBLES
         - zero.share) / (1 - zero.share), rel=1e-12)


def test_a_share_with_no_exact_count_is_estimated_with_its_error():
    regions = _by_id(regions_of(sum_above, {"x": (0, 1), "y": (0, 1)}))
    above = regions["path1"]
    assert above.weight_error > 0.0
    assert abs(above.weight - 0.5) < 4 * above.weight_error
    again = _by_id(regions_of(sum_above, {"x": (0, 1), "y": (0, 1)}))
    assert again["path1"].weight == above.weight
    other = _by_id(regions_of(sum_above, {"x": (0, 1), "y": (0, 1)},
                              RegionRules(seed=7)))
    assert other["path1"].weight != above.weight


def test_exact_cells_stay_exact_beside_an_estimated_relation():
    regions = _by_id(regions_of(fractional_part_inverse))
    assert _remainder(tuple(regions.values())).weight == 1.0
    (refused,) = refused_of(fractional_part_inverse)
    assert refused.exception == "ZeroDivisionError"
    assert refused.share_error > 0.0
    assert 0.0 < refused.share < doubles_between(0, math.inf, True) \
        / FINITE_DOUBLES


# Integers, Optional, text


def test_an_integer_with_no_stated_range_is_even_across_magnitudes():
    by_bands = _by_id(regions_of(stepped_count))
    expected = (sympy.Rational(6, 8) + 59) / 127
    assert by_bands["path1"].weight == float(expected)
    assert by_bands["path2"].weight == float(1 - expected)


@pytest.mark.parametrize("fn,share", [(is_zero, sympy.Rational(1, 127)),
                                      (is_one, sympy.Rational(1, 127)),
                                      (is_two, sympy.Rational(1, 254)),
                                      (is_five, sympy.Rational(1, 508))])
def test_an_integer_value_weighs_its_share_of_its_magnitude_band(fn, share):
    regions = _by_id(regions_of(fn))
    assert regions["path1"].weight == float(share)
    assert regions["path2"].weight == float(1 - share)


def test_magnitude_bands_are_one_zero_and_63_bands_each_side():
    assert magnitude_band_share(-sympy.oo, sympy.oo) == 1
    assert magnitude_band_share(0, 0) == sympy.Rational(1, 127)
    assert magnitude_band_share(1, 1) == sympy.Rational(1, 127)
    assert magnitude_band_share(-1, -1) == sympy.Rational(1, 127)
    assert magnitude_band_share(2, 3) == sympy.Rational(1, 127)
    assert magnitude_band_share(5, 5) == sympy.Rational(1, 508)
    assert magnitude_band_share(1, sympy.oo) == sympy.Rational(63, 127)
    assert magnitude_band_share(0.5, 1.5) == sympy.Rational(1, 127)


def test_the_largest_and_smallest_band_ends():
    top = 2 ** 63 - 1
    assert magnitude_band_share(2 ** 62, top) == sympy.Rational(1, 127)
    assert magnitude_band_share(top, top) == sympy.Rational(1, 127 * 2 ** 62)
    assert magnitude_band_share(-top, -(2 ** 62)) == sympy.Rational(1, 127)
    assert magnitude_band_share(-top, -top) == sympy.Rational(
        1, 127 * 2 ** 62)


def test_minus_two_to_the_63_lies_outside_every_band():
    low = -(2 ** 63)
    assert magnitude_band_share(low, low) == 0
    assert magnitude_band_share(-sympy.oo, -(2 ** 62)) \
        == sympy.Rational(1, 127)
    regions = regions_of(is_int64_min)
    assert _by_id(regions)["path1"].weight == 0.0
    assert locate(regions, {"n": low}).id == "path1"
    points = draw(is_int64_min, None, 2000, 23, Rules())
    assert all(p["n"] != low for p in points)


def test_a_stated_bounded_integer_range_counts_integers():
    on_domain = _by_id(regions_of(stepped_count, {"n": (0, 99)}))
    assert on_domain["path1"].weight == 0.9
    as_ints = _by_id(regions_of(stepped_count, None,
                                RegionRules(integer_measure="int64_count")))
    assert as_ints["path1"].weight == pytest.approx(
        (2 ** 63 - 10) / 2 ** 64, rel=1e-15)


def test_rules_read_the_integer_measure_from_a_plain_rules_record():
    plain = _by_id(regions_of(stepped_count, None,
                              Rules(integer_measure="int64_count")))
    assert plain["path1"].weight == pytest.approx((2 ** 63 - 10) / 2 ** 64,
                                                  rel=1e-15)
    default = _by_id(regions_of(stepped_count, None, Rules()))
    assert default["path1"].weight == float(
        (sympy.Rational(6, 8) + 59) / 127)
    with pytest.raises(ValueError):
        regions_of(stepped_count, None, Rules(integer_measure="bogus"))
    with pytest.raises(ValueError):
        RegionRules(integer_measure="float64_count")


def test_integers_are_drawn_from_the_magnitude_bands():
    n = 6000
    points = draw(stepped_count, None, n, 29, Rules())
    values = [p["n"] for p in points]
    assert all(isinstance(v, int) for v in values)
    assert all(-(2 ** 63) < v < 2 ** 63 for v in values)
    se = math.sqrt((1 / 127) * (126 / 127) / n)
    for lo, hi in ((0, 0), (1, 1), (2, 3), (1024, 2047),
                   (2 ** 62, 2 ** 63 - 1), (-(2 ** 63 - 1), -(2 ** 62))):
        landed = sum(1 for v in values if lo <= v <= hi) / n
        assert abs(landed - 1 / 127) < 5 * se, (lo, hi)
    positive = sum(1 for v in values if v > 0) / n
    assert abs(positive - 63 / 127) < 5 * math.sqrt(0.25 / n)


def test_the_none_case_of_an_optional_is_reported_apart():
    p = partition(optional_scale)
    assert p.none_cases == (NoneCase("x"),)
    assert _remainder(p.regions).weight == 0.0
    assert "None" not in _remainder(p.regions).cause
    assert _by_id(p.regions)["path1"].weight == pytest.approx(
        doubles_between(1, math.inf, lo_open=True) / FINITE_DOUBLES,
        rel=1e-15)
    marker = locate(p.regions, {"x": None})
    assert marker == NoneCase("x")
    assert not isinstance(marker, Region)
    assert partition(step).none_cases == ()


def test_a_text_parameter_carries_no_measure():
    p = partition(labelled)
    assert p.unmeasured == ("s",)
    assert [a.name for a in p.axes] == ["x"]
    assert all("s" not in str(r.cause) for r in p.regions)


def test_a_domain_for_a_name_that_is_not_a_parameter_is_refused():
    with pytest.raises(ValueError):
        regions_of(step, {"z": (0, 1)})
    with pytest.raises(ValueError):
        regions_of(labelled, {"s": (0, 1)})


# Paths dropped, refused and undecided


def test_an_impossible_path_is_dropped():
    p = partition(impossible)
    ids = [r.id for r in _returning(p.regions)]
    assert ids == ["path2", "path3"]
    assert p.dropped == 1


def test_a_raising_guard_is_refused_input_and_carries_no_weight():
    p = partition(refuses_negative)
    (refused,) = p.refused
    assert refused.exception == "ValueError"
    assert refused.written is True
    assert refused.share == pytest.approx(
        doubles_between(-math.inf, 0, hi_open=True) / FINITE_DOUBLES,
        rel=1e-15)
    (returning,) = _returning(p.regions)
    assert returning.weight == 1.0
    assert _remainder(p.regions).weight == 0.0
    on_domain = partition(refuses_negative, {"x": (-1, 3)})
    assert on_domain.refused[0].share == 0.25
    assert _returning(on_domain.regions)[0].weight == 1.0


def test_an_implicit_raise_is_refused_input():
    (zero,) = refused_of(divides)
    assert zero.exception == "ZeroDivisionError"
    assert zero.written is False


def test_a_loop_goes_to_the_remainder_with_its_cause():
    p = partition(counts_down)
    (rem,) = p.regions
    assert rem.id == REMAINDER
    assert rem.weight == 1.0
    assert "a loop at line 3" in rem.cause
    assert p.refused == ()


def test_an_elif_chain_falling_through_to_a_return_is_not_enumerated():
    (rem,) = regions_of(bands_falling_through)
    assert rem.id == REMAINDER
    assert rem.weight == 1.0
    assert rem.cause.startswith("not enumerated")


def test_a_raise_walk_that_does_not_read_the_body_sends_it_to_the_remainder():
    regions = regions_of(fractional_part_inverse)
    rem = _remainder(regions)
    assert "raise walk" in rem.cause
    assert rem.weight == 1.0


def test_paths_past_the_bound_go_to_the_remainder():
    regions = regions_of(ten_values, None, RegionRules(max_paths=3))
    assert [r.id for r in _returning(regions)] == ["path1", "path2",
                                                   "path3"]
    rem = _remainder(regions)
    assert "more than 3 paths" in rem.cause
    assert rem.weight > 1 - 1e-15
    assert math.fsum(r.weight for r in regions) == pytest.approx(1.0)


@pytest.mark.filterwarnings("ignore:.*inherits from global scope")
def test_the_function_is_never_called():
    CALLS.clear()
    partition(recorded)
    draw(recorded, None, 50, 1, Rules())
    locate(regions_of(recorded), {"x": 2.0})
    assert CALLS == []


# Draws and location


def test_draws_are_seeded():
    a = draw(step, {"x": (0, 1)}, 20, 5, Rules())
    b = draw(step, {"x": (0, 1)}, 20, 5, Rules())
    c = draw(step, {"x": (0, 1)}, 20, 6, Rules())
    assert a == b
    assert a != c
    assert all(0 <= p["x"] <= 1 for p in a)


@pytest.mark.parametrize("fn,domain", [(step, None), (step, {"x": (0, 1)}),
                                       (bands, None),
                                       (stepped_count, None)])
def test_draws_come_from_the_measure_of_the_weights(fn, domain):
    regions = regions_of(fn, domain)
    n = 3000
    points = draw(fn, domain, n, 11, Rules())
    for r in _returning(regions):
        landed = sum(1 for p in points if locate(regions, p) is r)
        se = math.sqrt(max(r.weight * (1 - r.weight), 1 / n) / n)
        assert abs(landed / n - r.weight) < 5 * se


def test_an_optional_is_drawn_as_real_values_only():
    points = draw(optional_scale, None, 500, 3, Rules())
    assert all(isinstance(p["x"], float) for p in points)


def test_integers_are_drawn_as_integers_under_the_int64_count():
    rules = RegionRules(integer_measure="int64_count")
    points = draw(stepped_count, {"n": (0, 99)}, 200, 2, rules)
    assert all(isinstance(p["n"], int) and 0 <= p["n"] <= 99
               for p in points)


def _value_at(region, point):
    value = region.value
    return float(value.xreplace({s: sympy.Float(point[str(s)], 30)
                                 for s in value.free_symbols}))


HAND_POINTS = {
    step: [{"x": v} for v in (0.5, math.nextafter(0.5, 0), -0.0, 0.0, 1e308,
                              -1e308, 5e-324)],
    step_split: [{"x": v} for v in (0.25, math.nextafter(0.25, 0), 0.5,
                                    math.nextafter(0.5, 0))],
    literal_tenth: [{"x": v} for v in (0.1, 0.3, math.nextafter(0.1, 1),
                                       math.nextafter(0.3, 0))],
    single_value: [{"x": v} for v in (3.0, math.nextafter(3.0, 4), -3.0)],
    bands: [{"x": v} for v in (-1.0, math.nextafter(-1.0, -2), 1.0,
                               math.nextafter(1.0, 2), 100.0, 99.0)],
    divides: [{"x": 1.0, "y": 0.0}, {"x": 1.0, "y": -0.0},
              {"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 4.0}],
    refuses_negative: [{"x": v} for v in (0.0, -0.0, -5e-324, 4.0)],
    stepped_count: [{"n": v} for v in (9, 10, 11, -5)],
    impossible: [{"x": v} for v in (1.0, math.nextafter(1.0, 2), -1.0)],
}


@pytest.mark.parametrize("fn", list(HAND_POINTS),
                         ids=[f.__name__ for f in HAND_POINTS])
def test_locate_agrees_with_running_the_function(fn):
    domain = None if fn is not stepped_count else {"n": (-50, 50)}
    rules = RegionRules(integer_measure="int64_count")
    regions = regions_of(fn, domain, rules)
    names = [a.name for a in partition(fn).axes]
    points = list(HAND_POINTS[fn]) + list(draw(fn, None, 200, 17, rules))
    if fn is not stepped_count:
        points += list(draw(fn, {k: (-2, 2) for k in names}, 200, 19,
                            rules))
    for point in points:
        try:
            ran = fn(**point)
        except Exception:
            assert locate(regions, point) is None, point
            continue
        region = locate(regions, point)
        assert isinstance(region, PathRegion), point
        assert region.id != REMAINDER, point
        value = _value_at(region, point)
        if math.isinf(ran):
            assert abs(value) > 1.7976931348623157e308, point
        else:
            assert value == pytest.approx(ran, rel=1e-12, abs=1e-300), point


def test_locate_puts_an_undecided_body_in_the_remainder():
    regions = regions_of(counts_down)
    for n in (-3, 0, 5):
        counts_down(n)
        assert locate(regions, {"n": n}).id == REMAINDER


def test_locate_needs_a_value_for_each_parameter_in_a_guard():
    with pytest.raises(ValueError):
        locate(regions_of(step), {"y": 1.0})


def test_a_nan_end_is_refused():
    with pytest.raises(ValueError):
        doubles_between(math.nan, 1.0)
    with pytest.raises(ValueError):
        doubles_between(0.0, math.nan)
    with pytest.raises(ValueError):
        integers_between(math.nan, 1.0)


def test_a_nan_input_is_refused_by_locate():
    with pytest.raises(ValueError):
        locate(regions_of(step_split), {"x": math.nan})
