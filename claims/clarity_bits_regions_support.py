# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions the claims about the regions of the bits measure
(`mathema._clarity_bits._regions`) are stated over. Each takes numbers a
claim can draw and returns a count, a share or a value a claim can
compare: counts of finite doubles between two ends, region weights of
the two step functions below on a stated interval, and the value of the
region an input is located in."""
from __future__ import annotations

import math

from mathema._clarity_bits import _regions as R

_N = R.FINITE_DOUBLES


def step(x: float) -> float:
    """0 below one half, 1 from one half on."""
    if x < 0.5:
        return 0.0
    return 1.0


def step_split(x: float) -> float:
    """`step` with its lower region split at one quarter, the lower part
    returning 2."""
    if x < 0.25:
        return 2.0
    if x < 0.5:
        return 0.0
    return 1.0


def single_value(x: float) -> float:
    """3 at x == 3, twice x elsewhere."""
    if x == 3.0:
        return 3.0
    return x * 2


def doubles_half_open(lo: float, hi: float) -> int:
    """The number of finite doubles in [lo, hi)."""
    return R.doubles_between(lo, hi, hi_open=True)


def doubles_closed(lo: float, hi: float) -> int:
    """The number of finite doubles in [lo, hi], zero counted once."""
    return R.doubles_between(lo, hi)


def share_of_doubles(lo: float, hi: float) -> float:
    """The share of the finite doubles that lie in [lo, hi]."""
    return R.doubles_between(lo, hi) / _N


def _weights(fn, lo: float, hi: float) -> dict[str, float]:
    if not lo < hi:
        raise ValueError("the interval has no length")
    return {r.id: r.weight for r in R.regions_of(fn, {"x": (lo, hi)})}


def share_below_half_on(lo: float, hi: float) -> float:
    """The weight of `step`'s region x < 1/2 on the stated [lo, hi]."""
    return _weights(step, lo, hi)["path1"]


def split_share_below_half_on(lo: float, hi: float) -> float:
    """The weights of `step_split`'s two regions below 1/2 together, on
    the stated [lo, hi]."""
    w = _weights(step_split, lo, hi)
    return w["path1"] + w["path2"]


def split_weights_sum_on(lo: float, hi: float) -> float:
    """The sum of all region weights of `step_split`, remainder
    included, on the stated [lo, hi]."""
    return math.fsum(_weights(step_split, lo, hi).values())


def located_value(x: float) -> float:
    """The value of `step_split` on the region `locate` puts x in,
    read from the region's lifted value without calling the function."""
    region = R.locate(R.regions_of(step_split), {"x": x})
    if region is None or region.value is None:
        raise ValueError("x falls in no returning region")
    return float(region.value)


def single_value_weight() -> float:
    """The weight of `single_value`'s region x == 3 with no stated
    domain."""
    return {r.id: r.weight for r in R.regions_of(single_value)}["path1"]
