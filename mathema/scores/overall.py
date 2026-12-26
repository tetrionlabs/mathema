# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    Overall, the one figure of a codebase from its coverage, intent and
    clarity: the share of the frame shaded by the triangle whose three
    spokes, 120 degrees apart, have those three lengths.

Notes:
    Two spokes x and y at angle t enclose a wedge of area
    `x * y * sin(t) / 2`; with equal angles each pair counts the same,
    so the share on the 0 to 1 fractions is `(a*b + b*c + c*a) / 3`.
    It is 1 when all three are 1, s squared when all three are s, and
    a single zero leaves one wedge: `(1, 1, 0)` gives 1/3.

    The figure grows with each input, so a lower bound on one input
    with the others measured gives a lower bound on overall.

    Overall has no definition tag of its own: it is defined by the tags
    of its three inputs.

    This module is the one place the combination is computed.
"""
from __future__ import annotations

from .measurement import Score

INPUTS = ("coverage", "intent", "clarity")


def area(a: float, b: float, c: float) -> float:
    """Intent:
        The share of the frame the triangle of `a`, `b` and `c` (each 0
        to 1) shades: `(a*b + b*c + c*a) / 3`.
    """
    return (a * b + b * c + c * a) / 3.0


def overall(coverage: Score, intent: Score, clarity: Score) -> Score:
    """Intent:
        Overall from the three scores: not current when one of them is
        not current, not measured (naming the first not measured) when
        one is not measured, a lower bound when one is a lower bound,
        else measured.
    """
    scores = dict(zip(INPUTS, (coverage, intent, clarity)))
    if any(s.state == "not current" for s in scores.values()):
        return Score(None, "not current")
    for name, s in scores.items():
        if s.state == "not measured":
            return Score(None, "not measured", f"{name} not measured")
    value = area(coverage.value, intent.value, clarity.value)
    bounds = [name for name, s in scores.items() if s.state == "at least"]
    if bounds:
        return Score(value, "at least", f"{bounds[0]} is only a lower bound")
    return Score(value, "measured")
