# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A container's floor item waits for a draw it fits.

A floor item that needs a longer draw than the trial's (a magnitude
corner repeated to the trial's length needs at least two entries) is
kept for a later trial rather than dropped, so every forced corner is
drawn once a draw long enough comes, whatever lengths the random draws
have before it.
"""
import random
import sys

from mathema import _floor

BIG = sys.float_info.max


def test_a_corner_meets_a_long_enough_draw_after_a_short_one():
    floor = _floor.corner_floor([(BIG, BIG)], length_free=False)
    draws = _floor.ContainerDraws("vec", floor, holes=[])
    rng = random.Random(0)
    for _ in range(_floor._DRAWS_BEFORE_CORNERS):
        assert draws.next([1.0, 2.0], rng) == [1.0, 2.0]
    # too short for the corner: the trial keeps its own draw
    assert draws.next([3.0], rng) == [3.0]
    assert draws.remaining() == 1
    assert draws.next([1.0, 2.0, 3.0], rng) == [BIG, BIG, BIG]
    assert draws.remaining() == 0


def test_an_item_needing_two_entries_waits_while_the_others_are_drawn():
    floor = _floor.vector_floor([None], admits_zero=False, length_free=False)
    draws = _floor.ContainerDraws("vec", floor, holes=[])
    rng = random.Random(0)
    seen = [draws.next([5.0], rng) for _ in range(4)]
    # the constant vector, the hole everywhere, the hole first, then the
    # trial's own draw while the hole-last item waits for two entries
    assert seen == [[5.0], [None], [None], [5.0]]
    assert draws.remaining() == 1
    assert draws.next([5.0, 6.0], rng) == [5.0, None]
    assert draws.remaining() == 0
