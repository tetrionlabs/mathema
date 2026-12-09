# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`count(xs)` counts the value slots of a list, or of nested lists:
every entry that is not a hole (None, nan, a missing sentinel). It needs
no numpy, so a policy premise written with it (`assuming count(xs) ==
0`) is read where numpy is not installed, and `len(xs)` beside it still
counts every slot."""
import math

import pytest

import mathema
from mathema import _linalg_eval
from mathema.domain import MISSING


@pytest.mark.parametrize("value, n", [
    ([1.0, math.nan, 2.0], 2),
    ([1.0, None, 2.0, MISSING], 2),
    ((0.5, 0.25), 2),
    ([[1.0, math.nan], [2.0, 3.0]], 3),
    ([], 0),
    ([None, math.nan], 0),
])
def test_count_counts_the_value_slots_of_a_list(value, n):
    assert _linalg_eval.FUNCTIONS["count"](value) == n


def mean_of(xs: list) -> float:
    present = [x for x in xs if x is not None and x == x]
    if not present:
        raise ValueError("no values")
    return sum(present) / len(present)


def test_a_policy_premise_on_count_is_read():
    rows = {p.name: p for p in mathema.check(mean_of, claims=[
        mathema.claim("for xs in [-1, 1]^n, -1 <= f(xs) <= 1", name="bounded"),
        mathema.claim("assuming count(xs) == 0, missing(f, xs) raises(ValueError)",
                      name="none"),
        mathema.claim("assuming count(xs) >= 1, missing(f, xs) drops",
                      name="some"),
        mathema.claim("assuming len(xs) >= 1 and count(xs) == 0, "
                      "missing(f, xs) raises(ValueError)",
                      name="all_missing")]).probes}
    for name in ("none", "some", "all_missing"):
        row = rows[name]
        assert row.verdict in ("proven", "holds"), (name, row.verdict, row.note)


@pytest.mark.parametrize("value", [
    ["a", "b"], "abc", [[1.0, math.nan], [2.0]], [1.0, [2.0, math.nan]],
])
def test_count_refuses_text_and_ragged_nesting(value):
    with pytest.raises(ValueError):
        _linalg_eval.FUNCTIONS["count"](value)
