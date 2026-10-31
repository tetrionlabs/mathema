# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A value nested far deeper than any hand-written one (a parsed JSON
document, a tree a parser builds) still reaches a verdict: looking for a
`Decimal` inside it walks it without recursion, and a value that holds
itself is walked once."""
from __future__ import annotations

import decimal

from mathema._decimal_rounding import holds_decimal
from mathema.conjecture import check_conjectures, claim

DEPTH = 700


def _nested(depth: int, leaf: object) -> list:
    value: object = leaf
    for _ in range(depth):
        value = [value]
    return value  # type: ignore[return-value]


def nest(n: int) -> list:
    value: list = []
    for _ in range(n):
        value = [value]
    return value


def test_a_decimal_at_the_bottom_of_a_deep_list_is_found():
    assert holds_decimal(_nested(DEPTH, decimal.Decimal("1.5"))) is True


def test_a_deep_list_with_no_decimal_holds_none():
    assert holds_decimal(_nested(DEPTH, 1.5)) is False


def test_a_deep_dict_is_walked_through_its_values():
    value: object = decimal.Decimal("2")
    for _ in range(DEPTH):
        value = {"k": value}
    assert holds_decimal(value) is True


def test_a_value_that_holds_itself_is_walked_once():
    looped: dict = {"a": 1}
    looped["self"] = looped
    assert holds_decimal(looped) is False
    looped["d"] = decimal.Decimal("3")
    assert holds_decimal(looped) is True


def test_a_claim_over_a_deeply_nested_result_is_decided():
    (row,) = check_conjectures(nest, [claim(f"for n in {{{DEPTH}}}, f(n) == f(n)")])
    assert row.verdict == "proven", (row.verdict, row.route)
