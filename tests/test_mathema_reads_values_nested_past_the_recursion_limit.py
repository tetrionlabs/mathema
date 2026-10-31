# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""mathema reads a value at any depth the code can build: every walk it
makes over an argument, a returned value or a claim side keeps its own
stack, so a value nested past Python's recursion limit is read to the
bottom, and a value that holds itself is read once. Where Python itself
cannot compare two values, the claim is undecided with a reason naming
the engine's limit, never falsified and never a crash."""
from __future__ import annotations

import math
import sys
from fractions import Fraction

import pytest

from mathema import _allowance, _brute_force, _conditioning, _examine
from mathema import _exact_body, _exact_side, _linalg_eval, _missing_policy
from mathema import _shapes, gates, matrices, probing
from mathema import conjecture
from mathema.conjecture import ENGINE_DEPTH_LIMIT, check_conjectures, claim

#: deeper than any recursion over the value could go
DEPTH = sys.getrecursionlimit() + 200


def nested(leaf, depth: int = DEPTH, kind=list):
    value = leaf
    for _ in range(depth):
        value = kind([value])
    return value


def nested_dict(leaf, depth: int = DEPTH) -> dict:
    value = leaf
    for _ in range(depth):
        value = {"k": value}
    return value


def bottom(value):
    """The one leaf at the bottom of `nested`, read without recursion."""
    while isinstance(value, (list, tuple)):
        (value,) = value
    return value


def test_an_exact_reading_reaches_the_bottom_of_a_deep_list():
    assert bottom(_exact_side._exact_value(nested(Fraction(1, 3)))) \
        == Fraction(1, 3)
    assert _exact_side._exact_value(nested(0.5)) is None


def test_floats_are_read_exactly_at_any_depth():
    read = _exact_side.to_exact(nested(0.1))
    assert bottom(read) == Fraction(0.1)
    assert bottom(_exact_side.to_float(read)) == 0.1


def test_a_tuple_stays_a_tuple_when_read_exactly():
    read = _exact_side.to_exact(nested(0.5, kind=tuple))
    assert isinstance(read, tuple) and bottom(read) == Fraction(1, 2)


def test_a_number_is_found_at_the_bottom_of_a_deep_value():
    assert _exact_side.holds_number(nested(3)) is True
    assert _exact_side.holds_number(nested("x")) is False
    assert _exact_side.holds_number(nested_dict(2.0)) is True


def test_a_nan_and_an_infinity_are_found_at_any_depth():
    assert probing.holds_nan(nested(math.nan)) is True
    assert probing.holds_nan(nested(1.0)) is False
    assert probing.holds_inf(nested(-math.inf)) == -1
    assert probing.holds_inf(nested(1.0)) == 0


def test_two_deep_values_are_compared_slot_by_slot():
    left, right = nested(1.0), nested(1.0)
    assert _allowance._exactly_equal(left, right) is True
    assert _allowance._exactly_equal(left, nested(2.0)) is False
    assert probing.values_agree(left, right) is True
    assert probing.values_agree(left, nested([1.0, 2.0])) is None
    assert _missing_policy._same_output(left, right) is True
    assert _missing_policy._same_output(left, nested(2.0)) is False


def test_the_numbers_of_a_deep_value_are_read_in_order():
    value = nested([1, 2.5])
    assert _allowance._elements(value) == [1, 2.5]
    assert _conditioning._numbers(value) == [1.0, 2.5]
    assert [n for _, n in _conditioning._leaves(value)] == [1, 2.5]
    assert _conditioning._exact_entries(nested([1, Fraction(1, 2)])) \
        == [1, Fraction(1, 2)]
    assert _conditioning._computed_entries(value) == [1, Fraction(5, 2)]
    assert list(_shapes.leaves(value)) == [1, 2.5]


def test_an_input_moved_at_its_path_is_moved_at_any_depth():
    path = (0,) * DEPTH
    moved = _conditioning._with_moved({"x": nested(1.0)}, {("x", path): 1})
    assert bottom(moved["x"]) == 1 + _conditioning._MOVE


def test_a_value_read_as_the_computation_held_it_keeps_its_depth():
    assert bottom(_exact_body._as_computed(nested(Fraction(1, 4)))) == 0.25
    assert _exact_body._only_raw(nested(0.5)) is True
    assert _exact_body._only_raw(nested(1)) is False
    key = _exact_body.memo_key(nested(1, kind=tuple))
    assert key is not None
    assert _exact_body.memo_key(nested([1], kind=tuple)) is None
    def innermost(outcome):
        while isinstance(outcome, tuple) and outcome[0] == "list":
            (outcome,) = outcome[1]
        return outcome
    assert innermost(_exact_body._outcome(nested(3))) == ("n", 3)
    assert innermost(_exact_body._outcome(nested(3.0))) == ("n", 3)


def test_a_deep_value_is_written_out_in_full():
    text = _brute_force._exact_text(nested(Fraction(1, 2)))
    assert text == "[" * DEPTH + "1/2" + "]" * DEPTH
    sides = gates._sides_text((nested(1), nested(2)), True)
    assert sides == ("[" * DEPTH + "1" + "]" * DEPTH + " vs "
                     + "[" * DEPTH + "2" + "]" * DEPTH)


def test_a_deep_witness_is_kept_for_replay():
    replay = conjecture._yaml_safe_args([nested(1 + 2j)])
    assert bottom(replay) == {"complex": "1+2j"}
    assert conjecture._plain(nested({"a": [1, "b"]})) is True
    assert conjecture._plain(nested(object())) is False
    assert bottom(conjecture._nan_filled(nested(math.nan), 0.0)) == 0.0
    assert bottom(gates._written_exactly(nested(0.1))) == Fraction("0.1")


def test_the_shape_of_a_deep_value_is_read():
    assert _shapes.observed_shape(nested_dict([1.0, 2.0])) == (2,)
    entries = matrices._entries(nested([1.0, 2.0]))
    assert entries == [1.0, 2.0]
    assert bottom(_linalg_eval.shown(nested(1.0, kind=tuple))) == 1.0
    assert _examine._immutable(nested(1, kind=tuple)) is True


def test_a_value_that_holds_itself_is_read_once():
    looped: list = [0.5]
    looped.append(looped)
    assert _exact_side.holds_number(looped) is True
    assert probing.holds_nan(looped) is False
    assert _exact_side._exact_value(looped) is None
    assert _exact_side._rows_of_floats(looped) is False
    assert _allowance._elements(looped) == [0.5]
    assert _allowance._exactly_equal(looped, looped) is True
    held: dict = {"a": None}
    held["self"] = held
    assert probing.inputs_missing([held]) is True


def nest_dicts(n: int) -> dict:
    value: object = 1.0
    for _ in range(n):
        value = {"k": value}
    return value  # type: ignore[return-value]


def test_where_python_cannot_compare_the_claim_is_undecided(monkeypatch):
    def too_deep(*args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded in "
                             "comparison")
    monkeypatch.setattr(conjecture, "relation_within", too_deep)
    (row,) = check_conjectures(nest_dicts, [
        claim("for n in {3}, f(n) == f(n)", route="probe")])
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert ENGINE_DEPTH_LIMIT in row.note


@pytest.mark.parametrize("relation, verdict", [("==", "proven"),
                                                ("!=", "falsified")])
def test_a_claim_over_a_deep_list_of_floats_is_decided(relation, verdict):
    def nest_floats(n: int) -> list:
        value: object = 0.5
        for _ in range(n):
            value = [value]
        return value  # type: ignore[return-value]
    (row,) = check_conjectures(nest_floats, [
        claim(f"for n in {{{DEPTH}}}, f(n) {relation} f(n)")])
    assert row.verdict == verdict, (row.verdict, row.route, row.note)
