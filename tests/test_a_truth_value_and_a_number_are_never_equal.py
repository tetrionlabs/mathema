# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A truth value and a number are values of different kinds, as in
JSON, so KOINE's `equal` never holds between them: `true` is not `1`
and `false` is not `0`, alone or inside a tuple, a list or a record.
`not_equal`, `in` and `not_in` follow from `equal`, an ordering across
the two kinds is not run, and the solver reading of a record document
agrees with the interpreter."""
import pytest

from _koine_docs import koi
from mathema.koine import Document, interpret
from mathema.koine.interpret import InterpretError, Value

ANY = """parameter(a, kind::unknown)
parameter(b, kind::unknown)"""


def _returns(expression: str, params: str = ANY) -> Document:
    return Document.parse(koi(
        f'statement::return({expression}, at: span(1, 1, ""))', params=params))


def _equal(left, right) -> bool:
    return interpret(_returns("operator::comparison::equal(a, b)"),
                     {"a": left, "b": right}).value


def _not_equal(left, right) -> bool:
    return interpret(_returns("operator::comparison::not_equal(a, b)"),
                     {"a": left, "b": right}).value


@pytest.mark.parametrize("literals", [
    "1, true", "true, 1", "0, false", "false, 0", "1.0, true", "0.0, false",
])
def test_a_truth_literal_is_not_equal_to_a_number_literal(literals):
    equal = _returns(f"operator::comparison::equal({literals})")
    not_equal = _returns(f"operator::comparison::not_equal({literals})")
    assert interpret(equal, {"a": 0, "b": 0}) == Value(False)
    assert interpret(not_equal, {"a": 0, "b": 0}) == Value(True)


def test_the_branch_on_one_equal_to_true_takes_the_unequal_side():
    document = _returns(
        "value::conditional(operator::comparison::equal(1, true), 10.0, 20.0)")
    assert interpret(document, {"a": 0, "b": 0}) == Value(20.0)


@pytest.mark.parametrize("left, right", [
    (True, 1), (1, True), (False, 0), (True, 1.0), (False, 0.0), (True, 1 + 0j),
    ((True, 2), (1, 2)), ([True], [1]), ([0, [False]], [0, [0]]),
    ({"k": True}, {"k": 1}), ({"k": [False]}, {"k": [0]}), ([{"k": 1}], [{"k": True}]),
    ({True: "v"}, {1: "v"}),
])
def test_a_truth_value_and_a_number_differ_at_any_depth(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


@pytest.mark.parametrize("left, right", [
    (True, True), (False, False), (1, 1), (1, 1.0), (0, 0.0),
    ((1, True), (1.0, True)), ([1, [False]], [1.0, [False]]),
    ({"k": True, "n": 2}, {"n": 2.0, "k": True}), ("a", "a"), (None, None),
])
def test_values_of_the_same_kind_still_compare_by_value(left, right):
    assert _equal(left, right) is True
    assert _not_equal(left, right) is False


@pytest.mark.parametrize("left, right", [
    ([1], [2]), ({"k": 1}, {"j": 1}), ({"k": 1}, {"k": 1, "j": 2}), ([1], [1, 1]),
])
def test_values_of_the_same_kind_that_differ_are_still_unequal(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


def test_a_nan_is_equal_to_nothing():
    nan = float("nan")
    assert _equal(nan, nan) is False
    assert _not_equal(nan, nan) is True


@pytest.mark.parametrize("item, members, found", [
    ("true", "[1, 2]", False), ("1", "[true]", False), ("false", "[0]", False),
    ("0", "[false, 0]", True), ("true", "[0, true]", True), ("1.0", "[true, 1]", True),
])
def test_membership_follows_equality(item, members, found):
    inside = _returns(f"operator::membership::in({item}, {members})")
    outside = _returns(f"operator::membership::not_in({item}, {members})")
    assert interpret(inside, {"a": 0, "b": 0}) == Value(found)
    assert interpret(outside, {"a": 0, "b": 0}) == Value(not found)


@pytest.mark.parametrize("value", [True, False])
def test_a_parameter_holding_a_truth_value_is_in_no_list_of_numbers(value):
    document = _returns("operator::membership::in(a, [0, 1])")
    assert interpret(document, {"a": value, "b": 0}) == Value(False)


@pytest.mark.parametrize("relation", ["less", "less_equal", "greater", "greater_equal"])
@pytest.mark.parametrize("literals", ["false, 1", "1, true", "true, 0.5"])
def test_an_ordering_across_the_two_kinds_is_not_run(relation, literals):
    document = _returns(f"operator::comparison::{relation}({literals})")
    with pytest.raises(InterpretError):
        interpret(document, {"a": 0, "b": 0})


def _record(expression):
    from mathema.koine import record_terms as rt
    return rt.function_of_one_value(expression)


@pytest.mark.parametrize("number, truth", [(1, True), (0, False)])
def test_the_solver_finds_no_truth_value_equal_to_a_number(number, truth):
    pytest.importorskip("z3")
    from mathema.koine import record_terms as rt
    from mathema.koine import solver_question
    from mathema.koine.syntax import Int, Name, Term
    v = Name(rt.PARAMETER)
    present = Term(rt.VALUE_OF_PRESENT, (v,))
    a_truth = _record(Term(rt.IS_OF_KIND, (v, Term("kind::bool"))))
    equal = _record(Term("operator::comparison::equal", (present, Int(number))))
    found = solver_question.find_member([a_truth, equal], [], valued_only=True)
    assert found.status == "none"
    assert rt.interpret(equal, [truth]) == Value(False)


@pytest.mark.parametrize("number", [0, 1])
def test_the_solver_reads_a_truth_value_as_unequal_to_a_number(number):
    pytest.importorskip("z3")
    from mathema.koine import record_terms as rt
    from mathema.koine import solver_question
    from mathema.koine.syntax import Int, Name, Term
    v = Name(rt.PARAMETER)
    present = Term(rt.VALUE_OF_PRESENT, (v,))
    a_truth = _record(Term(rt.IS_OF_KIND, (v, Term("kind::bool"))))
    unequal = _record(Term("operator::comparison::not_equal", (present, Int(number))))
    found = solver_question.find_member([a_truth], [unequal], valued_only=True)
    assert found.status == "none"
