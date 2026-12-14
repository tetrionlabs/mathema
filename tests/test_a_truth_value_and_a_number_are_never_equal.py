# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A truth value and a number are values of different kinds, as in
JSON, so KOINE's `equal` never holds between them: `true` is not `1`
and `false` is not `0`, alone or inside a tuple, a list or a record.
`not_equal`, `in` and `not_in` follow from `equal`, an ordering across
the two kinds is not run, and the solver reading of a record document
agrees with the interpreter."""
import collections
import types
from decimal import Decimal
from fractions import Fraction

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
def test_a_record_document_reads_a_truth_value_as_unequal_to_a_number(number, truth):
    from mathema.koine import record_terms as rt
    from mathema.koine.syntax import Int, Name, Term
    present = Term(rt.VALUE_OF_PRESENT, (Name(rt.PARAMETER),))
    equal = _record(Term("operator::comparison::equal", (present, Int(number))))
    assert rt.interpret(equal, [truth]) == Value(False)
    assert rt.interpret(equal, [number]) == Value(True)


@pytest.mark.parametrize("number", [0, 1])
def test_the_solver_finds_no_truth_value_equal_to_a_number(number):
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


@pytest.mark.parametrize("kind", ["kind::int", "kind::scalar"])
@pytest.mark.parametrize("truth", [True, False])
def test_the_solver_finds_no_number_equal_to_a_truth_constant(kind, truth):
    pytest.importorskip("z3")
    from mathema.koine import record_terms as rt
    from mathema.koine import solver_question
    from mathema.koine.syntax import Bool, Name, Term
    v = Name(rt.PARAMETER)
    present = Term(rt.VALUE_OF_PRESENT, (v,))
    a_number = _record(Term(rt.IS_OF_KIND, (v, Term(kind))))
    equal = _record(Term("operator::comparison::equal", (present, Bool(truth))))
    found = solver_question.find_member([a_number, equal], [], valued_only=True)
    assert found.status == "none"


@pytest.mark.parametrize("truth", [True, False])
def test_the_solver_finds_the_truth_value_equal_to_a_truth_constant(truth):
    pytest.importorskip("z3")
    from mathema.koine import record_terms as rt
    from mathema.koine import solver_question
    from mathema.koine.syntax import Bool, Name, Term
    present = Term(rt.VALUE_OF_PRESENT, (Name(rt.PARAMETER),))
    equal = _record(Term("operator::comparison::equal", (present, Bool(truth))))
    found = solver_question.find_member([equal], [], valued_only=True)
    assert found.status == "member" and found.member is truth


# Values a called function may return, beyond JSON's: the same rule
# holds for every value the interpreter compares.

_Point = collections.namedtuple("_Point", "x y")


@pytest.mark.parametrize("left, right", [
    (frozenset({True}), frozenset({1})), ({False}, {0}), ({(True, 2)}, {(1, 2)}),
    (types.MappingProxyType({"k": True}), {"k": 1}),
    (collections.UserDict(k=True), collections.UserDict(k=1)),
    (collections.OrderedDict(k=[True]), {"k": [1]}),
    (collections.deque([True]), collections.deque([1])),
    (collections.UserList([True]), collections.UserList([1])),
    (_Point(True, 2), (1, 2)), ({frozenset({True}): 1}, {frozenset({1}): 1}),
    (Fraction(1), True), (Decimal(0), False),
])
def test_a_truth_value_and_a_number_differ_in_any_collection(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


@pytest.mark.parametrize("left, right", [
    (frozenset({1, True}), frozenset({1, True})), ({1, 2}, {2.0, 1.0}),
    (types.MappingProxyType({"k": 1}), {"k": 1.0}),
    (collections.UserDict(k=True), {"k": True}),
    (collections.deque([1, True]), [1.0, True]), (collections.UserList([1]), [1]),
    (_Point(1, 2), (1, 2)), (_Point(1, True), _Point(1.0, True)),
])
def test_collections_of_the_same_kind_still_compare_by_their_items(left, right):
    assert _equal(left, right) is True
    assert _not_equal(left, right) is False


@pytest.mark.parametrize("left, right", [
    ([1, 2], (1, 2)), (_Point(1, 2), [1, 2]), ({1}, [1]), ({"k": 1}, [("k", 1)]),
    ("ab", ["a", "b"]),
])
def test_collections_of_different_kinds_are_unequal(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


def test_a_record_with_a_nan_key_or_member_equals_itself():
    nan = float("nan")
    for value in ({nan: 1}, {"k": nan}, [nan], (nan,), {nan}, frozenset({nan})):
        assert _equal(value, value) is True
        assert _not_equal(value, value) is False
    assert _equal({nan: 1}, {float("nan"): 1}) is False


def test_numpy_truth_values_are_truth_values():
    np = pytest.importorskip("numpy")
    for truth, number in ((np.True_, 1), (np.False_, 0), (np.bool_(True), 1.0)):
        assert _equal(truth, number) is False
        assert _not_equal(truth, number) is True
        assert _equal(truth, bool(truth)) is True
        assert _equal([truth], [bool(truth)]) is True
        assert _equal([truth], [number]) is False
    assert _equal(np.int64(1), True) is False
    assert _equal(np.float64(1.0), 1) is True


def test_an_equality_is_always_a_plain_truth_value():
    np = pytest.importorskip("numpy")
    for left, right in ((np.True_, True), (np.float64(1.0), 1.0), (np.int64(2), 3),
                        (np.True_, 1)):
        for compare in (_equal, _not_equal):
            assert type(compare(left, right)) is bool
    with pytest.raises(InterpretError):
        _equal(np.array([True]), np.array([True]))


def test_membership_finds_no_numpy_truth_value_among_numbers():
    np = pytest.importorskip("numpy")
    document = _returns("operator::membership::in(a, [0, 1])")
    for truth in (np.True_, np.False_):
        assert interpret(document, {"a": truth, "b": 0}) == Value(False)
    assert type(interpret(document, {"a": np.int64(1), "b": 0}).value) is bool


def test_a_called_function_returning_a_numpy_truth_value_is_not_a_number():
    np = pytest.importorskip("numpy")
    calls = {"py:src/g.py#g": lambda a: np.bool_(a > 0)}
    call = 'call::function("py:src/g.py#g", a)'
    for expression, expected in (
            (f"operator::comparison::equal({call}, 1)", False),
            (f"operator::comparison::equal({call}, true)", True),
            (f"operator::membership::in({call}, [1, 2])", False)):
        outcome = interpret(_returns(expression), {"a": 1, "b": 0}, calls)
        assert outcome == Value(expected) and type(outcome.value) is bool


@pytest.mark.parametrize("left, right", [
    (frozenset({range(1, 3)}), frozenset({(1, 2)})), ({range(1, 3): 0}, {(1, 2): 0}),
    ({range(1, 3), (1, 2)}, {(1, 2), range(1, 3)}),
])
def test_members_and_keys_compare_item_by_item(left, right):
    assert _equal(range(1, 3), (1, 2)) is True
    assert _equal(left, right) is True
    assert _not_equal(left, right) is False


def test_each_member_is_paired_with_a_different_partner():
    assert _equal({range(1, 3), (1, 2)}, {(1, 2), (3, 4)}) is False
    assert _equal({range(1, 3): 0, (1, 2): 0}, {(1, 2): 0, (3, 4): 0}) is False


def _cycles():
    a, b = [], []
    a.append(a)
    b.append(b)
    d1, d2 = {}, {}
    d1["k"] = d1
    d2["k"] = d2
    return [(a, b), (d1, d2), ([a], [b])]


@pytest.mark.parametrize("pair", range(3))
def test_two_distinct_cyclic_values_are_not_compared(pair):
    left, right = _cycles()[pair]
    with pytest.raises(InterpretError):
        _equal(left, right)
    with pytest.raises(InterpretError):
        _not_equal(left, right)
    assert _equal(left, left) is True


def test_a_value_nested_past_the_stack_is_not_compared():
    left, right = [], []
    for _ in range(5000):
        left, right = [left], [right]
    with pytest.raises(InterpretError):
        _equal(left, right)
