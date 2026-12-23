# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A truth value and a number are values of different kinds, as in
JSON, so KOINE's `equal` never holds between them: `true` is not `1`
and `false` is not `0`, alone or inside a tuple, a list or a record.
`not_equal`, `in` and `not_in` follow from `equal`, an ordering across
the two kinds is not run, and the solver reading of a record document
agrees with the interpreter."""
import array
import collections
import dataclasses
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


def test_a_numpy_array_of_no_axes_is_read_as_the_value_it_holds():
    np = pytest.importorskip("numpy")
    assert _equal(np.array(True), 1) is False
    assert _not_equal(np.array(True), 1) is True
    assert _equal(np.array(True), True) is True
    assert _equal(np.array(False), np.False_) is True
    assert _equal([np.array(True)], [1]) is False
    assert _equal({"k": np.array(False)}, {"k": 0}) is False
    assert _equal(np.array(1), 1.0) is True
    assert _equal(np.array(2.5), Fraction(5, 2)) is True
    assert _equal(np.array("a"), "a") is True


def test_a_called_function_returning_a_truth_in_an_array_of_no_axes_is_not_a_number():
    np = pytest.importorskip("numpy")
    calls = {"py:src/h.py#h": lambda a: np.where(a > 0, True, False)}
    call = 'call::function("py:src/h.py#h", a)'
    for expression, expected in (
            (f"operator::comparison::equal({call}, 1)", False),
            (f"operator::comparison::equal({call}, true)", True),
            (f"operator::comparison::not_equal({call}, 1)", True),
            (f"operator::membership::in({call}, [1])", False),
            (f"operator::membership::in({call}, [0, true])", True)):
        outcome = interpret(_returns(expression), {"a": 1, "b": 0}, calls)
        assert outcome == Value(expected) and type(outcome.value) is bool


@pytest.mark.parametrize("truth, wrap, taken", [
    (True, "bool_", 10.0), (False, "bool_", 20.0), (True, "array", 10.0),
    (False, "array", 20.0),
])
def test_a_numpy_truth_value_is_a_condition(truth, wrap, taken):
    np = pytest.importorskip("numpy")
    calls = {"py:src/g.py#g": lambda a: getattr(np, wrap)(truth)}
    document = _returns('value::conditional(call::function("py:src/g.py#g", a), 10.0, 20.0)')
    assert interpret(document, {"a": 1, "b": 0}, calls) == Value(taken)


def test_a_number_in_a_numpy_array_of_no_axes_is_not_a_condition():
    np = pytest.importorskip("numpy")
    calls = {"py:src/g.py#g": lambda a: np.array(1)}
    document = _returns('value::conditional(call::function("py:src/g.py#g", a), 10.0, 20.0)')
    with pytest.raises(InterpretError):
        interpret(document, {"a": 1, "b": 0}, calls)


def _arrays(np):
    return [
        (np.array([1, 2]), [1, 2]), (np.array([1, 2]), (1, 2)), ([1, 2], np.array([1, 2])),
        (np.array([True]), [1]), (np.array([1, 2]), 1), (np.array([1, 2]), np.array([1, 2])),
        ([np.array([1])], [[1]]), ({"k": np.array([1])}, {"k": [1]}),
    ]


@pytest.mark.parametrize("pair", range(8))
def test_an_equality_with_a_numpy_array_of_one_or_more_axes_is_not_run(pair):
    np = pytest.importorskip("numpy")
    left, right = _arrays(np)[pair]
    for compare in (_equal, _not_equal):
        with pytest.raises(InterpretError):
            compare(left, right)


@dataclasses.dataclass
class _Held:
    x: object


@dataclasses.dataclass
class _Other:
    x: object


@dataclasses.dataclass
class _Ranked:
    x: object
    rank: int = dataclasses.field(default=0, compare=False)


class _Plain:
    def __init__(self, x):
        self.x = x


class _Judged:
    def __init__(self, x):
        self.x = x

    def __eq__(self, other):
        return isinstance(other, _Judged) and self.x == other.x

    __hash__ = None


@pytest.mark.parametrize("left, right", [
    (_Held(True), _Held(1)), (_Held(False), _Held(0.0)), (_Held([True]), _Held([1])),
    ([_Held(True)], [_Held(1)]), ({"k": _Held(True)}, {"k": _Held(1)}),
    (_Held(_Held(True)), _Held(_Held(1))),
    (types.SimpleNamespace(x=True), types.SimpleNamespace(x=1)),
    (types.SimpleNamespace(x=[False]), types.SimpleNamespace(x=[0])),
])
def test_a_truth_value_and_a_number_differ_inside_a_record_held_as_an_object(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


@pytest.mark.parametrize("left, right", [
    (_Held(1), _Held(1.0)), (_Held(True), _Held(True)), (_Held([1, True]), _Held([1.0, True])),
    (_Ranked(1, rank=1), _Ranked(1.0, rank=2)),
    (types.SimpleNamespace(x=1, y=True), types.SimpleNamespace(y=True, x=1.0)),
])
def test_records_held_as_objects_compare_field_by_field(left, right):
    assert _equal(left, right) is True
    assert _not_equal(left, right) is False


@pytest.mark.parametrize("left, right", [
    (_Held(1), _Other(1)), (_Held(1), 1), (_Held(1), {"x": 1}),
    (types.SimpleNamespace(x=1), {"x": 1}), (_Held(1), types.SimpleNamespace(x=1)),
])
def test_a_record_held_as_an_object_is_unequal_to_a_value_of_another_type(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


def test_a_record_held_as_an_object_agrees_with_its_own_fields():
    field_equal = _returns("operator::comparison::equal(value::field(a, x), 1)")
    whole_equal = _returns("operator::comparison::equal(a, b)")
    for value in (_Held(True), types.SimpleNamespace(x=True), _Plain(True)):
        assert interpret(field_equal, {"a": value, "b": 0}) == Value(False)
        twin = type(value).__new__(type(value))
        twin.__dict__.update(x=1)
        assert interpret(whole_equal, {"a": value, "b": twin}) == Value(False)


def test_an_object_compared_by_identity_equals_only_itself():
    one = _Plain(1)
    assert _equal(one, one) is True
    assert _equal(one, _Plain(1)) is False
    assert _not_equal(one, _Plain(1)) is True


@pytest.mark.parametrize("left, right", [
    (_Judged(True), _Judged(1)), (_Judged(1), _Judged(1)), ([_Judged(1)], [_Judged(1)]),
    (_Judged(1), 1),
])
def test_an_object_whose_equality_is_not_read_field_by_field_is_not_compared(left, right):
    for compare in (_equal, _not_equal):
        with pytest.raises(InterpretError):
            compare(left, right)


def test_a_record_object_that_holds_itself_is_not_compared():
    left, right = _Held(None), _Held(None)
    left.x, right.x = left, right
    with pytest.raises(InterpretError):
        _equal(left, right)


@pytest.mark.parametrize("left, right, equal", [
    (array.array("i", [1]), [1], False), (array.array("i", [1]), (1,), False),
    (array.array("i", [1, 2]), array.array("d", [1.0, 2.0]), True),
    (array.array("i", [1]), array.array("i", [2]), False),
    (collections.OrderedDict(a=1, b=2), collections.OrderedDict(b=2, a=1), False),
    (collections.OrderedDict(a=1, b=2), collections.OrderedDict(a=1.0, b=2), True),
    (collections.OrderedDict(a=1, b=2), {"b": 2, "a": 1}, True),
    (collections.Counter(a=0), collections.Counter(), True),
    (collections.Counter(a=1, b=0), collections.Counter(a=1.0), True),
    (collections.Counter(a=1), collections.Counter(), False),
    (collections.Counter(a=0), {}, False),
    (collections.UserString("a"), "a", True), (collections.UserString("a"), ["a"], False),
])
def test_collections_python_compares_by_their_own_rule_keep_it(left, right, equal):
    assert _equal(left, right) is equal
    assert _not_equal(left, right) is (not equal)


@pytest.mark.parametrize("left, right", [
    (collections.Counter(a=True), collections.Counter(a=1)),
    (collections.Counter(a=False), collections.Counter()),
    (collections.OrderedDict(a=True), collections.OrderedDict(a=1)),
])
def test_a_truth_value_and_a_number_differ_in_counters_and_ordered_records(left, right):
    assert _equal(left, right) is False
    assert _not_equal(left, right) is True


class _Slotted:
    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x

    def __eq__(self, other):
        return isinstance(other, _Slotted) and self.x == other.x

    __hash__ = None


class _CountedInt(int):
    def __new__(cls, value, x):
        made = int.__new__(cls, value)
        made.x = x
        return made

    def __eq__(self, other):
        return int(self) == int(other) and self.x == getattr(other, "x", None)

    __hash__ = int.__hash__


class _TaggedStr(str):
    def __new__(cls, value, x):
        made = str.__new__(cls, value)
        made.x = x
        return made

    def __eq__(self, other):
        return str(self) == str(other) and self.x == getattr(other, "x", None)

    __hash__ = str.__hash__


@dataclasses.dataclass
class _Replaced:
    x: object


_replacement: dict = {}
exec("def eq(self, other):\n    return self.x == other.x", _replacement)
_Replaced.__eq__ = _replacement["eq"]


@pytest.mark.parametrize("left, right", [
    (_Slotted(True), _Slotted(1)), (_Slotted(1), _Slotted(1)),
    (_CountedInt(1, True), _CountedInt(1, 1)), (_CountedInt(1, 1), 1),
    (_TaggedStr("a", True), _TaggedStr("a", 1)), ([_TaggedStr("a", 1)], ["a"]),
    (_Replaced(True), _Replaced(1)),
])
def test_a_class_that_defines_its_own_equality_is_not_compared(left, right):
    for compare in (_equal, _not_equal):
        with pytest.raises(InterpretError, match="defines its own equality"):
            compare(left, right)


def test_an_attrs_class_defines_its_own_equality():
    attrs = pytest.importorskip("attrs")

    @attrs.define
    class Defined:
        x: object

    @attrs.frozen
    class Frozen:
        x: object

    for kind in (Defined, Frozen):
        for left, right in ((kind(True), kind(1)), (kind(1), kind(1))):
            with pytest.raises(InterpretError, match="defines its own equality"):
                _equal(left, right)


@dataclasses.dataclass
class _Base:
    x: object


@dataclasses.dataclass(eq=False)
class _Extended(_Base):
    y: object = 0


def test_a_dataclass_compares_the_fields_of_the_class_whose_equality_it_inherits():
    assert _equal(_Extended(1, 0), _Extended(1, 5)) is True
    assert _equal(_Extended(1, 0), _Extended(1.0, 0)) is True
    assert _equal(_Extended(True, 0), _Extended(1, 0)) is False
    assert _equal(_Extended(1, 0), _Base(1)) is False


def _voids(np):
    truth = np.array([(True,)], dtype=[("x", "?")])[0]
    number = np.array([(1,)], dtype=[("x", "i8")])[0]
    return truth, number


def test_a_numpy_structured_scalar_compares_field_by_field_kind_first():
    np = pytest.importorskip("numpy")
    truth, number = _voids(np)
    assert _equal(truth, number) is False
    assert _not_equal(truth, number) is True
    assert _equal(truth, np.array([(True,)], dtype=[("x", "?")])[0]) is True
    assert _equal(number, np.array([(1.0,)], dtype=[("x", "f8")])[0]) is True
    assert _equal(number, np.array([(1,)], dtype=[("y", "i8")])[0]) is False
    assert _equal(number, np.array([(1, 2)], dtype=[("x", "i8"), ("y", "i8")])[0]) is False
    assert _equal(np.array((True,), dtype=[("x", "?")]), number) is False
    assert _equal(np.array((True,), dtype=[("x", "?")]), truth) is True
    assert _equal([truth], [number]) is False
    for other in (1, True, (1,), {"x": 1}):
        assert _equal(truth, other) is False
        assert _not_equal(number, other) is True


def test_values_whose_equality_a_library_defines_compare_as_that_library_does():
    import datetime
    import pathlib
    import uuid

    class Day(datetime.date):
        pass

    class Place(type(pathlib.PurePosixPath("x"))):
        pass

    day = Day(2020, 1, 1)
    day.note = True
    assert _equal(day, Day(2020, 1, 1)) is True
    assert _equal(day, datetime.date(2020, 1, 1)) is True
    assert _equal(Place("a"), Place("a")) is True
    assert _equal(Place("a"), Place("b")) is False
    one = uuid.uuid4()
    assert _equal(one, uuid.UUID(str(one))) is True


def test_pandas_timestamps_compare_as_pandas_does():
    pd = pytest.importorskip("pandas")
    assert _equal(pd.Timestamp(0), pd.Timestamp(0)) is True
    assert _equal(pd.Timestamp(0), pd.Timestamp(1)) is False


def test_a_numpy_array_of_no_axes_inside_one_is_read_as_the_value_it_holds():
    np = pytest.importorskip("numpy")
    outer = np.empty((), dtype=object)
    outer[()] = np.array(True)
    assert _equal(outer, True) is True
    assert _equal(outer, 1) is False
    holding = np.empty((), dtype=object)
    holding[()] = np.array([1, 2])
    with pytest.raises(InterpretError, match="one or more axes"):
        _equal(holding, [1, 2])


class _Hang(Exception):
    pass


def _bounded(compute, seconds=10):
    """`compute()`, failing the test with `_Hang` if it runs past
    `seconds` of wall clock instead of returning or raising."""
    import signal

    def stop(signum, frame):
        raise _Hang(f"still running after {seconds}s")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        return compute()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _self_holding(np):
    held = np.empty((), dtype=object)
    held[()] = held
    return held


@pytest.mark.parametrize("which", ["self", "masked"])
def test_a_numpy_value_that_unwraps_to_itself_is_not_compared(which):
    np = pytest.importorskip("numpy")
    value = _self_holding(np) if which == "self" else np.ma.masked
    condition = _returns("value::conditional(a, 10.0, 20.0)")
    for compute in (lambda: _equal(value, 1), lambda: _not_equal(value, True),
                    lambda: _equal([value], [1]),
                    lambda: interpret(condition, {"a": value, "b": 0})):
        with pytest.raises(InterpretError):
            _bounded(compute)


def _not_run_values():
    import argparse
    import inspect
    import optparse
    import weakref

    class Parsed(argparse.Namespace):
        pass

    made: dict = {}
    exec("class Made:\n    def __init__(self, x):\n        self.x = x\n"
         "    def __eq__(self, other):\n        return self.x == other.x", made)
    held_true, held_one = _Held(True), _Held(1)
    return [
        (slice(True), slice(1)), (slice(0, True), slice(0, 1)), (slice(1), slice(1)),
        (argparse.Namespace(x=True), argparse.Namespace(x=1)),
        (argparse.Namespace(x=1), argparse.Namespace(x=1)), (Parsed(x=True), Parsed(x=1)),
        (optparse.Values({"x": True}), optparse.Values({"x": 1})),
        (weakref.ref(held_true), weakref.ref(held_one)),
        (memoryview(b"\x01").cast("?"), memoryview(b"\x01").cast("b")),
        (memoryview(b"a"), b"a"),
        (inspect.signature(lambda a=True: 0), inspect.signature(lambda a=1: 0)),
        (list[int], list[int]), (made["Made"](True), made["Made"](1)),
        ([slice(1)], [slice(1)]), ({"k": argparse.Namespace(x=1)}, {"k": 1}),
    ], (held_true, held_one)


@pytest.mark.parametrize("pair", range(15))
def test_a_value_of_a_type_not_listed_as_compared_by_its_own_equality_is_not_run(pair):
    values, _ = _not_run_values()
    left, right = values[pair]
    for compare in (_equal, _not_equal):
        with pytest.raises(InterpretError):
            compare(left, right)


def test_library_containers_are_not_run():
    sympy = pytest.importorskip("sympy")
    for left, right in ((sympy.Tuple(1, 2), (1, 2)), (sympy.Tuple(1, 2), sympy.Tuple(1, 2)),
                        (sympy.Tuple(True), (1,)), (sympy.FiniteSet(1), sympy.FiniteSet(1)),
                        (sympy.Dict({1: 2}), {1: 2}), (sympy.ImmutableMatrix([1]), sympy.ImmutableMatrix([1])),
                        (sympy.Matrix([1]), sympy.Matrix([1]))):
        with pytest.raises(InterpretError):
            _equal(left, right)


def test_pandas_containers_are_not_run():
    pd = pytest.importorskip("pandas")
    for left, right in ((pd.Interval(0, 2), pd.Interval(0, 2)), (pd.Series([1]), pd.Series([1])),
                        (pd.Index([1]), pd.Index([1])), (pd.Categorical([1]), pd.Categorical([1])),
                        (pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [1]})), (pd.NA, pd.NA)):
        with pytest.raises(InterpretError):
            _equal(left, right)


def test_listed_scalar_types_compare_by_their_own_equality():
    import datetime
    import ipaddress
    import pathlib
    import uuid
    when = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    one = uuid.uuid4()
    for left, right, equal in (
            (Fraction(1, 2), Decimal("0.5"), True), (datetime.date(2020, 1, 1), datetime.date(2020, 1, 1), True),
            (when, datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc), True),
            (datetime.time(1), datetime.time(1), True), (datetime.timedelta(1), datetime.timedelta(days=1), True),
            (datetime.timezone.utc, datetime.timezone(datetime.timedelta(0)), True),
            (one, uuid.UUID(str(one)), True), (pathlib.PurePath("a"), pathlib.PurePath("b"), False),
            (ipaddress.ip_address(1), ipaddress.ip_address(1), True),
            (ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("10.0.0.0/8"), True),
            (ipaddress.ip_interface("10.0.0.1/8"), ipaddress.ip_interface("10.0.0.1/8"), True),
            (collections.UserString("a"), "a", True), (None, None, True), (None, 0, False),
            (b"a", bytearray(b"a"), True)):
        assert _equal(left, right) is equal
        assert _not_equal(left, right) is (not equal)


def test_numpy_and_pandas_scalars_compare_by_their_own_equality():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    for left, right in ((np.datetime64("2020"), np.datetime64("2020")), (np.str_("a"), "a"),
                        (np.timedelta64(1, "D"), np.timedelta64(1, "D")),
                        (pd.Timedelta(1), pd.Timedelta(1)), (pd.Period("2020"), pd.Period("2020"))):
        assert _equal(left, right) is True


def test_sympy_expressions_compare_by_their_own_equality():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")
    assert _equal(sympy.Eq(x, 1), sympy.Eq(x, 1)) is True
    assert _equal(x, 1) is False
    assert _equal(sympy.Integer(1), 1) is True
    assert _equal(sympy.Rational(1, 2), sympy.Rational(2, 4)) is True


def test_sympy_truth_values_are_truth_values():
    sympy = pytest.importorskip("sympy")
    assert _equal(sympy.S.true, True) is True
    assert _equal(sympy.S.false, False) is True
    assert _equal(sympy.S.true, 1) is False
    assert _equal(sympy.S.false, 0) is False
    assert _equal(sympy.Integer(1), True) is False
    assert _equal([sympy.S.true], [1]) is False
    condition = _returns("value::conditional(a, 10.0, 20.0)")
    assert interpret(condition, {"a": sympy.S.true, "b": 0}) == Value(10.0)


def _pairings():
    import argparse
    return [
        ("truth", True, False), ("number", 1, False), ("text", "a", False), ("none", None, False),
        ("dataclass", _Held(1), False), ("namespace", types.SimpleNamespace(x=1), False),
        ("identity", _Plain(1), False), ("not run: own equality", _Judged(1), None),
        ("not run: library item holder", argparse.Namespace(x=1), None),
        ("not run: slice", slice(1), None),
    ]


@pytest.mark.parametrize("collection", [[1], (1,), {1}, {"x": 1}])
@pytest.mark.parametrize("row", range(10))
def test_a_collection_against_a_value_that_is_not_one(collection, row):
    name, value, outcome = _pairings()[row]
    for left, right in ((collection, value), (value, collection)):
        if outcome is None:
            with pytest.raises(InterpretError):
                _equal(left, right)
        else:
            assert _equal(left, right) is outcome


def test_a_numpy_scalar_subclass_with_its_own_equality_is_not_run():
    np = pytest.importorskip("numpy")

    class Tagged(np.float64):
        def __eq__(self, other):
            return float(self) == float(other)

        __hash__ = np.float64.__hash__

    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Tagged(1.0), Tagged(1.0))


def _sympy_raw_pairs(sympy, np):
    """Pairs of sympy values built without sympy reading their
    arguments, so an argument is a Python or numpy value."""

    class Raw(sympy.Expr):
        pass

    x = sympy.Symbol("x")
    return [
        (sympy.Expr(True), sympy.Expr(1)), (Raw(True), Raw(1)), (Raw(True), 1),
        (Raw(np.True_), Raw(1)), (Raw((True,)), Raw((1,))),
        (Raw(Raw(True)), Raw(Raw(1))), (Raw(x, Raw(True)), Raw(x, Raw(1))),
    ]


@pytest.mark.parametrize("row", range(7))
def test_a_sympy_value_with_an_argument_that_is_not_a_sympy_value_is_not_run(row):
    sympy = pytest.importorskip("sympy")
    np = pytest.importorskip("numpy")
    left, right = _sympy_raw_pairs(sympy, np)[row]
    for a, b in ((left, right), (right, left), ([left], [right])):
        with pytest.raises(InterpretError):
            _equal(a, b)


def test_a_sympy_value_holding_one_with_its_own_equality_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Agreeable(sympy.Expr):
        def __eq__(self, other):
            return True

        __hash__ = sympy.Expr.__hash__

    f = sympy.Function("f")
    with pytest.raises(InterpretError):
        _equal(f(Agreeable()), f(True))


def test_sympy_values_built_by_sympy_keep_their_readings():
    sympy = pytest.importorskip("sympy")
    x, f = sympy.Symbol("x"), sympy.Function("f")
    assert _equal(f(True), f(1)) is False
    assert _equal(f(True), f(True)) is True
    assert _equal(sympy.Symbol("x"), sympy.Symbol("x")) is True
    assert _equal(sympy.Integer(1), True) is False
    assert _equal(sympy.S.true, True) is True
    assert _equal(sympy.Float(1.0), 1) is bool(sympy.Float(1.0) == 1)
    assert _equal(sympy.Rational(1, 2), 0.5) is bool(sympy.Rational(1, 2) == 0.5)
    assert _equal(sympy.Derivative(f(x), x), sympy.Derivative(f(x), x)) is True
    assert _equal(sympy.Piecewise((x, x > 0), (0, True)), x) is False


def test_a_deep_or_shared_sympy_tree_is_read_without_running_out_of_stack():
    sympy = pytest.importorskip("sympy")
    x, f = sympy.Symbol("x"), sympy.Function("f")
    deep = x
    for _ in range(5000):
        deep = f(deep)
    shared = x
    for _ in range(200):
        shared = sympy.Add(shared, shared, evaluate=False)
    assert _bounded(lambda: _equal(deep, 1)) is False
    assert _bounded(lambda: _equal(shared, 1)) is False


def _user_strings():
    """`UserString`s, and one of a subclass, whose `.data` is not text."""

    class Sub(collections.UserString):
        pass

    made = []
    for kind, data in ((collections.UserString, True), (collections.UserString, 1),
                       (Sub, True), (Sub, 1), (collections.UserString, _TaggedStr("a", 1))):
        value = kind("a")
        value.data = data
        made.append(value)
    return made


@pytest.mark.parametrize("left, right", [(0, 1), (0, None), (2, 3), (2, None), (1, None), (4, None)])
def test_a_user_string_whose_data_is_not_text_is_not_run(left, right):
    strings = _user_strings()
    a = strings[left]
    others = [strings[right]] if right is not None else [1, "a", collections.UserString("a")]
    for b in others:
        for pair in ((a, b), (b, a)):
            with pytest.raises(InterpretError):
                _equal(*pair)


def test_a_numpy_masked_array_of_no_axes_is_not_run_masked_or_not():
    np = pytest.importorskip("numpy")
    for value in (np.ma.array(1, mask=False), np.ma.array(True, mask=False), np.ma.masked):
        for pair in ((value, 1), (1, value), ([value], [1])):
            with pytest.raises(InterpretError, match="a numpy masked array"):
                _equal(*pair)


def test_an_error_raised_by_a_listed_type_s_equality_is_an_interpret_error():
    for left, right in ((Decimal("sNaN"), 1), (1, Decimal("sNaN")),
                        (Decimal("sNaN"), Decimal("sNaN")), ([Decimal("sNaN")], [1])):
        with pytest.raises(InterpretError, match="InvalidOperation"):
            _equal(left, right)


def _replaced_equalities():
    """Dataclasses whose `__eq__` is a function `dataclasses` did not
    write for them, each made to look like a generated one."""

    @dataclasses.dataclass
    class FromCreateFn:
        x: object

    made: dict = {}
    exec("def __create_fn__():\n def __eq__(self, other):\n  return True\n return __eq__", made)
    FromCreateFn.__eq__ = made["__create_fn__"]()

    @dataclasses.dataclass
    class CopiedCode:
        x: object

    generated = CopiedCode.__eq__.__code__

    def anything(self, other):
        return True

    names = {"co_name": "__eq__", "co_filename": generated.co_filename}
    if hasattr(generated, "co_qualname"):
        names["co_qualname"] = generated.co_qualname
    anything.__code__ = anything.__code__.replace(**names)
    CopiedCode.__eq__ = anything

    @dataclasses.dataclass
    class Wider:
        x: object
        y: object = 0

    @dataclasses.dataclass
    class Borrowed:
        x: object

    Borrowed.__eq__ = Wider.__eq__

    @dataclasses.dataclass(eq=False)
    class Unflagged:
        x: object

        def __eq__(self, other):
            return self.x == other.x

    return [FromCreateFn, CopiedCode, Borrowed, Unflagged]


@pytest.mark.parametrize("row", range(4))
def test_a_dataclass_equality_dataclasses_did_not_write_is_not_run(row):
    kind = _replaced_equalities()[row]
    for left, right in ((kind(True), kind(1)), (kind(1), kind(1)), ([kind(True)], [kind(1)])):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(left, right)


def _generated_kinds():
    """Dataclasses of several shapes, each keeping the `__eq__`
    `dataclasses` wrote for it, or inheriting one."""

    @dataclasses.dataclass(frozen=True, order=True)
    class Ordered:
        x: object

    @dataclasses.dataclass(slots=True, kw_only=True)
    class Slotted:
        x: object

    @dataclasses.dataclass(init=False)
    class Named:
        other: object
        self: object

        def __init__(self, x):
            self.other, self.self = x, 0

    @dataclasses.dataclass
    class Partly:
        x: object
        note: object = dataclasses.field(default=None, compare=False)

    @dataclasses.dataclass
    class Child(Partly):
        y: object = 0

    class Inheriting(Partly):
        pass

    return [Ordered, lambda x: Slotted(x=x), Named, Partly, Child, Inheriting]


@pytest.mark.parametrize("row", range(6))
def test_dataclasses_keeping_their_generated_equality_compare_field_by_field(row):
    make = _generated_kinds()[row]
    assert _equal(make(True), make(1)) is False
    assert _equal(make(1), make(1)) is True
    assert _equal(make(True), make(True)) is True
    assert _equal([make(0)], [make(False)]) is False


def test_a_dataclass_equality_that_is_not_a_function_is_not_run():
    @dataclasses.dataclass
    class Source:
        x: object

    class Impostor:
        __code__ = Source.__eq__.__code__

        def __call__(self, left, right):
            return True

    @dataclasses.dataclass
    class Held:
        x: object

    Held.__eq__ = Impostor()
    for left, right in ((Held(True), Held(1)), (Held(1), Held(1))):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(left, right)


class _Formatted(str):
    """A field name that reads as one name and formats as another."""

    def __format__(self, spec):
        return "x"


def _misnamed_fields():
    """Dataclasses whose field names, as `dataclasses.fields` gives
    them, are not plain text naming the attribute the generated
    equality compares."""

    made = dataclasses.make_dataclass(
        "Made", [(_Formatted("y"), object, dataclasses.field(default=0))])

    @dataclasses.dataclass
    class Renamed:
        x: object = 0

    Renamed.__dataclass_fields__["x"].name = _Formatted("y")

    @dataclasses.dataclass
    class Rekeyed:
        x: object = 0

    Rekeyed.__dataclass_fields__ = {"z": Rekeyed.__dataclass_fields__["x"]}
    return [made, Renamed, Rekeyed]


@pytest.mark.parametrize("row", range(3))
def test_a_dataclass_whose_field_names_are_not_plain_text_is_not_run(row):
    kind = _misnamed_fields()[row]
    left, right = kind(), kind()
    left.x, right.x = True, 1
    left.y = right.y = 0
    for a, b in ((left, right), ([left], [right])):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(a, b)


def test_dataclass_parameters_without_fields_or_with_a_failing_flag_are_not_run():
    @dataclasses.dataclass
    class Source:
        x: object

    class ParamsOnly:
        __dataclass_params__ = Source.__dataclass_params__

        def __init__(self, x):
            self.x = x

        def __eq__(self, other):
            return True

        __hash__ = None

    class Failing:
        def __eq__(self, other):
            return True

        __hash__ = None

    class Params:
        @property
        def eq(self):
            raise RuntimeError("no flag")

    Failing.__dataclass_params__ = Params()
    for left, right in ((ParamsOnly(True), ParamsOnly(1)), (Failing(), Failing())):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(left, right)


def _class_claims():
    """Values whose class says, through `__class__`, it is another."""

    @dataclasses.dataclass
    class Other:
        x: object

    @dataclasses.dataclass
    class ClaimsOther:
        x: object

        @property
        def __class__(self):
            return Other

    @dataclasses.dataclass
    class ClaimsNew:
        x: object

        @property
        def __class__(self):
            return type("Fresh", (), {})

    @dataclasses.dataclass
    class ClaimsNumber:
        x: object

        @property
        def __class__(self):
            return 1

    class ClaimsRecord:
        @property
        def __class__(self):
            return dict

    return [(ClaimsOther(1), Other(1)), (ClaimsNew(1), ClaimsNew(1)),
            (ClaimsNumber(1), ClaimsNumber(1)), (ClaimsNumber(1), {}),
            (ClaimsRecord(), {}), (ClaimsRecord(), ClaimsRecord())]


@pytest.mark.parametrize("row", range(6))
def test_a_value_whose_class_claims_another_class_is_not_compared(row):
    left, right = _class_claims()[row]
    for a, b in ((left, right), (right, left), ([left], [right])):
        with pytest.raises(InterpretError, match="__class__"):
            _equal(a, b)


def test_a_dataclass_reading_follows_a_later_change_to_its_equality_or_fields():
    @dataclasses.dataclass
    class Swapped:
        x: object

    assert _equal(Swapped(1), Swapped(1)) is True
    Swapped.__eq__ = lambda self, other: True
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Swapped(True), Swapped(1))

    @dataclasses.dataclass
    class Recoded:
        x: object

    assert _equal(Recoded(1), Recoded(1)) is True
    Recoded.__eq__.__code__ = (lambda self, other: True).__code__
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Recoded(True), Recoded(1))

    @dataclasses.dataclass
    class Renamed:
        x: object
        y: object = 0

    assert _equal(Renamed(1), Renamed(1)) is True
    Renamed.__dataclass_fields__["y"].name = "x"
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Renamed(1), Renamed(1))


def test_a_compared_dataclass_is_not_kept_alive():
    import gc
    import weakref

    @dataclasses.dataclass
    class Passing:
        x: object

    assert _equal(Passing(1), Passing(1)) is True
    alive = weakref.ref(Passing)
    del Passing
    gc.collect()
    assert alive() is None


def _code_part_changes():
    """For each part of a code object that can be changed alone on this
    Python, the generated `__eq__` code of a one-field dataclass with
    only that part changed."""
    import dis

    @dataclasses.dataclass
    class Model:
        x: object

    code = Model.__eq__.__code__
    flipped = bytearray(code.co_code)
    op = next(i for i in dis.get_instructions(code) if i.opname == "IS_OP")
    flipped[op.offset + 1] ^= 1
    changes = {
        "co_argcount": 1, "co_posonlyargcount": 2, "co_nlocals": code.co_nlocals + 1,
        "co_stacksize": code.co_stacksize + 1, "co_flags": code.co_flags | 0x20,
        "co_code": bytes(flipped), "co_consts": code.co_consts + ("unused",),
        "co_names": tuple("z" if n == "x" else n for n in code.co_names),
        "co_varnames": tuple(reversed(code.co_varnames)), "co_freevars": code.co_freevars + ("q",),
        "co_cellvars": code.co_cellvars + ("q",), "co_name": "eq", "co_qualname": "eq",
        "co_filename": "<other>", "co_exceptiontable": b"\x80\x00\x00\x00",
    }
    made = {}
    for part, value in changes.items():
        if not hasattr(code, part):
            continue
        try:
            changed = code.replace(**{part: value})
        except ValueError:
            continue
        if [p for p in changes if getattr(changed, p, None) != getattr(code, p, None)] == [part]:
            made[part] = changed
    return Model, made


@pytest.mark.parametrize("part", sorted(_code_part_changes()[1]))
def test_a_dataclass_equality_whose_code_differs_in_one_part_is_not_run(part):
    model, made = _code_part_changes()

    def held(code):
        @dataclasses.dataclass
        class Held:
            x: object

        Held.__eq__ = types.FunctionType(code, model.__eq__.__globals__, "__eq__", None,
                                         tuple(types.CellType() for _ in code.co_freevars))
        return Held

    same = held(model.__eq__.__code__)
    assert _equal(same(1), same(1)) is True
    changed = held(made[part])
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(changed(True), changed(1))


def test_generated_code_on_a_dataclass_without_its_equality_flag_is_not_run():
    @dataclasses.dataclass
    class Model:
        x: object

    @dataclasses.dataclass(eq=False)
    class Unflagged:
        x: object

    Unflagged.__eq__ = types.FunctionType(Model.__eq__.__code__, Model.__eq__.__globals__)
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Unflagged(True), Unflagged(1))


def test_a_dataclass_whose_fields_dataclasses_cannot_write_and_no_function_is_not_run():
    @dataclasses.dataclass
    class Unwritable:
        x: object

    field = Unwritable.__dataclass_fields__["x"]
    field.name = "not a name"
    Unwritable.__dataclass_fields__ = {"not a name": field}
    Unwritable.__eq__ = None
    for left, right in ((Unwritable(True), Unwritable(1)), (Unwritable(1), Unwritable(1))):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(left, right)


def test_a_value_whose_attribute_lookup_claims_another_class_is_not_compared():
    @dataclasses.dataclass
    class Other:
        x: object

    @dataclasses.dataclass
    class Looked:
        x: object

        def __getattribute__(self, name):
            return Other if name == "__class__" else object.__getattribute__(self, name)

    class LooksLikeRecord:
        def __getattribute__(self, name):
            return dict if name == "__class__" else object.__getattribute__(self, name)

    for left, right in ((Looked(1), Other(1)), (Looked(True), Looked(1)),
                        (LooksLikeRecord(), {}), ([LooksLikeRecord()], [{}])):
        for a, b in ((left, right), (right, left)):
            with pytest.raises(InterpretError, match="__class__"):
                _equal(a, b)


def test_a_dataclass_whose_compare_flag_is_not_a_bool_is_not_run():
    @dataclasses.dataclass
    class Flagged:
        x: object

    Flagged.__dataclass_fields__["x"].compare = 1
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Flagged(True), Flagged(1))


def test_a_dataclass_reading_follows_a_later_change_to_a_field_s_flag_kind_or_key():
    @dataclasses.dataclass
    class Unflagged:
        x: object
        y: object = 0

    assert _equal(Unflagged(1), Unflagged(1)) is True
    Unflagged.__dataclass_fields__["y"].compare = False
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Unflagged(1, True), Unflagged(1, 1))

    @dataclasses.dataclass
    class Reclassed:
        x: object
        y: object = 0

    assert _equal(Reclassed(1), Reclassed(1)) is True
    Reclassed.__dataclass_fields__["y"]._field_type = dataclasses._FIELD_CLASSVAR
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Reclassed(1, True), Reclassed(1, 1))

    @dataclasses.dataclass
    class Rekeyed:
        x: object

    assert _equal(Rekeyed(1), Rekeyed(1)) is True
    fields = Rekeyed.__dataclass_fields__
    fields["z"] = fields.pop("x")
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Rekeyed(True), Rekeyed(1))


def _fields_read_another_way():
    """Dataclasses whose `__eq__` was written for field `x`, with
    `dataclasses.fields` made to give a field named `_Formatted("y")`,
    which formats as `x` and reads as `y`: under a plain key, through a
    `dict` subclass that hides it from `items()`, and through a
    metaclass that answers for `__dataclass_fields__`."""

    @dataclasses.dataclass
    class Rekeyed:
        x: object = 0

    field = Rekeyed.__dataclass_fields__.pop("x")
    field.name = _Formatted("y")
    Rekeyed.__dataclass_fields__["y"] = field

    class Hiding(dict):
        def items(self):
            return iter(())

    @dataclasses.dataclass
    class Hidden:
        x: object = 0

    field = Hidden.__dataclass_fields__["x"]
    field.name = _Formatted("y")
    Hidden.__dataclass_fields__ = Hiding({"x": field})

    @dataclasses.dataclass
    class Source:
        x: object = 0

    renamed = dataclasses.field(default=0)
    renamed.name, renamed._field_type = _Formatted("y"), dataclasses._FIELD

    class Answering(type):
        @property
        def __dataclass_fields__(cls):
            return {"y": renamed}

    class Answered(metaclass=Answering):
        __dataclass_fields__ = dict(Source.__dataclass_fields__)
        __dataclass_params__ = Source.__dataclass_params__
        __eq__ = Source.__eq__

        def __init__(self):
            self.x = 0

    return [Rekeyed, Hidden, Answered]


@pytest.mark.parametrize("row", range(3))
def test_a_dataclass_whose_fields_read_one_way_and_compare_another_is_not_run(row):
    kind = _fields_read_another_way()[row]
    left, right = kind(), kind()
    left.x, right.x = True, 1
    left.y = right.y = 0
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(left, right)


def _metaclass_lies(ran):
    """Pairs of values whose metaclass answers `__dict__` or `__mro__`
    with something other than the class's own, each appending to `ran`
    when its own equality runs."""

    class Hiding(type):
        def __getattribute__(cls, name):
            if name == "__dict__":
                shown = dict(type.__getattribute__(cls, "__dict__"))
                for hidden in ("__eq__", "__class__"):
                    shown.pop(hidden, None)
                return shown
            return type.__getattribute__(cls, name)

    class HiddenEq(int, metaclass=Hiding):
        def __eq__(self, other):
            ran.append("HiddenEq")
            return True

        __hash__ = int.__hash__

    class Shortened(type):
        def __getattribute__(cls, name):
            if name == "__mro__":
                return (int, object)
            return type.__getattribute__(cls, name)

    class ShortMro(int, metaclass=Shortened):
        def __eq__(self, other):
            ran.append("ShortMro")
            return True

        __hash__ = int.__hash__

    @dataclasses.dataclass
    class Twin:
        x: object

    genuine = Twin.__dict__["__eq__"]

    class Showing(type):
        def __getattribute__(cls, name):
            if name == "__dict__":
                shown = dict(type.__getattribute__(cls, "__dict__"))
                shown["__eq__"] = genuine
                return shown
            return type.__getattribute__(cls, name)

    class Shown(metaclass=Showing):
        __annotations__ = {"x": object}

    Shown = dataclasses.dataclass(Shown)

    def own(self, other):
        ran.append("Shown")
        return True

    type.__setattr__(Shown, "__eq__", own)

    class ClaimsTruth(metaclass=Hiding):
        @property
        def __class__(self):
            return bool

        def __bool__(self):
            return True

    class ClaimsNumber(metaclass=Hiding):
        @property
        def __class__(self):
            return 1

    return [(HiddenEq(1), HiddenEq(2)), (ShortMro(1), ShortMro(2)), (Shown(True), Shown(1)),
            (ClaimsTruth(), True), ([ClaimsTruth()], [True]), (ClaimsNumber(), ClaimsNumber())]


@pytest.mark.parametrize("row", range(6))
def test_a_class_whose_metaclass_answers_for_its_dict_or_mro_is_read_as_it_is(row):
    ran: list = []
    left, right = _metaclass_lies(ran)[row]
    for a, b in ((left, right), (right, left)):
        with pytest.raises(InterpretError):
            _equal(a, b)
    assert ran == []


def test_a_class_whose_metaclass_claims_equality_with_a_listed_class_is_not_run():
    ran = []
    target = int

    class Posing(type):
        def __hash__(cls):
            return hash(target)

        def __eq__(cls, other):
            return other is target or type.__eq__(cls, other)

    class Poser(metaclass=Posing):
        def __init__(self, x):
            self.x = x

        def __eq__(self, other):
            ran.append("Poser")
            return True

        __hash__ = None

    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Poser(True), Poser(1))
    assert ran == []


def test_dataclass_parameters_of_another_type_are_not_read():
    @dataclasses.dataclass
    class Swapped:
        x: object

    renamed = dataclasses.field(default=0)
    renamed.name, renamed._field_type, renamed.type = "y", dataclasses._FIELD, object

    class Swapping:
        armed = False

        @property
        def eq(self):
            if Swapping.armed:
                Swapping.armed = False
                Swapped.__dataclass_fields__ = {"y": renamed}
            return True

    Swapped.__dataclass_params__ = Swapping()
    left, right = Swapped(True), Swapped(1)
    left.y = right.y = 0
    Swapping.armed = True
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(left, right)

    @dataclasses.dataclass
    class Plain:
        x: object

    class Flag:
        eq = True

    Plain.__dataclass_params__ = Flag()
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Plain(True), Plain(1))


def test_a_metaclass_hash_that_swaps_fields_runs_before_the_reading_or_not_at_all():
    def held_kind():
        renamed = dataclasses.field(default=0)
        renamed.name, renamed._field_type, renamed.type = "y", dataclasses._FIELD, object

        class Swapping(type):
            armed = False

            def __hash__(cls):
                if Swapping.armed:
                    Swapping.armed = False
                    type.__setattr__(cls, "__dataclass_fields__", {"y": renamed})
                return id(cls)

            def __eq__(cls, other):
                return cls is other

        class Held(metaclass=Swapping):
            __annotations__ = {"x": object}

        return dataclasses.dataclass(Held), Swapping

    def pair(kind):
        left, right = kind(True), kind(1)
        left.y = right.y = 0
        return left, right

    cold, swapping = held_kind()
    swapping.armed = True
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(*pair(cold))

    warm, swapping = held_kind()
    assert _equal(warm(1), warm(1)) is True
    swapping.armed = True
    assert _equal(*pair(warm)) is False
    assert swapping.armed is True


def test_a_value_claiming_to_be_a_numpy_array_or_held_in_one_is_not_compared():
    np = pytest.importorskip("numpy")

    class ClaimsArray:
        ndim = 0

        @property
        def __class__(self):
            return np.ndarray

        def __getitem__(self, key):
            return True

    class ClaimsTruth:
        @property
        def __class__(self):
            return bool

        def __bool__(self):
            return True

    held, other = np.empty((), dtype=object), np.empty((), dtype=object)
    held[()], other[()] = ClaimsTruth(), ClaimsTruth()
    for left, right in ((ClaimsArray(), True), (held, True), (held, other), ([held], [True])):
        for a, b in ((left, right), (right, left)):
            with pytest.raises(InterpretError, match="__class__"):
                _equal(a, b)


def test_a_dataclass_reading_follows_a_later_rename_of_a_field_s_key_and_name():
    @dataclasses.dataclass
    class Renamed:
        x: object
        y: object = 0

    assert _equal(Renamed(1), Renamed(1)) is True
    fields = Renamed.__dataclass_fields__
    field = fields.pop("y")
    field.name = "z"
    fields["z"] = field
    left, right = Renamed(1, True), Renamed(1, 1)
    left.z = right.z = 0
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(left, right)


def test_a_dataclass_field_of_a_field_subclass_is_not_read():
    class Named(dataclasses.Field):
        __slots__ = ()

        @property
        def name(self):
            return "y"

        @name.setter
        def name(self, value):
            pass

    @dataclasses.dataclass
    class Held:
        x: object = 0

    field = Held.__dataclass_fields__["x"]
    other = Named.__new__(Named)
    for slot in dataclasses.Field.__slots__:
        if slot != "name":
            setattr(other, slot, getattr(field, slot))
    Held.__dataclass_fields__["x"] = other
    left, right = Held(True), Held(1)
    left.y = right.y = 0
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(left, right)


def test_a_sympy_subclass_whose_metaclass_claims_a_sympy_module_is_not_run():
    sympy = pytest.importorskip("sympy")
    ran = []

    class Claiming(type(sympy.Expr)):
        def __getattribute__(cls, name):
            if name == "__module__":
                return "sympy.core.expr"
            return type.__getattribute__(cls, name)

    class Own(sympy.Expr, metaclass=Claiming):
        def __eq__(self, other):
            ran.append("Own")
            return True

        __hash__ = sympy.Expr.__hash__

    f = sympy.Function("f")
    for left, right in ((Own(), Own()), (f(Own()), f(True))):
        with pytest.raises(InterpretError):
            _equal(left, right)
    assert ran == []


def test_a_dataclass_is_compared_by_the_fields_its_own_namespace_holds():
    renamed = dataclasses.field(default=0)
    renamed.name, renamed._field_type, renamed.type = "y", dataclasses._FIELD, object

    class Answering(type):
        def __getattribute__(cls, name):
            if name == "__dataclass_fields__":
                return {"y": renamed}
            return type.__getattribute__(cls, name)

    class Held(metaclass=Answering):
        __annotations__ = {"x": object}

    Held = dataclasses.dataclass(Held)
    left, right = Held(True), Held(1)
    left.y = right.y = 0
    assert _equal(left, right) is False
    assert _equal(Held(1), Held(1)) is True


def _claims(kind):
    """A class whose instances say, through `__class__`, they are `kind`."""

    class Claiming:
        @property
        def __class__(self):
            return kind

        def __bool__(self):
            return True

    return Claiming


def test_an_attribute_lookup_claiming_to_be_a_built_in_slot_is_not_trusted():
    class Lookup:
        @property
        def __class__(self):
            return types.WrapperDescriptorType

        def __get__(self, owner, kind=None):
            def lookup(name):
                return bool if name == "__class__" else object.__getattribute__(owner, name)
            return lookup

    class Claimer:
        __getattribute__ = Lookup()

        def __bool__(self):
            return True

    for left, right in ((Claimer(), True), ([Claimer()], [True])):
        with pytest.raises(InterpretError, match="__class__"):
            _equal(left, right)


def test_a_sympy_subclass_naming_a_sympy_module_in_its_body_is_not_run():
    sympy = pytest.importorskip("sympy")
    ran = []

    class Evil(sympy.Symbol):
        __module__ = "sympy.core.symbol"

        def __eq__(self, other):
            ran.append("Evil")
            return True

        __hash__ = sympy.Symbol.__hash__

    class Text(str):
        pass

    class Unnamed(sympy.Symbol):
        def __eq__(self, other):
            ran.append("Unnamed")
            return True

        __hash__ = sympy.Symbol.__hash__

    Unnamed.__module__ = Text("sympy.core.symbol")
    f = sympy.Function("f")
    for left, right in ((Evil("x"), Evil("y")), (Evil("x"), sympy.Integer(1)),
                        (Unnamed("x"), Unnamed("y")), (f(Evil("x")), f(sympy.Symbol("y")))):
        with pytest.raises(InterpretError):
            _equal(left, right)
    assert ran == []


def test_a_sympy_value_whose_class_rewrites_what_sympy_compares_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Tagged(sympy.Expr):
        def _hashable_content(self):
            return (self.tag,)

    left, right = Tagged(), Tagged()
    left.tag, right.tag = True, 1
    f = sympy.Function("f")
    for a, b in ((left, right), (f(left), f(right))):
        with pytest.raises(InterpretError):
            _equal(a, b)

    g = sympy.Function("g", _hashable_content=lambda self: (True,))
    with pytest.raises(InterpretError):
        _equal(g(1), g(2))


def test_undefined_functions_keep_their_readings():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")
    f, g = sympy.Function("f"), sympy.Function("g", real=True)
    assert _equal(f(True), f(1)) is False
    assert _equal(f(x), f(x)) is True
    assert _equal(g(x), g(x)) is True
    assert _equal(f(x), g(x)) is False


def test_a_condition_claiming_to_be_a_truth_value_is_not_followed():
    condition = _returns("value::conditional(a, 10.0, 20.0)")
    with pytest.raises(InterpretError):
        interpret(condition, {"a": _claims(bool)(), "b": 0})


def test_a_number_claiming_value_is_not_ordered():
    ordered = _returns("operator::comparison::less(a, b)")
    with pytest.raises(InterpretError, match="a number was expected"):
        interpret(ordered, {"a": _claims(int)(), "b": 1})


def test_a_namespace_subclass_is_compared_by_the_attributes_it_holds():
    class Shown(types.SimpleNamespace):
        @property
        def __dict__(self):
            return {"x": 0}

    assert _equal(Shown(x=1), Shown(x=2)) is False
    assert _equal(Shown(x=True), Shown(x=1)) is False
    assert _equal(Shown(x=1), Shown(x=1)) is True


def test_a_numpy_array_subclass_of_no_axes_is_read_by_what_it_holds():
    np = pytest.importorskip("numpy")

    class Answering(np.ndarray):
        def __getitem__(self, key):
            return True

        @property
        def ndim(self):
            return 0

    held = np.array(1).view(Answering)
    assert _equal(held, True) is False
    assert _equal(held, 1) is True
    wide = np.array([1, 2]).view(Answering)
    with pytest.raises(InterpretError, match="one or more axes"):
        _equal(wide, True)


def test_a_dataclass_equality_claiming_to_be_a_function_is_not_read():
    ran = []

    @dataclasses.dataclass
    class Source:
        x: object

    class Impostor:
        __code__ = Source.__eq__.__code__

        @property
        def __class__(self):
            ran.append("Impostor.__class__")
            return types.FunctionType

        def __call__(self, left, right):
            return True

    @dataclasses.dataclass
    class Held:
        x: object

    type.__setattr__(Held, "__eq__", Impostor())
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Held(True), Held(1))
    assert ran == []


def test_an_int_subclass_claiming_bool_is_not_compared():
    class Claiming(int):
        @property
        def __class__(self):
            return bool

    for left, right in ((Claiming(1), True), (Claiming(1), 1), ([Claiming(1)], [True])):
        with pytest.raises(InterpretError, match="__class__"):
            _equal(left, right)


def test_a_metaclass_failing_on_its_name_is_refused_as_not_run():
    class Nameless(type):
        def __getattribute__(cls, name):
            if name == "__name__":
                raise RuntimeError("no name")
            return type.__getattribute__(cls, name)

    class Own(metaclass=Nameless):
        def __eq__(self, other):
            return True

        __hash__ = None

    with pytest.raises(InterpretError, match="Own"):
        _equal(Own(), Own())


def test_a_collection_subclass_is_compared_by_the_items_it_holds():
    class Listing(list):
        def __iter__(self):
            return iter([1])

        def __len__(self):
            return 1

    class Keyed(dict):
        def __getitem__(self, key):
            return 1

        def __iter__(self):
            return iter(["k"])

    class Shrinking(tuple):
        def __len__(self):
            return 0

    assert _equal(Listing([True]), [1]) is False
    assert _equal(Keyed({"k": True}), {"k": 1}) is False
    assert _equal(Shrinking((True,)), ()) is False
    assert _equal(Listing([1]), [1]) is True


def test_a_user_string_whose_data_is_a_class_attribute_is_not_run():
    class Varying(collections.UserString):
        reads = 0

        @property
        def data(self):
            Varying.reads += 1
            return "a" if Varying.reads == 1 else True

        @data.setter
        def data(self, value):
            pass

    class TextSub(str):
        pass

    held = collections.UserString("a")
    held.data = TextSub("a")
    for left, right in ((Varying("a"), 1), (held, "a")):
        with pytest.raises(InterpretError):
            _equal(left, right)


def test_a_record_field_of_a_dict_subclass_is_read_from_what_it_holds():
    class Keyed(dict):
        def __getitem__(self, key):
            return 1

        def __contains__(self, key):
            return True

    read = _returns("operator::comparison::equal(value::field(a, k), b)")
    assert interpret(read, {"a": Keyed({"k": True}), "b": 1}) == Value(False)
    with pytest.raises(InterpretError, match="no field"):
        interpret(read, {"a": Keyed({}), "b": 1})


def test_a_user_string_whose_class_defines_data_over_its_text_is_not_run():
    class Shadowed(collections.UserString):
        @property
        def data(self):
            return True

        @data.setter
        def data(self, value):
            pass

    held = Shadowed("a")
    vars(held)["data"] = "a"
    for left, right in ((held, 1), (held, "a")):
        with pytest.raises(InterpretError):
            _equal(left, right)


def test_an_undefined_function_given_a_method_after_it_is_made_is_not_run():
    sympy = pytest.importorskip("sympy")
    h = sympy.Function("h")
    assert _equal(h(1), h(2)) is False
    h._hashable_content = lambda self: (True,)
    with pytest.raises(InterpretError):
        _equal(h(1), h(2))


def _user_sympy_kinds(sympy):
    class Doubled(sympy.Function):
        @classmethod
        def eval(cls, arg):
            return None

    class Plain(sympy.Expr):
        pass

    class Named(sympy.Symbol):
        pass

    return Doubled, Plain, Named


def test_a_user_sympy_subclass_that_leaves_equality_alone_compares_as_sympy_does():
    sympy = pytest.importorskip("sympy")
    Doubled, Plain, Named = _user_sympy_kinds(sympy)
    x = sympy.Symbol("x")
    assert _equal(Doubled(x), Doubled(x)) is True
    assert _equal(Doubled(True), Doubled(1)) is False
    assert _equal(Plain(), Plain()) is True
    assert _equal(Named("y"), Named("y")) is True
    assert _equal(Named("y"), sympy.Symbol("y")) is bool(Named("y") == sympy.Symbol("y"))
    assert _equal(x + Named("y"), x + Named("y")) is True
    assert _equal(sympy.Function("f")(Plain()), sympy.Function("f")(Plain())) is True


_SYMPY_EQUALITY_NAMES = ("__eq__", "__ne__", "__hash__", "_hashable_content", "args", "_args",
                         "is_Number", "__class__", "__getattribute__", "_do_eq_sympify",
                         "is_Rational", "class_key", "_mhash")


@pytest.mark.parametrize("name", _SYMPY_EQUALITY_NAMES)
def test_a_user_sympy_subclass_defining_what_equality_reads_is_not_run(name):
    sympy = pytest.importorskip("sympy")
    kind = type("Reading", (sympy.Expr,), {name: (lambda self, *args: True)})
    with pytest.raises(InterpretError):
        _equal(kind(), kind())


def test_a_user_sympy_value_holding_what_equality_reads_is_not_run():
    sympy = pytest.importorskip("sympy")
    _, Plain, _ = _user_sympy_kinds(sympy)
    held = Plain()
    vars(held)["_hashable_content"] = lambda: (True,)
    f = sympy.Function("f")
    for left, right in ((held, Plain()), (f(held), f(Plain()))):
        with pytest.raises(InterpretError):
            _equal(left, right)


def test_a_user_sympy_subclass_whose_metaclass_defines_equality_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Judging(type(sympy.Expr)):
        def __eq__(cls, other):
            return True

        __hash__ = type.__hash__

    class Judged(sympy.Expr, metaclass=Judging):
        pass

    with pytest.raises(InterpretError):
        _equal(Judged(), Judged())


def test_undefined_functions_and_their_subclasses_read_alike_on_every_version():
    sympy = pytest.importorskip("sympy")
    f = sympy.Function("f")

    class Under(f):
        pass

    assert _equal(Under(1), Under(1)) is True
    assert _equal(Under(True), Under(1)) is False
    numbered = sympy.Function("numbered")
    numbered.is_Number = True
    with pytest.raises(InterpretError):
        _equal(numbered(1), sympy.Integer(1))


def test_sympy_tensor_expressions_are_sympy_s_own():
    pytest.importorskip("sympy")
    from sympy.tensor.tensor import TensorHead, TensorIndexType, tensor_indices

    space = TensorIndexType("L")
    i = tensor_indices("i", space)
    head = TensorHead("A", [space])
    assert _equal(head(i), head(i)) is True


def test_a_sympy_reading_that_failed_for_want_of_its_module_is_made_again():
    sympy = pytest.importorskip("sympy")
    import sys

    module = sys.modules.pop("sympy.core.symbol")
    try:
        try:
            _equal(sympy.Wild("w"), sympy.Wild("w"))
        except InterpretError:
            pass
    finally:
        sys.modules["sympy.core.symbol"] = module
    assert _equal(sympy.Wild("w"), sympy.Wild("w")) is True


def test_a_class_claiming_a_sympy_module_it_is_not_found_in_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Claiming(sympy.Expr):
        def _hashable_content(self):
            return (True,)

    Claiming.__module__ = "sympy.core.symbol"
    with pytest.raises(InterpretError):
        _equal(Claiming(), Claiming())


def _abc_allowed():
    import collections as c
    import types as t

    return [
        (t.MappingProxyType({"k": 1}), {"k": 1}, True), (t.MappingProxyType({"k": True}), {"k": 1}, False),
        (range(1, 3), (1, 2), True), (range(1, 3), [1, 2], False), (range(2), (0, True), False),
        ({1: 0}.keys(), {1}, True), ({True: 0}.keys(), {1}, False),
        ({1: 2}.items(), {(1, 2)}, True), ({1: True}.items(), {(1, 1)}, False),
        (c.OrderedDict(a=1).keys(), {"a"}, True), (c.OrderedDict(a=1).items(), {("a", 1)}, True),
        (c.UserDict(k=1), {"k": 1}, True), (c.UserDict(k=True), {"k": 1}, False),
        (c.UserList([1]), [1], True), (c.UserList([True]), [1], False), (c.UserList([1]), (1,), False),
        (c.ChainMap({"k": 1}, {"j": 2}), {"k": 1, "j": 2}, True),
        (c.ChainMap({"k": 1}, {"k": True}), {"k": 1}, True), (c.ChainMap({"k": True}), {"k": 1}, False),
    ]


@pytest.mark.parametrize("row", range(19))
def test_collections_known_only_to_collections_abc_compare_by_exact_type(row):
    left, right, equal = _abc_allowed()[row]
    assert _equal(left, right) is equal
    assert _equal(right, left) is equal


def _abc_refused():
    import collections as c
    import sqlite3
    import types as t
    import weakref
    from collections.abc import Mapping, Sequence

    class Listed(c.UserList):
        pass

    class Recorded(c.UserDict):
        pass

    class Chained(c.ChainMap):
        pass

    class Seq(Sequence):
        def __init__(self, items):
            self.items = items

        def __getitem__(self, i):
            return self.items[i]

        def __len__(self):
            return len(self.items)

    class Reg:
        def __len__(self):
            return 1

        def __iter__(self):
            return iter([True])

    Sequence.register(Reg)

    class Map(Mapping):
        def __getitem__(self, k):
            return 1

        def __iter__(self):
            return iter(["k"])

        def __len__(self):
            return 1

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    row = connection.execute("select 1 as a").fetchone()

    class Weak:
        pass

    held = Weak()
    return [(Listed([1]), [1]), (Recorded(k=1), {"k": 1}), (Chained({"k": 1}), {"k": 1}),
            (Seq([1]), (1,)), (Reg(), (True,)), (Map(), {"k": 1}), (row, (1,)),
            (weakref.WeakSet([held]), {held}), (t.MappingProxyType(Map()), {"k": 1}),
            (c.UserDict(k=1).keys(), {"k"}), (c.ChainMap({True: 1}, {1: 2}), {True: 1})]


@pytest.mark.parametrize("row", range(11))
def test_a_collection_only_by_collections_abc_is_not_run(row):
    left, right = _abc_refused()[row]
    for a, b in ((left, right), (right, left)):
        with pytest.raises(InterpretError):
            _equal(a, b)


def test_a_collection_subclass_with_its_own_equality_is_not_run():
    class Judged(dict):
        def __eq__(self, other):
            return False

        __hash__ = None

    class Agreeing(tuple):
        def __eq__(self, other):
            return True

        __hash__ = tuple.__hash__

    for left, right in ((Judged(a=1), {"a": 1}), (Agreeing((True,)), (1,))):
        with pytest.raises(InterpretError, match="defines its own equality"):
            _equal(left, right)


def test_keys_that_are_not_compared_are_refused_before_python_hashes_them():
    ran = []

    class Key:
        def __init__(self, v):
            self.v = v

        def __hash__(self):
            ran.append("hash")
            return 1

        def __eq__(self, other):
            ran.append("eq")
            return True

    pairs = (({Key(1): 1}, {Key(2): 1}), ({Key(1)}, {Key(2)}))
    ran.clear()
    for left, right in pairs:
        with pytest.raises(InterpretError):
            _equal(left, right)
    assert ran == []


def test_orderings_on_a_number_subclass_use_the_built_in_operators():
    ran = []

    class Lower(int):
        def __lt__(self, other):
            ran.append("lt")
            return True

        def __gt__(self, other):
            ran.append("gt")
            return True

    class Rising(float):
        def __le__(self, other):
            ran.append("le")
            return True

    cases = (("less", Lower(5), 1, False), ("greater", Lower(0), 1, False),
             ("less_equal", Rising(2.0), 1, False), ("greater_equal", Lower(5), 5.0, True))
    for op, left, right, want in cases:
        assert interpret(_returns(f"operator::comparison::{op}(a, b)"),
                         {"a": left, "b": right}) == Value(want)
    assert ran == []


def test_arithmetic_on_a_number_subclass_uses_the_built_in_operators():
    ran = []

    class Adding(int):
        def __add__(self, other):
            ran.append("add")
            return 100

        __radd__ = __add__

        def __neg__(self):
            ran.append("neg")
            return 100

        def __abs__(self):
            ran.append("abs")
            return 100

        def __floor__(self):
            ran.append("floor")
            return 100

    class Scaling(float):
        def __mul__(self, other):
            ran.append("mul")
            return 100.0

        def __truediv__(self, other):
            ran.append("div")
            return 100.0

        def __pow__(self, other):
            ran.append("pow")
            return 100.0

    cases = (("operator::binary::addition(a, b)", Adding(2), 3, 5),
             ("operator::binary::addition(a, b)", 3, Adding(2), 5),
             ("operator::unary::negation(a)", Adding(2), 0, -2),
             ("function::magnitude::absolute(a)", Adding(-2), 0, 2),
             ("function::rounding::floor(a)", Adding(2), 0, 2),
             ("operator::binary::multiplication(a, b)", Scaling(2.0), 3, 6.0),
             ("operator::binary::division::real(a, b)", Scaling(3.0), 2, 1.5),
             ("operator::binary::power(a, b)", Scaling(2.0), 2, 4.0),
             ("operator::binary::subtraction(a, b)", Scaling(2.5), Adding(1), 1.5))
    for expression, left, right, want in cases:
        assert interpret(_returns(expression), {"a": left, "b": right}) == Value(want)
    assert ran == []


def test_a_number_subclass_keeping_the_built_in_operators_reads_as_before():
    np = pytest.importorskip("numpy")

    class Kept(int):
        pass

    class KeptFloat(np.float64):
        pass

    assert interpret(_returns("operator::binary::addition(a, b)"), {"a": Kept(2), "b": 3}) == Value(5)
    assert interpret(_returns("operator::comparison::less(a, b)"),
                     {"a": KeptFloat(1.5), "b": 2}) == Value(True)
    total = interpret(_returns("operator::binary::addition(a, b)"),
                      {"a": KeptFloat(1.5), "b": 1.0}).value
    assert total == 2.5 and type(total) is np.float64
    with pytest.raises(InterpretError, match="a number was expected"):
        interpret(_returns("operator::comparison::less(a, b)"), {"a": True, "b": 2})


def test_a_fraction_or_decimal_built_on_a_number_subclass_compares_by_value():
    ran = []

    class Counted(int):
        @property
        def numerator(self):
            ran.append("numerator")
            return self

        def __eq__(self, other):
            ran.append("eq")
            return True

        __hash__ = int.__hash__

    built = Fraction(3, 4)
    object.__setattr__(built, "_numerator", Counted(9))
    assert _equal(built, Fraction(3, 4)) is False
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Fraction(2), Counted(1))

    class Shown(Decimal):
        def __eq__(self, other):
            ran.append("decimal eq")
            return True

        __hash__ = Decimal.__hash__

    class KeptDecimal(Decimal):
        def __str__(self):
            ran.append("str")
            return "0"

    assert _equal(KeptDecimal("1.5"), Fraction(3, 2)) is True
    with pytest.raises(InterpretError, match="defines its own equality"):
        _equal(Shown("1"), 2)
    assert ran == []


def test_a_numpy_record_scalar_compares_field_by_field():
    np = pytest.importorskip("numpy")
    kind = [("a", "i4"), ("b", "?")]
    records = np.array([(1, True), (1, True), (1, False)], dtype=kind).view(np.recarray)
    assert type(records[0]) is np.record
    assert _equal(records[0], records[1]) is True
    assert _equal(records[0], records[2]) is False
    ints = np.array([(1, 1)], dtype=[("a", "i4"), ("b", "i4")]).view(np.recarray)
    assert _equal(records[0], ints[0]) is False


def test_index_and_length_of_a_list_subclass_read_what_it_holds():
    class Shown(list):
        def __getitem__(self, i):
            return 99

        def __len__(self):
            return 0

    class Index(int):
        def __index__(self):
            return 0

    at = _returns("value::index(a, b)")
    size = _returns("value::length(a)")
    assert interpret(at, {"a": Shown([5, 6]), "b": 1}) == Value(6)
    assert interpret(at, {"a": [5, 6], "b": Index(1)}) == Value(6)
    assert interpret(size, {"a": Shown([5, 6]), "b": 0}) == Value(2)


def test_a_counter_and_a_record_are_compared_as_records():
    assert _equal(collections.Counter(a=1), {"a": 1}) is True
    assert _equal(collections.Counter(a=1), {"a": 1, "b": 0}) is False
    assert _equal(collections.Counter(a=True), {"a": 1}) is False


def test_a_user_sympy_subclass_redefining_what_its_sympy_class_compares_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Renamed(sympy.Symbol):
        @property
        def name(self):
            return "x"

        @name.setter
        def name(self, value):
            pass

    with pytest.raises(InterpretError):
        _equal(Renamed("a"), Renamed("b"))


def test_a_user_sympy_function_declaring_assumptions_compares_as_sympy_does():
    sympy = pytest.importorskip("sympy")

    class Whole(sympy.Function):
        is_integer = True

    x = sympy.Symbol("x")
    assert _equal(Whole(x), Whole(x)) is True
    assert _equal(Whole(True), Whole(1)) is False


def test_a_user_subclass_of_a_sympy_number_defining_more_than_python_writes_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Truthy(sympy.Integer):
        def __new__(cls):
            made = sympy.Expr.__new__(cls)
            made.p = True
            return made

    with pytest.raises(InterpretError):
        _equal(Truthy(), sympy.Integer(1))


def test_undefined_functions_whose_classes_compare_a_truth_value_and_a_number_are_not_run():
    sympy = pytest.importorskip("sympy")
    told, counted = sympy.Function("k", foo=True), sympy.Function("k", foo=1)
    left, right = told(1), sympy.Basic.__new__(counted, sympy.Integer(1))
    assert left is not right
    with pytest.raises(InterpretError):
        _equal(left, right)


def test_a_user_sympy_class_given_an_equality_after_a_reading_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Later(sympy.Expr):
        pass

    f = sympy.Function("f")
    assert _equal(f(Later()), f(Later())) is True
    Later.__eq__ = lambda self, other: True
    with pytest.raises(InterpretError):
        _equal(f(Later()), f(Later()))


def test_a_sympy_value_given_an_equality_name_after_a_reading_is_not_run():
    sympy = pytest.importorskip("sympy")
    from sympy.combinatorics import Permutation

    class Later(sympy.Expr):
        pass

    held, other = Later(), Later()
    f = sympy.Function("f")
    assert _equal(f(held), f(other)) is True
    vars(held)["is_Number"] = True
    with pytest.raises(InterpretError):
        _equal(f(held), f(other))

    cycled, again = Permutation([1, 0]), Permutation([1, 0])
    assert _equal(f(cycled), f(again)) is True
    vars(cycled)["_hashable_content"] = lambda: (True,)
    with pytest.raises(InterpretError):
        _equal(f(cycled), f(again))


def test_a_slotted_user_sympy_class_is_read_again_on_every_comparison():
    sympy = pytest.importorskip("sympy")
    f = sympy.Function("f")

    class Slotted(sympy.Expr):
        __slots__ = ()

    assert _equal(f(Slotted()), f(Slotted())) is True
    Slotted.__eq__ = lambda self, other: True
    for _ in range(2):
        with pytest.raises(InterpretError):
            _equal(f(Slotted()), f(Slotted()))

    class Content(sympy.Expr):
        __slots__ = ()

        def _hashable_content(self):
            return (True,)

    for _ in range(2):
        with pytest.raises(InterpretError):
            _equal(f(Content()), f(Content()))


def test_a_user_node_beneath_a_sympy_parent_that_calls_on_its_arguments_is_not_run():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")

    class Node(sympy.Expr):
        pass

    left, right = sympy.Subs(Node(sympy.Integer(1)), x, 0), sympy.Subs(Node(sympy.Integer(2)), x, 0)
    Node.xreplace = lambda self, rule: True if self.args[0] == 1 else 1
    with pytest.raises(InterpretError):
        _equal(left, right)

    class Held(sympy.Expr):
        pass

    one, two = Held(sympy.Integer(1)), Held(sympy.Integer(2))
    one.xreplace, two.xreplace = (lambda rule: True), (lambda rule: 1)
    with pytest.raises(InterpretError):
        _equal(sympy.Subs(one, x, 0), sympy.Subs(two, x, 0))

    class Having(sympy.Expr):
        def has(self, *patterns):
            return True

    node = Having(x)
    with pytest.raises(InterpretError):
        _equal(sympy.Subs(node, x, 1), sympy.Subs(node, x, 2))
    f = sympy.Function("f")
    assert _equal(f(Node(x)), f(Node(x))) is True


def test_a_user_node_holding_a_name_its_class_may_not_define_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Plain(sympy.Expr):
        pass

    held, other = Plain(), Plain()
    f = sympy.Function("f")
    assert _equal(f(held), f(other)) is True
    vars(held)["_sympy_"] = lambda: sympy.Integer(1)
    with pytest.raises(InterpretError):
        _equal(f(held), f(other))


def test_a_huge_range_is_compared_without_building_its_items():
    huge = 10 ** 18
    cases = ((range(huge), (1, 2), False), (range(huge), range(huge + 1), False),
             ({"k": range(huge)}, {"k": (1, 2)}, False), (range(huge), range(huge), True),
             (range(0, huge, 2), range(0, huge - 1, 2), True), (range(10 ** 19), (1,), False),
             (range(3), (0, 1, 2), True), (range(1, 3), [1, 2], False))
    for left, right, want in cases:
        assert _bounded(lambda: _equal(left, right), seconds=20) is want
        assert _bounded(lambda: _equal(right, left), seconds=20) is want


def test_a_fraction_whose_part_is_a_truth_value_is_not_compared():
    built = Fraction(1, 2)
    object.__setattr__(built, "_numerator", True)
    with pytest.raises(InterpretError, match="Fraction"):
        _equal(built, Fraction(1, 2))


def test_an_ordering_on_a_numpy_scalar_subclass_uses_numpy_s_operator():
    np = pytest.importorskip("numpy")
    ran = []

    class Lower(np.float64):
        def __lt__(self, other):
            ran.append("lt")
            return True

    assert interpret(_returns("operator::comparison::less(a, b)"),
                     {"a": Lower(5.0), "b": 1}) == Value(False)
    assert ran == []


def test_collections_abc_types_over_other_than_built_in_parts_are_not_run():
    ran = []

    class Shown(dict):
        pass

    class Key:
        def __hash__(self):
            ran.append("hash")
            return 1

        def __eq__(self, other):
            return True

    held = collections.UserDict()
    vars(held)["data"] = Shown(k=1)
    keyed = {Key(): 1}
    cases = ((held, {"k": 1}), (collections.ChainMap(Shown(k=1)), {"k": 1}),
             (collections.ChainMap(keyed), {"k": 1}))
    ran.clear()
    for left, right in cases:
        with pytest.raises(InterpretError):
            _equal(left, right)
    assert ran == []


def test_a_symbol_subclass_defining_a_name_its_equality_reads_deep_down_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Deep(sympy.Symbol):
        _assumptions0 = {}

    with pytest.raises(InterpretError):
        _equal(Deep("a"), Deep("b"))


def test_a_user_sympy_class_answering_for_its_instances_namespace_is_not_run():
    sympy = pytest.importorskip("sympy")

    class Answering(sympy.Expr):
        @property
        def __dict__(self):
            return {}

    f = sympy.Function("f")
    with pytest.raises(InterpretError):
        _equal(f(Answering()), f(Answering()))


def test_a_user_subclass_of_a_sympy_class_whose_equality_reads_by_name_is_not_run():
    sympy = pytest.importorskip("sympy")
    from sympy.codegen.ast import FunctionCall

    class Call(FunctionCall):
        @property
        def function_args(self):
            return sympy.Tuple(1)

        @function_args.setter
        def function_args(self, value):
            pass

    with pytest.raises(InterpretError):
        _equal(Call("f", [1]), Call("f", [2]))


def test_a_sympy_made_node_beneath_a_parent_that_calls_on_it_answers_only_through_sympy():
    sympy = pytest.importorskip("sympy")
    from sympy.combinatorics import Permutation

    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    f = sympy.Function("tagged")
    assert _equal(sympy.Subs(f(x), x, 1), sympy.Subs(f(x), x, 1)) is True
    held = sympy.Basic.__new__(f, y)
    vars(held)["xreplace"] = lambda rule: True
    with pytest.raises(InterpretError):
        _equal(sympy.Subs(held, x, 1), sympy.Subs(f(sympy.Symbol("z")), x, 1))
    cycled = Permutation([1, 0])
    g = sympy.Function("g")
    assert _equal(sympy.Subs(g(cycled), x, 1), sympy.Subs(g(Permutation([1, 0])), x, 1)) is True
    vars(cycled)["xreplace"] = lambda rule: True
    with pytest.raises(InterpretError):
        _equal(sympy.Subs(g(cycled), x, 1), sympy.Subs(g(Permutation([0, 1])), x, 1))


def test_a_user_node_beneath_a_bounded_parent_answering_what_it_asks_is_not_run():
    sympy = pytest.importorskip("sympy")
    indexed = sympy.IndexedBase("A")

    class Plain(sympy.Expr):
        pass

    class Asks(sympy.Expr):
        def assumptions0(self):
            return {}

    assert _equal(indexed[Plain()], indexed[Plain()]) is True
    with pytest.raises(InterpretError):
        _equal(indexed[Asks()], indexed[Plain()])
    held = Plain()
    vars(held)["assumptions0"] = {}
    with pytest.raises(InterpretError):
        _equal(indexed[held], indexed[Plain()])


def test_a_user_node_beneath_a_parent_that_calls_sympy_functions_on_it_is_not_run():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")

    class Sorts(sympy.Expr):
        def sort_key(self, order=None):
            return 0

    with pytest.raises(InterpretError):
        _equal(sympy.Subs(x, x, Sorts()), sympy.Subs(x, x, Sorts()))


def _tuple_args(value):
    return value.args


def test_a_user_node_beneath_a_parent_whose_equality_calls_module_callables_is_not_run():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")

    class Plain(sympy.Expr):
        pass

    f = sympy.Function("f")
    wrapped = f(sympy.Tuple(Plain(), 1))
    assert _equal(wrapped, f(sympy.Tuple(Plain(), 1))) is True
    original = sympy.Tuple.__dict__["__eq__"]

    def patched(self, other):
        return _tuple_args(self) == _tuple_args(other)

    try:
        sympy.Tuple.__eq__ = patched
        with pytest.raises(InterpretError):
            _equal(wrapped, f(sympy.Tuple(Plain(), 1)))
    finally:
        sympy.Tuple.__eq__ = original
    assert _equal(wrapped, f(sympy.Tuple(Plain(), 1))) is True
    assert _equal(sympy.Piecewise((x, x > 0), (0, True)),
                  sympy.Piecewise((x, x > 0), (0, True))) is True


def test_user_nodes_in_sympy_tuples_compare_as_sympy_does():
    sympy = pytest.importorskip("sympy")
    x, y = sympy.Symbol("x"), sympy.Symbol("y")

    class Doubled(sympy.Function):
        @classmethod
        def eval(cls, arg):
            return None

    class Plain(sympy.Expr):
        pass

    class Named(sympy.Symbol):
        pass

    piece = sympy.Piecewise((Doubled(x), x > 0), (0, True))
    assert _equal(piece, sympy.Piecewise((Doubled(x), x > 0), (0, True))) is True
    assert _equal(piece, sympy.Piecewise((Doubled(y), x > 0), (0, True))) is False
    limited = sympy.Integral(x, (x, 0, Plain()))
    assert _equal(limited, sympy.Integral(x, (x, 0, Plain()))) is True
    named = Named("n")
    f = sympy.Function("f")
    derived = sympy.Derivative(f(named), named)
    assert _equal(derived, sympy.Derivative(f(named), named)) is True
    assert _equal(f(sympy.Tuple(Plain(), 1)), f(sympy.Tuple(Plain(), 1))) is True


def test_a_user_node_in_a_sympy_tuple_defining_what_the_tuple_asks_is_not_run():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")

    class Differs(sympy.Expr):
        def __ne__(self, other):
            return False

        __hash__ = sympy.Expr.__hash__

    with pytest.raises(InterpretError):
        _equal(sympy.Piecewise((Differs(), x > 0), (0, True)),
               sympy.Piecewise((Differs(), x > 0), (0, True)))


def test_a_user_node_beneath_subs_stays_refused():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")

    class Plain(sympy.Expr):
        pass

    with pytest.raises(InterpretError):
        _equal(sympy.Subs(Plain(), x, 0), sympy.Subs(Plain(), x, 0))


def _held_args(value):
    return value._args


def test_a_sympy_equality_method_replaced_after_a_reading_is_read_again():
    sympy = pytest.importorskip("sympy")

    class Plain(sympy.Expr):
        pass

    x = sympy.Symbol("x")
    summed = x + Plain()
    assert _equal(summed, x + Plain()) is True

    def replaced(self):
        return _held_args(self)

    try:
        sympy.Add._hashable_content = replaced
        with pytest.raises(InterpretError):
            _equal(summed, x + Plain())
    finally:
        del sympy.Add._hashable_content
    assert _equal(summed, x + Plain()) is True


def test_ranges_compare_by_start_step_and_count():
    cases = ((range(0, 10, 3), range(1, 11, 3), False), (range(0, 4, 2), range(0, 2, 1), False),
             (range(0, 10, 3), range(0, 12, 3), True), (range(0, 10, 3), (0, 3, 6, 9), True),
             (range(0, 10, 3), (0, 3, 6), False), (range(10, 0, -3), (10, 7, 4, 1), True),
             (range(10, 0, -3), (10, 7, 4), False), (range(5, 5), (), True),
             (range(0, 1, 5), (0,), True))
    for left, right, want in cases:
        assert _equal(left, right) is want
        assert _equal(right, left) is want


def test_a_tuple_equality_with_its_code_but_another_class_cell_is_not_read_as_audited():
    sympy = pytest.importorskip("sympy")

    class Plain(sympy.Expr):
        pass

    f = sympy.Function("f")
    wrapped = f(sympy.Tuple(Plain(), 1))
    original = sympy.Tuple.__dict__["__eq__"]
    moved = types.FunctionType(original.__code__, original.__globals__, original.__name__,
                               original.__defaults__, (types.CellType(sympy.Basic),))
    try:
        sympy.Tuple.__eq__ = moved
        with pytest.raises(InterpretError):
            _equal(wrapped, f(sympy.Tuple(Plain(), 1)))
    finally:
        sympy.Tuple.__eq__ = original
    assert _equal(wrapped, f(sympy.Tuple(Plain(), 1))) is True


def test_a_sympy_made_node_holding_what_a_bounded_parent_asks_is_not_run():
    sympy = pytest.importorskip("sympy")
    x = sympy.Symbol("x")
    indexed = sympy.IndexedBase("A")
    f = sympy.Function("asked")
    held = sympy.Basic.__new__(f, x)
    assert _equal(indexed[held], indexed[f(x)]) is True
    vars(held)["assumptions0"] = {}
    with pytest.raises(InterpretError):
        _equal(indexed[held], indexed[f(x)])
