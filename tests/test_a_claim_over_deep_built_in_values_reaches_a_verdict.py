# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Two lists, tuples or dicts the code returned are compared by mathema
itself, slot by slot with its own stack, so a claim over values nested
past Python's recursion limit reaches a verdict: equal values prove it,
a differing leaf falsifies it with a witness. The comparison answers as
Python's `==` answers at any shallow depth."""
from __future__ import annotations

import math

import pytest

from mathema._walk import equal
from mathema.conjecture import check_conjectures, claim


def nest_dicts(n: int) -> dict:
    value: object = 1.5
    for _ in range(n):
        value = {"k": value}
    return value  # type: ignore[return-value]


def nest_dicts_ending_in_n(n: int) -> dict:
    value: object = n % 2
    for _ in range(n):
        value = {"k": value}
    return value  # type: ignore[return-value]


@pytest.mark.parametrize("depth", [2_000, 12_000])
def test_two_deep_dicts_that_agree_prove_the_claim(depth):
    (row,) = check_conjectures(nest_dicts, [
        claim(f"for n in {{{depth}}}, f(n) == f(n)")])
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("depth", [2_000, 12_000])
def test_a_differing_leaf_at_the_bottom_falsifies_with_a_witness(depth):
    (row,) = check_conjectures(nest_dicts_ending_in_n, [
        claim(f"for n in {{{depth}, {depth + 1}}}, "
              f"f(n) == f({depth})")])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.counterexample is not None


def deep(leaf, depth: int, kind=list):
    value = leaf
    for _ in range(depth):
        value = kind([value]) if kind is not dict else {"k": value}
    return value


@pytest.mark.parametrize("kind", [list, tuple, dict])
def test_deep_built_in_values_compare_without_recursion(kind):
    assert equal(deep(1, 50_000, kind), deep(1.0, 50_000, kind)) is True
    assert equal(deep(1, 50_000, kind), deep(2, 50_000, kind)) is False
    assert equal(deep(1, 50_000, kind), deep(1, 49_999, kind)) is False


NAN = math.nan


class Always:
    def __eq__(self, other):
        return True

    __hash__ = object.__hash__

    def __repr__(self):
        return "Always()"


SHALLOW = [
    0, 1, 1.0, True, -0.0, NAN, float("nan"), None, "a", (1 + 0j),
    [], (), {}, [1], [1.0], (1,), [NAN], [float("nan")], [[1, 2], [3]],
    [[1, 2], (3,)], {"a": 1, "b": [2]}, {"b": [2], "a": 1}, {"a": 1},
    {"a": 1.0, "b": [2.0]}, {1: "x"}, {1.0: "x"}, {True: "x"},
    [Always()], Always(), [1, Always()], {"a": Always()}, {1, 2}, {1, 2.0},
    frozenset({1}), [{"a": [1, (2, 3)]}], [{"a": [1, (2, 3.0)]}],
    [{"a": [1, [2, 3]]}],
]


def python_says(a, b):
    try:
        return ("value", bool(a == b))
    except Exception as exc:
        return ("raises", type(exc).__name__)


def mathema_says(a, b):
    try:
        return ("value", equal(a, b))
    except Exception as exc:
        return ("raises", type(exc).__name__)


@pytest.mark.parametrize("a", SHALLOW, ids=repr)
def test_a_shallow_comparison_answers_as_python_does(a):
    for b in SHALLOW + [a]:
        assert mathema_says(a, b) == python_says(a, b), (a, b)


def test_the_same_nan_inside_a_container_is_equal_as_python_reads_it():
    shared = [NAN]
    assert equal(shared, shared) is True
    assert equal([NAN], [NAN]) is True
    assert equal([float("nan")], [float("nan")]) is False


def test_an_array_inside_a_list_answers_as_python_does():
    np = pytest.importorskip("numpy")
    one, two = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    assert mathema_says([one], [two]) == python_says([one], [two])
    assert equal([one], [one]) is True
    assert equal(np.array([3.0]), np.array([3.0])) is True


class EndlessEquality:
    """A value whose own `==` asks itself again, without end."""

    def __eq__(self, other):
        return self == other

    __hash__ = object.__hash__


def returns_endless_equality(n: int) -> list:
    return [EndlessEquality()]


def test_a_recursion_in_the_codes_own_equality_is_the_codes_raise():
    # the comparison reaches the code's own `__eq__`, whose RecursionError
    # leaves the check as the code raised it: the innermost frame is the
    # code's, not mathema's
    with pytest.raises(RecursionError) as raised:
        check_conjectures(returns_endless_equality, [
            claim("for n in {1}, f(n) == f(n)")])
    innermost = raised.traceback[-1]
    assert innermost.name == "__eq__"
    assert innermost.path.name == (
        "test_a_claim_over_deep_built_in_values_reaches_a_verdict.py")


def depth_of(xs: list) -> int:
    depth = 0
    while isinstance(xs, list) and xs:
        xs = xs[0]
        depth += 1
    return depth


def test_a_witness_too_deep_to_print_is_summarised_and_its_record_writes():
    import json

    import yaml

    from mathema.records import claim_row
    from mathema.spec import dump_yaml
    witness: list = [1.5]
    for _ in range(1_500):
        witness = [witness]
    cj = claim("for xs in R, f(xs) <= 3", route="probe")
    cj.pins = [{"args": [witness]}]
    (row,) = check_conjectures(depth_of, [cj])
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "<list nested 1501 levels deep>" in str(row.counterexample)
    (entry,) = row.meta["mathema.counterexample_args"]
    assert entry["mathema.encoded"] == "nodes"
    record = {**claim_row(row), "meta": row.meta}
    assert yaml.safe_load(dump_yaml(record))["meta"][
        "mathema.counterexample_args"] == [entry]
    json.dumps(record, default=str)


class Boom:
    """A value whose own `==` raises."""

    def __eq__(self, other):
        raise ValueError("boom")

    __hash__ = object.__hash__

    def __repr__(self):
        return "Boom()"


def test_tuples_of_different_lengths_compare_their_shared_elements_first():
    # Python's tuple `==` compares elements up to the shorter length
    # before it reads the lengths, so an element that raises is reached
    short, longer = (Boom(),), (Boom(), 2)
    with pytest.raises(ValueError):
        short == longer  # noqa: B015
    with pytest.raises(ValueError):
        equal(deep(short, 60_000), deep(longer, 60_000))
    assert equal(deep((1,), 60_000), deep((1, 2), 60_000)) is False
    assert equal(deep((1,), 60_000), deep((2, 2), 60_000)) is False


def test_lists_and_dicts_of_different_lengths_are_unequal_at_once():
    # a list or dict `==` reads the lengths first
    assert equal(deep([Boom()], 60_000), deep([Boom(), 2], 60_000)) is False
    assert equal(deep({"a": Boom()}, 60_000),
                 deep({"a": Boom(), "b": 2}, 60_000)) is False


#: deep enough that Python's own `==` reaches its recursion limit on
#: every supported version, so the comparison is mathema's own walk
WALKED = 50_000


@pytest.fixture(scope="module")
def chains():
    """Two separate chains, WALKED deep, per kind of container, each
    with its bottom slot open: `(top, set_bottom)`."""
    built = {}
    for kind in (list, tuple, dict):
        pair = []
        for _ in range(2):
            if kind is tuple:
                cell: list = [None]
                value: object = (cell,)
                for _ in range(WALKED - 2):
                    value = (value,)
                pair.append((value, cell.__setitem__))
            elif kind is list:
                cell = [None]
                value = cell
                for _ in range(WALKED - 1):
                    value = [value]
                pair.append((value, cell.__setitem__))
            else:
                slot: dict = {"k": None}
                value = slot
                for _ in range(WALKED - 1):
                    value = {"k": value}
                pair.append((value, lambda _i, v, s=slot: s.update(k=v)))
        built[kind] = pair
    return built


@pytest.mark.parametrize("kind", [list, tuple, dict], ids=lambda k: k.__name__)
def test_each_pinned_pair_compares_as_python_does_when_walked(
        kind, chains, monkeypatch):
    from mathema import _walk
    walked = []
    real = _walk._walked_equal

    def counted(x, y):
        walked.append(1)
        return real(x, y)
    monkeypatch.setattr(_walk, "_walked_equal", counted)
    (top_a, put_a), (top_b, put_b) = chains[kind]
    wrapped = (lambda v: [[v]]) if kind is list else (
        (lambda v: (([v],),)) if kind is tuple else
        (lambda v: {"k": {"k": v}}))
    pairs = [(x, y) for x in SHALLOW for y in SHALLOW]
    for x, y in pairs:
        put_a(0, x)
        put_b(0, y)
        assert mathema_says(top_a, top_b) == python_says(
            wrapped(x), wrapped(y)), (kind, x, y)
    # Python's own `==` gave way on every pair, so the walk answered
    assert len(walked) == len(pairs)


def holding_itself(build):
    value: list = []
    value.extend(build(value))
    return value


@pytest.mark.parametrize("left, right, same", [
    (lambda v: [v, v], lambda v: [v, v], True),
    (lambda v: [[v], 1], lambda v: [[v], 1], True),
    (lambda v: [[v], 1], lambda v: [[v], 2], False),
    (lambda v: [v], lambda v: [v], True),
    (lambda v: [[[v]], [v]], lambda v: [[[v]], [v]], True),
], ids=["two branches", "branch through a chain", "differing leaf",
        "one element", "branches of different lengths"])
def test_two_values_holding_themselves_are_compared_to_an_answer(
        left, right, same):
    from mathema._timeout import _with_timeout
    a, b = holding_itself(left), holding_itself(right)
    assert _with_timeout(lambda: equal(a, b), 5) is same
