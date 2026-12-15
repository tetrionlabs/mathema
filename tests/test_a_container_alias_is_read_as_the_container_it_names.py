# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A parameter annotated with an alias (`IntList = list[int]`) is read
as the type the alias names, so `IntList`, `FloatList`, `RealSequence`
and `NumberSequence` are sequences, never the scalar word their name
starts with. A class that subclasses a container (`class PointSet(set)`)
is a sequence too; a named tuple is a record, not a sequence. A name
that cannot be resolved and only holds a container or scalar word in it
(`intlist`, `settings`) states no kind by its text, and the body's use
decides.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import pytest

from mathema.analysis import annotation_kind, effective_facts
from mathema.conjecture import check_conjectures, claim

IntList = list[int]
FloatList = list[float]
RealSequence = list[float]
NumberSequence = tuple[float, ...]
SetOfFloats = set[float]
ListOfFloats = list[float]


class PointSet(set):
    pass


class TupleLike(tuple):
    pass


class Point(NamedTuple):
    x: float
    y: float


def count(xs: IntList) -> int:
    return len(xs)


def count_optional(xs: Optional[IntList]) -> int:
    return 0 if xs is None else len(xs)


def total(xs: FloatList) -> float:
    return sum(xs)


def total_r(xs: RealSequence) -> float:
    return sum(xs)


def total_n(xs: NumberSequence) -> float:
    return sum(xs)


def total_s(xs: SetOfFloats) -> float:
    return sum(xs)


def total_l(xs: ListOfFloats) -> float:
    return sum(xs)


def size_p(xs: PointSet) -> int:
    return len(xs)


def size_t(xs: TupleLike) -> int:
    return len(xs)


def norm1(p: Point) -> float:
    return abs(p.x) + abs(p.y)


@pytest.mark.parametrize("fn", [count, count_optional, total, total_r,
                                total_n, total_s, total_l, size_p, size_t])
def test_a_container_alias_or_subclass_is_a_sequence(fn):
    kinds = effective_facts(fn).param_kinds
    assert kinds["xs"] == "sequence", kinds


def test_a_named_tuple_is_not_a_sequence():
    assert effective_facts(norm1).param_kinds["p"] != "sequence"


@pytest.mark.parametrize("text", ["intlist", "floatlist", "realsequence",
                                  "numbersequence", "int_list", "strset",
                                  "boolarray_like"])
def test_an_unresolved_name_starting_with_a_scalar_word_is_no_scalar(text):
    assert annotation_kind(text) not in ("int", "scalar", "string", "bool",
                                         "complex"), text


@pytest.mark.parametrize("text, kind", [
    ("int", "int"), ("int64", "int"), ("integer", "int"), ("float", "scalar"),
    ("float64", "scalar"), ("floating", "scalar"), ("real", "scalar"),
    ("number", "scalar"), ("str", "string"), ("string", "string"),
    ("bool", "bool"),
    ("complex", "complex"), ("complex128", "complex"),
    ("optional[int]", "int"), ("int | none", "int"),
])
def test_a_scalar_named_by_its_type_keeps_its_kind(text, kind):
    assert annotation_kind(text) == kind, text


@pytest.mark.parametrize("law", ["f(xs) >= 0", "f(xs) == len(xs)"])
def test_a_count_over_an_int_list_alias_holds(law):
    (p,) = check_conjectures(count, [claim(law)], float_companions=False)
    assert p.verdict in ("proven", "holds"), (p.verdict, p.counterexample,
                                              p.note)
