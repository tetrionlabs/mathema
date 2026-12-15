# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Each parameter's annotation is resolved on its own: an annotation
that cannot be resolved at run time (a name imported only for type
checking, a name defined nowhere) leaves that one parameter to the
body's use, and an alias on any other parameter (`xs: IntList`) is
still read as the type it names.

`numbers.Integral`, an `Optional[Integral]` and the integer enums
(`IntEnum`, `IntFlag`) are integers.
"""
from __future__ import annotations

from enum import IntEnum, IntFlag
from numbers import Integral
from typing import TYPE_CHECKING, Optional

import pytest

from mathema.analysis import annotation_kind, effective_facts
from mathema.conjecture import check_conjectures, claim

if TYPE_CHECKING:
    from decimal import Context

IntList = list[int]


def count_items(v):
    return len(v)


def n_items_tc(xs: IntList, ctx: Optional[Context] = None) -> int:
    return count_items(xs)


def n_items_missing(xs: IntList, other: NotDefinedAnywhere = None) -> int:  # noqa: F821
    return count_items(xs)


def steps(n: Integral) -> int:
    return len(range(n))


def steps_optional(n: Optional[Integral]) -> int:
    return 0 if n is None else len(range(n))


def steps_enum(n: IntEnum) -> int:
    return n


def steps_flag(n: IntFlag) -> int:
    return n


@pytest.mark.parametrize("fn", [n_items_tc, n_items_missing])
def test_one_unresolvable_annotation_leaves_the_others_resolved(fn):
    assert effective_facts(fn).param_kinds["xs"] == "sequence"


def test_a_claim_over_the_resolved_alias_holds():
    (p,) = check_conjectures(n_items_tc, [claim("f(xs) >= 0")], float_companions=False)
    assert p.verdict in ("proven", "holds"), (p.verdict, p.counterexample)


@pytest.mark.parametrize("fn", [steps, steps_optional, steps_enum, steps_flag])
def test_an_integral_or_int_enum_parameter_is_an_int(fn):
    assert effective_facts(fn).param_kinds["n"] == "int"


def test_a_claim_over_an_integral_holds():
    (p,) = check_conjectures(steps, [claim("f(n) >= 0")])
    assert p.verdict in ("proven", "holds"), (p.verdict, p.counterexample)


@pytest.mark.parametrize("text", ["integral", "numbers.integral",
                                  "optional[integral]", "intenum",
                                  "enum.intenum", "intflag", "enum.intflag"])
def test_the_integral_names_are_int(text):
    assert annotation_kind(text) == "int", text
