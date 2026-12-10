# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An annotation written as text is read without evaluating it, and
reads `A | B` as the union of A and B and `tuple[T, ...]` as a tuple of
T, so a `Decimal` parameter written either way still sets the context
flags when it is divided."""
from __future__ import annotations

import typing  # noqa: F401
from decimal import Decimal

import pytest

from mathema._examine import examine


def f_union(d: Decimal | None):
    return d / 3


def f_tuple_ell(t: tuple[Decimal, ...]):
    return t[0] / 3


def k_opt_param(d: "Decimal | None"):
    return d / 3


def k_tuple_param(t: "tuple[Decimal, ...]"):
    return t[0] / 3


@pytest.mark.parametrize("name", ["f_union", "f_tuple_ell", "k_opt_param",
                                  "k_tuple_param"])
def test_a_union_or_ellipsis_tuple_of_decimal_sets_the_flags(name):
    e = examine(globals()[name])
    assert any("context flags" in s.text for s in e.writes), (name, e)
