# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim that fills a sequence parameter with a literal (`f([1.0])
== 3`) is checked at the one point that literal names, and a note that
names the point names the literal: `xs = [1.0]`, never an empty point
or a call with no arguments."""
import pytest

from mathema.conjecture import check_conjectures, claim

np = pytest.importorskip("numpy")


def _spin():
    i = 0
    while i < 3:
        i += 1


def root_two_squared_plus(xs: list) -> float:
    _spin()
    return float(np.sqrt(2.0) ** 2) + len(xs)


def test_the_note_names_the_literal_the_point_is():
    (p,) = check_conjectures(root_two_squared_plus, [claim("f([1.0]) == 3")])
    assert p.verdict == "unknown", (p.verdict, p.route, p.note)
    assert "at xs = [1.0]" in (p.note or ""), p.note
    assert "root_two_squared_plus()" not in (p.note or ""), p.note


def total_plus(xs: list, k: int) -> int:
    i = 0
    while i < 1:
        i += 1
    return k + sum(xs)


def test_a_falsified_call_with_variables_names_its_literal_argument():
    (p,) = check_conjectures(total_plus, [claim("for k in {1, 2}, f([1, 2], k) == k + 4")])
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "xs = [1, 2]" in (p.counterexample or ""), p.counterexample
    assert "k = 1" in (p.counterexample or ""), p.counterexample
