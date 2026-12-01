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
    assert p.verdict == "proven", (p.verdict, p.route, p.note)
    assert "(xs = [1.0])" in (p.note or ""), p.note
    assert "root_two_squared_plus()" not in (p.note or ""), p.note
