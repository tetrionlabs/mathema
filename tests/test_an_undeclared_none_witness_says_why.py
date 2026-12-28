# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A value claim that compares f's None with None fails where f's return
type does not declare the absence: that None is no value. The witness of
such a failure says so. Printed as two equal sides (`None vs None`) it
reads as a comparison that failed on equal values, so the counterexample
carries the reason instead: f returned None from present inputs, and
its return type does not declare it.

Claims of this shape are decided on the brute-force route, at the
claim's own call (a ground claim) or at every member of a finite set.
A return type that declares the absence makes the same claims hold.
"""
from __future__ import annotations

from typing import Optional

import pytest

from mathema.claims import check_conjectures, claim


def number_undeclared(literal, k, how):
    if not isinstance(literal, int):
        return None
    return literal + k


def number_declared(literal, k, how) -> Optional[int]:
    if not isinstance(literal, int):
        return None
    return literal + k


_LAWS = [
    'f("text", 1, "add") == None',
    'for k in {1, 2}, f("text", k, "add") == None',
]

#: claims that state no None, each with how its witness opens: the
#: claim's own calls for a ground claim, the point run for a claim over
#: a set
_POINTS = [('f("text", 1, "add") == f("text", 2, "add")',
            "f('text', 1, 'add'), f('text', 2, 'add'): "),
           ('for literal in {"text"}, f(literal, 1, "add") == '
            'f(literal, 2, "add")', "literal = 'text'")]


@pytest.mark.parametrize("law, point", _POINTS)
def test_the_witness_of_an_undeclared_none_names_the_absence(law, point):
    (p,) = check_conjectures(number_undeclared, [claim(law)])
    assert p.verdict == "falsified", (p.verdict, p.note)
    cx = p.counterexample or ""
    assert "None vs None" not in cx, cx
    assert "f returned None from present inputs" in cx, cx
    assert "does not declare it" in cx, cx
    assert cx.startswith(point), cx


@pytest.mark.parametrize("law", _LAWS)
def test_a_declared_none_makes_the_same_claim_hold(law):
    (p,) = check_conjectures(number_declared, [claim(law)])
    assert p.verdict in ("proven", "holds"), (p.verdict, p.counterexample)


def test_a_none_against_a_value_still_shows_both_sides():
    (p,) = check_conjectures(number_undeclared,
                             [claim('f("text", 1, "add") == 3')])
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "None vs 3" in (p.counterexample or ""), p.counterexample
