# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`f(x) is None` and `None == f(x)` are two more spellings of the claim
`f(x) == None`: the same statement, the same parts, the same verdict.
The fold reads only a relation of the claim itself, so `is None` inside
a string or a call's argument is left as written, and `is not None` is
not a spelling of this claim.
"""
from __future__ import annotations

import pytest

from mathema.conjecture import InvalidConjecture, check_conjectures, claim


def none_plain(x):
    return None


def zero(x: float) -> float:
    return 0.0


def echo(s):
    return s


_SPELLINGS = [
    ("f(1) is None", "f(1) == None"),
    ("None == f(1)", "f(1) == None"),
    ("for x in {0, 1}, f(x) is None", "for x in {0, 1}, f(x) == None"),
    ("for x in [0, 1], None == f(x)", "for x in [0, 1], f(x) == None"),
]


@pytest.mark.parametrize("written, canonical", _SPELLINGS)
def test_each_spelling_is_the_same_claim(written, canonical):
    a, b = claim(written), claim(canonical)
    assert (a.lhs, a.relation, a.rhs) == (b.lhs, b.relation, b.rhs)
    assert a.name == b.name, (a.name, b.name)


@pytest.mark.parametrize("written, canonical", _SPELLINGS)
@pytest.mark.parametrize("fn", [none_plain, zero])
def test_each_spelling_gets_the_same_verdict(fn, written, canonical):
    (a,) = check_conjectures(fn, [claim(written)], float_companions=False)
    (b,) = check_conjectures(fn, [claim(canonical)], float_companions=False)
    assert a.verdict == b.verdict, (a.verdict, b.verdict)
    assert a.verdict == ("falsified" if fn is zero else a.verdict)
    if fn is none_plain:
        assert a.verdict in ("proven", "holds"), a.verdict


def test_is_none_inside_a_string_is_left_as_written():
    cj = claim('f("a is None") == "a is None"')
    assert cj.lhs == 'f("a is None")', cj.lhs
    assert cj.rhs == '"a is None"', cj.rhs


def test_is_not_none_is_not_this_claim():
    with pytest.raises(InvalidConjecture):
        claim("f(1) is not None")
