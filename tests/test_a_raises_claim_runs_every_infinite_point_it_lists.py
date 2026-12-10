# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `raises(...)` claim is run at every infinite point its domain lists:
a member of a finite set (`{-inf, -1}`) or a closed end it writes
(`[-oo, -1]`). The draws stand a finite reach in for an infinity, so the
listed point is called as itself. A call there that raises another
exception, or returns, falsifies the claim with that point as the
witness; a call that raises the claimed exception leaves the claim to
its ordinary reading."""
import math
from typing import Annotated

import pytest

from mathema.authoring import enforce_structure
from mathema.conjecture import check_conjectures, claim
from mathema.types import Finite


@enforce_structure()
def negative_raises_key(x: Annotated[float, Finite], y):
    if x < 0:
        raise KeyError("negative")
    return x


def negative_raises_key_guarded(x: float, y):
    if not math.isfinite(x):
        raise ValueError("x must be finite")
    if x < 0:
        raise KeyError("negative")
    return x


def negative_raises_key_unless_infinite(x: float, y):
    if x < 0 and math.isfinite(x):
        raise KeyError("negative")
    return x


def negative_raises_key_everywhere(x: float, y):
    if x < 0:
        raise KeyError("negative")
    return x


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("fn", [negative_raises_key,
                                negative_raises_key_guarded],
                         ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("text", [
    "for x in {-inf, -1}, raises(f(x, 1), KeyError)",
    "for x in [-oo, -1], raises(f(x, 1), KeyError)",
])
def test_a_guard_raising_another_exception_at_a_listed_point_falsifies(
        fn, text):
    p = _row(fn, text)
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "x = -inf" in (p.counterexample or ""), p.counterexample
    assert "ValueError" in (p.counterexample or ""), p.counterexample
    assert "KeyError" in (p.counterexample or ""), p.counterexample


def test_a_call_returning_at_a_listed_point_falsifies():
    p = _row(negative_raises_key_unless_infinite,
             "for x in {-inf, -1}, raises(f(x, 1), KeyError)")
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "x = -inf" in (p.counterexample or ""), p.counterexample
    assert "returned" in (p.counterexample or ""), p.counterexample


def test_the_claimed_exception_at_a_listed_point_is_not_falsified():
    p = _row(negative_raises_key_everywhere,
             "for x in {-inf, -1}, raises(f(x, 1), KeyError)")
    assert p.verdict in ("proven", "holds"), \
        (p.verdict, p.route, p.counterexample, p.note)


@pytest.mark.parametrize("fn", [negative_raises_key,
                                negative_raises_key_guarded],
                         ids=lambda fn: fn.__name__)
def test_an_open_end_names_no_point(fn):
    p = _row(fn, "for x in (-oo, -1], raises(f(x, 1), KeyError)")
    assert p.verdict in ("proven", "holds"), \
        (p.verdict, p.route, p.counterexample, p.note)
