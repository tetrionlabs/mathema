# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A guard that refuses settles the likeness of what it lets through.

A guard that raises before the body runs leaves only the arguments it
admits, so the parameter's likeness lies among the likenesses it admits:

- `if not isinstance(x, float): raise` admits numbers only;
  `isinstance(x, int)` admits numbers and flags (a bool is an int);
- `if term not in {"1m", ...}: raise` admits values equal to one of the
  strings: text, and `other` (a user's type may define equality with a
  string);
- `@enforce_domain` holding `term` to a set of strings, before it tests
  likeness, tests an iterable that is not text, bytes or a dict member
  by member, so it admits text, a sequence or a mapping of members, and
  `other`;
- `@enforce_domain` holding `x` to an interval tests numbers only and
  lets anything else through, so it entails no likeness.

Figures: six likenesses, log2 6 = 2.585 bits posed. An unenforced
annotation `str` gives text posterior 1/2 and each other likeness 1/10
(`r_declared` 1/2), settling 0.424 bits. A guard admitting a set S keeps
the posterior on S, renormalised.
"""
import math

import pytest
from mathema import enforce_domain
from mathema.scores.clarity.score import score_function

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

CAP = 600


def _entropy(ps):
    total = sum(ps)
    return -sum(p / total * math.log2(p / total) for p in ps if p > 0)


#: the bits a guard admitting text and k other likenesses settles after an
#: unenforced annotation `str`
def _after_str(k):
    return math.log2(6) - _entropy([0.5] + [0.1] * k)


def term_months_guarded(term: str) -> int:
    """The number of months in a deposit term."""
    if term not in {"1m", "3m", "6m", "12m"}:
        raise ValueError(term)
    return int(term[:-1])


@enforce_domain({"term": {"1m", "3m", "6m", "12m"}})
def term_months_enforced(term: str) -> int:
    """The number of months in a deposit term."""
    return int(term[:-1])


def doubled(x):
    """Twice x, refusing anything that is not a float."""
    if not isinstance(x, float):
        raise TypeError(x)
    return 2.0 * x


def counted(n):
    """n plus one, refusing anything that is not an int."""
    if not isinstance(n, int):
        raise TypeError(n)
    return n + 1


@enforce_domain({"x": (0.0, 1.0)})
def share(x: float) -> float:
    """Half of x."""
    return 0.5 * x


def _likeness(fn, p):
    fs = score_function(fn, check_seconds=CAP)
    return {g.id: g for g in fs.groups}[f"domain.likeness[{p}]"].figure.settled


def test_an_isinstance_float_guard_settles_the_likeness_in_full():
    assert _likeness(doubled, "x") == pytest.approx(math.log2(6), abs=1e-6)


def test_an_isinstance_int_guard_leaves_number_or_flag():
    assert _likeness(counted, "n") == pytest.approx(math.log2(3), abs=1e-6)


def test_a_membership_guard_on_strings_leaves_text_or_other():
    assert _likeness(term_months_guarded, "term") == pytest.approx(
        _after_str(1), abs=1e-6)


def test_enforce_domain_on_a_set_of_strings_leaves_four_likenesses():
    assert _likeness(term_months_enforced, "term") == pytest.approx(
        _after_str(3), abs=1e-6)


def test_enforce_domain_on_an_interval_entails_no_likeness():
    assert _likeness(share, "x") == pytest.approx(_after_str(5), abs=1e-6)
