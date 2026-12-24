# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A call is posed as a seam only when the function's body makes it.

A decorator, an argument's default and an annotation are evaluated once,
when the function is defined, not when it is called, so none of them
poses a `dependencies.seam` question: `@enforce_domain({...})` is not a
call `term_months` makes.
"""
from mathema import enforce_domain
from mathema.scores.clarity.questions import pose


def months_in(term: str) -> int:
    """The number of months a term names."""
    return int(term[:-1])


def default_term() -> str:
    """The term a deposit takes when none is given."""
    return "1m"


@enforce_domain({"term": {"1m", "3m", "6m", "12m"}})
def term_months_enforced(term: str) -> int:
    """The number of months in a deposit term."""
    return int(term[:-1])


def term_with_default(term: str = default_term()) -> int:
    """The number of months in a deposit term."""
    return months_in(term)


def _seams(fn):
    return [q.id for q in pose(fn).questions
            if q.id.startswith("dependencies.seam")]


def test_a_decorator_is_not_posed_as_a_call():
    assert _seams(term_months_enforced) == []


def test_a_default_is_not_posed_as_a_call_and_the_body_s_call_is():
    seams = _seams(term_with_default)
    assert not any("default_term" in s for s in seams)
    assert any("months_in" in s for s in seams)
