# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Where `@enforce_domain` holds a parameter to a finite set and its
domain row lets the instances of a class of the union through
(`meta["mathema.excluded"]["let_through"]`), the set is not every input
the function accepts: its members are not run as the whole function, and
the likeness the refusal entails includes "other", the likeness of an
instance of a class of no likeness of its own.
"""
from mathema.scores.clarity.evidence import (finite_runs, location_of,
                                             refusal_likenesses)
from mathema.scores.clarity.questions import pose


class _Row:
    def __init__(self, name, verdict="proven", meta=None):
        self.name, self.verdict, self.meta = name, verdict, meta or {}


def term_months(term):
    """The number of months in a deposit term."""
    return int(term[:-1])


term_months.__mathema_enforced_domain__ = {"term": frozenset({"1m", "3m"})}

_LETS_UNSET = {"mathema.excluded": {"domain": "{1m, 3m}", "each_element": False,
                                    "let_through": ["instance of Unset"]}}


def _rows(meta):
    return [_Row("excluded_outside_domain[term]", meta=meta),
            _Row("is_deterministic"), _Row("is_state_safe")]


def test_members_are_not_run_as_the_whole_function_when_a_class_is_let_through():
    posed = pose(term_months)
    reading = finite_runs(term_months, posed, _rows(_LETS_UNSET),
                          location_of(term_months), check_seconds=30)
    assert reading.evidence == ()
    assert any("Unset" in n for n in reading.notes), reading.notes


def test_the_entailed_likeness_includes_other_when_a_class_is_let_through():
    posed = pose(term_months)
    found = refusal_likenesses(term_months, posed, _rows(_LETS_UNSET),
                               location_of(term_months))
    on = [e for e in found if e.group_id == "domain.likeness[term]"]
    assert on, found
    from mathema.scores.clarity.questions import LIKENESSES
    other = LIKENESSES.index("other")
    for e in on:
        assert e.likelihood[other] > 0, e


def test_with_nothing_let_through_the_members_are_still_run():
    posed = pose(term_months)
    reading = finite_runs(term_months, posed, _rows({}),
                          location_of(term_months), check_seconds=30)
    assert reading.evidence != ()
