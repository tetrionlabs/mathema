# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The run of an enforced finite domain member by member is a step of the
clarity reading like the engine check: it runs under the cap left before
the reading's deadline, and when less than a second of the budget is left
it is not run and is named as a step that stopped at the cap."""
from __future__ import annotations

import time

import mathema
import pytest
from mathema import enforce_domain
from mathema.records import Probe
from mathema.scores.clarity.evidence import engine_reading
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.score import capped_steps

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

#: how long the stand-in engine check takes
CHECK_TAKES = 1.5

calls: list[str] = []


@enforce_domain({"term": {"1m", "3m"}})
def term_months(term: str) -> int:
    """The number of months in a deposit term."""
    calls.append(term)
    return int(term[:-1])


def _proven(name: str) -> Probe:
    return Probe(name=name, statement=name, verdict="proven", n=0,
                 route="examine", meta={})


class _Record:
    meta: dict = {}
    probes = [_proven("excluded_outside_domain[term]"),
              _proven("is_deterministic"), _proven("is_state_safe")]


@pytest.fixture
def slow_check(monkeypatch):
    def check(fn, *args, **kwargs):
        time.sleep(CHECK_TAKES)
        return _Record()
    monkeypatch.setattr(mathema, "check", check)


def test_members_are_not_run_once_the_budget_is_spent(slow_check):
    calls.clear()
    posed = pose(term_months)
    # the check gets a cap of 2 s, and under a second is left after it
    deadline = time.monotonic() + CHECK_TAKES + 0.9

    reading = engine_reading(term_months, posed, check_seconds=60,
                             deadline=deadline)

    assert calls == []
    assert capped_steps(reading.notes)
    assert not any("every member of the enforced domain" in e.source
                   for e in reading.evidence)


def test_members_are_run_when_the_budget_allows(slow_check):
    calls.clear()
    posed = pose(term_months)

    reading = engine_reading(term_months, posed, check_seconds=60,
                             deadline=time.monotonic() + 60)

    assert set(calls) == {"1m", "3m"}
    assert any("every member of the enforced domain" in e.source
               for e in reading.evidence)
