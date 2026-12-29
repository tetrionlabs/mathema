# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function's clarity reading runs within one total budget.

Each premise is checked in batches, each under the step cap. With many
premises the steps add up, so the whole reading has a budget: a batch
that would start after it is not run, its queries are undecided, and
the function's clarity names the premises left unasked
(`FunctionScore.capped`).
"""
from __future__ import annotations

import time

import mathema
import mathema.claims
import pytest
from mathema.records import Probe
from mathema.scores.clarity.score import score_function

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

#: how long the stand-in engine takes over one batch of claims
BATCH_SECONDS = 2.0


def twice_squared(x: float) -> float:
    """Twice x squared."""
    return 2.0 * x * x


@pytest.fixture
def slow_engine(monkeypatch):
    def timed_out(*args, **kwargs):
        raise TimeoutError("the check did not finish")

    def slow(fn, batch, *args, **kwargs):
        time.sleep(BATCH_SECONDS)
        return []
    monkeypatch.setattr(mathema, "check", timed_out)
    monkeypatch.setattr(mathema.claims, "check_conjectures", slow)


def _premises(k):
    return [Probe(name=f"c{i}", statement=f"f({i}) == {2 * i * i}",
                  verdict="proven", n=0, route="proof", meta={})
            for i in range(k)]


def test_premises_past_the_budget_are_left_unasked_and_named(slow_engine):
    start = time.monotonic()
    fs = score_function(twice_squared, claims=_premises(6), check_seconds=60,
                        budget_seconds=5)
    took = time.monotonic() - start
    unasked = [s for s in fs.capped if s.startswith("premise ")]
    assert unasked and "premise c5" in unasked
    assert took < 5 + 2 * BATCH_SECONDS + 15
