# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A proven claim settles only what follows from it.

When the engine's own check of a function does not finish, its facts
about the code are not read and those questions stay open. A proven
claim that implies none of the listed answers (here `f(0) == 0` about
`2 x^2`) leaves them open too: it settles the same bits with the check
read or not, nothing more than the function settles without it.
"""
from __future__ import annotations

import mathema
import pytest
from mathema.records import Probe
from mathema.scores.clarity.score import score_function

#: a cap far above what the engine needs on this function
CAP = 600


def twice_squared(x: float) -> float:
    """Twice x squared."""
    return 2.0 * x * x


def _proven(statement: str) -> Probe:
    return Probe(name="c1", statement=statement, verdict="proven", n=0,
                 route="proof", meta={})


@pytest.fixture
def check_times_out(monkeypatch):
    def timed_out(*args, **kwargs):
        raise TimeoutError("the check did not finish")
    monkeypatch.setattr(mathema, "check", timed_out)


@pytest.mark.filterwarnings("ignore::Warning")
def test_a_claim_implying_no_listed_answer_settles_nothing_when_the_check_times_out(
        check_times_out):
    bare = score_function(twice_squared, check_seconds=CAP)
    claimed = score_function(twice_squared, claims=[_proven("f(0) == 0")],
                             check_seconds=CAP)
    assert any("engine check did not finish" in n for n in bare.notes)
    assert claimed.settled == pytest.approx(bare.settled, abs=1e-9)
