# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Under the wall clock, any stop means not measured: a function whose
reading had a wall-clock cap fire anywhere, the engine's own inner caps
included, reads its clarity as not measured, the reason naming the
caps, even when no step of the clarity reading itself stopped."""
from dataclasses import replace

import pytest
from mathema.scores import measure
from mathema.scores.clarity import score as clarity
from mathema.scores.clarity.questions import pose

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def twice_squared(x: float) -> float:
    """Twice x squared."""
    return 2.0 * x * x


def test_an_inner_cap_leaves_the_function_not_measured(monkeypatch):
    fs = replace(clarity.score_posed(pose(twice_squared), ()), caps_fired=2)
    assert fs.capped == ()
    monkeypatch.setattr(clarity, "score_function", lambda fn, **kw: fs)
    score, profile, ok = measure._clarity(twice_squared, [])
    assert score.state == "not measured"
    assert score.reason.startswith(measure.CAPPED_REASON)
    assert "2 caps inside the engine" in score.reason
    assert measure._left_out(score) == "capped"


def test_a_reading_with_no_cap_is_measured(monkeypatch):
    fs = clarity.score_posed(pose(twice_squared), ())
    monkeypatch.setattr(clarity, "score_function", lambda fn, **kw: fs)
    score, _, _ = measure._clarity(twice_squared, [])
    assert score.state == "measured"
