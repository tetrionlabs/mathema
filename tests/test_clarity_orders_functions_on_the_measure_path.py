# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Clarity orders functions the way a developer expects, as `measure`
scores them.

`measure` scores a function's clarity with `scores.clarity.score.
score_function`, the function's verified rows read by
`measure._probes`. These tests score the scenarios of
`tests/fixtures/clarity_scenarios.py` on that path, and pin the order a
developer expects: a proof on an interval no more than a proof
everywhere; a bare annotation below a hand-written guard, which is no
more than `@enforce_domain`; a hand-written guard with a proof above
itself without one. They pin orders, never an exact score. A rise is at least one point; "no more" allows
`SAME_MARGIN` points either way.
"""
import functools
import importlib.util
import pathlib
import sys

import pytest

from mathema.scores.clarity.score import score_function
from mathema.scores.measure import _probes

_PATH = pathlib.Path(__file__).parent / "fixtures" / "clarity_scenarios.py"


def _load():
    spec = importlib.util.spec_from_file_location("clarity_scenarios", _PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["clarity_scenarios"] = module
    spec.loader.exec_module(module)
    return module


S = _load()

#: a cap far above what the engine needs on these functions
CAP = 600


@functools.lru_cache(maxsize=None)
def clarity(scenario_id: str) -> float:
    """The scenario's clarity in percent, as measure scores it."""
    _id, fn_name, rows, _callees = next(s for s in S.SCENARIOS
                                        if s[0].split()[0] == scenario_id)
    fs = score_function(getattr(S, fn_name), claims=_probes(rows),
                        check_seconds=CAP)
    return 100.0 * fs.settled / fs.posed


def rises(low: str, high: str) -> bool:
    return clarity(high) >= clarity(low) + 1.0


def no_more(low: str, high: str) -> bool:
    return clarity(low) <= clarity(high) + S.SAME_MARGIN


pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def test_a_proof_on_an_interval_scores_no_more_than_one_everywhere():
    assert no_more("C2", "C3")
    assert clarity("C2") <= clarity("C3")


def test_a_hand_guard_scores_above_a_bare_annotation():
    assert rises("E0", "E2")


def test_enforce_domain_scores_no_less_than_a_hand_guard():
    assert clarity("E1") >= clarity("E2") - S.SAME_MARGIN
    assert rises("E0", "E1")


def test_enforce_domain_on_text_scores_above_a_bare_annotation():
    assert rises("S1", "S1e")


def test_a_proof_scores_above_the_same_guarded_function_without_one():
    assert rises("E2", "E4")
