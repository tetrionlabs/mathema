# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function's clarity whose reading stopped, at a step cap or at the
end of the function's budget, is not stored in the clarity cache, so the
next measurement reads the function again. A budget can end with no
wall-clock cap firing: the step left without time is not run.
"""
from __future__ import annotations

from types import SimpleNamespace

from mathema.scores import clarity_cache, measure
from mathema.scores.measurement import Clarity, Score


def test_a_reading_cut_by_the_budget_is_not_stored(monkeypatch, tmp_path):
    capped = Score(None, "not measured",
                   f"{measure.CAPPED_REASON}: premise positive")
    profile = Clarity(posed=10.0, settled=2.0, aspects={})
    monkeypatch.setattr(measure, "_clarity",
                        lambda fn, rows: (capped, profile, True))
    stored = []
    monkeypatch.setattr(clarity_cache, "read", lambda root, digest: None)
    monkeypatch.setattr(clarity_cache, "write",
                        lambda root, digest, s, p: stored.append(s))
    reach = SimpleNamespace(digest=lambda env, key, fn: "reach")
    cache = measure._ClarityCache(root=str(tmp_path), env="env", reach=reach)
    score, _ = measure._cached_clarity("m.f", len, [], cache)
    assert score == capped
    assert stored == []
