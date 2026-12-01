# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Inside one check, a family whose load failed is not loaded again for
each claim; the next check tries it again."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return x + 1


class _FailingEntryPoint:
    name = "cost"
    value = "brokenpkg.family:FAMILY"
    group = families.FAMILY_GROUP
    dist = None

    def __init__(self):
        self.loads = 0

    def load(self):
        self.loads += 1
        raise ImportError("a module it needs is not installed")


@pytest.fixture
def failing(monkeypatch):
    ep = _FailingEntryPoint()
    monkeypatch.setattr(families, "entry_points",
                        lambda **kwargs: [ep] if kwargs.get("group") == families.FAMILY_GROUP
                        else [])
    families._reset_discovery()
    try:
        yield ep
    finally:
        monkeypatch.undo()
        families._reset_discovery()


def test_a_failed_load_is_tried_once_in_a_check(failing):
    claims = [claim(f"for x in [1, 5], cost(f(x)) >= {i}", name=f"cost[{i}]") for i in range(4)]
    with pytest.warns(UserWarning, match="failed to load"):
        rows = check_conjectures(gain, claims)
    assert all(p.verdict == "skipped" for p in rows), [p.note for p in rows]
    assert failing.loads == 1
    check_conjectures(gain, claims[:1])
    assert failing.loads == 2
