# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A package is named by the distribution that registered its entry
point, whether its family failed to load or raised once loaded, and
whatever its modules are called."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return x + 1


class _RaisingFamily:
    supplied_names = frozenset({"cost"})

    def can_handle(self, fn, facts, claim_name):
        raise RuntimeError("broken can_handle")

    def routes(self):
        return {}


_RaisingFamily.__module__ = "brokenmods.family"
for _value in vars(_RaisingFamily).values():
    if callable(_value):
        _value.__module__ = "brokenmods.family"


class _EntryPoint:
    name = "cost"
    value = "brokenmods.family:FAMILY"
    group = families.FAMILY_GROUP

    class dist:
        name = "broken-distribution"

    def __init__(self, loads):
        self.loads = loads

    def load(self):
        if not self.loads:
            raise ImportError("a module it needs is not installed")
        return _RaisingFamily()


@pytest.fixture
def entry_point(monkeypatch):
    def install(loads):
        monkeypatch.setattr(families, "entry_points",
                            lambda **kwargs: [_EntryPoint(loads)]
                            if kwargs.get("group") == families.FAMILY_GROUP else [])
        families._reset_discovery()

    try:
        yield install
    finally:
        monkeypatch.undo()
        families._reset_discovery()


COST = "for x in [1, 5], cost(f(x)) >= 0"


def test_the_note_names_the_distribution(entry_point):
    entry_point(True)
    (p,) = check_conjectures(gain, [claim(COST, name="cost")])
    assert p.verdict == "skipped", p.note
    assert "broken-distribution" in p.note, p.note
    assert "brokenmods" not in p.note.replace("broken-distribution", ""), p.note


def test_a_failed_load_names_the_distribution(entry_point):
    entry_point(False)
    with pytest.raises(ImportError) as raised:
        check_conjectures(gain, [claim(COST, name="cost")])
    said = str(raised.value)
    assert "broken-distribution" in said, said
    assert "brokenmods" not in said.replace("broken-distribution", "").replace(
        "'brokenmods.family:FAMILY'", ""), said
