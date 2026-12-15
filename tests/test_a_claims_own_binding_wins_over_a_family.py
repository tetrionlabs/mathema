# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A name a claim binds itself, by `let` or by `funcs=`, means what the
claim binds it to, whatever the claim is named. A registered family is
never offered a claim that binds one of the family's own names, so a
claim named `cost` that binds its own `cost` is adjudicated as the same
claim unnamed is, and the cost family's routes are never called."""
import importlib.util
import sys
import types

import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim


def scale(x: float) -> float:
    return 2.0 * x


class _Cost:
    """A stand-in for a family registered as `cost` that supplies `cost`
    and `Theta`, takes every claim named `cost`, and raises when its
    derive route is called, as a real family's route raised on a claim
    it was never meant to read."""

    supplied_names = frozenset({"cost", "Theta"})
    relations = frozenset({"in"})

    def __init__(self):
        self.asked = []

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"derive": self.derive}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        self.asked.append((lhs_src, relation, rhs_src))
        raise RuntimeError("the cost family read a claim that is not its own")


@pytest.fixture(autouse=True)
def subjects_module():
    """`cost_subjects.scale`, the function under test, importable by its
    dotted name for a `let`."""
    module = types.ModuleType("cost_subjects")
    module.scale = scale
    sys.modules["cost_subjects"] = module
    try:
        yield module
    finally:
        sys.modules.pop("cost_subjects", None)


@pytest.fixture
def cost_family():
    family = _Cost()
    families.register("cost", family)
    try:
        yield family
    finally:
        families._REGISTRY.pop("cost", None)


def _row(statement, name=None, **kwargs):
    made = claim(statement, name=name, **kwargs) if name else claim(statement, **kwargs)
    (p,) = check_conjectures(scale, [made], float_companions=False)
    return p


LET_COST = "let cost = cost_subjects.scale, for x in [0, 1], cost(f(x)) <= 4"


def test_an_unnamed_claim_binding_cost_is_proven(cost_family):
    p = _row(LET_COST)
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert cost_family.asked == []


def test_a_claim_named_cost_that_binds_cost_by_let_is_its_own(cost_family):
    p = _row(LET_COST, name="cost")
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert cost_family.asked == []


def test_a_claim_named_cost_that_binds_cost_by_funcs_is_its_own(cost_family):
    p = _row("for x in [0, 1], cost(f(x)) <= 4", name="cost", funcs={"cost": scale})
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert cost_family.asked == []


def test_a_claim_binding_another_name_the_family_supplies_is_its_own(cost_family):
    p = _row("let Theta = cost_subjects.scale, for x in [0, 1], Theta(f(x)) <= 4", name="cost")
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert cost_family.asked == []


def test_the_name_decides_nothing_when_the_claim_binds_cost(cost_family):
    named = _row(LET_COST, name="cost")
    unnamed = _row(LET_COST)
    assert (named.verdict, named.route) == (unnamed.verdict, unnamed.route)


ENGINE = all(importlib.util.find_spec(m) is not None
             for m in ("tetrion_engine", "mathema_lifters"))


@pytest.mark.skipif(not ENGINE, reason="needs tetrion_engine and mathema_lifters")
def test_the_installed_cost_family_does_not_take_a_claim_binding_cost(monkeypatch):
    import importlib.metadata
    from mathema import _providers
    monkeypatch.setattr(_providers, "entry_points", importlib.metadata.entry_points)
    _providers._discovered.cache_clear()
    _providers._load.cache_clear()
    families._reset_discovery()
    assert "cost" in families.families()
    p = _row(LET_COST, name="cost")
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
