# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Code a package contributes is called at a boundary: its family's
`can_handle`, its `routes()`, each route it offers and the load of its
entry point. An exception raised there gives the claim that reached it a
row, `skipped` (load, `can_handle`, `routes()`) or `unknown` (a route),
whose note names the package and the exception's type. It never ends the
check, and never reads as `holds` or `falsified`. The other claims in
the same check, and the other families, keep their verdicts. The
wall-clock expiry, and the `TimeoutError` it becomes, still end the
check as before."""
import pytest

from mathema import _timeout, families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def f(x):
    return x + 1


def _from_package(cls):
    """`cls` and its functions as code of the package `brokenpkg`."""
    cls.__module__ = "brokenpkg.family"
    for value in vars(cls).values():
        if callable(value):
            value.__module__ = "brokenpkg.family"
    return cls


@_from_package
class _Cost:
    """A stand-in for a family registered as `cost`, supplying `cost` and
    `Theta`, that raises `error` from the call named by `where`."""

    supplied_names = frozenset({"cost", "Theta"})
    relations = frozenset({"in"})

    def __init__(self, where, error=None):
        self.where = where
        self.error = error if error is not None else RuntimeError(f"broken {where}")

    def _maybe_raise(self, where):
        if self.where == where:
            raise self.error

    def can_handle(self, fn, facts, claim_name):
        self._maybe_raise("can_handle")
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        self._maybe_raise("routes")
        return {"derive": self.derive, "probe:algorithmic": self.probe}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        self._maybe_raise("derive")
        return ProofResult("proven", sketch="the stand-in counted")

    def probe(self, fn, facts, cj, domain, rng, trials):
        self._maybe_raise("probe")
        return "holds", 1, None


class _Steps:
    """A working family registered as `steps`, beside the broken one."""

    supplied_names = frozenset({"steps", "Order"})
    relations = frozenset({"in"})

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": self.derive}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        return ProofResult("proven", sketch="the family counted")


@pytest.fixture
def register():
    def install(name, family):
        families.register(name, family)
        return family

    try:
        yield install
    finally:
        families._REGISTRY.pop("cost", None)
        families._REGISTRY.pop("steps", None)


COST = "for x in [1, 5], cost(f(x)) in Theta(1)"
ORDINARY = "for x in [1, 5], f(x) >= 2"
STEPS = "for x in [1, 5], steps(f(x)) in Order(1)"


def _rows(*claims):
    return {p.name: p for p in check_conjectures(f, list(claims))}


@pytest.mark.parametrize("where, route, verdict", [
    ("can_handle", "best", "skipped"),
    ("routes", "best", "skipped"),
    ("derive", "derive", "unknown"),
    ("probe", "probe", "unknown"),
])
def test_a_raise_in_package_code_gives_the_claim_a_row(register, where, route, verdict):
    register("cost", _Cost(where))
    rows = _rows(claim(COST, name="cost", route=route))
    p = rows["cost"]
    assert p.verdict == verdict, p.note
    assert "brokenpkg" in p.note and "RuntimeError" in p.note, p.note


@pytest.mark.parametrize("where, route", [
    ("can_handle", "best"), ("routes", "best"), ("derive", "derive"), ("probe", "probe"),
])
def test_the_other_claims_and_families_keep_their_verdicts(register, where, route):
    register("steps", _Steps())
    alone = _rows(claim(ORDINARY, name="ordinary"),
                  claim(STEPS, name="steps[Order(1)]", route="derive"))
    register("cost", _Cost(where))
    rows = _rows(claim(COST, name="cost", route=route),
                 claim(ORDINARY, name="ordinary"),
                 claim(STEPS, name="steps[Order(1)]", route="derive"))
    assert rows["cost"].verdict in ("skipped", "unknown"), rows["cost"].note
    for name in ("ordinary", "steps[Order(1)]"):
        assert (rows[name].verdict, rows[name].route) == \
            (alone[name].verdict, alone[name].route), rows[name].note


class _EntryPoint:
    """An entry point registered as `cost` whose load raises."""

    name = "cost"
    value = "brokenpkg.family:FAMILY"
    group = families.FAMILY_GROUP

    class dist:
        name = "brokenpkg"
        metadata = {"Name": "brokenpkg"}

    def load(self):
        raise ImportError("brokenpkg needs a module that is not installed")


@pytest.fixture
def broken_entry_point(monkeypatch):
    real = families.entry_points

    def entry_points(**kwargs):
        if kwargs.get("group") == families.FAMILY_GROUP:
            return [_EntryPoint()]
        return real(**kwargs)

    monkeypatch.setattr(families, "entry_points", entry_points)
    families._reset_discovery()
    yield
    monkeypatch.undo()
    families._reset_discovery()


def test_a_family_that_fails_to_load_skips_the_claims_that_call_it(broken_entry_point):
    with pytest.warns(UserWarning, match="failed to load"):
        rows = _rows(claim(COST, name="cost"), claim(ORDINARY, name="ordinary"))
    p = rows["cost"]
    assert p.verdict == "skipped", p.note
    assert "brokenpkg" in p.note and "ImportError" in p.note, p.note
    assert rows["ordinary"].verdict in ("proven", "holds"), rows["ordinary"].note


def test_a_claim_named_for_a_family_that_fails_to_load_is_skipped(broken_entry_point):
    with pytest.warns(UserWarning, match="failed to load"):
        rows = _rows(claim(ORDINARY, name="cost"))
    assert rows["cost"].verdict == "skipped", rows["cost"].note
    assert "brokenpkg" in rows["cost"].note and "ImportError" in rows["cost"].note, \
        rows["cost"].note


@pytest.mark.parametrize("error", [_timeout._WallClockExpired("expired"),
                                   TimeoutError("expired")],
                         ids=["wall-clock", "timeout"])
@pytest.mark.parametrize("where, route", [("derive", "derive"), ("probe", "probe")])
def test_the_wall_clock_expiry_still_ends_the_check(register, error, where, route):
    register("cost", _Cost(where, error))
    with pytest.raises(type(error)):
        check_conjectures(f, [claim(COST, name="cost", route=route)])
