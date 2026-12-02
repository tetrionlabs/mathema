# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's disproof that names no witness is read inside a check as
every disproof no run of the code reproduced: undecided, marked
uncorroborated, its reason that the family gave no witness. It is not a
fault of the family's package, and the check carries on."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def reciprocal(x: float) -> float:
    return 1.0 / (x - 2.0)


def _disproves(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("disproven", sketch="the stand-in says it breaks")


_disproves.__module__ = "brokenpkg.family"


@pytest.fixture
def disproving_family():
    families.register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_disproves))
    try:
        yield
    finally:
        families._REGISTRY.pop("is_pkg_safe", None)


def test_a_safety_disproof_without_a_witness_is_uncorroborated(disproving_family):
    rows = {p.name: p for p in check_conjectures(reciprocal, [
        claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="best"),
        claim("for x in [1, 2], x >= 1", name="ordinary")])}
    p = rows["is_pkg_safe[x]"]
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == "the family gave no witness", p.meta
    assert "mathema.package_raised" not in p.meta, p.meta
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note


def _undecided(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("undecided", sketch="the stand-in could not decide it")


def _falsifies_without_a_witness(fn, facts, cj, domain, rng, trials):
    return "falsified", 5, None


_undecided.__module__ = _falsifies_without_a_witness.__module__ = "brokenpkg.family"


def test_a_safety_probe_falsification_without_a_witness_is_uncorroborated():
    families.register("is_pkg_safe", SafetyFamily(
        "is_pkg_safe", derive=_undecided, probe=_falsifies_without_a_witness))
    try:
        rows = {p.name: p for p in check_conjectures(reciprocal, [
            claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="best"),
            claim("for x in [1, 2], x >= 1", name="ordinary")])}
    finally:
        families._REGISTRY.pop("is_pkg_safe", None)
    p = rows["is_pkg_safe[x]"]
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == "the family gave no witness", p.meta
    assert "mathema.package_raised" not in p.meta, p.meta
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note


class _CostFalsifiesWithoutAWitness:
    """A plain family from `brokenpkg` registered as `cost` whose probe
    falsifies every claim and names no witness."""

    supplied_names = frozenset({"cost"})

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        return "falsified", 5, None


_CostFalsifiesWithoutAWitness.__module__ = "brokenpkg.family"
for _value in vars(_CostFalsifiesWithoutAWitness).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


def test_a_plain_family_probe_falsification_without_a_witness_is_uncorroborated():
    families.register("cost", _CostFalsifiesWithoutAWitness())
    try:
        rows = {p.name: p for p in check_conjectures(reciprocal, [
            claim("for x in [3, 5], cost(f(x)) >= 0", name="cost", route="probe"),
            claim("for x in [1, 2], x >= 1", name="ordinary")])}
    finally:
        families._REGISTRY.pop("cost", None)
    p = rows["cost"]
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == "the family gave no witness", p.meta
    assert "mathema.package_raised" not in p.meta, p.meta
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note


class _BuiltInFalsifiesWithoutAWitness(_CostFalsifiesWithoutAWitness):
    """The same family, as mathema's own code."""


_BuiltInFalsifiesWithoutAWitness.__module__ = "mathema.claim_families"
_BuiltInFalsifiesWithoutAWitness.probe = _from_core = (
    lambda self, fn, facts, cj, domain, rng, trials: ("falsified", 5, None))
_from_core.__module__ = "mathema.claim_families"
_BuiltInFalsifiesWithoutAWitness.routes = _core_routes = (
    lambda self: {"probe:algorithmic": self.probe})
_core_routes.__module__ = "mathema.claim_families"
_BuiltInFalsifiesWithoutAWitness.can_handle = _core_handles = (
    lambda self, fn, facts, claim_name: str(claim_name).split("[", 1)[0] == "cost")
_core_handles.__module__ = "mathema.claim_families"


def test_a_built_in_family_probe_falsification_without_a_witness_is_uncorroborated():
    families.register("cost", _BuiltInFalsifiesWithoutAWitness())
    try:
        rows = {p.name: p for p in check_conjectures(reciprocal, [
            claim("for x in [3, 5], cost(f(x)) >= 0", name="cost", route="probe"),
            claim("for x in [1, 2], x >= 1", name="ordinary")])}
    finally:
        families._REGISTRY.pop("cost", None)
    p = rows["cost"]
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == "the family gave no witness", p.meta
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note
