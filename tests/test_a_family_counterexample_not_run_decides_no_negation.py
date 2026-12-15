# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's disproof whose counterexample mathema did not run decides
neither the claim nor its negation: `not P(x)` comes out unknown and
uncorroborated, never proven by the positive claim's unrun disproof. A
value claim (a comparison) whose family disproof was not run is decided
by the ordinary derive route, as the same claim under any other name
is."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

NOT_RUN = "the family's counterexample was not run"
PACKAGE = "brokenpkg.family"


def fine(x: float) -> float:
    return x + 1.0


def _disproves(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("disproven", sketch="the stand-in says it breaks",
                       counterexample="x = 2.0 raised ZeroDivisionError")


_disproves.__module__ = PACKAGE


class _ValueFamily:
    """A family deciding a value claim, whose derive disproves it with
    a counterexample given as text."""

    def can_handle(self, fn, facts, claim_name):
        return True

    def routes(self):
        return {"derive": self.derive}

    def derive(self, fn, facts, lhs, rhs, rel, domain=None, tolerance=None,
               assumption=None):
        return ProofResult("disproven", sketch="the stand-in says it fails",
                           counterexample="x = 2.0: f(x) = -1.0")


_ValueFamily.__module__ = PACKAGE
for _value in vars(_ValueFamily).values():
    if callable(_value):
        _value.__module__ = PACKAGE


@pytest.fixture
def register():
    names = []

    def install(name, family):
        names.append(name)
        families.register(name, family)

    try:
        yield install
    finally:
        for name in names:
            families._REGISTRY.pop(name, None)


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_negated_claim_is_not_proven_by_an_unrun_disproof(register, route):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_disproves))
    (p,) = check_conjectures(fine, [claim(
        "for x in [1, 5], not is_pkg_safe(x)", route=route)])
    assert p.verdict == "unknown", (p.verdict, p.note)
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NOT_RUN, p.meta


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_value_claim_with_an_unrun_disproof_takes_the_ordinary_route(
        register, route):
    register("valfam", _ValueFamily())
    (p,) = check_conjectures(fine, [claim(
        "for x in [1, 5], f(x) >= 0", name="valfam", route=route)], float_companions=False)
    assert p.verdict == "proven", (p.verdict, p.note)
    assert p.route == "derive"
    assert p.meta.get("mathema.corroboration") is None, p.meta
