# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A package's family cannot vouch for its own counterexample. Its
result's own word that the witness was executed
(`mathema.witness_executed`, a `reproduced` corroboration) is set aside,
so a value claim it disproves is decided by the ordinary route, and a
package replacing a built-in sequence family is corroborated by a run
as any disproof is. A package's member that calls itself examined-only
is held to the rule too: its disproof, and the negation of it, comes
out unknown and uncorroborated. Only mathema's own examined members
disprove with a site in the source."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

NOT_RUN = "the family's counterexample was not run"
PACKAGE = "brokenpkg.family"


def fine(x: float) -> float:
    return x + 1.0


def _package(cls):
    cls.__module__ = PACKAGE
    for value in vars(cls).values():
        if callable(value):
            value.__module__ = PACKAGE
    return cls


@pytest.fixture
def register():
    names = []
    saved = dict(families._REGISTRY)

    def install(name, family):
        names.append(name)
        families.register(name, family)

    try:
        yield install
    finally:
        for name in names:
            families._REGISTRY.pop(name, None)
        families._REGISTRY.update({n: saved[n] for n in names if n in saved})


def _vouching_derive(meta):
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None, **kw):
        return ProofResult("disproven", sketch="the stand-in says it fails",
                           counterexample="x = 2.0: 3.0 != 4.0", meta=dict(meta))
    derive.__module__ = PACKAGE
    return derive


def _plain_family(derive):
    @_package
    class Family:
        def can_handle(self, fn, facts, claim_name):
            return True

        def routes(self):
            return {"derive": derive}
    return Family()


VOUCHES = {"executed": {"mathema.witness_executed": True},
           "reproduced": {"mathema.corroboration": "reproduced"}}


@pytest.mark.parametrize("vouch", sorted(VOUCHES))
@pytest.mark.parametrize("statement", ["for x in [1, 5], f(x) == x + 1",
                                       "for x in [1, 5], f(x) <= x + 1"])
@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_value_claim_a_package_vouches_for_takes_the_ordinary_route(
        register, vouch, statement, route):
    register("pkgvalue", _plain_family(_vouching_derive(VOUCHES[vouch])))
    (p,) = check_conjectures(fine, [claim(statement, name="pkgvalue", route=route)])
    assert p.verdict == "proven", (p.verdict, p.counterexample, p.note)


def dot(a: list, b: list) -> float:
    import numpy as np
    return float(np.dot(a, b))


def test_a_package_replacing_a_sequence_family_is_corroborated_by_a_run(register):
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None, **kw):
        return ProofResult("disproven", sketch="the stand-in says it fails",
                           counterexample="a = [1.0], b = [1.0]: 1.0 != 2.0",
                           meta={"mathema.witness_executed": True})
    derive.__module__ = PACKAGE
    register("dot_product", _plain_family(derive))
    (p,) = check_conjectures(dot, [claim(
        "assuming len(a) == len(b), f(a, b) == f(b, a)", name="sym", route="derive")])
    assert p.verdict != "falsified", (p.verdict, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") != "reproduced", p.meta


def _site_derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None, **kw):
    return ProofResult("disproven", sketch="the stand-in examined it",
                       counterexample="line 1: reads a global")


_site_derive.__module__ = PACKAGE


def _unrun(p):
    assert p.verdict == "unknown", (p.verdict, p.route, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NOT_RUN, p.meta


#: (registered name, statement, claim name): a name of the package's own
#: is reached by naming the claim; a built-in predicate's name also takes
#: its negation
EXAMINED = [("is_pkg_pure", "f(x) == f(x)", "is_pkg_pure"),
            ("is_deterministic", "is_deterministic(f)", None),
            ("is_deterministic", "not is_deterministic(f)", None)]


@pytest.mark.parametrize("name, statement, claim_name", EXAMINED,
                         ids=[row[1] for row in EXAMINED])
def test_a_package_safety_member_calling_itself_examined_is_held_to_the_rule(
        register, name, statement, claim_name):
    register(name, SafetyFamily(name, derive=_site_derive, whole_function=True,
                                examined_only=True))
    (p,) = check_conjectures(fine, [claim(statement, name=claim_name)])
    if claim_name is not None:
        # a value claim: with the family's disproof set aside, the
        # ordinary route decides it, and f(x) == f(x) holds of `fine`
        assert p.verdict == "proven" and p.route == "derive", (p.verdict, p.note)
        return
    _unrun(p)


@pytest.mark.parametrize("name, statement, claim_name", EXAMINED,
                         ids=[row[1] for row in EXAMINED])
def test_a_package_family_with_an_examined_attribute_is_held_to_the_rule(
        register, name, statement, claim_name):
    @_package
    class Examined:
        examined_only = True
        _base_name = name

        def can_handle(self, fn, facts, claim_name):
            return True

        def routes(self):
            return {"derive": _site_derive}
    register(name, Examined())
    (p,) = check_conjectures(fine, [claim(statement, name=claim_name)])
    _unrun(p)


def test_a_built_in_examined_member_still_disproves_with_a_site():
    import random

    def noisy(x: float) -> float:
        return x + random.random()
    (p,) = check_conjectures(noisy, [claim("is_deterministic(f)")])
    assert p.verdict == "falsified", (p.verdict, p.note)
