# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A run mathema makes itself counts whichever family the claim reached.
`is_defined` over a domain that lists a missing value is run at that
value by mathema, so a raise there falsifies the claim even when a
package's family answers for `is_defined`. A negated `is_state_safe` or
`is_deterministic` is proven by mathema's own witness call, run in a
child process, even when a package's examined family answers for the
claim; the package's own disproof still decides nothing."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

PACKAGE = "brokenpkg.family"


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


def _row(fn, text, route="best"):
    rows = check_conjectures(fn, [claim(text, route=route)])
    return next(r for r in rows if not r.name.endswith("[float]"))


def doubled(x):
    return x * 2.0


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_listed_missing_value_mathema_ran_falsifies_beside_a_package(
        register, route):
    core = families._REGISTRY["is_defined"]

    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None, **kw):
        return ProofResult("undecided", sketch="the stand-in could not decide it")
    derive.__module__ = PACKAGE

    class Defined:
        def can_handle(self, fn, facts, claim_name):
            return True

        def routes(self):
            return {**families._routes_of(core), "derive": derive}
    Defined.__module__ = PACKAGE
    for value in list(vars(Defined).values()):
        if callable(value):
            value.__module__ = PACKAGE
    register("is_defined", Defined())
    p = _row(doubled, "for x in {1, None}, is_defined(f)", route)
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "None" in (p.counterexample or ""), p.counterexample


_log: list = []


def writes(x: float) -> float:
    _log.append(x)
    return x


def _disproves(fn, facts, lhs, rhs, rel, domain=None, tolerance=None, **kw):
    return ProofResult("disproven", sketch="the stand-in examined it",
                       counterexample="line 2: writes _log")


_disproves.__module__ = PACKAGE


def test_a_negation_mathemas_witness_proves_beside_a_package_examination(register):
    register("is_state_safe", SafetyFamily("is_state_safe", derive=_disproves,
                                           whole_function=True, examined_only=True))
    negation = _row(writes, "not is_state_safe(f)")
    assert negation.verdict == "proven", (negation.verdict, negation.note)
    assert "proven by a witness" in (negation.sketch or ""), negation.sketch
    positive = _row(writes, "is_state_safe(f)")
    assert positive.verdict == "unknown", (positive.verdict, positive.note)
