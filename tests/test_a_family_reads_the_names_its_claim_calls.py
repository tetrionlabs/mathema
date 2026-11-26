# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A registered family that recognises a claim by name reads the names
its statement calls: in `steps(f(x)) == 3` or `steps(f(x)) == Order(1)`
neither `steps` nor `Order` is a Python function, and the family, not
name resolution, decides the claim. A claim no family takes that calls
a name bound nowhere is still misspecified."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def f(x):
    return x + 1


class _Steps:
    """A family for `steps(...)`: every claim it is asked is proved."""

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": self.derive,
                "probe:algorithmic": lambda *args: ("holds", 1, None)}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        return ProofResult("proven", sketch="the family counted")


@pytest.fixture
def steps_family():
    families.register("steps", _Steps())
    try:
        yield
    finally:
        families._REGISTRY.pop("steps", None)


@pytest.mark.parametrize("statement", [
    "for x in [1, 5], steps(f(x)) == 3",
    "for x in [1, 5], steps(f(x)) == Order(1)",
])
def test_the_family_decides_a_claim_calling_its_own_names(steps_family, statement):
    (p,) = check_conjectures(f, [claim(statement, name="steps[x]", route="derive")])
    assert (p.verdict, p.route) == ("proven", "derive"), p.note


def test_the_probe_route_reaches_the_family_too(steps_family):
    (p,) = check_conjectures(f, [claim("for x in [1, 5], steps(f(x)) == 3", name="steps[x]", route="probe")])
    assert p.verdict == "holds", p.note


def test_without_the_family_the_unbound_name_is_still_misspecified():
    (p,) = check_conjectures(f, [claim("for x in [1, 5], steps(f(x)) == 3", name="steps[x]", route="derive")])
    assert p.verdict == "skipped:misspecified", p.note
