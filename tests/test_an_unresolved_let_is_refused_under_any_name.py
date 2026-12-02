# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `let` that binds a name to something that does not resolve refuses
the claim, with the same verdict and the same reason whatever the claim
is named. A claim named for a family is refused as the same claim
unnamed is, even when the name it binds is one the family supplies, and
the family is never asked."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def total(xs: list[float]) -> float:
    s = 0.0
    for x in xs:
        s += x
    return s


class _Cost:
    """A stand-in for a family registered as `cost`, supplying `cost` and
    `Theta`, that proves every claim it is asked."""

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
        return ProofResult("proven", sketch="the stand-in counted")


@pytest.fixture
def cost_family():
    family = _Cost()
    families.register("cost", family)
    try:
        yield family
    finally:
        families._REGISTRY.pop("cost", None)


def _row(statement, name=None):
    made = claim(statement, name=name) if name else claim(statement)
    (p,) = check_conjectures(total, [made])
    return p


@pytest.mark.parametrize("statement, unresolved", [
    ("let Theta = nowhere_pkg.cost.Theta, for xs in [-1, 1]^n, cost(f(xs)) in Theta(n)",
     "Theta is bound to nowhere_pkg.cost.Theta, which does not resolve"),
    ("let g = nowhere_pkg.cost.g, for xs in [-1, 1]^n, cost(f(xs)) in Theta(g(n))",
     "g is bound to nowhere_pkg.cost.g, which does not resolve"),
])
@pytest.mark.parametrize("name", [None, "cost", "linear_time"])
def test_an_unresolved_let_is_refused(cost_family, statement, unresolved, name):
    p = _row(statement, name)
    assert p.verdict == "skipped:misspecified", p.note
    assert unresolved in p.note, p.note
    assert cost_family.asked == []


def test_the_name_does_not_change_the_refusal(cost_family):
    statement = ("let Theta = nowhere_pkg.cost.Theta, "
                 "for xs in [-1, 1]^n, cost(f(xs)) in Theta(n)")
    named, unnamed = _row(statement, "cost"), _row(statement)
    assert (named.verdict, named.route) == (unnamed.verdict, unnamed.route)
