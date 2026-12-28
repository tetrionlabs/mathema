# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Only `let` and `funcs=` make a name the claim's own. A name the claim
calls that the function's module happens to define is bound from that
module, and the family a claim is named for still takes the claim."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def total(xs: list[float]) -> float:
    t = 0.0
    for x in xs:
        t += x
    return t


def Theta(n):
    """A helper in the same module as `total`, unrelated to any family."""
    return n


class _Cost:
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


def test_a_module_name_does_not_take_the_claim_from_its_family(cost_family):
    (p,) = check_conjectures(total, [claim("for xs in [-1, 1]^n, cost(f(xs)) in Theta(n)",
                                           name="cost")])
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert cost_family.asked
