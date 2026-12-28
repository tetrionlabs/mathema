# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A registered family may declare, under `relations`, relations outside
the comparisons that its claims are stated with, such as `in` in
`steps(f(x)) in Order(1)`. A claim named for the family and stated with
a relation it declares reaches the family; one stated with a relation it
does not declare does not, and a name the claim calls that is neither
bound nor the family's own is still refused. A family's declarations are
read once, as sets of names: a declaration that is not one supplies
nothing, with a warning, and a declaration read from a generator gives
the same verdict every time."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def f(x):
    return x + 1


class _Steps:
    """A family for `steps[...]` claims that proves every claim it is
    asked and keeps the relation it was asked with."""

    def __init__(self, names=None, relations=None):
        if names is not None:
            self.supplied_names = names
        if relations is not None:
            self.relations = relations
        self.asked = []

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": self.derive}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        self.asked.append(relation)
        return ProofResult("proven", sketch="the family counted")


@pytest.fixture
def register():
    def install(family):
        families.register("steps", family)
        return family

    try:
        yield install
    finally:
        families._REGISTRY.pop("steps", None)


def _row(statement, name="steps[Order(1)]"):
    (p,) = check_conjectures(f, [claim(statement, name=name, route="derive")])
    return p


IN_ORDER = "for x in [1, 5], steps(f(x)) in Order(1)"


def test_a_claim_stated_with_a_declared_relation_reaches_the_family(register):
    family = register(_Steps(names={"steps", "Order"}, relations={"in"}))
    p = _row(IN_ORDER)
    assert (p.verdict, p.route) == ("proven", "derive"), p.note
    assert family.asked == ["in"]


def test_a_relation_the_family_does_not_declare_keeps_the_claim_from_it(register):
    family = register(_Steps(names={"steps", "Order"}))
    p = _row(IN_ORDER)
    assert p.verdict == "skipped:misspecified", p.note
    assert family.asked == []


def test_an_unknown_name_in_a_claim_with_a_declared_relation_is_refused(register):
    family = register(_Steps(names={"steps", "Order"}, relations={"in"}))
    p = _row("for x in [1, 5], steps(f(x)) in Order(g(1))")
    assert p.verdict == "skipped:misspecified", p.note
    assert "g is not defined" in p.note
    assert family.asked == []


@pytest.mark.parametrize("field", ["names", "relations"])
@pytest.mark.parametrize("value", [True, 7, [1, 2], object()])
def test_a_declaration_that_is_not_a_set_of_names_supplies_nothing(register, field, value):
    good = {"names": {"steps", "Order"}, "relations": {"in"}}
    with pytest.warns(UserWarning, match="not a set of names"):
        register(_Steps(**{**good, field: value}))
    p = _row(IN_ORDER)
    assert p.verdict == "skipped:misspecified", p.note


def test_a_declaration_from_a_generator_reads_the_same_every_time(register):
    register(_Steps(names=(n for n in ["steps", "Order"]), relations=(r for r in ["in"])))
    verdicts = [_row(IN_ORDER).verdict for _ in range(3)]
    assert verdicts == ["proven"] * 3


def test_a_declaration_reads_as_sets_of_names():
    family = _Steps(names=["steps", "Order"], relations="in")
    assert families.supplied_names(family) == frozenset({"steps", "Order"})
    assert families.declared_relations(family) == frozenset({"in"})
    assert families.declared_relations(_Steps()) == frozenset()
