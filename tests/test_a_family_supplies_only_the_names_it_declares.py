# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A registered family may declare the names its claims call that it
gives a meaning to, under `supplied_names`. A claim the family takes may
call those names unbound: in `steps(f(x)) == Order(1)` neither `steps`
nor `Order` is a Python function, and the family decides the claim. Any
other name the claim calls must still be bound, or the claim is
misspecified, and a family that declares nothing supplies no name.
Every family core registers today declares nothing, and each one's
claims call no name left unbound."""
import pytest

from mathema import families
from mathema.conjecture import _unresolved_bound_names, check_conjectures, claim
from mathema.symbolic import ProofResult


def f(x):
    return x + 1


class _Steps:
    """A family for `steps[...]` claims: every claim it is asked is proved."""

    def __init__(self, supplied=None):
        if supplied is not None:
            self.supplied_names = frozenset(supplied)

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": self.derive,
                "probe:algorithmic": lambda *args: ("holds", 1, None)}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        return ProofResult("proven", sketch="the family counted")


@pytest.fixture
def register():
    added = []

    def install(family):
        families.register("steps", family)
        added.append("steps")

    try:
        yield install
    finally:
        for name in added:
            families._REGISTRY.pop(name, None)


def _row(statement, route):
    (p,) = check_conjectures(f, [claim(statement, name="steps[x]", route=route)])
    return p


@pytest.mark.parametrize("statement", [
    "for x in [1, 5], steps(f(x)) == 3",
    "for x in [1, 5], steps(f(x)) == Order(1)",
])
def test_a_family_claim_calling_only_its_declared_names_is_decided(register, statement):
    register(_Steps({"steps", "Order"}))
    p = _row(statement, "derive")
    assert (p.verdict, p.route) == ("proven", "derive"), p.note


def test_the_probe_route_reaches_the_family_too(register):
    register(_Steps({"steps"}))
    p = _row("for x in [1, 5], steps(f(x)) == 3", "probe")
    assert p.verdict == "holds", p.note


@pytest.mark.parametrize("route", ["derive", "probe", "best"])
def test_an_unknown_name_beside_the_declared_ones_is_still_refused(register, route):
    register(_Steps({"steps", "Order"}))
    p = _row("for x in [1, 5], steps(f(x)) == Order(g(1))", route)
    assert p.verdict == "skipped:misspecified", p.note
    assert "g is not defined" in p.note
    assert "steps is not defined" not in p.note and "Order" not in p.note.split("\n")[0]


@pytest.mark.parametrize("route", ["derive", "probe", "best"])
def test_a_family_that_declares_nothing_supplies_no_name(register, route):
    register(_Steps())
    with_family = _row("for x in [1, 5], steps(f(x)) == 3", route)
    families._REGISTRY.pop("steps", None)
    without = _row("for x in [1, 5], steps(f(x)) == 3", route)
    assert with_family.verdict == without.verdict == "skipped:misspecified"
    assert with_family.note == without.note


def test_the_supplied_names_of_a_family_read_as_a_set_of_names():
    assert families.supplied_names(_Steps()) == frozenset()
    assert families.supplied_names(_Steps(["steps", "Order"])) == frozenset({"steps", "Order"})


#: a claim of each family core registers, in the form its claims take
_SHAPES = {"affine": "for x in [-10, 10], d(f(x), x, x) == 0",
           "convex": "for x in [-10, 10], d(f(x), x, x) >= 0",
           "concave": "for x in [-10, 10], d(f(x), x, x) <= 0",
           "monotonic_increasing": "for x in [-10, 10], d(f(x), x) >= 0",
           "monotonic_decreasing": "for x in [-10, 10], d(f(x), x) <= 0",
           "dot_product": "f(a, b) == f(a, b)",
           "general_sum": "f(xs) == f(xs)",
           "linear_fold": "f(x, 1.0) == x[-1]"}

BUILT_IN = (
    "affine", "concave", "convex", "dot_product", "excluded_outside_domain", "excluded_outside_likeness", "general_sum",
    "is_computation_safe", "is_concurrency_safe", "is_defined", "is_deterministic",
    "is_diagonal", "is_dimension_safe", "is_elementwise", "is_empty_safe", "is_finite", "is_finite_over_floats",
    "is_identity", "is_input_safe", "is_language_defined", "is_library_safe",
    "is_lower_triangular", "is_missing_safe", "is_number_set_safe", "is_numerically_defined",
    "is_numerically_stable", "is_order_invariant", "is_orthogonal", "is_overflow_safe",
    "is_pole_safe", "is_positive_definite", "is_positive_semidefinite", "is_precision_safe",
    "is_real", "is_recursion_safe", "is_repeatable", "is_representation_consistent",
    "is_representation_safe", "is_reproducible", "is_skew_symmetric", "is_sorted_output",
    "is_state_safe", "is_symmetric", "is_upper_triangular", "linear_fold",
    "monotonic_decreasing", "monotonic_increasing", "output_never_none")


def _example(name):
    if name in _SHAPES:
        statement = _SHAPES[name]
        return claim(statement, name=f"{name}[x]" if "d(" in statement else name)
    if name == "is_numerically_stable":
        return claim("g(f, x) == 1", name=name, funcs={"g": "mathema.f.accurate"})
    return claim(f"for x in [1, 5], {name}(f)", name=name)


def test_the_built_in_families_are_the_ones_listed_here():
    assert tuple(sorted(families._REGISTRY)) == BUILT_IN


@pytest.mark.parametrize("name", BUILT_IN)
def test_each_built_in_family_declares_no_name_and_its_claims_need_none(name):
    assert families.supplied_names(families._REGISTRY[name]) == frozenset()
    assert _unresolved_bound_names(_example(name)) == []
