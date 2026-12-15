# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A suggestion gate answers the parameter names its family is relevant
for. A package's gate that answers anything else (None, a number, names
mixed with other values) breaks that contract: suggestions leave the
package's family out, with a warning naming the package, and a roll-up
that runs the gate skips with a row naming the package. Neither ends
the call."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.suggest import suggest_claims
from mathema.symbolic import ProofResult

PACKAGE = "brokenpkg.family"

SHAPES = {"none": None, "int": 3, "mixed": ["x", 1]}


def gain(x: float) -> float:
    return x + 1


def _undecided(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("undecided", sketch="the stand-in could not decide it")


_undecided.__module__ = PACKAGE


def _gate_answering(answer):
    def gate(fn, facts):
        return answer
    gate.__module__ = PACKAGE
    return gate


def _plain_family(answer):
    class _Gate:
        def can_handle(self, fn, facts, claim_name):
            return str(claim_name).startswith("is_gen_safe")

        def routes(self):
            return {}

        def suggest_targets(self, fn, facts):
            return answer

        def suggested_route(self):
            return "best"

    _Gate.__module__ = PACKAGE
    for value in vars(_Gate).values():
        if callable(value):
            value.__module__ = PACKAGE
    return _Gate()


FAMILIES = {
    "safety-family": lambda answer: SafetyFamily(
        "is_gen_safe", derive=_undecided, suggest_targets=_gate_answering(answer)),
    "plain-family": _plain_family,
}


@pytest.fixture
def register():
    replaced = {}

    def install(name, family):
        replaced.setdefault(name, families._REGISTRY.get(name))
        families.register(name, family)

    try:
        yield install
    finally:
        for name, family in replaced.items():
            if family is None:
                families._REGISTRY.pop(name, None)
            else:
                families._REGISTRY[name] = family


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("kind", sorted(FAMILIES))
def test_a_gate_of_the_wrong_shape_suggests_nothing(register, kind, shape):
    without = {c.name for c in suggest_claims(gain)}
    register("is_gen_safe", FAMILIES[kind](SHAPES[shape]))
    with pytest.warns(UserWarning, match=r"brokenpkg raised"):
        made = {c.name for c in suggest_claims(gain)}
    assert made == without


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_member_gate_of_the_wrong_shape_skips_the_roll_up(register, shape):
    register("is_recursion_safe", _plain_family(SHAPES[shape]))
    rows = {p.name: p for p in check_conjectures(gain, [
        claim("is_computation_safe(f)"),
        claim("for x in [1, 5], f(x) >= 2", name="ordinary")], float_companions=False)}
    (broken,) = [p for n, p in rows.items() if n != "ordinary"]
    assert broken.verdict == "skipped", broken.note
    assert "brokenpkg" in broken.note, broken.note
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note
