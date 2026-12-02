# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's disproof that offers a point (`witness`) but no run of
the code there is read as a disproof with no witness: undecided, marked
uncorroborated, its reason that the family gave no witness. A point the
claim does not admit (outside its domain, excluded by its premises, of
the wrong kind) never falsifies it."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult
from tests._equivalence_rows import claim_row

NO_WITNESS = "the family gave no witness"


def raises_at_100(x: float) -> float:
    return 1.0 / (x - 100.0)


def divides(x: float, y: float) -> float:
    return x / y


def raises_at_3(x: float) -> float:
    return 1.0 / (x - 3.0)


SAFETY_CASES = {
    "outside-the-domain": (raises_at_100, {"x": 100.0},
                           "for x in [1, 5], is_pkg_safe(x)"),
    "every-parameter-outside": (divides, {"x": 1.0, "y": 0.0},
                                "for x in [1, 5], for y in [1, 2], is_pkg_safe(x)"),
    "excluded-by-the-premise": (raises_at_3, {"x": 3.0},
                                "for x in [1, 5], assuming x > 4, is_pkg_safe(x)"),
    "wrong-kind": (raises_at_100, {"x": "boom"}, "for x in [1, 5], is_pkg_safe(x)"),
}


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


def _uncorroborated(p):
    assert p.verdict == "unknown", (p.verdict, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NO_WITNESS, p.meta


@pytest.mark.parametrize("case", sorted(SAFETY_CASES))
def test_a_safety_disproof_offering_a_point_is_uncorroborated(register, case):
    fn, point, statement = SAFETY_CASES[case]

    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        return ProofResult("disproven", sketch="the stand-in says it breaks",
                           witness=point)
    derive.__module__ = "brokenpkg.family"
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=derive))
    (p,) = check_conjectures(fn, [claim(statement, name="is_pkg_safe[x]", route="derive")])
    _uncorroborated(p)


def mean3(a, b, c):
    return (a + b + c) / 3.0


def mean3_off_outside(a, b, c):
    return (a + b + c) / 3.0 + (1.0 if a > 50 else 0.0)


class _Equivalence:
    def can_handle(self, fn, facts, claim_name):
        return True

    def routes(self):
        return {"equivalence": self.equivalence}

    def equivalence(self, fn, facts, gfn, gfacts, **kwargs):
        return {"verdict": "falsified", "witness": {"a": 100.0, "b": 0.0, "c": 0.0}}


_Equivalence.__module__ = "brokenpkg.family"
for _value in vars(_Equivalence).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


def test_an_equivalence_falsification_offering_a_point_is_uncorroborated(register):
    register("equivalence", _Equivalence())
    p = claim_row(check_conjectures(mean3, [claim(
        "for a in [-10, 10], for b in [-10, 10], for c in [-10, 10], f =:= g",
        funcs={"g": mean3_off_outside})]))
    _uncorroborated(p)
