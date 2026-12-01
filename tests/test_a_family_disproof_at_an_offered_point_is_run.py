# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's disproof that offers a point (`witness`) but no run of
the code there is run at that point by mathema. When the run reproduces
the failure the claim is falsified, with the executed point as its
counterexample; when it does not, the disproof is uncorroborated, as one
with no point at all."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult
from tests._equivalence_rows import claim_row

NO_WITNESS = "the family gave no witness"


def reciprocal(x: float) -> float:
    return 1.0 / (x - 2.0)


def _disproving_at(point):
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        return ProofResult("disproven", sketch="the stand-in says it breaks",
                           witness=point)
    derive.__module__ = "brokenpkg.family"
    return derive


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


def _safety_row(point, register):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_disproving_at(point)))
    rows = {p.name: p for p in check_conjectures(reciprocal, [
        claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="best")])}
    return rows["is_pkg_safe[x]"]


def test_a_safety_disproof_whose_point_fails_when_run_is_falsified(register):
    p = _safety_row({"x": 2.0}, register)
    assert p.verdict == "falsified", p.note
    assert "x = 2.0" in (p.counterexample or ""), p.counterexample
    assert "ZeroDivisionError" in (p.counterexample or ""), p.counterexample


def test_a_safety_disproof_whose_point_runs_clean_is_uncorroborated(register):
    p = _safety_row({"x": 3.0}, register)
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NO_WITNESS, p.meta


def mean3(a, b, c):
    return (a + b + c) / 3.0


def mean3_off_at_seven(a, b, c):
    return (a + b + c) / 3.0 + (1.0 if a == 7.0 else 0.0)


class _Equivalence:
    """An equivalence family that falsifies every pair at `point`
    without running it."""

    def __init__(self, point):
        self.point = point

    def can_handle(self, fn, facts, claim_name):
        return True

    def routes(self):
        return {"equivalence": self.equivalence}

    def equivalence(self, fn, facts, gfn, gfacts, **kwargs):
        return {"verdict": "falsified", "witness": self.point}


def _equivalence_row(g, register):
    register("equivalence", _Equivalence({"a": 7.0, "b": 1.0, "c": 1.0}))
    return claim_row(check_conjectures(mean3, [claim("f =:= g", funcs={"g": g})]))


def test_an_equivalence_falsification_whose_point_disagrees_when_run_is_falsified(
        register):
    p = _equivalence_row(mean3_off_at_seven, register)
    assert p.verdict == "falsified", p.note
    assert "a=7" in (p.counterexample or "").replace(" ", ""), p.counterexample


def test_an_equivalence_falsification_whose_point_agrees_when_run_is_uncorroborated(
        register):
    p = _equivalence_row(mean3, register)
    assert p.verdict == "unknown", p.note
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NO_WITNESS, p.meta
