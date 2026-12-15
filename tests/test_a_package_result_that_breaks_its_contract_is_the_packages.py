# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""What a package's code hands back is held to the contract of the call
that asked for it: a derive route answers a `ProofResult` or None, a
probe answers `(verdict, checked, cx)` with an optional sketch and meta
and a verdict of the closed vocabulary, and a `SafetyFamily` member's
answers also keep the safety contract. An answer that breaks it is the
package's fault: the claim is `unknown`, naming the package and the
contract, and the other claims keep their verdicts. A suggestion gate
that hands back a generator is read in full at the boundary, so a raise
while it is read leaves the package's suggestions out, with a warning."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.suggest import suggest_claims
from mathema.symbolic import ProofResult


def gain(x: float) -> float:
    return x + 1


PACKAGE = "brokenpkg.family"


def _from_package(obj):
    obj.__module__ = PACKAGE
    for value in vars(obj).values() if isinstance(obj, type) else ():
        if callable(value):
            value.__module__ = PACKAGE
    return obj


def _returning(value):
    return _from_package(lambda *args, **kwargs: value)


def _undecided(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("undecided", sketch="the stand-in could not decide it")


_from_package(_undecided)


def _gate(fn, facts):
    yield "x"
    raise RuntimeError("the gate fails while it is read")


_from_package(_gate)


@_from_package
class _Answers:
    """A family from `brokenpkg` registered as `cost` whose derive and
    probe answer `derived` and `probed`."""

    supplied_names = frozenset({"cost"})

    def __init__(self, derived=None, probed=None):
        self.derived, self.probed = derived, probed

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"derive": self.derive, "probe:algorithmic": self.probe}

    def derive(self, fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        return self.derived

    def probe(self, fn, facts, cj, domain, rng, trials):
        return self.probed


@_from_package
class _GeneratorGate:
    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).startswith("is_gen_safe")

    def routes(self):
        return {}

    suggest_targets = staticmethod(_gate)

    def suggested_route(self):
        return "best"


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


ORDINARY = "for x in [1, 5], f(x) >= 2"


def _broken_and_ordinary(statement, name=None, route="best"):
    made = claim(statement, name=name, route=route) if name else claim(statement, route=route)
    rows = check_conjectures(gain, [made, claim(ORDINARY, name="ordinary")], float_companions=False)
    (broken,) = [p for p in rows if p.name != "ordinary"]
    (ordinary,) = [p for p in rows if p.name == "ordinary"]
    return broken, ordinary


@pytest.mark.parametrize("probe", [
    ("bogus", 1, None),
    ("holds", 1),
    ("proven", 1, None),
], ids=["verdict", "arity", "proven-without-sketch"])
def test_a_safety_probe_answer_that_breaks_the_contract(register, probe):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_undecided,
                                         probe=_returning(probe)))
    broken, ordinary = _broken_and_ordinary("for x in [1, 5], is_pkg_safe(x)",
                                            name="is_pkg_safe[x]")
    assert broken.verdict == "unknown", broken.note
    assert "brokenpkg" in broken.note and "ValueError" in broken.note, broken.note
    assert ordinary.verdict == "proven", ordinary.note


def test_a_safety_probe_falsification_without_a_witness_is_uncorroborated(register):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_undecided,
                                         probe=_returning(("falsified", 1, None))))
    broken, ordinary = _broken_and_ordinary("for x in [1, 5], is_pkg_safe(x)",
                                            name="is_pkg_safe[x]")
    assert broken.verdict == "unknown", broken.note
    assert broken.meta.get("mathema.corroboration") == "uncorroborated", broken.meta
    assert broken.meta.get("mathema.corroboration_reason") == \
        "the family gave no witness", broken.meta
    assert "mathema.package_raised" not in broken.meta, broken.meta
    assert ordinary.verdict == "proven", ordinary.note


@pytest.mark.parametrize("derived", ["proven", ProofResult("maybe")],
                         ids=["not-a-proof", "status"])
def test_a_safety_derive_answer_that_breaks_the_contract(register, derived):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_returning(derived)))
    broken, _ = _broken_and_ordinary("for x in [1, 5], is_pkg_safe(x)",
                                     name="is_pkg_safe[x]")
    assert broken.verdict == "unknown", broken.note
    assert "brokenpkg" in broken.note, broken.note


def test_a_derive_answer_that_is_not_a_proof(register):
    register("cost", _Answers(derived={"status": "proven"}))
    broken, ordinary = _broken_and_ordinary("for x in [1, 5], cost(f(x)) >= 0",
                                            name="cost", route="derive")
    assert broken.verdict == "unknown", broken.note
    assert "brokenpkg" in broken.note and "TypeError" in broken.note, broken.note
    assert ordinary.verdict == "proven", ordinary.note


@pytest.mark.parametrize("probed", [("holds",), ("bogus", 1, None)], ids=["arity", "verdict"])
def test_a_probe_answer_that_breaks_the_contract(register, probed):
    register("cost", _Answers(probed=probed))
    broken, _ = _broken_and_ordinary("for x in [1, 5], cost(f(x)) >= 0",
                                     name="cost", route="probe")
    assert broken.verdict == "unknown", broken.note
    assert "brokenpkg" in broken.note and "ValueError" in broken.note, broken.note


@pytest.mark.parametrize("family", [
    lambda: SafetyFamily("is_gen_safe", derive=_undecided, suggest_targets=_gate),
    lambda: _GeneratorGate(),
], ids=["safety-family", "plain-family"])
def test_a_generator_gate_that_raises_while_read_suggests_nothing(register, family):
    without = {c.name for c in suggest_claims(gain)}
    register("is_gen_safe", family())
    with pytest.warns(UserWarning, match=r"brokenpkg raised RuntimeError"):
        made = {c.name for c in suggest_claims(gain)}
    assert made == without


def test_a_member_rule_generator_that_raises_skips_the_roll_up(register):
    register("is_recursion_safe", _GeneratorGate())
    broken, ordinary = _broken_and_ordinary("is_computation_safe(f)")
    assert broken.verdict == "skipped", broken.note
    assert "brokenpkg" in broken.note, broken.note
    assert ordinary.verdict == "proven", ordinary.note
