# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""What a package's route hands back is checked against the route's
contract by mathema's own code. Only an answer the check refuses as
breaking the contract, or a raise from code that is not mathema's (a
package object's own `__deepcopy__`, say), is the package's fault. A
fault in the check itself is a fault in mathema, and stops the check."""
import pytest

from mathema import claim_families, conjecture, families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

PACKAGE = "brokenpkg.family"


def gain(x: float) -> float:
    return x + 1


def _in_module(module, source, name):
    """The function `name` that `source` defines, run as code of `module`."""
    scope = {"__name__": module}
    exec(source, scope)
    return scope[name]


def _core_bug(module):
    return _in_module(module, "def bug(*args, **kwargs):\n"
                              "    return {}['a fault in mathema']\n", "bug")


def _undecided(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("undecided", sketch="the stand-in could not decide it")


def _holds(fn, facts, cj, domain, rng, trials):
    return "holds", 5, None


_undecided.__module__ = _holds.__module__ = PACKAGE


class _Probes:
    """A family from `brokenpkg` registered as `cost` whose probe answers
    `answer`."""

    supplied_names = frozenset({"cost"})

    def __init__(self, answer):
        self.answer = answer

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        return self.answer


_Probes.__module__ = PACKAGE
for _value in vars(_Probes).values():
    if callable(_value):
        _value.__module__ = PACKAGE


class _RefusesCopy:
    def __deepcopy__(self, memo):
        raise RuntimeError("the package's object refuses to be copied")


_RefusesCopy.__module__ = PACKAGE
_RefusesCopy.__deepcopy__.__module__ = PACKAGE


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


def _safe():
    return claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="best")


def _cost():
    return claim("for x in [1, 5], cost(f(x)) >= 0", name="cost", route="probe")


@pytest.mark.parametrize("module, attribute", [
    (claim_families, "split_probe_result"),
    (claim_families, "_safety_proof"),
    (families, "_proof_or_none"),
], ids=["split-probe-result", "safety-proof", "proof-or-none"])
def test_a_core_fault_in_a_safety_contract_check_raises(register, monkeypatch, module,
                                                        attribute):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_undecided, probe=_holds))
    monkeypatch.setattr(module, attribute, _core_bug(module.__name__))
    with pytest.raises(KeyError, match="a fault in mathema"):
        check_conjectures(gain, [_safe()])


def test_a_core_fault_in_a_probe_contract_check_raises(register, monkeypatch):
    register("cost", _Probes(("holds", 5, None)))
    monkeypatch.setattr(conjecture, "_family_probe_result",
                        _core_bug("mathema.conjecture"))
    with pytest.raises(KeyError, match="a fault in mathema"):
        check_conjectures(gain, [_cost()])


@pytest.mark.parametrize("meta", [{"held": _RefusesCopy()}, {"held": pytest}],
                         ids=["own-deepcopy", "not-copyable"])
def test_meta_the_package_cannot_have_copied_is_the_packages(register, meta):
    register("cost", _Probes(("holds", 5, None, meta)))
    rows = {p.name: p for p in check_conjectures(gain, [
        _cost(), claim("for x in [1, 5], f(x) >= 2", name="ordinary")])}
    assert rows["cost"].verdict == "unknown", rows["cost"].note
    assert "brokenpkg" in rows["cost"].note, rows["cost"].note
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note
