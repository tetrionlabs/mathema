# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Besides `can_handle`, `routes()` and its routes, a family a package
contributes is asked for its suggestion gate (`suggest_targets`) and
suggested route, for the declarations `whole_function`, `reserved`,
`probe_route` and `examined_only`, and, as a child of a roll-up, for the
members the roll-up runs. A family built from mathema's `SafetyFamily`
calls the package's own derive, probe and gate. An exception raised in
any of these never ends a check and never gives a verdict: the claim
that reached it is `skipped` (`unknown` when a route raised) with the
package and the exception named, and a suggestion the package would
have made is left out, with a warning naming the package."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.suggest import suggest_claims
from mathema.symbolic import ProofResult


def gain(x: float) -> float:
    return 2 * x


PACKAGE = "brokenpkg.family"


def _from_package(obj):
    """`obj`, a class or function, and a class's functions, as code of
    the package `brokenpkg`."""
    obj.__module__ = PACKAGE
    for value in vars(obj).values() if isinstance(obj, type) else ():
        if callable(value):
            value.__module__ = PACKAGE
    return obj


def _raiser(what):
    def raises(*args, **kwargs):
        raise RuntimeError(f"broken {what}")
    return _from_package(raises)


def _proven(fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
    return ProofResult("proven", sketch="the stand-in examined it")


_from_package(_proven)


@_from_package
class _Hooked:
    """A family from `brokenpkg` that proves every claim it takes and
    raises when the declaration or gate named by `broken` is read."""

    def __init__(self, base, broken):
        self.base, self.broken = base, broken

    def _read(self, field, value):
        if self.broken == field:
            raise RuntimeError(f"broken {field}")
        return value

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == self.base

    def routes(self):
        return {"derive": _proven, "probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        return "holds", 1, None

    @property
    def whole_function(self):
        return self._read("whole_function", False)

    @property
    def reserved(self):
        return self._read("reserved", None)

    @property
    def probe_route(self):
        return self._read("probe_route", "probe:algorithmic")

    @property
    def examined_only(self):
        return self._read("examined_only", False)

    def suggest_targets(self, fn, facts):
        return self._read("suggest_targets", ["x"])

    def suggested_route(self):
        return self._read("suggested_route", "best")


@pytest.fixture
def register():
    replaced = {}

    def install(name, family):
        replaced.setdefault(name, families._REGISTRY.get(name))
        families.register(name, family)
        return family

    try:
        yield install
    finally:
        for name, family in replaced.items():
            if family is None:
                families._REGISTRY.pop(name, None)
            else:
                families._REGISTRY[name] = family


def _names_the_package(p, error="RuntimeError"):
    return "brokenpkg" in (p.note or "") and error in (p.note or "")


ORDINARY = "for x in [1, 5], f(x) >= 2"


@pytest.mark.parametrize("field, statement, route", [
    ("whole_function", "is_cyber_safe(f)", "best"),
    ("examined_only", "is_cyber_safe(x)", "best"),
    ("reserved", "for x in [1, 5], cyber(f(x)) >= 0", "derive"),
    ("probe_route", "for x in [1, 5], cyber(f(x)) >= 0", "probe"),
])
def test_a_declaration_that_raises_skips_only_its_claim(register, field, statement, route):
    base = "is_cyber_safe" if statement.startswith("is_") else "cyber"
    family = _Hooked(base, field)
    family.supplied_names = frozenset({"cyber"})
    register(base, family)
    name = None if base == "is_cyber_safe" else "cyber"
    made = claim(statement, name=name, route=route) if name else claim(statement)
    rows = check_conjectures(gain, [made, claim(ORDINARY, name="ordinary")])
    broken = next(p for p in rows if p.name != "ordinary")
    assert broken.verdict == "skipped", broken.note
    assert _names_the_package(broken), broken.note
    (ordinary,) = [p for p in rows if p.name == "ordinary"]
    alone = check_conjectures(gain, [claim(ORDINARY, name="ordinary")])[0]
    assert (ordinary.verdict, ordinary.route) == (alone.verdict, alone.route)


@pytest.mark.parametrize("field", ["suggest_targets", "suggested_route"])
def test_a_suggestion_gate_that_raises_suggests_nothing_and_warns(register, field):
    without = {c.name for c in suggest_claims(gain)}
    register("is_cyber_safe", _Hooked("is_cyber_safe", field))
    with pytest.warns(UserWarning, match=r"brokenpkg raised RuntimeError"):
        made = {c.name for c in suggest_claims(gain)}
    assert made == without


def test_a_working_gate_still_suggests(register):
    register("is_cyber_safe", _Hooked("is_cyber_safe", None))
    assert "is_cyber_safe[x]" in {c.name for c in suggest_claims(gain)}


def test_a_safety_family_whose_package_derive_raises_is_unknown(register):
    register("is_cyber_safe", SafetyFamily("is_cyber_safe", derive=_raiser("derive")))
    rows = check_conjectures(gain, [claim("is_cyber_safe(x)"), claim(ORDINARY, name="ordinary")], float_companions=False)
    (p,) = [r for r in rows if r.name != "ordinary"]
    assert p.verdict == "unknown", p.note
    assert _names_the_package(p), p.note


def test_a_safety_family_whose_package_probe_raises_is_unknown(register):
    register("is_cyber_safe", SafetyFamily("is_cyber_safe", derive=lambda *a, **k: None,
                                           probe=_raiser("probe")))
    (p,) = check_conjectures(gain, [claim("is_cyber_safe(x)")])
    assert p.verdict == "unknown", p.note
    assert _names_the_package(p), p.note


def test_a_safety_family_whose_package_gate_raises_suggests_nothing(register):
    without = {c.name for c in suggest_claims(gain)}
    register("is_cyber_safe", SafetyFamily("is_cyber_safe", derive=_proven,
                                           suggest_targets=_raiser("suggest_targets")))
    with pytest.warns(UserWarning, match=r"brokenpkg raised RuntimeError"):
        made = {c.name for c in suggest_claims(gain)}
    assert made == without


def test_a_member_rule_that_raises_skips_the_roll_up(register):
    child = _Hooked("is_recursion_safe", "suggest_targets")
    register("is_recursion_safe", child)
    rows = check_conjectures(gain, [claim("is_computation_safe(f)"),
                                    claim(ORDINARY, name="ordinary")], float_companions=False)
    (p,) = [r for r in rows if r.name != "ordinary"]
    assert p.verdict == "skipped", p.note
    assert _names_the_package(p), p.note
    (ordinary,) = [r for r in rows if r.name == "ordinary"]
    assert ordinary.verdict in ("proven", "holds"), ordinary.note
