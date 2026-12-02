# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's falsification whose counterexample is text alone, with no
run of the code behind it, is read inside a check as every disproof no
run reproduced: unknown, marked uncorroborated, its reason that the
family's counterexample was not run. This holds for any family, a
package's or mathema's own. A falsification whose witness mathema's own
code executed stays falsified, and a route called directly, outside a
check, answers as it always has."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult
from tests._equivalence_rows import claim_row

NOT_RUN = "the family's counterexample was not run"
TEXT = "x = 2.0 raised ZeroDivisionError"
PACKAGE = "brokenpkg.family"
CORE = "mathema.claim_families"


def fine(x: float) -> float:
    return x + 1.0


def reciprocal(x: float) -> float:
    return 1.0 / (x - 2.0)


@pytest.fixture
def register():
    names = []

    def install(name, family):
        names.append(name)
        families.register(name, family)

    saved = dict(families._REGISTRY)
    try:
        yield install
    finally:
        for name in names:
            families._REGISTRY.pop(name, None)
        families._REGISTRY.update({n: saved[n] for n in names if n in saved})


def _family(name: str, mode: str, module: str, meta: "dict | None" = None):
    """A safety family whose derive (`mode` derive) or probe (`mode`
    probe) falsifies with `TEXT` as its counterexample, its code placed
    in `module`."""
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        if mode == "derive":
            return ProofResult("disproven", sketch="the stand-in says it breaks",
                               counterexample=TEXT, meta=dict(meta or {}))
        return ProofResult("undecided", sketch="the stand-in could not decide it")

    def probe(fn, facts, cj, domain, rng, trials):
        if meta is None:
            return "falsified", 1, TEXT
        return "falsified", 1, TEXT, None, dict(meta)
    derive.__module__ = probe.__module__ = module
    return SafetyFamily(name, derive=derive, probe=probe)


def _row(fn, name: str, mode: str):
    (p,) = check_conjectures(fn, [claim(
        f"for x in [1, 5], {name}(x)", name=f"{name}[x]",
        route="derive" if mode == "derive" else "best")])
    return p


def _uncorroborated(p):
    assert p.verdict == "unknown", (p.verdict, p.route, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NOT_RUN, p.meta
    assert "mathema.package_raised" not in (p.meta or {}), p.meta
    assert "mathema bug" not in (p.note or ""), p.note


@pytest.mark.parametrize("mode", ["derive", "probe"])
@pytest.mark.parametrize("module", [PACKAGE, CORE], ids=["package", "built-in"])
def test_a_text_only_counterexample_is_uncorroborated(register, mode, module):
    register("is_pkg_safe", _family("is_pkg_safe", mode, module))
    _uncorroborated(_row(fine, "is_pkg_safe", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_built_in_name_with_a_text_only_counterexample_is_uncorroborated(
        register, mode):
    register("is_pole_safe", _family("is_pole_safe", mode, CORE))
    _uncorroborated(_row(fine, "is_pole_safe", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_package_saying_its_witness_was_executed_is_still_uncorroborated(
        register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode, PACKAGE,
                                    meta={"mathema.witness_executed": True}))
    _uncorroborated(_row(fine, "is_pkg_safe", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_built_in_witness_mathema_executed_stays_falsified(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode, CORE,
                                    meta={"mathema.witness_executed": True}))
    p = _row(fine, "is_pkg_safe", mode)
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert p.counterexample == TEXT


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_the_real_pole_family_still_falsifies_a_real_pole(mode):
    p = _row(reciprocal, "is_pole_safe", mode)
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "2" in (p.counterexample or ""), p.counterexample


def test_a_direct_route_call_answers_as_develop_does(register):
    family = _family("is_pkg_safe", "probe", PACKAGE)
    probe = families._routes_of(family)["probe:algorithmic"]
    from mathema.analysis import analyze_source
    import random
    result = probe(fine, analyze_source(fine), None, {"x": (1.0, 5.0)},
                   random.Random(0), 5)
    assert result[0] == "falsified" and result[2] == TEXT, result


class _Equivalence:
    def can_handle(self, fn, facts, claim_name):
        return True

    def routes(self):
        return {"equivalence": self.equivalence}

    def equivalence(self, fn, facts, gfn, gfacts, **kwargs):
        return {"verdict": "falsified", "counterexample": "a = 1.0: 1.0 != 2.0"}


_Equivalence.__module__ = PACKAGE
for _value in vars(_Equivalence).values():
    if callable(_value):
        _value.__module__ = PACKAGE


def mean3(a, b, c):
    return (a + b + c) / 3.0


def test_an_equivalence_counterexample_given_as_text_is_uncorroborated(register):
    register("equivalence", _Equivalence())
    p = claim_row(check_conjectures(mean3, [claim(
        "for a in [-10, 10], for b in [-10, 10], for c in [-10, 10], f =:= g",
        funcs={"g": mean3})]))
    _uncorroborated(p)
