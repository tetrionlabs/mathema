# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's counterexample given only as text (`x = 2.0 raised
ZeroDivisionError`) is run through the call by mathema inside a check,
as any other counterexample is: where the call at the point the text
names raises the exception the text names, the claim is falsified with
that executed run behind it. A witness that does not reproduce there, or
names no exception, or lies outside the claim's domain, stays unknown,
marked uncorroborated."""
import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

NOT_RUN = "the family's counterexample was not run"
PACKAGE = "fakepkg.family"


def reciprocal(x: float) -> float:
    return 1.0 / (x - 2.0)


def fine(x: float) -> float:
    return x + 1.0


def ascii_only(s: str) -> bytes:
    return s.encode("ascii")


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


def _family(name: str, mode: str, text: str):
    """A package's safety family whose derive (`mode` derive) or probe
    (`mode` probe) falsifies with `text` as its counterexample."""
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        if mode == "derive":
            return ProofResult("disproven", sketch="the stand-in says it breaks",
                               counterexample=text)
        return ProofResult("undecided", sketch="the stand-in could not decide it")

    def probe(fn, facts, cj, domain, rng, trials):
        return "falsified", 1, text
    derive.__module__ = probe.__module__ = PACKAGE
    return SafetyFamily(name, derive=derive, probe=probe)


def _row(fn, text: str, mode: str):
    (p,) = check_conjectures(fn, [claim(
        text, name="is_pkg_safe[x]" if "x" in text.split(",")[0] else "is_pkg_safe[s]",
        route="derive" if mode == "derive" else "best")])
    return p


def _uncorroborated(p):
    assert p.verdict == "unknown", (p.verdict, p.route, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") == "uncorroborated", p.meta
    assert p.meta.get("mathema.corroboration_reason") == NOT_RUN, p.meta


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_that_reproduces_is_falsified(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode,
                                    "x = 2.0 raised ZeroDivisionError"))
    p = _row(reciprocal, "for x in [1, 5], is_pkg_safe(x)", mode)
    assert p.verdict == "falsified", (p.verdict, p.route, p.counterexample, p.note)
    assert "x = 2.0" in (p.counterexample or ""), p.counterexample
    assert p.meta.get("mathema.corroboration") == "reproduced", p.meta
    assert p.meta.get("mathema.witness_executed") is True, p.meta


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_that_does_not_reproduce_is_unknown(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode,
                                    "x = 2.0 raised ZeroDivisionError"))
    _uncorroborated(_row(fine, "for x in [1, 5], is_pkg_safe(x)", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_naming_another_exception_is_unknown(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode,
                                    "x = 2.0 raised KeyError"))
    _uncorroborated(_row(reciprocal, "for x in [1, 5], is_pkg_safe(x)", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_naming_no_exception_is_unknown(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode,
                                    "x = 2.0 is unsafe"))
    _uncorroborated(_row(reciprocal, "for x in [1, 5], is_pkg_safe(x)", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_outside_the_domain_is_unknown(register, mode):
    register("is_pkg_safe", _family("is_pkg_safe", mode,
                                    "x = 2.0 raised ZeroDivisionError"))
    _uncorroborated(_row(reciprocal, "for x in [3, 5], is_pkg_safe(x)", mode))


@pytest.mark.parametrize("mode", ["derive", "probe"])
def test_a_text_witness_of_a_string_with_trailing_words_is_run(register, mode):
    register("is_pkg_safe", _family(
        "is_pkg_safe", mode,
        "s = 'é' (LATIN SMALL LETTER E WITH ACUTE, Ll) raised "
        "UnicodeEncodeError on an encoding hazard"))
    p = _row(ascii_only, "for s in {'a', 'é'}, is_pkg_safe(s)", mode)
    assert p.verdict == "falsified", (p.verdict, p.route, p.counterexample, p.note)
    assert p.meta.get("mathema.corroboration") == "reproduced", p.meta
