# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's text witness falsifies a claim only where the call the
claim is about fails at a point the claim admits: the function under
check itself, called in the checking process as the probe calls it,
at a point inside the claim's domain and premises and of each
parameter's declared type, with every coordinate taken from the text.
Only mathema's own families try values outside the domain on purpose."""
import functools
import os

import pytest

from mathema import families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

WITNESS = "x = 2.0 raised ZeroDivisionError"


def _raw(x: float) -> float:
    return 1.0 / (x - 2.0)


def _catching(g):
    @functools.wraps(g)
    def w(x: float) -> float:
        try:
            return g(x)
        except ZeroDivisionError:
            return 0.0
    return w


def reciprocal(x: float) -> float:
    return 1.0 / (x - 2.0)


def plus(x: float) -> float:
    return x + 1.0


CONFIGURED = [False]


def configured_reciprocal(x: float) -> float:
    if CONFIGURED[0]:
        return 0.0 if x == 2.0 else 1.0 / (x - 2.0)
    return 1.0 / (x - 2.0)


def env_reciprocal(x: float) -> float:
    if os.environ.get("MY_APP_SESSION_MODE") == "safe":
        return 0.0 if x == 2.0 else 1.0 / (x - 2.0)
    return 1.0 / (x - 2.0)


def two_args(x: float, y: float) -> float:
    return 1.0 / (x - 2.0) + y


@pytest.fixture
def register():
    saved = dict(families._REGISTRY)
    try:
        yield lambda name, family: families.register(name, family)
    finally:
        families._REGISTRY.clear()
        families._REGISTRY.update(saved)


def _family(base, text, mode):
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        if mode == "derive":
            return ProofResult("disproven", sketch="stand-in", counterexample=text)
        return ProofResult("undecided", sketch="stand-in")

    def probe(fn, facts, cj, domain, rng, trials):
        return "falsified", 1, text
    derive.__module__ = probe.__module__ = "fakepkg.family"
    return SafetyFamily(base, derive=derive, probe=probe)


def _row(register, fn, law, text, mode, base="is_pkg_safe"):
    register("is_pkg_safe", _family(base, text, mode))
    (row,) = check_conjectures(fn, [claim(
        law, name="is_pkg_safe[x]", route="derive" if mode == "derive" else "best")])
    return row


MODES = ["derive", "probe"]


@pytest.mark.parametrize("mode", MODES)
def test_the_function_under_check_is_run_not_what_it_wraps(register, mode):
    safe = _catching(_raw)
    p = _row(register, safe, "for x in [1, 5], is_pkg_safe(x)", WITNESS, mode)
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_the_witness_runs_with_the_checking_process_state(register, mode):
    CONFIGURED[0] = True
    try:
        p = _row(register, configured_reciprocal,
                 "for x in [1, 5], is_pkg_safe(x)", WITNESS, mode)
    finally:
        CONFIGURED[0] = False
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_the_witness_runs_with_the_checking_process_environment(register, monkeypatch, mode):
    monkeypatch.setenv("MY_APP_SESSION_MODE", "safe")
    p = _row(register, env_reciprocal, "for x in [1, 5], is_pkg_safe(x)", WITNESS, mode)
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_a_witness_outside_the_claims_premise_is_not_run(register, mode):
    p = _row(register, reciprocal, "for x in [1, 5], assuming x != 2, is_pkg_safe(x)",
             WITNESS, mode)
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_a_witness_of_another_type_than_the_parameter_is_not_run(register, mode):
    p = _row(register, plus, "is_pkg_safe(x)", "x = 'a' raised TypeError", mode)
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_a_package_family_named_like_an_outside_domain_member_keeps_the_domain(register, mode):
    p = _row(register, reciprocal, "for x in [3, 5], is_pkg_safe(x)", WITNESS, mode,
             base="is_language_defined")
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_a_witness_missing_a_coordinate_is_not_run(register, mode):
    p = _row(register, two_args, "for x in [1, 5], y in [0, 1], is_pkg_safe(x)",
             WITNESS, mode)
    assert p.verdict != "falsified", (p.verdict, p.note)


@pytest.mark.parametrize("mode", MODES)
def test_a_witness_with_every_coordinate_is_run(register, mode):
    p = _row(register, two_args, "for x in [1, 5], y in [0, 1], is_pkg_safe(x)",
             "x = 2.0, y = 0.5 raised ZeroDivisionError", mode)
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert p.meta.get("mathema.corroboration") == "reproduced", p.meta
