# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A raise that escapes a package's code is read by where it came from.
A library's frames (sympy, json) say nothing about whose fault it is:
the innermost frame that is mathema's or the package's own decides, so
a fault in mathema that surfaces through a library still stops the
check. When the function under check raises while a package's probe
runs it, the raise is the function's: the row says so and names no
package fault, whether the function raised itself or a mathema helper
it called refused its input."""
import pytest
import sympy

from mathema import _tolerance, families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

PACKAGE = "brokenpkg.family"


def _from_package(fn):
    fn.__module__ = PACKAGE
    return fn


@_from_package
def _undecided(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    return ProofResult("undecided", sketch="the stand-in could not decide it")


@_from_package
def _probe_runs_f(fn, facts, cj, domain, rng, trials):
    for x in (1, 2, 3, 4, 5):
        fn(x)
    return "holds", 5, None


@_from_package
def _derive_through_core(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
    from mathema._exact_witness import exact_number
    exact_number("1 +* 2", 1.0)
    return ProofResult("undecided", sketch="unreached")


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


def ok(x):
    return x + 1


def raises_itself(x):
    if x > 3:
        raise ValueError("the function under check raised")
    return x


def core_refuses(x):
    return _tolerance._number(x - 3, "x")


def _safe():
    return claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="best")


def _ordinary():
    return claim("for x in [1, 2], x >= 1", name="ordinary")


def test_a_core_fault_surfacing_through_a_library_raises(register):
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_derive_through_core))
    with pytest.raises(sympy.SympifyError):
        check_conjectures(ok, [_safe()])


@pytest.mark.parametrize("fn", [raises_itself, core_refuses],
                         ids=["raises-itself", "core-refuses-its-input"])
def test_the_function_raising_in_a_package_probe_is_the_functions(register, fn):
    (alone,) = check_conjectures(fn, [_ordinary()], float_companions=False)
    register("is_pkg_safe", SafetyFamily("is_pkg_safe", derive=_undecided,
                                         probe=_probe_runs_f))
    rows = {p.name: p for p in check_conjectures(fn, [_safe(), _ordinary()])}
    row = rows["is_pkg_safe[x]"]
    assert row.verdict == "unknown", row.note
    assert "brokenpkg raised" not in row.note, row.note
    assert "f raised ValueError" in row.note, row.note
    assert "mathema.package_raised" not in (row.meta or {}), row.meta
    assert rows["ordinary"].verdict == alone.verdict, rows["ordinary"].note
