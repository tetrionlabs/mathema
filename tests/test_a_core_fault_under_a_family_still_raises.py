# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Only a raise from a package's own code is the package's. A fault in
mathema's own code stops the check as it always has: in a built-in
family's route, whatever wraps it (a `functools.partial`, a bound
method), and in a core function a package's route calls, where the
innermost frame of the raise is mathema's. A raise from the package's
own code, or from a library it calls, still gives the claim `unknown`
naming the package."""
import json

import pytest

from mathema import claim_families, families
from mathema.conjecture import check_conjectures, claim


def square(x: float) -> float:
    return x * x


PACKAGE = "brokenpkg.family"


def _from_package(obj):
    obj.__module__ = PACKAGE
    for value in vars(obj).values() if isinstance(obj, type) else ():
        if callable(value):
            value.__module__ = PACKAGE
    return obj


@_from_package
class _Probing:
    """A family from `brokenpkg` registered as `cost` whose probe calls
    `inner`."""

    supplied_names = frozenset({"cost"})

    def __init__(self, inner):
        self.inner = inner

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        self.inner()
        return "holds", 1, None


@pytest.fixture
def cost_family():
    def install(inner):
        families.register("cost", _Probing(inner))

    try:
        yield install
    finally:
        families._REGISTRY.pop("cost", None)


COST = claim("for x in [1, 5], cost(f(x)) >= 0", name="cost", route="probe")


def test_a_core_fault_in_a_built_in_route_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise KeyError("a fault in mathema")
    monkeypatch.setattr(claim_families, "_interval_ends", broken)
    with pytest.raises(KeyError, match="a fault in mathema"):
        check_conjectures(square, [claim("for x in [-10, 10], d(f(x), x, x) >= 0",
                                         name="convex[x]", route="probe")])


def test_a_core_function_a_package_calls_that_raises_raises(cost_family):
    cost_family(lambda: claim_families.split_probe_result(("only one",)))
    with pytest.raises(ValueError, match="a family probe returned 1 elements"):
        check_conjectures(square, [COST])


def test_the_packages_own_raise_is_unknown(cost_family):
    def own():
        raise RuntimeError("the package's own fault")
    cost_family(_from_package(own))
    (p,) = check_conjectures(square, [COST])
    assert p.verdict == "unknown", p.note
    assert "brokenpkg" in p.note and "RuntimeError" in p.note, p.note


def test_a_raise_from_a_library_the_package_calls_is_the_packages(cost_family):
    cost_family(_from_package(lambda: json.loads("{")))
    (p,) = check_conjectures(square, [COST])
    assert p.verdict == "unknown", p.note
    assert "brokenpkg" in p.note and "JSONDecodeError" in p.note, p.note
