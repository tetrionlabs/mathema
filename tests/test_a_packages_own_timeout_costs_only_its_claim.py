# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `TimeoutError` a package's own code raises (a socket that did not
answer, say) is the package's like any other exception: the claim that
reached it gets a row naming the package, and the other claims keep
their verdicts. mathema's own wall-clock expiry still ends the check."""
import socket

import pytest

from mathema import _timeout, families
from mathema.claim_families import SafetyFamily
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return x + 1


def _raising(error):
    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        raise error
    derive.__module__ = "brokenpkg.family"
    return derive


@pytest.fixture
def register():
    try:
        yield lambda derive: families.register(
            "is_pkg_safe", SafetyFamily("is_pkg_safe", derive=derive))
    finally:
        families._REGISTRY.pop("is_pkg_safe", None)


def _rows():
    return {p.name: p for p in check_conjectures(gain, [
        claim("for x in [1, 2], x >= 1", name="ordinary"),
        claim("for x in [1, 5], is_pkg_safe(x)", name="is_pkg_safe[x]", route="derive")])}


@pytest.mark.parametrize("error", [socket.timeout("the licence server did not answer"),
                                   TimeoutError("the package's own deadline")],
                         ids=["socket-timeout", "timeout-error"])
def test_a_packages_own_timeout_gives_its_claim_a_row(register, error):
    register(_raising(error))
    rows = _rows()
    p = rows["is_pkg_safe[x]"]
    assert p.verdict == "unknown", p.note
    assert "brokenpkg" in p.note and "TimeoutError" in p.note, p.note
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note


@pytest.mark.parametrize("error", [TimeoutError(_timeout._EXPIRED),
                                   _timeout._WallClockExpired(_timeout._EXPIRED)],
                         ids=["converted-expiry", "wall-clock"])
def test_mathemas_own_expiry_still_ends_the_check(register, error):
    register(_raising(error))
    with pytest.raises(type(error)):
        _rows()


def test_a_cap_mathema_sets_inside_a_package_route_still_ends_the_check(register):
    import time

    def derive(fn, facts, lhs, rhs, rel, domain=None, tolerance=None):
        return _timeout._with_timeout(lambda: time.sleep(5), 1)
    derive.__module__ = "brokenpkg.family"
    register(derive)
    with pytest.raises(TimeoutError):
        _rows()
