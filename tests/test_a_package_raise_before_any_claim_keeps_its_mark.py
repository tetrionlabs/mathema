# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A package's raise is still known as the package's when it reaches a
nested check before that check has any claim in hand: the claim the
outer check was adjudicating takes the row naming the package, and the
other claims keep their verdicts."""
import pytest

from mathema import conjecture, families
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return x + 1


def _package_code():
    raise RuntimeError("the package's code is broken")


_package_code.__module__ = "brokenpkg.family"


@pytest.fixture
def raises_in_nested_checks(monkeypatch):
    ordered = conjecture._adjudication_order

    def raising(claims):
        if any("[link" in c.name for c in claims):
            families._guarded(_package_code, "route", _package_code)
        return ordered(claims)

    monkeypatch.setattr(conjecture, "_adjudication_order", raising)


def test_the_outer_claim_takes_the_packages_row(raises_in_nested_checks):
    rows = {p.name: p for p in check_conjectures(gain, [
        claim("for x in [1, 5], 0 <= f(x) <= 10", name="chained"),
        claim("for x in [1, 5], f(x) >= 2", name="ordinary")])}
    assert rows["chained"].verdict == "unknown", rows["chained"].note
    assert "brokenpkg" in rows["chained"].note, rows["chained"].note
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note
