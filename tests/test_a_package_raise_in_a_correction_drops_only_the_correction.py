# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsified claim is offered corrections, each adjudicated as a claim
of its own. A package's code that raises while a correction is
adjudicated drops that correction and nothing else: every claim keeps
the verdict it has with the package absent, and no other claim's row is
laid on the package."""
import pytest

from mathema import _corrections, families
from mathema.conjecture import check_conjectures, claim


def one(x):
    return [x + 1]


class _RaisesInCorrections:
    """A family from `brokenpkg` whose `can_handle` raises only while a
    correction is adjudicated."""

    supplied_names = frozenset()

    def can_handle(self, fn, facts, claim_name):
        if _corrections.adjudicating():
            raise RuntimeError("raises only while a correction is adjudicated")
        return False

    def routes(self):
        return {}


_RaisesInCorrections.__module__ = "brokenpkg.family"
for _value in vars(_RaisesInCorrections).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


def _rows():
    return {p.name: p for p in check_conjectures(one, [
        claim("for x in [1, 5], f(x) == x + 1", name="cost", route="probe"),
        claim("for x in [1, 5], x + 1 >= 2", name="ordinary"),
        claim("for x in [1, 5], x <= 100", name="other")])}


@pytest.fixture
def raising_family():
    families.register("cost", _RaisesInCorrections())
    try:
        yield
    finally:
        families._REGISTRY.pop("cost", None)


def test_every_claim_keeps_its_verdict(raising_family):
    families._REGISTRY.pop("cost", None)
    alone = _rows()
    families.register("cost", _RaisesInCorrections())
    rows = _rows()
    assert {n: p.verdict for n, p in rows.items()} == \
        {n: p.verdict for n, p in alone.items()}
    assert rows["cost"].verdict == "falsified", rows["cost"].note


def test_no_row_is_laid_on_the_package(raising_family):
    for p in _rows().values():
        assert "brokenpkg" not in (p.note or ""), p.note
