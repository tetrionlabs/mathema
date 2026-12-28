# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family's declarations (`supplied_names`, `relations`) are read once.
A declaration that raises when read supplies nothing, with one warning,
and the family stays usable for every claim it takes without it, so a
broken declaration never breaks a check. The warning points at the code
that called into mathema, and for a declaration read from an iterator it
shows the items read and names the one that is not a name. Registering
the same family twice keeps its first reading, and a dict declares its
keys."""
import warnings
from unittest.mock import MagicMock, patch

import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult


def f(x):
    return x + 1


class _Steps:
    """A family for `steps[...]` claims that proves every claim it is
    asked; `relations` raises when `broken` is set."""

    supplied_names = {"steps", "Order"}

    def __init__(self, relations=None, broken=False):
        self._relations, self._broken = relations, broken

    @property
    def relations(self):
        if self._broken:
            raise RuntimeError("boom")
        return self._relations

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": self.derive}

    def derive(self, fn, facts, lhs_src, rhs_src, relation, domain=None, tolerance=None):
        return ProofResult("proven", sketch="the family counted")


@pytest.fixture
def clean():
    families._reset_discovery()
    try:
        yield
    finally:
        families._REGISTRY.pop("steps", None)
        families._reset_discovery()


def _row(statement, name):
    (p,) = check_conjectures(f, [claim(statement, name=name, route="derive")])
    return p


IN_ORDER = ("for x in [1, 5], steps(f(x)) in Order(1)", "steps[Order(1)]")
COMPARISON = ("for x in [1, 5], f(x) <= 6", "steps[x]")


def _entry_point(family):
    ep = MagicMock()
    ep.name, ep.value = "steps", "fake:steps"
    ep.load.return_value = family
    return ep


@pytest.mark.usefixtures("clean")
def test_an_external_family_whose_declaration_raises_never_breaks_a_check():
    with patch("mathema.families.entry_points", return_value=[_entry_point(_Steps(broken=True))]):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows = [_row(*IN_ORDER) for _ in range(2)] + [_row(*COMPARISON)]
    assert [p.verdict for p in rows] == ["skipped:misspecified", "skipped:misspecified", "proven"]
    about = [w for w in caught if "relations" in str(w.message) and "boom" in str(w.message)]
    assert len(about) == 1, [str(w.message) for w in caught]
    assert "failed to load" not in str(about[0].message)


@pytest.mark.usefixtures("clean")
def test_a_registered_family_whose_declaration_raises_supplies_nothing():
    family = _Steps(broken=True)
    with pytest.warns(UserWarning, match="boom"):
        families.register("steps", family)
    assert families.declared_relations(family) == frozenset()
    assert _row(*COMPARISON).verdict == "proven"


@pytest.mark.parametrize("read", [
    lambda fam: families.declared_relations(fam),
    lambda fam: families.register("steps", fam),
])
@pytest.mark.usefixtures("clean")
def test_the_warning_points_at_the_caller(read):
    with pytest.warns(UserWarning, match="not a set of names") as caught:
        read(_Steps(relations=7))
    assert [w.filename for w in caught] == [__file__]


def test_an_iterator_declaration_warns_with_its_items_and_the_bad_one():
    with pytest.warns(UserWarning) as caught:
        families.declared_relations(_Steps(relations=(r for r in ["in", 3])))
    (message,) = [str(w.message) for w in caught]
    assert "['in', 3]" in message
    assert "3 is not a name" in message
    assert "generator" not in message


@pytest.mark.usefixtures("clean")
def test_registering_the_same_family_twice_keeps_its_first_reading():
    family = _Steps(relations=(r for r in ["in"]))
    families.register("steps", family)
    families.register("steps", family)
    assert families.declared_relations(family) == frozenset({"in"})
    assert _row(*IN_ORDER).verdict == "proven"


def test_a_dict_declares_its_keys():
    family = _Steps(relations={"in": "membership"})
    assert families.declared_relations(family) == frozenset({"in"})
