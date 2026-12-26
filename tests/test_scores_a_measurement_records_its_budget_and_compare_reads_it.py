# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A measurement records the budget its clarity reading ran under: the
meter (the wall clock today), the cap on each step and the budget of a
function's whole reading, in seconds (`Identity.budget`). Two
measurements under different budgets measured clarity under different
definitions, so compare does not compare their clarity, nor overall."""
from mathema.scores import measure
from mathema.scores.clarity.evidence import BUDGET_STEPS, CHECK_SECONDS
from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Identity, Measurement
from tests._scores_measurements import measurement, row


def test_measure_records_the_wall_clock_budget(tmp_path):
    m = measure.measure(str(tmp_path), ignore_current=True, cache=False)
    assert m.identity.budget == {"meter": "wall clock",
                                 "step cap seconds": CHECK_SECONDS,
                                 "budget seconds": BUDGET_STEPS * CHECK_SECONDS}
    again = Measurement.from_dict(m.to_dict())
    assert again.identity.budget == m.identity.budget


def _under(budget):
    from dataclasses import replace
    m = measurement({"m.f": row("f(x) = x", clarity=0.5)})
    return replace(m, identity=replace(m.identity, budget=budget))


def test_a_change_of_budget_is_not_compared():
    base = _under({"meter": "wall clock", "step cap seconds": 60,
                   "budget seconds": 180})
    head = _under({"meter": "wall clock", "step cap seconds": 30,
                   "budget seconds": 90})
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert not v.scores["clarity"].compared
    assert v.scores["clarity"].why.startswith("budget changed")
    assert not v.scores["overall"].compared
    assert v.scores["intent"].compared


def test_the_same_budget_is_compared():
    budget = {"meter": "wall clock", "step cap seconds": 60,
              "budget seconds": 180}
    v = compare(_under(budget), _under(dict(budget)), Policy(),
                base_tree="tree-base")
    assert v.scores["clarity"].compared


def test_an_identity_with_no_budget_reads_none():
    doc = measurement({}).identity.to_dict()
    doc.pop("budget", None)
    assert Identity.from_dict(doc).budget is None
