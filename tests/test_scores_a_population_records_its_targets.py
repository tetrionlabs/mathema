# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A measurement's population records the targets it was measured over:
a sorted tuple of module or package names, or None when it measured the
whole root. measure fills it, and it reads back from the JSON document.

A document written before the population carried its targets reads as
the whole root, unless its rule says `functions defined under X, Y`, in
which case the names in the rule are its targets."""
from __future__ import annotations

import json
import sys

import pytest

from mathema.scores import measure
from mathema.scores.measurement import Measurement, Population

PACKAGE = "tgtpkg"


@pytest.fixture
def project(tmp_path):
    pkg = tmp_path / PACKAGE
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "alpha.py").write_text("def one(x: float) -> float:\n    return x\n")
    (pkg / "beta.py").write_text("def two(x: float) -> float:\n    return 2.0 * x\n")
    yield tmp_path
    for name in [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]:
        del sys.modules[name]


def _round_trip(m: Measurement) -> Measurement:
    return Measurement.from_dict(json.loads(json.dumps(m.to_dict())))


def test_measure_records_the_targets_sorted(project):
    m = measure.measure(str(project), targets=[f"{PACKAGE}.beta", f"{PACKAGE}.alpha"],
                        cache=False, budget=0)
    assert m.population.targets == (f"{PACKAGE}.alpha", f"{PACKAGE}.beta")
    assert _round_trip(m).population.targets == (f"{PACKAGE}.alpha", f"{PACKAGE}.beta")


def test_measure_of_the_whole_root_records_no_targets(project):
    m = measure.measure(str(project), cache=False, budget=0)
    assert m.population.targets is None
    assert _round_trip(m).population.targets is None


def test_the_targets_round_trip_through_the_document():
    p = Population(rule="functions defined under a, b", count=0, targets=("a", "b"))
    doc = json.loads(json.dumps(p.to_dict()))
    assert doc["targets"] == ["a", "b"]
    assert Population.from_dict(doc) == p
    whole = Population(rule="every function defined under the root", count=0)
    assert Population.from_dict(json.loads(json.dumps(whole.to_dict()))).targets is None


def test_a_document_without_targets_reads_them_from_its_rule():
    doc = {"rule": "functions defined under pkg.shapes, pkg.helpers", "count": 2,
           "excluded": {}}
    assert Population.from_dict(doc).targets == ("pkg.helpers", "pkg.shapes")


@pytest.mark.parametrize("rule", ["every function defined under the root",
                                  "own packages", ""])
def test_a_document_without_targets_and_no_rule_naming_them_is_the_whole_root(rule):
    doc = {"rule": rule, "count": 0, "excluded": {}}
    assert Population.from_dict(doc).targets is None
