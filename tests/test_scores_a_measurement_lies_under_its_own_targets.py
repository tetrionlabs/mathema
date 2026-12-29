# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A measurement's targets are null or a list of dotted module or
package names, each optionally narrowed to one function as
`module:qualname`; a document stating them any other way is refused.
Each function row of a measurement lies under its own targets: compare
reads each side against its own scope before taking the scope both
share, and could not run (exit 2) names the side and the key when a
row lies outside its side's targets.
"""
from __future__ import annotations

import dataclasses
import json

import pytest
from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Measurement, MeasurementError, Population
from tests._scores_measurements import claim, measurement, row

A, B = "py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb"


def _over(m, targets):
    rule = ("functions defined under " + ", ".join(targets) if targets
            else "every function defined under the root")
    return dataclasses.replace(m, population=Population(
        rule=rule, count=len(m.functions),
        targets=tuple(sorted(targets)) if targets else None))


def _round_trip(m):
    return Measurement.from_dict(json.loads(json.dumps(m.to_dict())))


def _compare(base, head):
    return compare(base, head, Policy(), base_tree=base.identity.tree)


def _doc(targets):
    return {"rule": "functions defined under calc", "count": 1, "excluded": {},
            "targets": targets}


@pytest.mark.parametrize("targets", ["calc", ["calc.py"], ["cpkg.a/"], "cpkg.a/",
                                     ["calc", 3], ["calc..f"], [""], ["calc:"],
                                     ["calc/a:f"], {"calc": 1}])
def test_a_document_whose_targets_are_not_dotted_names_is_refused(targets):
    with pytest.raises(MeasurementError, match="population targets"):
        Population.from_dict(_doc(targets))


@pytest.mark.parametrize("rule", ["functions defined under calc.py",
                                  "functions defined under cpkg.a/"])
def test_a_rule_naming_a_path_is_refused(rule):
    with pytest.raises(MeasurementError, match="population targets"):
        Population.from_dict({"rule": rule, "count": 0, "excluded": {}})


@pytest.mark.parametrize("targets,read", [
    (["calc"], ("calc",)), (["calc:another"], ("calc:another",)),
    (["pkg.sub", "pkg.a:Shape.area"], ("pkg.a:Shape.area", "pkg.sub")),
    (None, None)])
def test_a_list_of_dotted_names_or_null_is_read(targets, read):
    assert Population.from_dict(_doc(targets)).targets == read


def test_a_population_holding_a_path_cannot_be_made():
    with pytest.raises(MeasurementError, match="population targets"):
        Population(rule="functions defined under calc.py", count=0,
                   targets=("calc.py",))


def _sides(head_targets):
    base = _over(measurement({"calc.f": row(A, claims=[claim("adds", "proven")])}),
                 ["calc"])
    head = _over(measurement({"calc.f": row(B, claims=[claim("adds", "falsified")])},
                             tree="tree-head"), head_targets)
    return _round_trip(base), _round_trip(head)


def test_the_head_over_its_own_targets_fails_on_the_falsified_claim():
    v = _compare(*_sides(["calc"]))
    assert (v.result, v.exit) == ("fails", 1)


@pytest.mark.parametrize("head_targets", [["other"], ["calc:another"]])
def test_a_head_row_outside_the_head_s_own_targets_refuses(head_targets):
    base, head = _sides(head_targets)
    v = _compare(base, head)
    assert (v.result, v.exit) == ("could not run", 2)
    assert any("head" in r and "calc.f" in r for r in v.reasons), v.reasons


@pytest.mark.parametrize("base_targets", [["other"], ["calc:another"]])
def test_a_base_row_outside_the_base_s_own_targets_refuses(base_targets):
    head, base = _sides(base_targets)
    v = _compare(base, head)
    assert (v.result, v.exit) == ("could not run", 2)
    assert any("base" in r and "calc.f" in r for r in v.reasons), v.reasons
