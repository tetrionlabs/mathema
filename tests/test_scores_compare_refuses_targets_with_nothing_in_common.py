# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When the base and the head were measured over targets with nothing in
common, compare could not run (exit 2) and names both target lists. It
is read from the targets: targets that overlap compare even when no
function lies in the scope they share.
"""
from __future__ import annotations

import dataclasses

import pytest
from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Population
from tests._scores_measurements import claim, measurement, row

A, B = "py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb"


def _over(m, targets):
    rule = ("functions defined under " + ", ".join(targets) if targets
            else "every function defined under the root")
    return dataclasses.replace(m, population=Population(
        rule=rule, count=len(m.functions),
        targets=tuple(sorted(targets)) if targets else None))


def _compare(base, head):
    return compare(base, head, Policy(), base_tree=base.identity.tree)


@pytest.mark.parametrize("base_targets,head_targets,base_keys,head_keys", [
    (["cpkg.a"], ["cpkg.b"], ["cpkg.a.f"], ["cpkg.b.g"]),
    (["cpkg.a:f"], ["cpkg.a:g"], ["cpkg.a.f"], ["cpkg.a.g"]),
    (["cpkg.a", "cpkg.c"], ["cpkg.b", "cpkg.ab"], ["cpkg.a.f"], ["cpkg.ab.g"]),
    (["cpkg.a"], ["cpkg.b"], [], []),
])
def test_targets_with_nothing_in_common_refuse(base_targets, head_targets,
                                               base_keys, head_keys):
    base = _over(measurement({k: row(A) for k in base_keys}), base_targets)
    head = _over(measurement({k: row(B, claims=[claim("c", "falsified")])
                              for k in head_keys}), head_targets)
    v = _compare(base, head)
    assert (v.result, v.exit) == ("could not run", 2)
    assert v.reasons == (
        f"the base was measured over {', '.join(sorted(base_targets))} and the "
        f"head over {', '.join(sorted(head_targets))}, which have no target in "
        f"common: measure both over targets that overlap, then compare again",)


@pytest.mark.parametrize("base_targets,head_targets", [
    (["cpkg"], ["cpkg.empty"]), (["cpkg.a:f"], ["cpkg.a"]), (None, ["cpkg.b"]),
    (["cpkg.a"], None)])
def test_targets_that_overlap_compare_with_no_function_in_common(base_targets,
                                                                 head_targets):
    base = _over(measurement({}), base_targets)
    head = _over(measurement({}), head_targets)
    v = _compare(base, head)
    assert (v.result, v.exit) == ("passes", 0)
