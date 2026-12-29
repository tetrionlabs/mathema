# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A base function can be the source of a move only when it lies under
a target the head also measured: a base key under a target only the base
covered was never looked for on the head, so it is not gone, and a head
function of its form is not read as moved from it.
"""
from __future__ import annotations

import dataclasses

import pytest
from mathema.scores.compare import Policy, _can_move_from, compare
from mathema.scores.measurement import Population
from tests._scores_measurements import claim, measurement, row

A, E = "py:aaaaaaaaaaaa", "py:eeeeeeeeeeee"


def _over(m, targets):
    rule = ("functions defined under " + ", ".join(targets) if targets
            else "every function defined under the root")
    return dataclasses.replace(m, population=Population(
        rule=rule, count=len(m.functions),
        targets=tuple(sorted(targets)) if targets else None))


@pytest.mark.parametrize("key,targets,can", [
    ("cpkg.a.f", ["cpkg.a"], True), ("cpkg.a.f", None, True),
    ("cpkg.a.f", ["cpkg"], True), ("cpkg.a.f", ["cpkg.a:f"], True),
    ("cpkg.x.z", ["cpkg.a"], False), ("cpkg.a.f", ["cpkg.a:g"], False),
    ("cpkg.ab.f", ["cpkg.a"], False)])
def test_a_move_source_lies_under_the_head_s_targets(key, targets, can):
    head = _over(measurement({}), targets)
    assert _can_move_from(key, head) is can


def test_a_head_function_of_a_base_only_function_s_form_is_new():
    base = _over(measurement({"cpkg.x.z": row(A, claims=[claim("adds", "falsified")]),
                              "cpkg.a.f": row(E)}), ["cpkg.a", "cpkg.x"])
    head = _over(measurement({"cpkg.a.f": row(E),
                              "cpkg.a.n": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a"])
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert {r.key: (r.kind, r.base_key) for r in v.functions} == {"cpkg.a.n": ("new", None)}
    assert (v.result, v.exit) == ("fails", 1)
    assert v.reasons == ("cpkg.a.n: claim adds newly falsified",)
    assert {(o.key, o.side) for o in v.outside_scope} == {("cpkg.x.z", "base")}
