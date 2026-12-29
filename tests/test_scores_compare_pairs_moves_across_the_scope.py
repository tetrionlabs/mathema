# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""compare pairs moves over both sides' whole populations before it
takes the scope both share: a function moved from a target both sides
covered into one only the head covered is graded as moved, its claims
read against its base key, and is never read as removed, new or outside
the compared scope. A base function under a target only the base
covered is never the source of a move. A move with neither end in the
shared scope stays outside it.
"""
from __future__ import annotations

import dataclasses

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


def _outside(v) -> set[tuple[str, str]]:
    return {(o.key, o.side) for o in v.outside_scope}


def test_a_function_moved_into_a_head_only_target_is_graded_as_moved():
    base = _over(measurement({"cpkg.a.f": row(A, claims=[claim("adds", "proven")])}),
                 ["cpkg.a"])
    head = _over(measurement({"cpkg.b.f": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a", "cpkg.b"])
    v = _compare(base, head)
    assert {r.key: (r.kind, r.base_key) for r in v.functions} == {
        "cpkg.b.f": ("moved", "cpkg.a.f")}
    assert (v.result, v.exit) == ("fails", 1)
    assert "cpkg.b.f: claim adds newly falsified" in v.reasons
    assert _outside(v) == set()
    assert v.compared == {"base": 1, "head": 1}


def test_a_function_of_a_base_only_target_s_form_on_the_head_is_new():
    base = _over(measurement({"cpkg.b.f": row(A, claims=[claim("adds", "proven")])}),
                 ["cpkg.a", "cpkg.b"])
    head = _over(measurement({"cpkg.a.f": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a"])
    v = _compare(base, head)
    assert {r.key: (r.kind, r.base_key) for r in v.functions} == {
        "cpkg.a.f": ("new", None)}
    assert (v.result, v.exit) == ("fails", 1)
    assert _outside(v) == {("cpkg.b.f", "base")}


def test_a_moved_function_s_claims_are_read_against_its_base_key():
    base = _over(measurement({"cpkg.a.f": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a"])
    head = _over(measurement({"cpkg.b.f": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a", "cpkg.b"])
    v = _compare(base, head)
    assert {r.key: r.kind for r in v.functions} == {"cpkg.b.f": "moved"}
    assert (v.result, v.exit) == ("passes", 0)
    assert v.debt.carried == 1


def test_a_move_with_neither_end_in_the_shared_scope_stays_outside_it():
    base = _over(measurement({"cpkg.a.g": row(B), "cpkg.b.f": row(A)}),
                 ["cpkg.a", "cpkg.b"])
    head = _over(measurement({"cpkg.a.g": row(B),
                              "cpkg.c.f": row(A, claims=[claim("adds", "falsified")])}),
                 ["cpkg.a", "cpkg.c"])
    v = _compare(base, head)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert _outside(v) == {("cpkg.b.f", "base"), ("cpkg.c.f", "head")}


def test_a_base_only_function_is_not_counted_among_the_move_sources():
    base = _over(measurement({"cpkg.a.f": row(A), "cpkg.b.f": row(A)}),
                 ["cpkg.a", "cpkg.b"])
    head = _over(measurement({"cpkg.a.g": row(A)}), ["cpkg.a"])
    v = _compare(base, head)
    assert {r.key: (r.kind, r.base_key) for r in v.functions} == {
        "cpkg.a.g": ("moved", "cpkg.a.f")}
    assert _outside(v) == {("cpkg.b.f", "base")}
