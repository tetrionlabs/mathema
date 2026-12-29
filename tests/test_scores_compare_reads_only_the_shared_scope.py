# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When the base and the head were measured over different targets,
compare grades only the functions under targets both sides covered. A
function outside that shared scope is listed in the verdict as outside
the compared scope, with the side that had it, and is never read as
removed, new or moved. With the same targets on both sides, or the
whole root on both, nothing changes."""
from __future__ import annotations

import dataclasses
import json

from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Population
from tests._scores_measurements import claim, measurement, row

A, B, C = "py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb", "py:cccccccccccc"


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


def test_a_narrower_head_reads_the_functions_outside_it_as_outside_the_scope():
    base = _over(measurement({"pkg.helpers.scale": row(A), "pkg.shapes.doubled": row(B),
                              "pkg.shapes.half_sum": row(C)}), ["pkg"])
    head = _over(measurement({"pkg.helpers.scale": row(A)}), ["pkg.helpers"])
    v = _compare(base, head)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert _outside(v) == {("pkg.shapes.doubled", "base"), ("pkg.shapes.half_sum", "base")}


def test_a_wider_head_reads_the_functions_outside_the_base_as_outside_the_scope():
    base = _over(measurement({"pkg.helpers.scale": row(A)}), ["pkg.helpers"])
    head = _over(measurement({"pkg.helpers.scale": row(A),
                              "pkg.shapes.doubled": row(B, claims=[claim("c", "falsified")])}),
                 ["pkg"])
    v = _compare(base, head)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert _outside(v) == {("pkg.shapes.doubled", "head")}
    assert v.debt.untouched_falsified == 0


def test_a_change_inside_the_shared_scope_is_still_graded():
    base = _over(measurement({"pkg.helpers.scale": row(A), "pkg.shapes.doubled": row(B)}),
                 ["pkg"])
    head = _over(measurement({"pkg.helpers.scale": row(C)}), ["pkg.helpers"])
    v = _compare(base, head)
    assert {r.key: r.kind for r in v.functions} == {"pkg.helpers.scale": "edited"}
    assert _outside(v) == {("pkg.shapes.doubled", "base")}


def test_a_root_measurement_against_a_targeted_one_shares_the_targets():
    base = _over(measurement({"pkg.helpers.scale": row(A), "other.f": row(B)}), None)
    head = _over(measurement({"pkg.helpers.scale": row(A)}), ["pkg"])
    v = _compare(base, head)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert _outside(v) == {("other.f", "base")}


def test_a_base_key_the_head_did_not_measure_is_no_move_source():
    base = _over(measurement({"pkg.a.f": row(A)}), ["pkg"])
    head = _over(measurement({"pkg.b.g": row(A)}), ["pkg.b"])
    v = _compare(base, head)
    assert {r.key: (r.kind, r.base_key) for r in v.functions} == {"pkg.b.g": ("new", None)}
    assert _outside(v) == {("pkg.a.f", "base")}


def test_a_key_both_sides_have_outside_their_own_targets_refuses():
    base = _over(measurement({"pkg.a.f": row(A), "pkg.c.h": row(B)}), ["pkg.a"])
    head = _over(measurement({"pkg.a.f": row(A), "pkg.c.h": row(C)}), ["pkg.a", "pkg.b"])
    v = _compare(base, head)
    assert (v.result, v.exit, v.functions) == ("could not run", 2, ())
    assert v.reasons == (
        "the base measurement holds pkg.c.h, not under its own targets (pkg.a)",
        "the head measurement holds pkg.c.h, not under its own targets (pkg.a, pkg.b)")


def test_the_same_targets_or_the_whole_root_on_both_sides_list_nothing_outside():
    rows = {"pkg.a.f": row(A), "pkg.b.g": row(B)}
    for targets in (None, ["pkg.a", "pkg.b"]):
        base = _over(measurement(dict(rows)), targets)
        head = _over(measurement({"pkg.a.f": row(A)}), targets)
        v = _compare(base, head)
        assert {r.key: r.kind for r in v.functions} == {"pkg.b.g": "removed"}
        assert v.outside_scope == ()


def test_the_verdict_document_lists_what_lay_outside_the_scope():
    base = _over(measurement({"pkg.helpers.scale": row(A), "pkg.shapes.doubled": row(B)}),
                 ["pkg"])
    head = _over(measurement({"pkg.helpers.scale": row(A)}), ["pkg.helpers"])
    doc = json.loads(json.dumps(_compare(base, head).to_dict()))
    assert doc["outside_scope"] == [{"key": "pkg.shapes.doubled", "side": "base"}]
