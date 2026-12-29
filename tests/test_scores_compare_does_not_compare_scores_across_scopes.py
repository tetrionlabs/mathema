# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When the base and the head were measured over different targets, the
four codebase scores describe different sets of functions, so none of
them is compared: each reads not compared, with a reason naming both
target lists, and no difference or grade. Function rows are still graded
over the shared part, and the verdict counts the function keys in the
shared scope on each side (`compared`). A floor is reported against the
head and never fails the verdict. With the same targets on both sides,
or the whole root on both, the scores are compared as before."""
from __future__ import annotations

import dataclasses
import json

from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import SCORES, Population
from tests._scores_measurements import measurement, row

A, B, C = "py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb", "py:cccccccccccc"


def _over(m, targets):
    rule = ("functions defined under " + ", ".join(targets) if targets
            else "every function defined under the root")
    return dataclasses.replace(m, population=Population(
        rule=rule, count=len(m.functions),
        targets=tuple(sorted(targets)) if targets else None))


def _compare(base, head, policy=Policy()):
    return compare(base, head, policy, base_tree=base.identity.tree)


def _narrowed(head_scores=None):
    base = _over(measurement({"pkg.helpers.scale": row(A), "pkg.shapes.doubled": row(B)},
                             scores={"intent": 0.5}), ["pkg"])
    head = _over(measurement({"pkg.helpers.scale": row(C)},
                             scores=head_scores or {"intent": 0.9}), ["pkg.helpers"])
    return base, head


def test_no_score_is_compared_across_different_targets():
    base, head = _narrowed()
    v = _compare(base, head)
    assert v.not_compared == SCORES
    for name in SCORES:
        grade = v.scores[name]
        assert (grade.compared, grade.grade, grade.difference) == (False, None, None)
        assert "pkg" in grade.why and "pkg.helpers" in grade.why
        assert "base" in grade.why and "head" in grade.why


def test_function_rows_are_still_graded_over_the_shared_part():
    base, head = _narrowed()
    v = _compare(base, head)
    assert {r.key: r.kind for r in v.functions} == {"pkg.helpers.scale": "edited"}
    assert v.compared == {"base": 1, "head": 1}


def test_a_whole_root_side_is_named_as_such():
    base = _over(measurement({"pkg.a.f": row(A), "other.g": row(B)}), None)
    head = _over(measurement({"pkg.a.f": row(A)}), ["pkg"])
    v = _compare(base, head)
    assert "the whole root" in v.scores["coverage"].why
    assert v.compared == {"base": 1, "head": 1}


def test_a_floor_never_fails_the_verdict_through_a_scope_change():
    base, head = _narrowed(head_scores={"intent": 0.1})
    v = _compare(base, head, Policy(floors={"intent": 0.5}))
    assert (v.result, v.exit, v.reasons) == ("passes", 0, ())
    assert v.scores["intent"].compared is False


def test_the_same_targets_or_the_whole_root_compare_the_scores_as_before():
    for targets in (None, ["pkg"]):
        base = _over(measurement({"pkg.a.f": row(A)}, scores={"intent": 0.5}), targets)
        head = _over(measurement({"pkg.a.f": row(A)}, scores={"intent": 0.9}), targets)
        v = _compare(base, head)
        assert v.not_compared == ()
        assert v.scores["intent"].grade == "higher"
        assert v.compared is None


def test_the_verdict_document_carries_the_count_and_the_reason():
    base, head = _narrowed()
    doc = json.loads(json.dumps(_compare(base, head).to_dict()))
    assert doc["compared"] == {"base": 1, "head": 1}
    assert doc["scores"]["overall"]["compared"] is False
    assert "pkg.helpers" in doc["scores"]["overall"]["why"]
    same = _over(measurement({"pkg.a.f": row(A)}), None)
    assert json.loads(json.dumps(_compare(same, same).to_dict()))["compared"] is None
