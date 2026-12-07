# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Posing the question list for a function: the questions, the groups
with their allowed tuples, and the gates, checked against figures
worked by hand."""
from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
import textwrap

import pytest

from mathema._clarity_bits._measure import (
    entropy_bits, gated_rollup, posed_bits, posterior, total,
)
from mathema._clarity_bits._questions import (
    CHARACTER_RULES, KIND_QUESTIONS, KINDS, QUESTION_TYPES,
    RESULTS7_IMPLICATIONS, VERSION, Posed, allowed_tuples, pose,
)
from mathema._clarity_bits._types import Figure

L = math.log2
CHAR = ("character.direction", "character.curvature",
        "character.mirrored", "character.applied_twice")


def helper(xs):
    return xs


def double(x):
    return 2 * x


def typed_double(x: float) -> float:
    return 2 * x


def add(a, b):
    return a + b


def answer():
    return 42


def uses_helper(xs):
    first = helper(xs)
    second = helper(xs[:1])
    return len(first) + len(second) + len(textwrap.dedent("a"))


def uses_helper_renamed(xs):
    one = helper(xs)
    two = helper(xs[:1])
    return len(one) + len(two) + len(textwrap.dedent("a"))


def shadows_helper(xs):
    helper = sorted
    return helper(xs)


def countdown(n):
    return 0 if n <= 0 else countdown(n - 1)


def without_body(name):
    return name


def _uniform_figure(p: Posed) -> Figure:
    """Posed and open bits with no evidence, the gates rolled up by the
    chain rule with a uniform parent."""
    parents = {g.parent for g in p.gates}
    whole = total(Figure(posed_bits(p.group(g)), posed_bits(p.group(g)))
                  for g in p.top if g not in parents)
    for gate in p.gates:
        parent = p.group(gate.parent)
        children = [total(Figure(posed_bits(p.group(c)),
                                 posed_bits(p.group(c)))
                          for c in gate.children(a))
                    for a in parent.allowed]
        whole = whole + gated_rollup(posterior(parent, []), children)
    return whole


def _joint_entropy(p: Posed) -> float:
    """The entropy of the uniform distribution over every answer tuple
    of the top groups, with each gate's parent uniform and its children
    uniform under each answer, enumerated outright."""
    parents = {g.parent for g in p.gates}
    h = math.fsum(L(p.group(g).size) for g in p.top if g not in parents)
    for gate in p.gates:
        parent = p.group(gate.parent)
        masses = []
        for a in parent.allowed:
            sizes = [p.group(c).size for c in gate.children(a)]
            n = math.prod(sizes)
            masses += [1 / (parent.size * n)] * n
        h += entropy_bits(masses)
    return h


def _children(p: Posed, parent: str, answer: str) -> tuple[str, ...]:
    gate = next(g for g in p.gates if g.parent == parent)
    return gate.children((answer,))


# The list


def test_the_list_carries_its_version():
    assert VERSION == "draft-1"
    assert pose(double).version == VERSION


def test_every_question_type_has_a_finite_answer_set_of_the_listed_size():
    sizes = {t.stem: len(t.answers) for t in QUESTION_TYPES}
    assert sizes["domain.kind"] == 5
    assert sizes["domain.missing"] == sizes["domain.absent"] == 6
    assert sizes["mapping.form"] == 5
    assert sizes["mapping.pieces"] == 4
    assert sizes["mapping.size"] == 4
    assert sizes["effects.opening"] == 3
    for stem in ("character.direction", "character.curvature",
                 "character.mirrored"):
        assert sizes[stem] == 4
    for stem in ("domain.refuses", "domain.empty", "mapping.bounded_below",
                 "mapping.bounded_above", "mapping.no_value",
                 "character.applied_twice", "character.order",
                 "character.scaling", "character.list_order",
                 "character.shift", "effects.determinism",
                 "execution.accurate", "execution.representable",
                 "execution.recursion_ends", "dependencies.seam"):
        assert sizes[stem] == 2, stem


def test_every_kind_lists_its_questions():
    assert tuple(KIND_QUESTIONS) == KINDS
    assert KIND_QUESTIONS["other"] == ()


# Character and the implication table


def _decision_list(d, c, m, i):
    # The six implications for one numeric parameter as a decision
    # list, in the order they are tried.
    if m == "both":
        return (d, c, i) == ("both", "both", "yes")
    if d == "both":
        return c == "both" and m == "even" and i == "yes"
    if m == "even" and d != "neither":
        return False
    if c == "both":
        return d != "neither" and not (i == "yes"
                                       and (d, m) != ("up", "odd"))
    if m == "odd" and c != "neither":
        return False
    if d == "down" and i == "yes":
        return False
    return True


def test_the_character_rules_leave_33_tuples_for_one_parameter():
    got = allowed_tuples(CHAR, CHARACTER_RULES)
    assert len(got) == 33
    assert L(len(got)) == pytest.approx(5.044, abs=1e-3)


def test_the_character_rules_agree_with_the_decision_list():
    every = itertools.product(*(next(t.answers for t in QUESTION_TYPES
                                     if t.stem == s) for s in CHAR))
    want = {a for a in every if _decision_list(*a)}
    assert set(allowed_tuples(CHAR, CHARACTER_RULES)) == want


def test_one_numeric_parameter_poses_33_character_tuples():
    g = pose(double).group_of("character.direction[x]",
                              under=("domain.kind[x]", "number"))
    assert g.size == 33
    assert g.question_ids == tuple(f"{s}[x]" for s in CHAR)


def test_the_measured_table_leaves_331_profiles_for_one_parameter():
    g = pose(double, RESULTS7_IMPLICATIONS).group_of(
        "character.direction[x]", under=("domain.kind[x]", "number"))
    assert g.size == 331
    assert set(g.question_ids) == {
        "mapping.form[x]", "mapping.pieces", "mapping.bounded_below",
        "mapping.bounded_above", *(f"{s}[x]" for s in CHAR)}


def test_the_331_profiles_project_onto_the_33_character_tuples():
    g = pose(double, RESULTS7_IMPLICATIONS).group_of(
        "character.direction[x]", under=("domain.kind[x]", "number"))
    at = [g.question_ids.index(f"{s}[x]") for s in CHAR]
    assert {tuple(a[i] for i in at) for a in g.allowed} \
        == set(allowed_tuples(CHAR, CHARACTER_RULES))


def test_an_empty_table_leaves_the_mapping_questions_apart():
    p = pose(double)
    under = ("domain.kind[x]", "number")
    assert p.group_of("mapping.form[x]", under=under).size == 5
    assert p.group("mapping.pieces").size == 4
    assert "mapping.pieces" in p.top


def test_the_dropped_effects_rule_is_not_in_the_table():
    roles = {s for r in RESULTS7_IMPLICATIONS for s in r.roles}
    assert not any(s.startswith("effects.") for s in roles)


def test_the_kind_of_result_and_no_value_are_counted_jointly():
    # R14: text, sequence or mapping is never no value, leaving 7 of 10.
    p = pose(double, RESULTS7_IMPLICATIONS)
    assert p.group_of("mapping.no_value").size == 7


def test_a_missing_policy_that_raises_refuses_some_input():
    # R15: of 6 x 2 pairs only (raises, accepts all) is excluded.
    p = pose(double, RESULTS7_IMPLICATIONS)
    g = p.group_of("domain.refuses", under=("domain.kind[x]", "number"))
    assert g.size == 11
    assert ("raises", "accepts all") not in g.allowed


# Worked by hand


def test_double_with_an_empty_table_poses_these_bits():
    p = pose(double)
    assert p.top == (
        "domain.kind[x]", "domain.absent[x]", "domain.refuses",
        "mapping.result_kind", "mapping.bounded_below",
        "mapping.bounded_above", "mapping.no_value", "mapping.pieces",
        "effects.opening", "execution.accurate")
    assert _children(p, "domain.kind[x]", "number") == (
        "domain.missing[x]", "mapping.form[x]",
        "+".join(f"{s}[x]" for s in CHAR), "execution.representable[x]")
    assert _children(p, "domain.kind[x]", "text") == (
        "domain.empty[x]", "mapping.size[x]", "character.applied_twice[x]")
    assert _children(p, "domain.kind[x]", "other") == ()
    # Top, not gate parents: absent 6, refuses 2, result kind 5, the two
    # bounds, no value and accurate 2 each, pieces 4.
    top = L(6) + L(5) + 7
    # Under each kind, uniform: number 6 * 5 * 33 * 2; text and mapping
    # 2 * 4 * 2; sequence 6 * 2 * 4 * 2 * 2 * 2; other nothing.
    kinds = L(5) + (2 * L(6) + L(5) + L(33) + 1 + 4 + 6 + 4) / 5
    # Effects: nothing outside poses nothing; reads only and writes each
    # pose the 127 non-empty sets of families and determinism.
    effects = L(3) + 2 / 3 * (L(127) + 1)
    f = _uniform_figure(p)
    assert f.posed == pytest.approx(top + kinds + effects)
    assert f.open == pytest.approx(f.posed)


def test_double_with_the_measured_table_poses_these_bits():
    p = pose(double, RESULTS7_IMPLICATIONS)
    assert p.top == ("domain.kind[x]", "domain.absent[x]",
                     "mapping.result_kind+mapping.no_value",
                     "effects.opening", "execution.accurate")
    # Refuses, pieces and the bounds move under the kind gate: joint
    # with the number questions, apart under every other kind.
    top = L(6) + L(7) + 1
    kinds = L(5) + ((L(11) + L(331) + 1)      # number
                    + (1 + 1 + 1 + 1 + 2 + 2 + 1)      # text
                    + (L(11) + 1 + 1 + 1 + 2 + 2 + 1 + 1 + 1)  # sequence
                    + (1 + 1 + 1 + 1 + 2 + 2 + 1)      # mapping
                    + (1 + 1 + 1 + 2)) / 5             # other
    effects = L(3) + 2 / 3 * (L(127) + 1)
    assert _uniform_figure(p).posed == pytest.approx(top + kinds + effects)


def test_two_parameters_pose_order_scaling_and_no_applied_twice():
    p = pose(add)
    assert p.parameters == ("a", "b")
    assert {"character.order", "character.scaling"} <= set(p.top)
    ids = {q.id for q in p.questions}
    assert not any(i.startswith("character.applied_twice") for i in ids)
    for x in "ab":
        g = p.group_of(f"character.direction[{x}]",
                       under=(f"domain.kind[{x}]", "number"))
        # Direction, curvature and mirror in x for every value of the
        # other parameter: zero 1, constant and not zero 1, even and not
        # constant 3 (neither direction, curvature not both), odd 6
        # (curvature both or neither), neither 12.
        assert g.size == 1 + 1 + 3 + 6 + 12
    assert p.notes == ()


def test_two_parameters_with_the_measured_table_tie_form_in_each():
    p = pose(add, RESULTS7_IMPLICATIONS)
    g = p.group_of("mapping.form[a]", under=("domain.kind[a]", "number"))
    assert set(g.question_ids) == {"mapping.form[a]",
                                   "character.direction[a]",
                                   "character.curvature[a]",
                                   "character.mirrored[a]"}
    # Form against direction, curvature and mirror in a: constant 2,
    # straight line 3 * 2, polynomial 4 + 7, pieces 15, other 15.
    assert g.size == 2 + 6 + 11 + 15 + 15
    assert "mapping.pieces" in p.top
    assert any("R3" in n and "R15" in n for n in p.notes)


def test_a_function_of_no_parameters_poses_no_kind_gate():
    p = pose(answer)
    assert p.parameters == ()
    assert [g.parent for g in p.gates] == ["effects.opening"]
    assert not any("[" in q.id for q in p.questions
                   if not q.id.startswith("effects.kind"))


def test_annotations_do_not_change_what_is_posed():
    a, b = pose(double), pose(typed_double)
    assert (a.questions, a.groups, a.gates, a.top) \
        == (b.questions, b.groups, b.gates, b.top)


# Dependencies and recursion


def test_one_seam_per_call_site_of_a_resolvable_callee():
    p = pose(uses_helper)
    seams = [q.id for q in p.questions
             if q.id.startswith("dependencies.seam")]
    here = f"{__name__}.helper"
    assert seams == [f"dependencies.seam[{here}#0]",
                     f"dependencies.seam[{here}#1]",
                     "dependencies.seam[textwrap.dedent#0]"]
    assert all(s in p.top for s in seams)


def test_a_local_name_shadowing_a_callee_is_no_seam():
    p = pose(shadows_helper)
    assert not any(q.id.startswith("dependencies.seam")
                   for q in p.questions)


def test_a_self_call_poses_recursion_ends_and_no_seam():
    p = pose(countdown)
    ids = [q.id for q in p.questions]
    assert "execution.recursion_ends" in ids
    assert not any(i.startswith("dependencies.seam") for i in ids)
    assert "execution.recursion_ends" not in {q.id for q in pose(double)
                                              .questions}


# Functions whose source cannot be read


def test_a_builtin_poses_what_its_signature_allows_and_says_so():
    p = pose(len)
    assert not p.source_read
    assert p.parameters == ("obj",)
    assert any("source not readable" in n for n in p.notes)
    assert not any(q.id.startswith(("dependencies.", "execution.recursion"))
                   for q in p.questions)


def test_a_function_without_source_poses_as_its_signature_allows():
    ns: dict = {}
    exec("def without_body(name):\n    return name\n", ns)
    a, b = pose(without_body), pose(ns["without_body"])
    assert a.source_read and not b.source_read
    assert (a.questions, a.groups, a.gates, a.top) \
        == (b.questions, b.groups, b.gates, b.top)


def test_a_callable_with_no_signature_poses_the_function_questions():
    p = pose(max)
    assert not p.source_read
    assert p.parameters == ()
    assert any("signature not readable" in n for n in p.notes)
    assert [g.parent for g in p.gates] == ["effects.opening"]
    assert pose(answer).top == p.top


# Determinism and refactoring


def _key(p: Posed):
    return (p.parameters, p.questions, p.groups, p.gates, p.top,
            p.stem_of, p.source_read, p.notes)


def test_posing_twice_gives_the_same_result():
    for fn in (double, add, uses_helper, countdown, len):
        for table in ((), RESULTS7_IMPLICATIONS):
            assert pose(fn, table) == pose(fn, table)


def test_ids_are_the_same_in_another_process():
    script = textwrap.dedent("""
        import json, sys
        sys.path.insert(0, %r)
        import test_clarity_bits_questions as t
        from mathema._clarity_bits._questions import (
            RESULTS7_IMPLICATIONS, pose)
        out = []
        for fn in (t.double, t.add, t.uses_helper):
            p = pose(fn, RESULTS7_IMPLICATIONS)
            out.append([[g.id, len(g.allowed)] for g in p.groups])
            out.append([[g.parent, [list(c) for _, c in g.children_by_answer]]
                        for g in p.gates])
        print(json.dumps(out))
    """) % os.path.dirname(__file__)
    runs = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        done = subprocess.run([sys.executable, "-c", script], env=env,
                              capture_output=True, text=True, check=True)
        runs.append(json.loads(done.stdout))
    assert runs[0] == runs[1] == runs[2]


def test_renaming_locals_changes_nothing():
    a, b = pose(uses_helper), pose(uses_helper_renamed)
    assert _key(a) == _key(b)
    assert a.function != b.function


def test_the_function_is_never_called():
    calls = []

    def watched(x):
        calls.append(x)
        return watched(x)

    pose(watched, RESULTS7_IMPLICATIONS)
    assert calls == []


# Gates


@pytest.mark.parametrize("fn", [double, add, uses_helper, answer])
@pytest.mark.parametrize("table", [(), RESULTS7_IMPLICATIONS])
def test_uniform_kinds_reproduce_the_chain_rule_figure(fn, table):
    p = pose(fn, table)
    f = _uniform_figure(p)
    assert f.open == pytest.approx(_joint_entropy(p))
    assert f.posed == pytest.approx(f.open)
    assert f.settled == pytest.approx(0.0, abs=1e-9)


def test_each_kind_weighs_one_fifth_under_uniform_kinds():
    p = pose(double)
    gate = next(g for g in p.gates if g.parent == "domain.kind[x]")
    parent = p.group(gate.parent)
    children = [total(Figure(posed_bits(p.group(c)), posed_bits(p.group(c)))
                      for c in gate.children(a)) for a in parent.allowed]
    f = gated_rollup(posterior(parent, []), children)
    assert f.posed == pytest.approx(L(5) + sum(c.posed for c in children) / 5)


def test_every_gated_group_is_posed_under_some_answer():
    for fn in (double, add, uses_helper):
        p = pose(fn, RESULTS7_IMPLICATIONS)
        reached = set(p.top) | {c for g in p.gates
                                for _, ids in g.children_by_answer
                                for c in ids}
        assert reached == {g.id for g in p.groups}
        for gate in p.gates:
            assert len(gate.children_by_answer) \
                == p.group(gate.parent).size
