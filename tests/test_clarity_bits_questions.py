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
    gated_rollup, group_figure, posed_bits, posterior, total,
)
from mathema._clarity_bits._questions import (
    CHARACTER_RULES, LIKENESS_QUESTIONS, LIKENESSES, PAIR_QUESTIONS,
    QUESTION_TYPES, RESULT_LIKENESS_QUESTIONS, RESULTS7_IMPLICATIONS,
    SOLO_LIKENESS_QUESTIONS, VERSION,
    Posed, allowed_tuples, pose, rollup,
)
from mathema._clarity_bits._types import Figure

L = math.log2
CHAR = ("character.direction", "character.curvature",
        "character.mirrored", "character.applied_twice")
RK = "mapping.result_likeness"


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


def _parents(p: Posed) -> list[str]:
    return [g.parent for g in p.gates]


def _uniform_figure(p: Posed) -> Figure:
    """Posed and open bits with no evidence: every parent uniform, every
    group's figure its own with nothing settled."""
    posts = {g: posterior(p.group(g), []) for g in _parents(p)}
    figs = {g.id: group_figure(g, []) for g in p.groups}
    return rollup(p, posts, figs)


def _joint_entropy(p: Posed) -> float:
    """The entropy of the joint distribution over every parent answer
    and every group's answer, each parent uniform and independent, the
    groups posed under an assignment of the parents uniform: a mixture
    of disjoint uniform blocks, one per assignment c, so that
    H = sum_c P(c) (log2 1/P(c) + log2 N_c), N_c the number of answer
    tuples under c."""
    parents = _parents(p)
    sets = [p.group(g).allowed for g in parents]
    combos = list(itertools.product(*sets))
    h = 0.0
    for combo in combos:
        c = dict(zip(parents, (a[0] for a in combo)))
        bits = math.fsum(L(p.group(g).size) for g in p.posed_under(c)
                         if g not in parents)
        h += (L(len(combos)) + bits) / len(combos)
    return h


def _single(p: Posed, parent: str, answer: str) -> tuple[str, ...]:
    gate = next(g for g in p.gates if g.parent == parent)
    return gate.children((answer,))


def _joint(p: Posed, parents: tuple[str, ...],
           answers: tuple[str, ...]) -> tuple[str, ...]:
    gate = next(g for g in p.joint_gates if g.parents == parents)
    return gate.children(answers)


NUM = {"domain.likeness[x]": "number", RK: "number"}


# The list


def test_the_list_carries_its_version():
    assert VERSION == "draft-1"
    assert pose(double).version == VERSION


def test_every_question_type_has_a_finite_answer_set_of_the_listed_size():
    sizes = {t.stem: len(t.answers) for t in QUESTION_TYPES}
    assert sizes["domain.likeness"] == 6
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


def test_every_likeness_lists_its_questions():
    assert tuple(LIKENESS_QUESTIONS) == LIKENESSES
    assert tuple(RESULT_LIKENESS_QUESTIONS) == LIKENESSES
    assert LIKENESS_QUESTIONS["other"] == RESULT_LIKENESS_QUESTIONS["other"] == ()
    assert LIKENESS_QUESTIONS["flag"] == RESULT_LIKENESS_QUESTIONS["flag"] == ()
    assert SOLO_LIKENESS_QUESTIONS["flag"] == ()


def test_the_likeness_of_result_gates_bounds_form_and_size():
    assert RESULT_LIKENESS_QUESTIONS["number"] == ("mapping.bounded_below",
                                               "mapping.bounded_above")
    for r in ("text", "sequence", "mapping"):
        assert RESULT_LIKENESS_QUESTIONS[r] == ()
    assert PAIR_QUESTIONS[("number", "number")] == ("mapping.form",)
    tsm = ("text", "sequence", "mapping")
    assert {k for k, v in PAIR_QUESTIONS.items()
            if v == ("mapping.size",)} == set(itertools.product(tsm, tsm))
    assert len(PAIR_QUESTIONS) == 1 + 9


def test_scopes_mark_the_per_region_questions():
    region = {t.stem for t in QUESTION_TYPES if t.scope == "region"}
    assert region == {"mapping.form", "mapping.bounded_below",
                      "mapping.bounded_above", "mapping.no_value",
                      "mapping.size"}
    assert {t.scope for t in QUESTION_TYPES} == {"function", "region"}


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
    g = pose(double).group_of("character.direction[x]", under=NUM)
    assert g.size == 33
    assert g.question_ids == tuple(f"{s}[x]" for s in CHAR)


def test_the_measured_table_leaves_331_profiles_for_one_parameter():
    g = pose(double, RESULTS7_IMPLICATIONS).group_of(
        "character.direction[x]", under=NUM)
    assert g.size == 331
    assert set(g.question_ids) == {
        "mapping.form[x]", "mapping.pieces", "mapping.bounded_below",
        "mapping.bounded_above", *(f"{s}[x]" for s in CHAR)}


def test_the_331_profiles_project_onto_the_33_character_tuples():
    g = pose(double, RESULTS7_IMPLICATIONS).group_of(
        "character.direction[x]", under=NUM)
    at = [g.question_ids.index(f"{s}[x]") for s in CHAR]
    assert {tuple(a[i] for i in at) for a in g.allowed} \
        == set(allowed_tuples(CHAR, CHARACTER_RULES))


def test_a_result_of_another_likeness_leaves_the_33_character_tuples():
    p = pose(double, RESULTS7_IMPLICATIONS)
    for r in ("text", "sequence", "mapping", "other"):
        g = p.group_of("character.direction[x]",
                       under={"domain.likeness[x]": "number", RK: r})
        assert g.size == 33


def test_an_empty_table_leaves_the_mapping_questions_apart():
    p = pose(double)
    assert p.group_of("mapping.form[x]", under=NUM).size == 5
    assert p.group("mapping.pieces").size == 4
    assert "mapping.pieces" in p.top


def test_the_dropped_rules_are_not_in_the_table():
    ids = {r.id for r in RESULTS7_IMPLICATIONS}
    assert "R14" not in ids and "R13" not in ids
    roles = {s for r in RESULTS7_IMPLICATIONS for s in r.roles}
    assert not any(s.startswith("effects.") for s in roles)
    assert "mapping.no_value" not in roles


def test_can_be_no_value_stays_ungated_and_apart():
    p = pose(double, RESULTS7_IMPLICATIONS)
    assert "mapping.no_value" in p.top
    assert p.group("mapping.no_value").size == 2


def test_a_missing_policy_that_raises_refuses_some_input():
    # R15: of 6 x 2 pairs only (raises, accepts all) is excluded.
    p = pose(double, RESULTS7_IMPLICATIONS)
    g = p.group_of("domain.refuses", under=NUM)
    assert g.size == 11
    assert ("raises", "accepts all") not in g.allowed


# Worked by hand


def test_double_with_an_empty_table_poses_these_bits():
    p = pose(double)
    assert _parents(p) == ["domain.likeness[x]", RK, "effects.opening"]
    assert p.top == (
        "domain.likeness[x]", "domain.absent[x]", "domain.refuses", RK,
        "mapping.no_value", "mapping.pieces", "effects.opening",
        "execution.accurate")
    assert _single(p, "domain.likeness[x]", "number") == (
        "domain.missing[x]", "+".join(f"{s}[x]" for s in CHAR),
        "execution.representable[x]")
    assert _single(p, "domain.likeness[x]", "text") == (
        "domain.empty[x]", "character.applied_twice[x]")
    assert _single(p, "domain.likeness[x]", "other") == ()
    assert _single(p, "domain.likeness[x]", "flag") == ()
    assert _single(p, RK, "number") == ("mapping.bounded_below",
                                        "mapping.bounded_above")
    assert _single(p, RK, "text") == ()
    pair = ("domain.likeness[x]", RK)
    assert _joint(p, pair, ("number", "number")) == ("mapping.form[x]",)
    assert _joint(p, pair, ("text", "sequence")) == ("mapping.size[x]",)
    assert _joint(p, pair, ("number", "text")) == ()
    assert _joint(p, pair, ("text", "number")) == ()
    # Top, not gate parents: absent 6, refuses, no value and accurate 2
    # each, pieces 4.
    top = L(6) + 5
    # Under the likeness of x, uniform over six: number 6 * 33 * 2; text
    # and mapping 2 * 2; sequence 6 * 2 * 2 * 2 * 2; flag and other
    # nothing.
    likeness = (2 * L(6) + L(33) + 1 + 2 + 4 + 2) / 6
    # Under the likeness of result: number poses the two bounds.
    result = 2 / 6
    # Under the pair: form (5) at (number, number), size (4) at the nine
    # pairs of text, sequence and mapping; each pair weighs 1/36.
    pair_bits = L(5) / 36 + 9 * 2 / 36
    # Effects: nothing outside poses nothing; reads only and writes each
    # pose the 127 non-empty sets of families and determinism.
    effects = 2 / 3 * (L(127) + 1)
    parents = L(6) + L(6) + L(3)
    f = _uniform_figure(p)
    assert f.posed == pytest.approx(
        parents + top + likeness + result + pair_bits + effects)
    assert f.open == pytest.approx(f.posed)


def test_double_with_the_measured_table_poses_these_bits():
    p = pose(double, RESULTS7_IMPLICATIONS)
    assert p.top == ("domain.likeness[x]", "domain.absent[x]", RK,
                     "mapping.no_value", "effects.opening",
                     "execution.accurate")
    top = L(6) + 2
    # Under (likeness of x, likeness of result), each pair weighing 1/36;
    # per likeness of x the bits posed whatever the result, then the mean
    # over the six results of what each adds (a flag result adds what
    # other adds).
    number = L(11) + 1 + (L(331) + 5 * (L(33) + 2)) / 6
    text = (1 + 1 + 1 + 2) + (2 + 3 * 2) / 6      # empty, twice, refuses, pieces
    sequence = (L(11) + 1 + 1 + 1 + 1 + 2) + (2 + 3 * 2) / 6
    mapping = text
    other = (1 + 2) + 2 / 6                       # refuses, pieces; bounds
    flag = other
    pairs = (number + flag + text + sequence + mapping + other) / 6
    effects = 2 / 3 * (L(127) + 1)
    parents = L(6) + L(6) + L(3)
    assert _uniform_figure(p).posed == pytest.approx(
        parents + top + pairs + effects)


def test_two_parameters_pose_order_scaling_and_no_applied_twice():
    p = pose(add)
    assert p.parameters == ("a", "b")
    assert {"character.order", "character.scaling"} <= set(p.top)
    ids = {q.id for q in p.questions}
    assert not any(i.startswith("character.applied_twice") for i in ids)
    for x in "ab":
        g = p.group_of(f"character.direction[{x}]",
                       under={f"domain.likeness[{x}]": "number"})
        # Direction, curvature and mirror in x for every value of the
        # other parameter: zero 1, constant and not zero 1, even and not
        # constant 3 (neither direction, curvature not both), odd 6
        # (curvature both or neither), neither 12.
        assert g.size == 1 + 1 + 3 + 6 + 12


def test_two_parameters_with_the_measured_table_tie_form_in_each():
    p = pose(add, RESULTS7_IMPLICATIONS)
    g = p.group_of("mapping.form[a]",
                   under={"domain.likeness[a]": "number", RK: "number"})
    assert set(g.question_ids) == {"mapping.form[a]",
                                   "character.direction[a]",
                                   "character.curvature[a]",
                                   "character.mirrored[a]"}
    # Form against direction, curvature and mirror in a: constant 2,
    # straight line 3 * 2, polynomial 4 + 7, pieces 15, other 15.
    assert g.size == 2 + 6 + 11 + 15 + 15
    assert "mapping.pieces" in p.top
    assert any("R3" in n and "R15" in n for n in p.notes)


def test_a_function_of_no_parameters_poses_no_likeness_gate():
    p = pose(answer)
    assert p.parameters == ()
    assert _parents(p) == [RK, "effects.opening"]
    assert p.joint_gates == ()
    assert not any("[" in q.id for q in p.questions
                   if not q.id.startswith("effects.kind"))


def test_annotations_do_not_change_what_is_posed():
    a, b = pose(double), pose(typed_double)
    assert (a.questions, a.groups, a.gates, a.joint_gates, a.top) \
        == (b.questions, b.groups, b.gates, b.joint_gates, b.top)


# Scopes and regions


@pytest.mark.parametrize("fn", [double, add, uses_helper, answer])
@pytest.mark.parametrize("table", [(), RESULTS7_IMPLICATIONS])
def test_more_than_one_region_never_poses_fewer_bits(fn, table):
    one = _uniform_figure(pose(fn, table)).posed
    many = _uniform_figure(pose(fn, table, single_region=False)).posed
    assert many >= one - 1e-9


def test_more_than_one_region_groups_per_region_questions_apart():
    p = pose(double, RESULTS7_IMPLICATIONS, single_region=False)
    g = p.group_of("mapping.form[x]", under=NUM)
    # Form against the bounds alone (R4 to R6): constant 1, straight
    # line 1, polynomial 3, pieces 4, other 4.
    assert set(g.question_ids) == {"mapping.form[x]",
                                   "mapping.bounded_below",
                                   "mapping.bounded_above"}
    assert g.size == 1 + 1 + 3 + 4 + 4
    assert p.group_of("character.direction[x]", under=NUM).size == 33
    scopes = {q.id: q.scope for q in p.questions}
    for grp in p.groups:
        if len(grp.question_ids) > 1:
            assert len({scopes[q] for q in grp.question_ids}) == 1


def test_more_than_one_region_is_noted_per_rule():
    p = pose(double, RESULTS7_IMPLICATIONS, single_region=False)
    for rid in ("R1", "R2", "R3", "R7", "R8", "R9", "R10", "R11"):
        assert any(n.startswith(f"{rid} not applied") and "region" in n
                   for n in p.notes), rid
    for rid in ("R4", "R5", "R6", "R15"):
        assert not any(n.startswith(f"{rid} not applied")
                       for n in p.notes), rid


def test_each_rule_not_applied_is_noted_with_its_reason():
    p = pose(add, RESULTS7_IMPLICATIONS)
    notes = {n.split(" not applied")[0]: n for n in p.notes
             if " not applied: " in n}
    assert "one parameter only" in notes["C6"]
    assert "one parameter only" in notes["R9"]
    assert "2 parameters" in notes["R3"]
    assert "2 parameters" in notes["R15"]
    for rid in ("R1", "R2", "R8", "C1", "C5"):
        assert rid not in notes
    assert all(" not applied: " not in n
               for n in pose(double, RESULTS7_IMPLICATIONS).notes)


# Witnesses for the rules in one parameter of two


_X = [i / 4 for i in range(-16, 17)]
_Y = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def _cl(v, lo, hi):
    return max(lo, min(hi, v))


_G = {
    "1": (lambda x: 1.0, "constant"),
    "-2": (lambda x: -2.0, "constant"),
    "x": (lambda x: x, "straight line"),
    "-x": (lambda x: -x, "straight line"),
    "x+1": (lambda x: x + 1, "straight line"),
    "x^2": (lambda x: x * x, "polynomial"),
    "-x^2": (lambda x: -x * x, "polynomial"),
    "x^3": (lambda x: x ** 3, "polynomial"),
    "x^3-x": (lambda x: x ** 3 - x, "polynomial"),
    "x^2+x": (lambda x: x * x + x, "polynomial"),
    "x^3+x^2": (lambda x: x ** 3 + x * x, "polynomial"),
    "-x^3-1": (lambda x: -x ** 3 - 1, "polynomial"),
    "|x|": (abs, "pieces"),
    "-|x|": (lambda x: -abs(x), "pieces"),
    "max(x,0)": (lambda x: max(x, 0.0), "pieces"),
    "min(x,0)": (lambda x: min(x, 0.0), "pieces"),
    "clamp": (lambda x: _cl(x, -1, 1), "pieces"),
    "|clamp|": (lambda x: abs(_cl(x, -1, 2)), "pieces"),
    "sign": (lambda x: (x > 0) - (x < 0) + 0.0, "pieces"),
    "x+|x|/2": (lambda x: x + abs(x) / 2, "pieces"),
    "-clamp-1": (lambda x: -_cl(x, -1, 1) - 1, "pieces"),
    "exp": (math.exp, "other"),
    "-exp(-x)": (lambda x: -math.exp(-x), "other"),
    "sin": (math.sin, "other"),
    "cos": (math.cos, "other"),
    "tanh": (math.tanh, "other"),
    "exp(-x^2)": (lambda x: math.exp(-x * x), "other"),
    "x*sin": (lambda x: x * math.sin(x), "other"),
    "-x-sin-1": (lambda x: -x - math.sin(x) - 1, "other"),
    "cosh": (math.cosh, "other"),
    "-cosh": (lambda x: -math.cosh(x), "other"),
    "x-cosh": (lambda x: x - math.cosh(x), "other"),
}
_H = {
    "1": lambda y: 1.0, "-1": lambda y: -1.0, "y": lambda y: y,
    "y^2+1": lambda y: y * y + 1, "-y^2-1": lambda y: -y * y - 1,
    "y^3": lambda y: y ** 3, "cos y": math.cos,
}


def _family():
    out = []
    for gn, (g, form) in _G.items():
        for hn, h in _H.items():
            out.append((f"{gn} + {hn}", lambda x, y, g=g, h=h: g(x) + h(y),
                        form))
            out.append((f"({gn}) * ({hn})",
                        lambda x, y, g=g, h=h: g(x) * h(y), form))
    out += [
        ("max(x, y)", max, "pieces"),
        ("min(x, y)", min, "pieces"),
        ("|x - y|", lambda x, y: abs(x - y), "pieces"),
        ("-|x - y|", lambda x, y: -abs(x - y), "pieces"),
        ("|x + y|", lambda x, y: abs(x + y), "pieces"),
        ("|x| * y", lambda x, y: abs(x) * y, "pieces"),
        ("max(x * y, 0)", lambda x, y: max(x * y, 0.0), "pieces"),
        ("clamp(x, -|y|, |y|)", lambda x, y: _cl(x, -abs(y), abs(y)),
         "pieces"),
        ("x * y + y", lambda x, y: x * y + y, "straight line"),
        ("x * |y|", lambda x, y: x * abs(y), "straight line"),
        ("x^2 * y", lambda x, y: x * x * y, "polynomial"),
        ("x^3 * y + y", lambda x, y: x ** 3 * y + y, "polynomial"),
        ("x^2 * y + x", lambda x, y: x * x * y + x, "polynomial"),
        ("exp(x * y)", lambda x, y: math.exp(x * y), "other"),
        ("sin(x + y)", lambda x, y: math.sin(x + y), "other"),
        ("cos(x) * y + y", lambda x, y: math.cos(x) * y + y, "other"),
    ]
    return out


def _two(a: bool, b: bool, names: tuple[str, str]) -> str:
    return ("both" if a and b else names[0] if a else names[1] if b
            else "neither")


def _profile(f) -> tuple[str, str, str]:
    rows = [[f(x, y) for x in _X] for y in _Y]
    eps = 1e-9 * (1 + max(abs(v) for r in rows for v in r))
    up = down = cvx = ccv = True
    for r in rows:
        d = [b - a for a, b in zip(r, r[1:])]
        dd = [b - a for a, b in zip(d, d[1:])]
        up &= all(v >= -eps for v in d)
        down &= all(v <= eps for v in d)
        cvx &= all(v >= -eps for v in dd)
        ccv &= all(v <= eps for v in dd)
    even = all(abs(f(-x, y) - f(x, y)) <= eps for x in _X for y in _Y)
    odd = all(abs(f(-x, y) + f(x, y)) <= eps for x in _X for y in _Y)
    return (_two(up, down, ("up", "down")),
            _two(cvx, ccv, ("convex", "concave")),
            _two(even, odd, ("even", "odd")))


def _witnessed():
    return {name: (form, *_profile(f)) for name, f, form in _family()}


def test_no_two_parameter_witness_shows_an_excluded_character_tuple():
    allowed = set(pose(add).group_of(
        "character.direction[a]", under={"domain.likeness[a]": "number"})
        .allowed)
    bad = {n: t[1:] for n, t in _witnessed().items()
           if t[1:] not in allowed}
    assert bad == {}


def test_no_two_parameter_witness_shows_an_excluded_form_profile():
    g = pose(add, RESULTS7_IMPLICATIONS).group_of(
        "mapping.form[a]", under={"domain.likeness[a]": "number", RK: "number"})
    order = [g.question_ids.index(f"{s}[a]") for s in (
        "mapping.form", "character.direction", "character.curvature",
        "character.mirrored")]
    allowed = {tuple(a[i] for i in order) for a in g.allowed}
    bad = {n: t for n, t in _witnessed().items() if t not in allowed}
    assert bad == {}


def test_the_witnesses_show_every_allowed_tuple():
    seen = set(_witnessed().values())
    char = set(pose(add).group_of(
        "character.direction[a]", under={"domain.likeness[a]": "number"})
        .allowed)
    assert {t[1:] for t in seen} == char
    g = pose(add, RESULTS7_IMPLICATIONS).group_of(
        "mapping.form[a]", under={"domain.likeness[a]": "number", RK: "number"})
    order = [g.question_ids.index(f"{s}[a]") for s in (
        "mapping.form", "character.direction", "character.curvature",
        "character.mirrored")]
    assert seen == {tuple(a[i] for i in order) for a in g.allowed}


def test_the_witness_grid_reads_known_profiles():
    seen = _witnessed()
    assert seen["x * y + y"] == ("straight line", "neither", "both",
                                 "neither")
    assert seen["(x) * (y)"] == ("straight line", "neither", "both", "odd")
    assert seen["x^2 + y"] == ("polynomial", "neither", "convex", "even")
    assert seen["(1) * (y)"] == ("constant", "both", "both", "even")
    assert seen["max(x, y)"] == ("pieces", "up", "convex", "neither")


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
    assert (a.questions, a.groups, a.gates, a.joint_gates, a.top) \
        == (b.questions, b.groups, b.gates, b.joint_gates, b.top)


def test_a_callable_with_no_signature_poses_the_function_questions():
    p = pose(max)
    assert not p.source_read
    assert p.parameters == ()
    assert any("signature not readable" in n for n in p.notes)
    assert _parents(p) == [RK, "effects.opening"]
    assert pose(answer).top == p.top


# Determinism and refactoring


def _key(p: Posed):
    return (p.parameters, p.questions, p.groups, p.gates, p.joint_gates,
            p.top, p.stem_of, p.source_read, p.notes)


def test_posing_twice_gives_the_same_result():
    for fn in (double, add, uses_helper, countdown, len):
        for table in ((), RESULTS7_IMPLICATIONS):
            for one in (True, False):
                assert pose(fn, table, one) == pose(fn, table, one)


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
            out.append([[list(g.parents),
                         [[list(a), list(c)] for a, c in g.children_by_answer]]
                        for g in p.joint_gates])
            out.append(list(p.notes))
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
@pytest.mark.parametrize("one", [True, False])
def test_uniform_parents_reproduce_the_joint_entropy(fn, table, one):
    p = pose(fn, table, one)
    f = _uniform_figure(p)
    assert f.open == pytest.approx(_joint_entropy(p))
    assert f.posed == pytest.approx(f.open)
    assert f.settled == pytest.approx(0.0, abs=1e-9)


def test_each_likeness_weighs_one_sixth_under_uniform_likenesses():
    p = pose(double)
    gate = next(g for g in p.gates if g.parent == "domain.likeness[x]")
    parent = p.group(gate.parent)
    children = [total(Figure(posed_bits(p.group(c)), posed_bits(p.group(c)))
                      for c in gate.children(a)) for a in parent.allowed]
    f = gated_rollup(posterior(parent, []), children)
    assert f.posed == pytest.approx(L(6) + sum(c.posed for c in children) / 6)


def test_a_pair_gate_weighs_by_the_product_of_its_parents():
    # Likeness of x at 1/2 on number, 1/10 elsewhere; likeness of result certain
    # number: form at (number, number) weighs 1/2 * 1.
    p = pose(double)
    posts = {g: posterior(p.group(g), []) for g in _parents(p)}
    posts["domain.likeness[x]"] = (0.5, 0.1, 0.1, 0.1, 0.1, 0.1)
    posts[RK] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    zero = {g.id: Figure(0.0, 0.0) for g in p.groups}
    form = dict(zero, **{"mapping.form[x]": Figure(L(5), L(5))})
    base = rollup(p, posts, zero)
    assert rollup(p, posts, form).posed - base.posed \
        == pytest.approx(0.5 * L(5))
    size = dict(zero, **{"mapping.size[x]": Figure(2.0, 2.0)})
    assert rollup(p, posts, size).posed == pytest.approx(base.posed)


def test_every_gated_group_is_posed_under_some_answer():
    for fn in (double, add, uses_helper):
        p = pose(fn, RESULTS7_IMPLICATIONS)
        reached = set(p.top) | {c for g in p.gates
                                for _, ids in g.children_by_answer
                                for c in ids} \
            | {c for g in p.joint_gates
               for _, ids in g.children_by_answer for c in ids}
        assert reached == {g.id for g in p.groups}
        for gate in p.gates:
            assert len(gate.children_by_answer) \
                == p.group(gate.parent).size
        for jg in p.joint_gates:
            assert len(jg.children_by_answer) == math.prod(
                p.group(q).size for q in jg.parents)
