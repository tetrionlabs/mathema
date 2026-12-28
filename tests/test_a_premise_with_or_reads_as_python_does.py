# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An `assuming` clause with `or` reads as the Python expression it is.

`and` binds tighter than `or`, so `a and b or c` is `(a and b) or c`
and only a top-level `and` splits a clause into conjuncts. An `or`
holds where any of its parts holds. Read as one relation split at its
first operator, `k == 2 or k == 1` would be `k == (2 or k == 1)`, which
is `k == 2`: a premise narrowed to fewer points than it names, under
which a false claim can be proven. A part an `or` joins that is not a
plain relation is refused, never evaluated as something else.
"""
import itertools

import pytest

from mathema.claims import check_conjectures, claim

POINTS = list(itertools.product((0, 1), repeat=3))


def code(a, b, c):
    return 4 * a + 2 * b + c


def is_two(k):
    return k == 2


def is_b(s):
    return s == "b"


def magnitude(x):
    return abs(x)


def _region(premise: str) -> set:
    """The codes of the grid points where `premise` holds, as Python
    evaluates it."""
    return {code(a, b, c) for a, b, c in POINTS
            if eval(premise, {}, {"a": a, "b": b, "c": c})}


PREMISES = [
    "a == 1 or b == 1",
    "a == 1 and b == 1 or c == 1",
    "a == 1 or b == 1 and c == 1",
    "(a == 1 or b == 1) and c == 1",
    "c == 1 and (a == 1 or b == 1)",
    "a > 0 or b >= 1 or c != 0",
]


@pytest.mark.parametrize("premise", PREMISES)
def test_an_or_premise_admits_exactly_the_points_python_admits(premise):
    # `f(a, b, c) != n` holds under the premise exactly when the point
    # whose code is n lies outside the premise region
    region = _region(premise)
    claims = [claim(f"for a in {{0, 1}}, b in {{0, 1}}, c in {{0, 1}}, "
                    f"assuming {premise}, f(a, b, c) != {n}", name=f"not_{n}")
              for n in range(8)]
    for n, p in zip(range(8), check_conjectures(code, claims)):
        if n in region:
            assert p.verdict == "falsified", (premise, n, p.verdict, p.note)
        else:
            assert p.verdict in ("proven", "holds"), \
                (premise, n, p.verdict, p.counterexample, p.note)


def test_a_false_claim_under_an_or_premise_is_not_proven():
    p = check_conjectures(is_two, [claim(
        "for k in {1, 2, 3}, assuming k == 2 or k == 1, f(k) == True")])[0]
    assert p.verdict == "falsified", (p.verdict, p.sketch)
    assert "1" in (p.counterexample or ""), p.counterexample


def test_a_false_claim_under_an_or_premise_over_texts_is_not_proven():
    p = check_conjectures(is_b, [claim(
        'for s in {"a", "b", "c"}, assuming s == "b" or s == "a", '
        'f(s) == True')])[0]
    assert p.verdict not in ("proven", "holds"), (p.verdict, p.sketch)


def test_a_true_claim_under_an_or_premise_holds():
    p = check_conjectures(is_two, [claim(
        "for k in {1, 2, 3}, assuming k == 2 or k == 1, f(k) == (k == 2)")])[0]
    assert p.verdict in ("proven", "holds"), (p.verdict, p.note)


@pytest.mark.parametrize("route", ["probe", "best"])
def test_an_or_premise_over_an_interval_is_sampled_on_both_sides(route):
    held = check_conjectures(magnitude, [claim(
        "for x in [-2, 2], assuming x < -1 or x > 1, f(x) > 1",
        route=route)])[0]
    assert held.verdict in ("proven", "holds"), (held.verdict, held.note)
    false = check_conjectures(magnitude, [claim(
        "for x in [-2, 2], assuming x < -1 or x > 0, f(x) > 1",
        route=route)])[0]
    assert false.verdict == "falsified", (false.verdict, false.note)
    (x,) = false.meta["mathema.counterexample_args"]
    assert x < -1 or x > 0, x


@pytest.mark.parametrize("premise", [
    "k == 1 or k is None",
    "k == 1 or k in (2, 3)",
    "k == 1 or (k == 2) == True",
])
def test_an_or_joining_a_part_that_is_not_a_plain_relation_is_refused(premise):
    p = check_conjectures(is_two, [claim(
        f"for k in {{1, 2, 3}}, assuming {premise}, f(k) == True")])[0]
    assert p.verdict == "skipped:misspecified", (p.verdict, p.note)
    assert "or" in (p.note or ""), p.note


def test_a_conditional_expression_premise_is_refused():
    p = check_conjectures(is_two, [claim(
        "for k in {1, 2, 3}, assuming k == 1 if k > 2 else k == 2, "
        "f(k) == True")])[0]
    assert p.verdict.startswith("skipped"), (p.verdict, p.note)


def test_a_conjunction_without_or_splits_as_before():
    from mathema.conjecture import _split_top_and
    assert _split_top_and("x > 0 and y > 0") == ["x > 0", "y > 0"]
    assert _split_top_and("(x > 0 and y > 0) and z > 0") \
        == ["(x > 0 and y > 0)", "z > 0"]
    assert _split_top_and("|x| < 1 and y > 0") == ["|x| < 1", "y > 0"]
    assert _split_top_and('s == "p and q" and y > 0') \
        == ['s == "p and q"', "y > 0"]


@pytest.mark.parametrize("text", [
    "a == 1 or b == 1",
    "a == 1 and b == 1 or c == 1",
    "a == 1 or b == 1 and c == 1",
    "|a| < 1 or b > 0",
])
def test_a_clause_whose_top_level_is_or_is_one_conjunct(text):
    from mathema.conjecture import _split_top_and
    assert _split_top_and(text) == [text]


def test_a_relation_is_not_read_out_of_an_or():
    from mathema.conjecture import _parse_assuming_links, _parse_assuming_relation
    assert _parse_assuming_relation("k == 2 or k == 1") is None
    assert _parse_assuming_links("k == 2 or k == 1") is None


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def shifted_mean(xs: list[float], k: float) -> float:
    return sum(xs) / len(xs) + k


@pytest.mark.parametrize("premise", [
    "len(xs) >= 1 or len(xs) >= 2",
    "len(xs) >= 2 or len(xs) == 1",
])
def test_an_or_premise_that_excludes_the_empty_list_owes_no_empty_input_line(
        premise):
    rows = check_conjectures(mean, [claim(
        f"for xs in [-5, 5]^n, assuming {premise}, f(xs) <= 5")],
        float_companions=True)
    assert all(p.verdict != "falsified" for p in rows), \
        [(p.name, p.verdict, p.counterexample) for p in rows]
    assert not any(p.name.startswith("is_empty_safe") for p in rows), \
        [p.name for p in rows]


@pytest.mark.parametrize("premise", [
    "k > 9.9 or k < -9.9",
    "len(xs) > 0 and k > 9.9 or len(xs) > 1",
    "(len(xs) > 0 or len(xs) > 1) and k > 0",
])
def test_the_empty_input_line_draws_its_point_inside_an_or_premise(premise):
    import re
    rows = check_conjectures(shifted_mean, [claim(
        f"for xs in [-5, 5]^n, k in [-10, 10], assuming {premise}, "
        f"f(xs, k) <= 100")], float_companions=True)
    for p in rows:
        if p.verdict != "falsified":
            continue
        k = float(re.search(r"k = (-?[0-9.e+-]+)", p.counterexample).group(1))
        xs = [] if "xs = []" in p.counterexample else [0.0, 0.0]
        assert eval(premise, {"len": len}, {"xs": xs, "k": k}), \
            (p.name, p.counterexample)


@pytest.mark.parametrize("text, parts", [
    ("(a == 1)and b == 2", ["(a == 1)", "b == 2"]),
    ("a == 1 and(b == 2)", ["a == 1", "(b == 2)"]),
])
def test_a_conjunction_splits_wherever_python_reads_its_and(text, parts):
    from mathema.conjecture import _split_top_and
    assert _split_top_and(text) == parts


def test_a_premise_without_spaces_round_its_and_is_read():
    p = check_conjectures(is_two, [claim(
        "for k in {1, 2, 3}, assuming (k >= 2)and k <= 2, f(k) == True")])[0]
    assert p.verdict in ("proven", "holds"), (p.verdict, p.note)


def test_an_or_beside_approximate_equality_is_refused_naming_it():
    p = check_conjectures(magnitude, [claim(
        "for x in [-2, 2], assuming x ~= 1 or x > 1.5, f(x) > 0.5")])[0]
    assert p.verdict == "skipped:misspecified", (p.verdict, p.note)
    assert "~=" in (p.note or "") and "joins something else" not in p.note, \
        p.note


def test_the_parts_of_an_or_are_read_once_per_text(monkeypatch):
    import mathema.conjecture as conjecture
    calls = []
    real = conjecture._parse_assuming_disjunction

    def counting(text):
        calls.append(text)
        return real(text)
    monkeypatch.setattr(conjecture, "_parse_assuming_disjunction", counting)
    text = "k == 2 or k == 7 and k > 0"
    for k in range(20):
        conjecture.premise_link_holds(
            text, "or", "",
            lambda lhs, rel, rhs, k=k: eval(f"{lhs} {rel} {rhs}", {}, {"k": k}))
    assert len(calls) <= 1, len(calls)
