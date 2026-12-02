# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A built-in family's counterexample says what the run at that point
did, and carries `mathema.witness_executed` only when the run executed
what the claim names:

- is_language_defined shrinks a crash to a minimal string that raises
  the same exception, and names what that string's own call raised;
- is_representation_safe counts a raise only when the type guard it
  read raised it, and its text names that guard's line;
- a matrix structure claim over `f(...)` carries the marker when its
  witness came from a call of f; one over the matrices alone was
  evaluated whole by mathema at the witness."""
import pytest

from mathema.conjecture import check_conjectures, claim


def crashes_long_or_all_a(s: str) -> int:
    k = [0][len(s) // 101]
    return k + (None if s and set(s) == {"A"} else 0)


def test_a_shrunk_language_witness_names_its_own_raise():
    (p,) = check_conjectures(crashes_long_or_all_a, [claim("is_language_defined(s)")])
    assert p.verdict == "falsified", (p.verdict, p.note)
    cx = p.counterexample
    assert "raised IndexError" in cx, cx
    shown = cx.split(" = ", 1)[1].split(" raised", 1)[0]
    value = eval(shown)
    with pytest.raises(IndexError):
        crashes_long_or_all_a(value)


def divides_then_guards(x: float) -> float:
    y = 1.0 / (x - 1.0)
    if isinstance(x, float):
        raise TypeError("no floats")
    return y


def test_a_representation_witness_is_the_guards_own_raise():
    (p,) = check_conjectures(divides_then_guards, [claim(
        "for x in [1, 5], is_representation_safe(x)", route="derive")])
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "ZeroDivisionError" not in p.counterexample, p.counterexample
    assert "raised TypeError" in p.counterexample, p.counterexample
    line = divides_then_guards.__code__.co_firstlineno + 3
    assert f"type guard on line {line}" in p.counterexample, p.counterexample


def keep(a: list) -> list:
    return a


def test_a_matrix_witness_from_a_call_of_f_is_marked():
    (p,) = check_conjectures(keep, [claim("is_symmetric(f(a))", route="examine")])
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "result is not symmetric" in p.counterexample, p.counterexample
    assert p.meta.get("mathema.witness_executed") is True, p.meta


def raises_small_then_guards(x: float) -> float:
    if isinstance(x, float):
        if x < 2.0:
            raise ValueError("small")
        raise TypeError("no floats")
    return x


def test_a_raise_under_a_value_check_inside_a_guard_is_not_the_guards():
    (p,) = check_conjectures(raises_small_then_guards, [claim(
        "for x in [1, 5], is_representation_safe(x)", route="derive")])
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert "ValueError" not in p.counterexample, p.counterexample
    line = raises_small_then_guards.__code__.co_firstlineno + 4
    assert f"raised TypeError at the type guard on line {line}" in p.counterexample, \
        p.counterexample


def floats_refused_in_the_else(x: float) -> float:
    if not isinstance(x, float):
        return x
    else:
        raise TypeError("no floats")


def test_a_guard_raising_in_its_else_branch_is_counted():
    from mathema.analysis import analyze_source
    from mathema.claim_families import _type_guard_raise_lines
    fn = floats_refused_in_the_else
    lines = _type_guard_raise_lines(fn, analyze_source(fn), "x")
    assert lines == {fn.__code__.co_firstlineno + 4}, lines
