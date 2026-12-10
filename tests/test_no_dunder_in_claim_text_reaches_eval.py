# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim's text is refused before any evaluation when it reaches for a
dunder name (`().__class__.__base__.__subclasses__()`), wherever in the
claim it is written: a side, a premise, a binding, a domain, a call's
argument. No such text reaches `eval`, `sympify` or `parse_expr`, and a
policy premise holding one is not met without being evaluated. Branch
conditions read from the function's own source and claim sides checked
point by point are evaluated over their syntax tree, which reads names
from the given environment only and never an attribute that begins with
an underscore."""
import builtins
import sys
import types

import pytest
import sympy
import sympy.parsing.sympy_parser as sympy_parser

from mathema.conjecture import InvalidConjecture, check_conjectures, claim

PAYLOAD = "().__class__.__base__.__subclasses__()"


def f(x, y=1.0):
    return x + y


def _has_dunder(obj) -> bool:
    if isinstance(obj, types.CodeType):
        return (any(n.startswith("__") and n != "__builtins__" for n in obj.co_names)
                or any(_has_dunder(c) for c in obj.co_consts
                       if isinstance(c, types.CodeType)))
    return isinstance(obj, str) and "__" in obj


@pytest.fixture
def reached(monkeypatch):
    seen: list = []
    real_eval = builtins.eval

    def spy_eval(code, *args, **kwargs):
        if _has_dunder(code):
            seen.append(("eval", code))
        return real_eval(code, *args, **kwargs)
    monkeypatch.setattr(builtins, "eval", spy_eval)
    module = sys.modules["sympy.core.sympify"]
    real_sympify = module.sympify

    def spy_sympify(a, *args, **kwargs):
        if _has_dunder(a):
            seen.append(("sympify", a))
        return real_sympify(a, *args, **kwargs)
    monkeypatch.setattr(module, "sympify", spy_sympify)
    monkeypatch.setattr(sympy, "sympify", spy_sympify)
    real_parse = sympy_parser.parse_expr

    def spy_parse(s, *args, **kwargs):
        if _has_dunder(s):
            seen.append(("parse_expr", s))
        return real_parse(s, *args, **kwargs)
    monkeypatch.setattr(sympy_parser, "parse_expr", spy_parse)
    return seen


@pytest.mark.parametrize("text", [
    f"for x in [0, 1], f(x) == {PAYLOAD}",
    f"for x in [0, 1], {PAYLOAD} == f(x)",
    "for x in [0, 1], f(x).__class__ == f(x).__class__",
    "for x in [0, 1], assuming x.__class__ == x.__class__, f(x) >= 0",
    f"for x in [0, 1], assuming {PAYLOAD} != 0, f(x) >= 0",
    "for x in [0, ().__class__], f(x) >= 0",
    "for x in {0, ().__class__}, f(x) >= 0",
    "let g = ().__class__, for x in [0, 1], f(x) >= 0",
    "let g = f.__globals__, for x in [0, 1], g(x) >= 0",
    "for x in [0, 1], f(x, y=().__class__) >= 0",
    "for x in [0, 1], f(x) == f(x) +- ().__class__",
    f"for x in [0, 1], f(x) in [0, {PAYLOAD}]",
    f"for x in [0, 1], raises(f({PAYLOAD}), ValueError)",
    "f(().__class__) == 0",
    f"for x in [0, 1], f(x) >= 0 where {PAYLOAD}",
    "for x in [0, 1], is_pole_safe(x.__class__)",
])
def test_a_claim_reaching_for_a_dunder_is_refused_before_evaluation(reached, text):
    with pytest.raises(InvalidConjecture):
        cj = claim(text)
        check_conjectures(f, [cj])
    assert reached == [], reached


def test_a_dunder_inside_a_string_literal_is_text(reached):
    (row,) = [r for r in check_conjectures(
        f, [claim("for x in [0, 1], f(x) != '__class__'")])
              if not r.name.endswith("[float]")]
    assert row.verdict in ("proven", "holds"), (row.verdict, row.note)
    assert reached == [], reached


def test_a_policy_premise_reaching_for_a_dunder_is_not_met(reached):
    from mathema.policy import _premise_holds
    assert _premise_holds(f"len({PAYLOAD}) >= 0", {"x": 1.0}) is False
    assert reached == [], reached


def test_a_branch_condition_reaching_for_a_dunder_is_not_evaluated(reached):
    from mathema.claim_families import _taken_at_a_missing_value
    # read by eval, `x.__class__.__name__ == 'float'` holds at nan
    assert _taken_at_a_missing_value("x.__class__.__name__ == 'float'", True,
                                     "x", "[0, 1] : float|nan") is False
    assert reached == [], reached


@pytest.mark.parametrize("source", [
    PAYLOAD, "x.__class__", "x.gi_frame", "x._private", "abs(x)",
    "(lambda: 1)()", "[v for v in x]",
])
def test_the_restricted_evaluation_refuses(source):
    from mathema._restricted_eval import evaluate
    with pytest.raises((ValueError, NameError)):
        evaluate(source, {"x": (1.0,)})


@pytest.mark.parametrize("source, env, want", [
    ("x + 2 * y ** 2", {"x": 1, "y": 3}, 19),
    ("0 < x <= 1 < y", {"x": 1, "y": 3}, True),
    ("x and y or 5", {"x": 0, "y": 3}, 5),
    ("not x", {"x": 0}, True),
    ("g(x, *y, k=2)", {"g": lambda *a, k: (a, k), "x": 1, "y": [2]}, ((1, 2), 2)),
    ("A.T[0][1:]", {"A": type("M", (), {"T": [[1, 2, 3]]})()}, [2, 3]),
    ("{'a': x, **y}", {"x": 1, "y": {"b": 2}}, {"a": 1, "b": 2}),
    ("x if y else -x", {"x": 1, "y": 0}, -1),
    ("x in y and x is not None", {"x": 1, "y": {1}}, True),
])
def test_the_restricted_evaluation_reads_as_python_does(source, env, want):
    from mathema._restricted_eval import evaluate
    assert evaluate(source, env) == want
    assert eval(source, {"__builtins__": {}}, dict(env)) == want


def test_a_witness_coordinate_given_as_text_never_reaches_sympify(reached):
    from mathema.gates import _exact_argument
    with pytest.raises(ValueError):
        _exact_argument(PAYLOAD)
    assert _exact_argument("3/10") == __import__("fractions").Fraction(3, 10)
    assert reached == [], reached


def test_a_recorded_point_given_as_text_never_reaches_sympify(reached):
    from mathema.probing import _hints_from_points, _pole_safety
    _hints_from_points([{"variable": "x", "at": PAYLOAD}, {"variable": "x", "at": "1/2"}])
    verdict, _ = _pole_safety((0.0, 1.0), [{"at": PAYLOAD}])
    assert verdict == "undecided", verdict
    assert reached == [], reached


@pytest.mark.parametrize("entry", [
    {"claims": [{"statement": f"for x in [0, 1], f(x) == {PAYLOAD}"}]},
    {"claims": [{"statement": "for x in [0, 1], f(x) >= 0",
                 "domain": {"x": f"[0, {PAYLOAD}]"}}]},
    {"claims": [{"statement": "for x in [0, 1], f(x) >= 0",
                 "domain": {"x": "{0, ().__class__}"}}]},
    {"claims": [{"statement": f"missing(f, x) skips when len({PAYLOAD}) >= 0"}]},
    {"defines": ["missing := {().__class__}"]},
    {"claims": [{"statement": "for x in [0, 1], f(x) >= 0",
                 "tolerance": "().__class__"}]},
])
def test_a_claims_file_field_reaching_for_a_dunder_never_reaches_eval(reached, entry):
    from mathema.spec import ClaimsFileError, validate_claims_file
    data = {"tests.test_no_dunder_in_claim_text_reaches_eval.f": entry}
    try:
        validate_claims_file(data, "claims/x.claims.yaml")
    except ClaimsFileError:
        pass
    for c in entry.get("claims", []):
        if "__" in c["statement"]:
            with pytest.raises(InvalidConjecture):
                claim(c["statement"])
    assert reached == [], reached
