# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A premise written with a closed bound (`assuming x <= 2`) admits its
endpoint, exactly as a closed domain end does: `for x in [0, 3],
assuming x <= 2` and `for x in [0, 2]` describe the same points. A
claim that fails only at that endpoint (`f(x) != 2` for the identity)
is falsified with the endpoint as its witness, never proven, whichever
way round the premise is written, whether it bounds one parameter or a
sum of several, and whatever the body's shape. The same claims under a
strict premise, or with a value the premise excludes, still prove."""
import pytest
import sympy

from mathema.conjecture import check_conjectures, claim
from mathema.symbolic._proof_support import _provably_signed


def ident(x: float) -> float:
    return x


def ident_int(x: int) -> int:
    return x


def plus_one(x):
    return x + 1


def square(x: float) -> float:
    return x * x


def magnitude(x: float) -> float:
    return abs(x)


def ramp(x: float) -> float:
    if x < 1:
        return 0.0
    return x


def add(x: float, y: float) -> float:
    return x + y


def _one(fn, statement):
    (p,) = check_conjectures(fn, [claim(statement)])
    return p


# (function, claim, the witness the premise's endpoint gives)
_MET_AT_THE_ENDPOINT = [
    (ident, "for x in [0, 3], assuming x <= 2, f(x) != 2", "x = 2"),
    (ident, "for x in [0, 3], assuming x >= 1, f(x) != 1", "x = 1"),
    (ident, "for x in [0, 3], assuming 2 >= x, f(x) != 2", "x = 2"),
    (ident, "for x in [0, 3], assuming 1 <= x, f(x) != 1", "x = 1"),
    (ident, "for x in [0, 3], assuming 1 <= x <= 2, f(x) != 2", "x = 2"),
    (ident, "for x in [0, 3], assuming 1 <= x <= 2, f(x) != 1", "x = 1"),
    (ident, "for x in [0, 3], assuming x <= 2 and x >= 1, f(x) != 2",
     "x = 2"),
    (ident, "for x in [-3, 3], assuming x <= -1, f(x) != -1", "x = -1"),
    (ident, "for x in [-3, 3], assuming x >= 0, f(x) != 0", "x = 0"),
    (ident, "for x in [-3, 3], assuming x <= 0, f(x) != 0", "x = 0"),
    (ident_int, "for x in {0, 1, 2, 3}, assuming x <= 2, f(x) != 2",
     "x = 2"),
    (plus_one, "for x in {0, 1, 2, 3}, assuming x <= 2, f(x) != 3",
     "x = 2"),
    (plus_one, "for x in [0, 3], assuming x <= 2, f(x) != 3", "x = 2"),
    (plus_one, "for x in [0, 3], assuming x - 2 <= 0, f(x) != 3", "x = 2"),
    (plus_one, "for x in [0, 3], assuming x + 1 <= 3, f(x) != 3", "x = 2"),
    (magnitude, "for x in [-3, 3], assuming x <= -2, f(x) != 2", "x = -2"),
    (ramp, "for x in [0, 3], assuming x <= 2, f(x) != 2", "x = 2"),
]

# (function, claim): the endpoint set is a line, so any point of it
# is a witness
_MET_ON_A_LINE = [
    (add, "for x in [0, 3], for y in [0, 3], assuming x + y <= 2, "
          "f(x, y) != 2"),
    (add, "for x in [-3, 3], for y in [-3, 3], assuming x - y >= 0, "
          "f(x, -y) != 0"),
]


# (function name, claim): the cases whose failing point is found by
# nlsat, the `smt` extra's rung; without z3 the probe's sampling reads
# them `holds`, never `proven`
_FOUND_BY_NLSAT = {
    ("ident", "for x in [0, 3], assuming x <= 2, f(x) != 2"),
    ("ident", "for x in [0, 3], assuming x >= 1, f(x) != 1"),
    ("ident", "for x in [0, 3], assuming 2 >= x, f(x) != 2"),
    ("ident", "for x in [0, 3], assuming 1 <= x, f(x) != 1"),
    ("ident", "for x in [0, 3], assuming 1 <= x <= 2, f(x) != 2"),
    ("ident", "for x in [0, 3], assuming 1 <= x <= 2, f(x) != 1"),
    ("ident", "for x in [0, 3], assuming x <= 2 and x >= 1, f(x) != 2"),
    ("ident", "for x in [-3, 3], assuming x <= -1, f(x) != -1"),
    ("ident", "for x in [-3, 3], assuming x <= 0, f(x) != 0"),
    ("plus_one", "for x in [0, 3], assuming x <= 2, f(x) != 3"),
    ("plus_one", "for x in [0, 3], assuming x - 2 <= 0, f(x) != 3"),
    ("plus_one", "for x in [0, 3], assuming x + 1 <= 3, f(x) != 3"),
    ("magnitude", "for x in [-3, 3], assuming x <= -2, f(x) != 2"),
    ("ramp", "for x in [0, 3], assuming x <= 2, f(x) != 2"),
    ("add", "for x in [0, 3], for y in [0, 3], assuming x + y <= 2, "
            "f(x, y) != 2"),
    ("square", "for x in [0, 3], assuming x <= 2, f(x) != 4"),
    ("square", "for x in [-3, 3], assuming x >= 2, f(x) != 4"),
    ("add", "for x in [0, 3], for y in [0, 3], assuming x <= 1, "
            "assuming y <= 1, f(x, y) != 2"),
    ("add", "for x in [0, 3], for y in [0, 3], assuming x + y <= 2, "
            "f(x, y) < 2"),
}


def _cases(rows, fn=None):
    """Each row as a test case, marked `needs_smt` where nlsat finds its
    failing point; `fn` names the function for rows that do not."""
    out = []
    for row in rows:
        key = ((fn or row[0]).__name__, row[0] if fn else row[1])
        marks = [pytest.mark.needs_smt] if key in _FOUND_BY_NLSAT else []
        out.append(pytest.param(*row, marks=marks))
    return out


@pytest.mark.parametrize("fn, statement, witness", _cases(_MET_AT_THE_ENDPOINT),
                         ids=[f"{f.__name__}: {s}"
                              for f, s, _w in _MET_AT_THE_ENDPOINT])
def test_a_disequality_met_at_the_premise_endpoint_is_falsified_there(
        fn, statement, witness):
    p = _one(fn, statement)
    assert p.verdict == "falsified", (statement, p.verdict, p.route,
                                      p.sketch)
    assert p.counterexample == witness, (statement, p.counterexample)


@pytest.mark.parametrize("fn, statement", _cases(_MET_ON_A_LINE),
                         ids=[f"{f.__name__}: {s}" for f, s in _MET_ON_A_LINE])
def test_a_disequality_met_on_a_premise_boundary_line_is_falsified(
        fn, statement):
    p = _one(fn, statement)
    assert p.verdict == "falsified", (statement, p.verdict, p.route,
                                      p.sketch)


@pytest.mark.parametrize("fn, statement", _cases([
    (ident, "for x in [0, 3], assuming x <= 2, f(x) < 2"),
    (ident, "for x in [0, 3], assuming x <= 2, 2 > f(x)"),
    (ident, "for x in [0, 3], assuming x >= 1, f(x) > 1"),
    (ident, "for x in [0, 3], assuming 1 <= x <= 2, f(x) < 2"),
    (ident_int, "for x in [0, 5], assuming x <= 2, f(x) != 2"),
    (ident_int, "for x in [0, 5], assuming x <= 2, f(x) < 2"),
    (plus_one, "for x in [0, 3], assuming x <= 2, f(x) < 3"),
    (square, "for x in [0, 3], assuming x <= 2, f(x) != 4"),
    (square, "for x in [-3, 3], assuming x >= 2, f(x) != 4"),
    (magnitude, "for x in [-3, 3], assuming x >= 2, f(x) > 2"),
    (ramp, "for x in [0, 3], assuming x >= 2, f(x) > 2"),
    (add, "for x in [0, 3], for y in [0, 3], assuming x <= 1, "
          "assuming y <= 1, f(x, y) != 2"),
    (add, "for x in [0, 3], for y in [0, 3], assuming x + y <= 2, "
          "f(x, y) < 2"),
    (add, "for x in [0, 3], for y in [0, 3], assuming x <= y, "
          "f(x, y) != 0"),
]))
def test_a_strict_claim_met_at_the_premise_endpoint_is_not_proven(
        fn, statement):
    p = _one(fn, statement)
    assert p.verdict == "falsified", (statement, p.verdict, p.route,
                                      p.sketch)


@pytest.mark.parametrize("premised, as_domain", _cases([
    ("for x in [0, 3], assuming x <= 2, f(x) != 2", "for x in [0, 2], f(x) != 2"),
    ("for x in [0, 3], assuming x >= 1, f(x) != 1", "for x in [1, 3], f(x) != 1"),
    ("for x in [0, 3], assuming x <= 2, f(x) < 2", "for x in [0, 2], f(x) < 2"),
], fn=ident))
def test_a_premise_bound_reads_as_the_same_bound_written_as_the_domain(
        premised, as_domain):
    assert _one(ident, premised).verdict == _one(ident, as_domain).verdict


@pytest.mark.parametrize("fn, statement", [
    (ident, "for x in [0, 3], assuming x < 2, f(x) != 2"),
    (ident, "for x in [0, 3], assuming x <= 2, f(x) != 2.5"),
    (ident, "for x in [0, 3], assuming x < 2, f(x) < 2"),
    (ident, "for x in [0, 3], assuming x <= 2, f(x) <= 2"),
    (ident, "for x in [0, 3], assuming x >= 1, f(x) >= 1"),
    (ident_int, "for x in [0, 5], assuming x < 2, f(x) != 2"),
    (square, "for x in [0, 3], assuming x < 2, f(x) != 4"),
    (magnitude, "for x in [-3, 3], assuming x > 2, f(x) > 2"),
    (add, "for x in [0, 3], for y in [0, 3], assuming x + y < 2, "
          "f(x, y) != 2"),
    (add, "for x in [0, 3], for y in [0, 3], assuming x <= 1, "
          "assuming y <= 1, f(x, y) != 2.5"),
])
def test_the_same_claim_away_from_the_endpoint_still_proves(fn, statement):
    p = _one(fn, statement)
    assert p.verdict == "proven", (statement, p.verdict, p.note)


def test_a_closed_premise_leaves_the_sign_at_its_endpoint_open():
    x = sympy.Symbol("x", real=True)
    params = {"x": x}
    for context, expr in [
        (sympy.Q.nonnegative(2 - x), x - 2),
        (sympy.Q.nonnegative(x - 1), 1 - x),
        (sympy.Q.nonnegative(2 - x) & sympy.Q.ge(x, 0), x - 2),
    ]:
        assert _provably_signed(expr, {}, params, context) is not False, \
            (context, expr)
    strict = sympy.Q.positive(2 - x)
    assert _provably_signed(x - 2, {}, params, strict) is False

