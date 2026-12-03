# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A missing value written in the union is the claim's own point, also
where a type clause follows the union (`[0, 1] | {None} : float|absent`,
`[0, 1] | {nan} : float|nan`, `[0, 1] | {None} : float`). Only a value
the type clause alone admits is the parameter's policy. The printed
statement keeps the union, so the record reads back naming the same
value. A `NaN` or `NAN` in a set is the nan hole, as `nan` is. A point
where two parameters sit at their named values is judged once."""
from typing import Optional

import pytest

import mathema
from mathema.conjecture import check_conjectures, claim
from mathema.spec import canonical_claim_text


def neg_none(x: Optional[float]) -> float:
    if x is None:
        return -1.0
    return x * x


def neg_nan(x: float) -> float:
    if x != x:
        return -1.0
    return x * x


def ok_none_raise(x: Optional[float]) -> float:
    if x is None:
        return 0.0
    raise ValueError("v")


def neg_none_y(x: float, y: Optional[float]) -> float:
    if y is None:
        return -1.0
    return x * x


def joint_raise(x: Optional[float], y: Optional[float]) -> float:
    if x is None and y is None:
        return x + y  # type: ignore[operator]
    return 1.0


UNION_BEFORE_CLAUSE = [
    (neg_nan, "for x in [0, 1] | {nan} : float|nan, f(x) >= 0", "x = nan"),
    (neg_none, "for x in [0, 1] | {None} : float|absent, f(x) >= 0", "x = None"),
    (neg_none, "for x in [0, 1] | {None} : float|absent|missing, f(x) >= 0", "x = None"),
    (neg_none, "for x in [0, 1] | {None} : float, f(x) >= 0", "x = None"),
    (neg_none, "for x in R | {None} : float|absent, f(x) >= 0", "x = None"),
    (ok_none_raise, "for x in [0, 1] | {None} : float|absent, raises(f(x), ValueError)",
     "x = None"),
    (neg_none_y, "for x in [0, 1], y in [0, 1] | {None} : float|absent, f(x, y) >= 0",
     "y = None"),
]


@pytest.mark.parametrize("route", [None, "probe"])
@pytest.mark.parametrize("fn, text, witness", UNION_BEFORE_CLAUSE,
                         ids=[t for _f, t, _w in UNION_BEFORE_CLAUSE])
def test_a_value_written_in_the_union_before_a_clause_is_judged(fn, text, witness, route):
    extra = {"route": route} if route else {}
    (row,) = check_conjectures(fn, [claim(text, **extra)])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert witness in (row.counterexample or ""), row.counterexample


@pytest.mark.parametrize("written, union", [
    ("[0, 1] | {None} : float|absent", "| {absent}"),
    ("[0, 1] | {nan} : float|nan", "| {nan}"),
    ("[0, 1] | {None} : float", "| {absent}"),
])
def test_the_printed_statement_keeps_the_union(written, union):
    text = canonical_claim_text(claim(f"for x in {written}, f(x) >= 0"))
    assert union in text, text
    assert canonical_claim_text(claim(text)) == text
    (row,) = check_conjectures(neg_none if "absent" in union else neg_nan, [claim(text)])
    assert row.verdict == "falsified", (row.verdict, row.note)


@pytest.mark.parametrize("spelling", ["NaN", "NAN"])
def test_nan_in_any_case_in_a_set_is_the_nan_hole(spelling):
    (row,) = check_conjectures(neg_nan, [claim(f"for x in {{1, {spelling}}}, f(x) >= 0")])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = nan" in (row.counterexample or ""), row.counterexample


def test_a_raise_at_the_joint_named_point_is_judged_once():
    rec = mathema.check(joint_raise, claims=[claim(
        "for x in {1, None}, y in {1, None}, f(x, y) >= 0", name="c")])
    headline = next(line for line in str(rec).splitlines() if line.startswith("  c  "))
    assert "falsified" in headline, headline
    rows = {p.name: p for p in rec.probes}
    assert "x = None, y = None it raises TypeError" in (rows["c"].note or ""), rows["c"].note
    assert (rows["c"].meta or {}).get("mathema.listed_left_out") == {"x": ["absent"]}, \
        rows["c"].meta


@pytest.mark.parametrize("written, printed", [
    ("[0, 1] | {nan}", "[0.0, 1.0] | {nan}"),
    ("[0, 1] | {missing}", "[0.0, 1.0] | {missing}"),
    ("[0, 1] | {nan} : float|nan", "[0.0, 1.0] | {nan} : float|nan"),
    ("[0, 1] | {missing} : float|missing", "[0.0, 1.0] | {missing} : float|missing"),
    ("[0, 1] | {missing} ⊂ R", "[0.0, 1.0] | {missing} : float|missing"),
])
def test_the_written_hole_word_is_kept_and_never_folded(written, printed):
    # `nan` and `missing` are different values to a column that holds
    # both (pandas Float64 holds NaN and NA), so neither is printed as
    # the other
    text = canonical_claim_text(claim(f"for x in {written}, f(x) >= 0"))
    assert text == f"for x in {printed}, f(x) >= 0", text
    assert canonical_claim_text(claim(text)) == text


@pytest.mark.parametrize("unicode_text, ascii_text", [
    ("∀ x ∈ [0.0, 1.0] ∪ {∅} ⊂ ℝ ∪ {∅}, f(x) ≥ 0",
     "for x in [0.0, 1.0] | {missing} : float|missing, f(x) >= 0"),
    ("∀ x ∈ [0.0, 1.0] ∪ {absent} ⊂ ℝ ∪ {absent}, f(x) ≥ 0",
     "for x in [0.0, 1.0] | {absent} : float|absent, f(x) >= 0"),
])
def test_the_unicode_union_before_a_clause_reads_back_as_written(unicode_text, ascii_text):
    assert canonical_claim_text(claim(unicode_text)) == ascii_text
