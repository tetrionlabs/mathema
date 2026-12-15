# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A derive `proven` is the mathematics in exact arithmetic. A plain
`check_conjectures(fn, [claim(...)])` call returns it with its
computation line, `<name>[float]`, directly after it: the same relation
executed against the code in float. Where float and the exact
mathematics disagree, that line is falsified beside the proof.

The adjudications that run claims of their own and read their rows one
per claim (a wrapper read through to the function it wraps, a
function-wide predicate folded from one claim per parameter, a
repeatability claim folded from its children) still decide as they do
over one row per claim."""
import functools

from mathema.conjecture import check_conjectures, claim


def square(x: float) -> float:
    return x * x


def absorbs(x: float) -> float:
    return (x + 1e16) - 1e16


def product(x: float, y: float) -> float:
    return x * y


def _catches(fn):
    @functools.wraps(fn)
    def catching(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TypeError:
            return 0.0
    return catching


def _by_name(rows):
    return {p.name: p for p in rows}


def test_a_derive_proof_comes_back_with_its_float_line():
    rows = check_conjectures(square, [claim("for x in [0, 1], f(x) >= 0",
                                            name="c", route="derive")])
    assert [p.name for p in rows] == ["c", "c[float]"]
    proof, line = rows
    assert proof.verdict == "proven" and proof.route == "derive"
    assert line.verdict == "holds", (line.verdict, line.note)
    assert line.meta["mathema.companion_of"] == "c"


def test_the_float_line_is_falsified_where_float_disagrees_with_the_mathematics():
    rows = _by_name(check_conjectures(
        absorbs, [claim("for x in [0, 1], f(x) == x", name="c", route="derive")]))
    assert rows["c"].verdict == "proven"
    assert rows["c[float]"].verdict == "falsified", rows["c[float]"].note


def test_a_wrapper_that_only_catches_is_still_proven_through_the_function_it_wraps():
    rows = _by_name(check_conjectures(_catches(product), [claim(
        "for x in [0, 1], y in [-1, 1], f(x, y) == x * y", name="c",
        route="derive")]))
    row = rows["c"]
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)
    said = f"{row.sketch} {row.note}"
    assert "the same claim" in said and "returns on the whole domain" in said, said


def test_a_function_wide_predicate_is_one_row_folded_from_its_parameters():
    found = check_conjectures(product, [claim("is_missing_safe(f)", name="c")])
    alone = check_conjectures(product, [claim("is_missing_safe(f)", name="c")],
                              float_companions=False)
    assert [p.name for p in found] == ["c"]
    assert (found[0].verdict, found[0].note) == (alone[0].verdict, alone[0].note)


def test_a_repeatability_claim_folds_its_children_alone():
    (row,) = [p for p in check_conjectures(
        square, [claim("for x in [0, 1], is_repeatable(f)", name="c")])
        if p.name == "c"]
    assert row.verdict == "proven", (row.verdict, row.note)
    children = row.meta.get("mathema.children") or {}
    assert children and not any("[float]" in name for name in children), children
