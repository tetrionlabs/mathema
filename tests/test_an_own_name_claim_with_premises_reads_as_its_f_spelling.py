# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim that calls the function under test by its own name reads
exactly as the same claim written with `f`, premises included: one
premise, several, a premise that itself calls the function, and one
joined by `or`. A claim false without its premise and true with it,
and one false even with it, reach the same verdict under either
spelling. A claim that calls the function by its own name only in its
premise reads as the same claim with `f` there: proven where it is
true, falsified where it is false."""
import pytest

from mathema.conjecture import check_conjectures, claim


def g(x):
    return x + 1


def _verdict(statement: str) -> str:
    rows = check_conjectures(g, [claim(statement)])
    row = next(r for r in rows if not r.name.endswith("[float]"))
    return row.verdict


def _both(template: str) -> tuple:
    return (_verdict(template.format(call="f")),
            _verdict(template.format(call="g")))


@pytest.mark.parametrize("template,expected", [
    ("for x in [0, 10], assuming x >= 1, {call}(x) >= 2", "proven"),
    ("for x in [0, 10], assuming {call}(x) >= 3, x >= 2", "proven"),
    ("for x in [0, 10], assuming x >= 1 and x <= 5, {call}(x) <= 6",
     "proven"),
    ("for x in [0, 10], assuming x >= 1 and {call}(x) <= 4, "
     "{call}(x) >= 2", "proven"),
    ("for x in [0, 10], assuming {call}(x) <= 2 or {call}(x) >= 4, "
     "abs({call}(x) - 3) >= 1", "holds"),
])
def test_a_premised_claim_reads_alike_under_either_spelling(template,
                                                            expected):
    as_f, as_g = _both(template)
    assert as_f == expected, as_f
    assert as_g == as_f, (as_g, as_f)


def test_a_claim_true_only_under_its_premise_keeps_the_premise():
    without_f, without_g = _both("for x in [0, 10], {call}(x) >= 2")
    with_f, with_g = _both("for x in [0, 10], assuming x >= 1, {call}(x) >= 2")
    assert without_f == without_g == "falsified", (without_f, without_g)
    assert with_f == with_g == "proven", (with_f, with_g)


def test_a_claim_false_under_its_premise_stays_false():
    as_f, as_g = _both("for x in [0, 10], assuming x >= 1, {call}(x) >= 5")
    assert as_f == as_g == "falsified", (as_f, as_g)


def test_a_premise_calling_the_function_by_name_still_constrains():
    without_f, without_g = _both("for x in [0, 10], {call}(x) ** 2 >= 16")
    with_f, with_g = _both(
        "for x in [0, 10], assuming {call}(x) >= 4, {call}(x) ** 2 >= 16")
    assert without_f == without_g == "falsified", (without_f, without_g)
    assert with_f == with_g == "proven", (with_f, with_g)
    as_f, as_g = _both(
        "for x in [0, 10], assuming {call}(x) >= 4, {call}(x) ** 2 >= 25")
    assert as_f == as_g == "falsified", (as_f, as_g)


def test_a_premise_alone_calling_the_function_by_name_reads_as_f():
    as_f, as_g = _both("for x in [0, 10], assuming {call}(x) >= 4, x >= 3")
    assert as_f == as_g == "proven", (as_f, as_g)
    as_f, as_g = _both("for x in [0, 10], assuming {call}(x) >= 4, x >= 4")
    assert as_f == as_g == "falsified", (as_f, as_g)
