# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A domain end written as a rational a double cannot hold (`1/3`,
`0.30000000000000000001`, `-1e-400`) is the number written: derive
reads it exactly, the claim's text prints it as written, and a record
stores it beside the double the probe draws near. A record written
before stores the double alone and reads back as it always has. Issue
#32."""
from fractions import Fraction

import pytest

from mathema.conjecture import check_conjectures, claim
from mathema.domain import (Interval, domain_bound_from_json,
                            domain_bound_to_json, parse_binding)


def parse_domain_text(text):
    return parse_binding(f"x in {text}")[1]


def ident(x: float) -> float:
    return x


def _row(law):
    return check_conjectures(ident, [claim(law)])[0]


@pytest.mark.parametrize("law", [
    "for x in [0, 1/3], f(x) < 1/3",
    "for x in [0, 1/3], 3*f(x) < 1",
    "for x in [0, 0.30000000000000000001], f(x) <= 0.3",
])
def test_a_claim_false_at_the_end_as_written_is_not_proven(law):
    row = _row(law)
    assert row.verdict not in ("proven", "holds"), (row.verdict, row.route,
                                                    row.note)


@pytest.mark.parametrize("law", [
    "for x in [0, 0.30000000000000000001], f(x) <= 0.30000000000000000001",
    "for x in [-1e-400, 1], f(x) >= -1e-400",
    "for x in [0, 1/3], 3*f(x) <= 1",
    "for x in [-1/3, 1], 3*f(x) >= -1",
])
def test_a_claim_true_at_the_end_as_written_is_derived(law):
    row = _row(law)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route.startswith("derive"), row.route


@pytest.mark.parametrize("text, end", [
    ("[0, 1/3]", Fraction(1, 3)),
    ("[0, 0.30000000000000000001]", Fraction("0.30000000000000000001")),
    ("(-1e-400, 1]", Fraction(-1, 10 ** 400)),
])
def test_the_end_as_written_survives_the_record_and_the_text(text, end):
    from mathema.domain import render_domain_bound
    bound = parse_domain_text(text)
    stored = domain_bound_to_json(bound)
    back = domain_bound_from_json(stored)
    ends = (back.exact_lo, back.exact_hi)
    assert end in ends, (stored, ends)
    again = parse_domain_text(render_domain_bound(bound))
    assert end in (again.exact_lo, again.exact_hi), render_domain_bound(bound)


def test_a_record_written_before_reads_as_it_always_has():
    back = domain_bound_from_json({"lo": 0.0, "hi": 0.3, "closed_lo": True,
                                   "closed_hi": True})
    assert isinstance(back, Interval)
    assert (back[0], back[1]) == (0.0, 0.3)
    assert domain_bound_to_json(parse_domain_text("[0, 0.5]")) == {
        "lo": 0.0, "hi": 0.5, "closed_lo": True, "closed_hi": True}
