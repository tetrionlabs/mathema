# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Three readings made exact.

The JSON report writes a witness value JSON has no spelling for as the
text the plain report shows for it, its `repr`; a value JSON cannot
spell anywhere else in the report is still an error, not hidden.

A binding to a module value that is None says the path names None; the
module has the attribute. A binding to a class method says it names a
class method, not a value.

The value filled in for a missing input is the middle of the
parameter's interval, `(lo + hi) / 2`, and the sum of halves only where
that overflows, so a subnormal interval fills with its own middle.
"""
from __future__ import annotations

import datetime
import json

import pytest

from mathema.cli import _format_check
from mathema.conjecture import _fill_value, check_conjectures, claim
from mathema.grammar import _as_domain

NOTHING = None


class Maker:
    @classmethod
    def make(cls, x):
        return x


def first(rules):
    return rules


MOD = first.__module__
WHEN = datetime.datetime(2026, 1, 1, 9, 30)


def _row(witness, problems=None):
    c = {"name": "same", "statement": "f(s) = s", "verdict": "falsified",
         "counterexample": f"s = {witness!r}",
         "meta": {"mathema.counterexample_args": [witness]}}
    return {"name": "m.bump", "tier": 0, "effects": None,
            "identity": {"form": "", "sig": ""}, "proven": 0, "holds": 0,
            "falsified": 1, "verified": 1, "total": 1, "coverage": "1/1",
            "claims": [c], "claim_rows": [],
            "problems": problems or ["1 falsified claim(s)"], "policy": []}


def test_a_witness_value_is_written_as_the_plain_report_shows_it():
    out = json.loads(_format_check([_row(WHEN)], "json"))
    (c,) = out["functions"][0]["claims"]
    assert c["meta"]["mathema.counterexample_args"] == [repr(WHEN)]
    assert c["counterexample"] == f"s = {WHEN!r}"


def test_a_value_json_cannot_spell_outside_a_witness_is_an_error():
    with pytest.raises(TypeError):
        _format_check([_row(1, problems=[WHEN])], "json")


def test_a_binding_to_a_module_value_that_is_none_says_so():
    (p,) = check_conjectures(first, [claim(
        "f(rules) == 1", funcs={"rules": f"{MOD}.NOTHING"})])
    assert p.verdict == "skipped:misspecified", p.verdict
    assert "has no attribute" not in p.note, p.note
    assert f"rules is bound to {MOD}.NOTHING, which is None" in p.note, p.note


def test_a_binding_to_a_class_method_names_a_class_method():
    (p,) = check_conjectures(first, [claim(
        "f(g(1)) == 1", funcs={"g": f"{MOD}.Maker.make"})])
    assert "classmethod value" not in (p.note or ""), p.note
    if p.verdict == "skipped:misspecified":
        assert "a class method" in p.note, p.note


@pytest.mark.parametrize("lo, hi, middle", [
    (5e-324, 2.5e-323, 1.5e-323),
    (1e-323, 1.5e-323, 1e-323),
    (0.0, 1.0, 0.5),
])
def test_the_fill_is_the_middle_of_the_interval(lo, hi, middle):
    assert _fill_value(_as_domain((lo, hi))) == middle


def test_the_fill_of_an_interval_whose_ends_sum_past_the_largest_float():
    assert _fill_value(_as_domain((1e308, 1.7e308))) == 1e308 / 2 + 1.7e308 / 2
