# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The JSON report writes every claim record whatever its values: a
domain over a set of complex numbers, like a witness, is written as the
text the plain report shows. A binding to a property says it names a
property, not a function.
"""
from __future__ import annotations

import json

from mathema.cli import _format_check
from mathema.conjecture import check_conjectures, claim


class Holder:
    @property
    def size(self):
        return 1


def first(rules):
    return rules


MOD = first.__module__


def _row(c):
    return {"name": "m.f", "tier": 0, "effects": None,
            "identity": {"form": "", "sig": ""}, "proven": 1, "holds": 0,
            "falsified": 0, "verified": 1, "total": 1, "coverage": "1/1",
            "claims": [c], "claim_rows": [], "problems": [], "policy": []}


def test_a_complex_set_domain_is_written():
    c = {"name": "on_set", "statement": "for z in {1j, 2}, f(z) == z",
         "verdict": "proven", "domain": {"z": [1j, 2]}}
    out = json.loads(_format_check([_row(c)], "json"))
    (written,) = out["functions"][0]["claims"]
    assert written["domain"] == {"z": [repr(1j), 2]}, written["domain"]
    assert written["statement"] == c["statement"]


def test_a_binding_to_a_property_names_a_property():
    (p,) = check_conjectures(first, [claim(
        "f(g(1)) == 1", funcs={"g": f"{MOD}.Holder.size"})])
    assert p.verdict == "skipped:misspecified", p.verdict
    assert "reaches the system" not in p.note, p.note
    assert f"g is bound to {MOD}.Holder.size, a property" in p.note, p.note
