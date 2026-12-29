# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A premised claim spelled with `f` is checked.

A claim calls the function under test as `f`. With an `assuming` premise
beside that call, the claim is checked on the premised region and proven
there."""
from mathema.conjecture import check_conjectures, claim


def g(x):
    return x + 1


def test_a_premised_claim_spelled_with_f_is_checked():
    rows = check_conjectures(g, [claim(
        "for x in [0, 10], assuming x >= 1, f(x) >= 2")])
    row = next(r for r in rows if not r.name.endswith("[float]"))
    assert row.verdict == "proven", (row.verdict, row.note)
