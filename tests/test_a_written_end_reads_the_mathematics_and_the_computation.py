# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A domain end a double does not hold is read on two lines. The
mathematics line is judged exactly inside the ends as written, and no
executed point outside them counts against it; the computation line
runs at the doubles the function receives, so `1.0` for the written end
`0.99999999999999999999`. `mathema.check` and `check_conjectures` give
the mathematics line the same verdict."""
import pytest

import mathema
from mathema.conjecture import check_conjectures, claim


def ident(x: float) -> float:
    return x


@pytest.mark.parametrize("law, at", [
    ("for x in [0, 0.99999999999999999999], f(x) < 1", "x = 1"),
    ("for x in [1e-400, 1], f(x) > 0", "x = 0"),
])
def test_the_mathematics_holds_inside_the_written_ends(law, at):
    rows = {p.name: p for p in mathema.check(ident, claims=[law]).probes}
    name = next(n for n in rows if not n.startswith("missing")
                and not n.endswith("[float]"))
    assert rows[name].verdict == "proven", (rows[name].verdict, rows[name].counterexample)
    computed = rows[f"{name}[float]"]
    assert computed.verdict == "falsified", (computed.verdict, computed.note)
    assert (computed.counterexample or "").startswith(at), computed.counterexample
    (alone, *_rest) = check_conjectures(ident, [claim(law)])
    assert alone.verdict == rows[name].verdict, (alone.verdict, alone.counterexample)


@pytest.mark.parametrize("law", [
    "for x in [0, 0.99999999999999999999], f(x) < 1",
    "for x in [1e-400, 1], f(x) > 0",
])
def test_check_conjectures_runs_the_computation_line_of_a_written_end(law):
    rows = {r.name: r for r in check_conjectures(ident, [claim(law)])}
    checked = {p.name: p for p in mathema.check(ident, claims=[law]).probes
               if not p.name.startswith("missing")}
    assert {n: r.verdict for n, r in rows.items()} == \
        {n: p.verdict for n, p in checked.items()}, (rows, checked)


def test_a_claim_with_ends_a_double_holds_keeps_one_row():
    assert len(check_conjectures(ident, [claim("for x in [0, 0.5], f(x) < 1")], float_companions=False)) == 1



def ident_by_a_loop(x: float) -> float:
    y = 0.0
    for _ in range(1):
        y = x
    return y


def test_a_claim_the_probe_holds_runs_its_computation_line_too():
    law = "for x in [0, 0.99999999999999999999], f(x) < 1"
    for rows in ({r.name: r for r in check_conjectures(ident_by_a_loop, [claim(law)])},
                 {p.name: p for p in mathema.check(ident_by_a_loop, claims=[law]).probes}):
        assert rows["f_x_lt_1"].verdict == "holds", rows["f_x_lt_1"].note
        computed = rows["f_x_lt_1[float]"]
        assert computed.verdict == "falsified", (computed.verdict, computed.note)
        assert computed.counterexample.startswith("x = 1"), computed.counterexample
