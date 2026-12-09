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
