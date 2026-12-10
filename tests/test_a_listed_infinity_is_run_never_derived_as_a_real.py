# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A finite set that lists an infinity (`{1, inf}`, `{inf}`) names a
point that is not a real number. Derive reads every variable as a real,
so a body test such as `x == math.inf` is never true for it there; the
listed point is run instead, and a function that answers differently at
it is falsified with that point as the witness. A closed infinite end
(`[0, oo]`) keeps its reading over the reals on the mathematics row, and
its computation row runs the end itself, where a nan the function
returns is no value."""
import math

import pytest

import mathema
from mathema.conjecture import check_conjectures, claim


def jumps_at_inf(x: float, y: float) -> float:
    if x == math.inf:
        return y + 1
    return y


def cancels(x: float, y: float) -> float:
    return (x - x) + y


def jumps_at_nan(x: float, y: float) -> float:
    if math.isnan(x):
        return y + 1
    return y


def plus_one(x: float) -> float:
    return x + 1


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


@pytest.mark.parametrize("fn", [jumps_at_inf, cancels],
                         ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("domain, point", [
    ("{1, inf}", "x = inf"),
    ("{inf}", "x = inf"),
    ("{-inf, 1}", "x = -inf"),
])
def test_a_listed_infinity_is_run_and_falsifies(fn, domain, point):
    if fn is jumps_at_inf and point == "x = -inf":
        pytest.skip("the body tests +inf only")
    row = _row(fn, f"for x in {domain}, y in [0, 1], f(x, y) == y")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert point in (row.counterexample or ""), row.counterexample


def test_a_listed_infinity_in_a_call_with_a_literal_is_run():
    def at_inf(x: float, y: float) -> float:
        return y + 1 if x == math.inf else y
    row = _row(at_inf, "for x in {1, inf}, f(x, 1) == 1")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)


def test_a_listed_nan_is_run_and_falsifies():
    row = _row(jumps_at_nan, "for x in {0, nan}, y in [0, 1], f(x, y) == y")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = nan" in (row.counterexample or ""), row.counterexample


def test_a_listed_infinity_where_the_claim_holds_is_not_falsified():
    row = _row(plus_one, "for x in {0, inf}, f(x) == x + 1")
    assert row.verdict in ("proven", "holds"), (row.verdict, row.note)


def test_a_listed_infinity_is_never_proven_over_the_reals_alone():
    row = _row(cancels, "for x in {1, inf}, y in [0, 1], f(x, y) == y")
    assert not (row.verdict == "proven" and row.route == "derive"), \
        (row.verdict, row.route, row.note)


@pytest.mark.parametrize("fn", [jumps_at_inf, cancels],
                         ids=lambda fn: fn.__name__)
def test_a_closed_infinite_end_runs_the_end_on_the_computation_row(fn):
    rows = {p.name: p for p in mathema.check(
        fn, claims=["for x in [0, oo], y in [0, 1], f(x, y) == y"]).probes}
    computed = rows["f_x_y_eq_y[float]"]
    assert computed.verdict == "falsified", (computed.verdict, computed.note)
    assert "x = inf" in (computed.counterexample or ""), computed.counterexample


def fails_in_a_band_at_inf(x: float, y: float) -> float:
    if x == math.inf and 0.6 < y < 0.9:
        return y + 1
    return y


_SEEN = {"n": 0}


def fails_at_inf_and_counts_its_calls(x: float, y: float) -> float:
    _SEEN["n"] += 1
    if x == math.inf and y > 0:
        return y + 1
    return y


@pytest.mark.parametrize("fn", [fails_in_a_band_at_inf,
                                fails_at_inf_and_counts_its_calls],
                         ids=lambda fn: fn.__name__)
def test_a_listed_infinity_is_drawn_beside_the_other_variables(fn):
    rows = {p.name: p for p in mathema.check(
        fn, claims=["for x in {1, inf}, y in [0, 1], f(x, y) == y"]).probes}
    row = rows["f_x_y_eq_y"]
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "x = inf" in (row.counterexample or ""), row.counterexample


_NEEDLE = {"n": 0}


def fails_at_one_listed_point(x: float, y: float, z: float, w: float) -> float:
    _NEEDLE["n"] += 1
    if x == math.inf and y == 16 and z == 16 and w == 16:
        return 1.0
    return 0.0


def test_every_listed_point_with_an_infinity_is_run_within_the_time_budget():
    sixteen = "{" + ", ".join(str(i) for i in range(1, 17)) + "}"
    law = (f"for x in {{1, inf}}, y in {sixteen}, z in {sixteen}, w in {sixteen}, "
           f"f(x, y, z, w) == 0")
    row = check_conjectures(fails_at_one_listed_point, [claim(law)])[0]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "x = inf" in (row.counterexample or ""), row.counterexample
