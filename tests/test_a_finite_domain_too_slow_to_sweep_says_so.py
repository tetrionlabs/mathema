# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A finite domain too slow to sweep in the time budget is never left
with a bare sampled verdict: the exhaustive route runs every point where
a discontinuity of the claim, then a seeded sample, and the record
says how much of the domain it executed."""
import math

import pytest

import mathema

_LAW = ("for periods in [1, 260] subset Z, active in [0, 260] subset Z, "
        "assuming active <= periods, "
        "f(active, periods) == ceil(100*active/periods)/100")


def slow_exposure(active: int, periods: int) -> float:
    days = [1 for d in range(periods) if d < active]
    sum(i * i for i in range(2000))
    return math.ceil(len(days) / periods * 100) / 100


def slow_exact(active: int, periods: int) -> float:
    days = [1 for d in range(periods) if d < active]
    sum(i * i for i in range(2000))
    return -((-100 * len(days)) // periods) / 100


def _too_slow_to_sweep(monkeypatch):
    """The domain is too large to sweep whole on either line: the derive
    brute force sweeps at most 1,000 points, the computation line none."""
    from mathema import _brute_force, gates
    monkeypatch.setattr(_brute_force, "SWEEP_POINT_BUDGET", 1000)
    monkeypatch.setattr(gates, "_SWEEP_SECONDS", 0.0)


def _main(fn):
    rec = mathema.check(fn, claims=[_LAW])
    (row,) = [p for p in rec.probes if p.name.startswith("f_active")
              and not p.name.endswith("]")]
    return row


@pytest.mark.needs_full_proof_budget
def test_a_slow_function_is_falsified_at_a_discontinuity(monkeypatch):
    _too_slow_to_sweep(monkeypatch)
    row = _main(slow_exposure)
    assert row.verdict == "falsified", (row.verdict, row.note)
    head = row.counterexample.split(":")[0]
    pairs = dict(part.split(" = ") for part in head.split(", "))
    a, p = int(pairs["active"]), int(pairs["periods"])
    assert round(slow_exposure(a, p) * 100) != -((-100 * a) // p)


@pytest.mark.needs_full_proof_budget
def test_a_slow_function_that_holds_says_the_sweep_was_skipped(monkeypatch):
    _too_slow_to_sweep(monkeypatch)
    row = _main(slow_exact)
    assert row.verdict in ("holds", "unknown"), (row.verdict, row.note)
    assert " at discontinuities of ceil(100*active/periods)" in row.note, row.note
    assert "; the domain has 34,190 points)" in row.note, row.note


@pytest.mark.needs_full_proof_budget
def test_a_sweep_its_time_failsafe_stops_still_says_what_it_ran(monkeypatch):
    from mathema import _brute_force
    _too_slow_to_sweep(monkeypatch)
    # every reading of the sweep's clock is past its failsafe: the sweep
    # stops after its first trial, and its note says what it ran
    ticks = iter(range(0, 10 ** 9, 10 ** 6))
    monkeypatch.setattr(_brute_force, "_sweep_clock", lambda: float(next(ticks)))
    row = _main(slow_exact)
    assert row.verdict in ("holds", "unknown"), (row.verdict, row.note)
    assert " at discontinuities of ceil(100*active/periods)" in row.note, row.note
    assert "before the sweep's time ran out" in row.note, row.note
    assert "; the domain has 34,190 points)" in row.note, row.note
