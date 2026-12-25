# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A brute-force sweep that its time budget cuts to a sample is a stop
that depends on the machine's speed, like a wall-clock cap. It is counted
with the caps that fired (`_timeout._WallClockExpired.fired`), the count
a caller reads to tell whether any stop changed what it was given."""
from mathema._timeout import _WallClockExpired
from mathema.conjecture import check_conjectures, claim


def zero_of_four(a, b, c, x):
    if x is None:
        return 0.0 * a
    return 0.0


def test_a_sweep_over_its_time_budget_counts_as_a_cap(monkeypatch):
    import mathema._brute_force as B
    monkeypatch.setattr(B, "_SWEEP_SECONDS", 1e-9)
    text = ("for a in {0, 1, 2, 3}, b in {0, 1, 2}, c in {0, 1}, x in {1, None}, "
            "f(a, b, c, x) == 0")
    before = _WallClockExpired.fired
    (row,) = check_conjectures(zero_of_four, [claim(text)])
    assert "over the sweep's time budget" in row.note, row.note
    assert _WallClockExpired.fired > before
