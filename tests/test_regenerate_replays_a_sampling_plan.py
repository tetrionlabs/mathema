# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`regenerate` draws a plan's points again, exactly, or raises.

The points a replay returns as called are the points the function was
called with, in order; a plan that does not match its replay (another
count of trials, words or calls, another draw code) raises
`PlanMismatch`. The same claim gives the same plan and the same draws in
two fresh processes under different hash seeds.
"""
import dataclasses
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mathema._sampling_plan import from_json, to_json
from mathema.claims import check_conjectures, claim
from mathema.testing import Draws, PlanMismatch, regenerate

_CALLS: list = []


def clamp01(x: float) -> float:
    _CALLS.append(x)
    return min(1.0, max(0.0, x))


def total(xs: list) -> float:
    _CALLS.append(list(xs))
    return float(sum(xs))


def _checked(fn, text):
    cj = claim(text, route="probe")
    _CALLS.clear()
    (row,) = check_conjectures(fn, [cj])
    return cj, row, list(_CALLS)


def _floats(values) -> set:
    return {repr(v) for v in values if type(v) is float}


def twice(n: int) -> int:
    _CALLS.append(n)
    return 2 * n


def test_the_called_points_are_the_points_f_was_called_with():
    cj, row, calls = _checked(twice, "for n in Z, f(n) >= -2000")
    assert row.verdict == "holds", row.note
    plan = row.meta["mathema.sampling_plan"]
    _CALLS.clear()
    draws = regenerate(plan, twice, cj)
    assert _CALLS == []
    assert isinstance(draws, Draws)
    assert len(draws.points) == plan["drawn"]
    assert len(draws.called()) == plan["called"]
    # the claim calls f once on each side of `>=`'s check, at each point
    assert calls[::2] == calls[1::2]
    assert [p["n"] for p in draws.called()] == calls[::2]


def test_a_float_claim_regenerates_the_values_f_was_called_with():
    cj, row, calls = _checked(clamp01, "for x in [0, 1], f(x) <= 1")
    draws = regenerate(row.meta["mathema.sampling_plan"], clamp01, cj)
    assert _floats(p["x"] for p in draws.called()) == _floats(calls)


def test_a_sequence_claim_regenerates_its_several_lengths():
    cj, row, calls = _checked(
        total, "for xs in R^n, assuming dim(xs) >= 3, f(xs) == sum(xs)")
    draws = regenerate(row.meta["mathema.sampling_plan"], total, cj)
    lengths = {len(p["xs"]) for p in draws.called()}
    assert len(lengths) > 1 and min(lengths) >= 3
    assert set(draws.dispositions) <= {"called", "premise", "domain",
                                       "path", "placement"}


def test_a_plan_whose_counts_differ_raises():
    cj, row, _calls = _checked(clamp01, "for x in [0, 1], f(x) <= 1")
    plan = from_json(row.meta["mathema.sampling_plan"])
    for change in ({"words": plan.words + 1}, {"called": plan.called - 1},
                   {"forced": plan.forced + 1}, {"stream": plan.stream + 1}):
        with pytest.raises(PlanMismatch):
            regenerate(dataclasses.replace(plan, **change), clamp01, cj)


def test_a_plan_from_other_draw_code_raises():
    cj, row, _calls = _checked(clamp01, "for x in [0, 1], f(x) <= 1")
    data = dict(row.meta["mathema.sampling_plan"])
    data["draws"] = "mathema 0.0.0, draws 0"
    with pytest.raises(PlanMismatch, match="drawn by"):
        regenerate(data, clamp01, cj)


def test_a_falsified_claim_regenerates_up_to_its_counterexample():
    cj, row, calls = _checked(clamp01, "for x in [0, 1], f(x) <= 0.5")
    assert row.verdict == "falsified"
    draws = regenerate(row.meta["mathema.sampling_plan"], clamp01, cj)
    assert _floats(p["x"] for p in draws.called()) == _floats(calls)


_SCRIPT = textwrap.dedent("""
    import json

    from mathema.claims import check_conjectures, claim
    from mathema.testing import regenerate


    def choose(s: str, x: float) -> float:
        return x


    cj = claim('for s in {"u", "v", "w", "q"}, for x in [0, 1], f(s, x) >= 0',
               route="probe")
    (row,) = check_conjectures(choose, [cj])
    plan = row.meta["mathema.sampling_plan"]
    draws = regenerate(plan, choose, cj)
    print(json.dumps([plan, [repr(sorted(p.items())) for p in draws.points],
                      list(draws.dispositions)]))
""")


def _plan_under(seed: str) -> list:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-c", _SCRIPT], env=env, cwd=root,
                          capture_output=True, text=True, check=True,
                          timeout=300)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_same_claim_gives_the_same_plan_and_draws_in_two_processes():
    first, second = _plan_under("1"), _plan_under("29")
    assert first == second
    plan, points, _dispositions = first
    assert to_json(from_json(plan)) == plan
    assert len(points) == plan["drawn"]
    drawn = " ".join(points)
    assert all(f"('s', '{m}')" in drawn for m in "uvwq"), drawn[:200]
