# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A generic probe row records how its points were drawn.

The row's meta holds the sampling plan (`mathema.sampling_plan`): each
parameter's source, the seed and the claim's own stream, the trials
drawn, how many were forced, how many reached the function, and why the
others did not. The row's sketch is the plan in one line.
"""
from mathema._sampling_plan import from_json, plan_text
from mathema._stream import claim_seed
from mathema.claims import check_conjectures, claim
from mathema.spec import canonical_claim_text


def clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def total(xs: list) -> float:
    return float(sum(xs))


def square(x: float) -> float:
    return x * x


def _row(fn, text):
    cj = claim(text, route="probe")
    (row,) = check_conjectures(fn, [cj])
    return cj, row


def test_an_interval_claim_records_its_uniform_source_and_counts():
    cj, row = _row(clamp01, "for x in [0, 1], f(x) <= 1")
    assert row.verdict == "holds", row.note
    plan = from_json(row.meta["mathema.sampling_plan"])
    source = plan.sources["x"]
    assert (source.kind, dict(source.args)) == ("uniform", {"lo": 0.0, "hi": 1.0})
    assert dict(source.mix) == {"edges": 0.3}
    assert plan.seed == 20260718
    assert plan.stream == claim_seed(20260718, canonical_claim_text(cj))
    assert plan.drawn == plan.forced + plan.generated
    assert plan.drawn >= plan.called >= row.n > 0
    assert plan.outcomes["counted"] == row.n
    assert plan.words > 0
    assert row.sketch == plan_text(plan)
    assert row.sketch.startswith("x ~ U(0, 1), edges at p = .3; seed 20260718; ")
    assert row.sketch.endswith(f"{plan.drawn} drawn ({plan.forced} forced), "
                               f"{plan.called} called")


def test_points_a_premise_rejects_are_drawn_but_not_called():
    _cj, row = _row(square, "for x in [-5, 5], assuming x > 0, f(x) > 0")
    assert row.verdict == "holds", row.note
    plan = from_json(row.meta["mathema.sampling_plan"])
    rejected = plan.outcomes["outside"].get("premise", 0)
    assert rejected > 0
    assert plan.called + rejected == plan.drawn


def test_a_sequence_with_a_length_premise_states_its_lengths():
    _cj, row = _row(total,
                    "for xs in R^n, assuming dim(xs) >= 3, f(xs) == sum(xs)")
    plan = from_json(row.meta["mathema.sampling_plan"])
    source = plan.sources["xs"]
    assert source.kind == "sequence"
    assert source.length["lo"] == 3
    assert source.element is not None and source.element.kind == "uniform"
    assert row.sketch.startswith("xs ~ Seq(len 3 to ")


def test_a_falsified_row_records_the_trials_it_ran():
    _cj, row = _row(clamp01, "for x in [0, 1], f(x) <= 0.5")
    assert row.verdict == "falsified"
    plan = from_json(row.meta["mathema.sampling_plan"])
    assert plan.outcomes["falsified"] == 1
    assert plan.drawn < plan.budget + sum(n for _k, n in plan.pinned) + 1
