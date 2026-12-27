# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A sampling plan states how a probe drew its points, as plain data.

A plan names the source each parameter was drawn from, the seed and the
claim's own stream, and the counts drawn and called. It reads back from
its JSON form unchanged, non-finite values included, and its one-line
text names every parameter's source, the seed and the counts.
"""
import json
import math

import pytest

from mathema._sampling_plan import SamplingPlan, Source, from_json, plan_text, to_json


def _plan(**over) -> SamplingPlan:
    fields = dict(
        draws="1", seed=20260718, stream=123456789, order=("x",),
        sources={"x": Source("uniform", {"lo": 0.0, "hi": 1.0},
                             mix=(("edges", 0.3),))},
        pinned=(("corner", 2),), budget=200, lap_floor=None,
        drawn=200, forced=10, generated=190, called=196,
        outcomes={"true": 196, "false": 0}, words=812)
    fields.update(over)
    return SamplingPlan(**fields)


def test_a_plan_reads_back_from_its_json_unchanged():
    plan = _plan(sources={
        "x": Source("uniform", {"lo": -1.0, "hi": 1.0},
                    forced=(("specials", (0.0, math.inf, math.nan, None)),)),
        "xs": Source("sequence", {}, element=Source("normal",
                                                     {"mean": 0.0, "sd": 1.0}),
                     length={"lo": 1, "hi": 8}, realised_as="tuple"),
        "n": Source("set", {"members": (1, 2, 3)}),
        "period": Source("held", {"value": "daily"})},
        order=("x", "xs", "n", "period"), lap_floor=(21, 10))
    data = to_json(plan)
    text = json.dumps(data, allow_nan=False)
    back = from_json(json.loads(text))
    assert to_json(back) == data
    specials = dict(back.sources["x"].forced)["specials"]
    assert specials[0] == 0.0 and specials[1] == math.inf
    assert math.isnan(specials[2]) and specials[3] is None
    assert back.sources["xs"].element == Source("normal", {"mean": 0.0, "sd": 1.0})
    assert back.lap_floor == (21, 10)
    assert back.order == ("x", "xs", "n", "period")


def test_a_plan_is_frozen():
    plan = _plan()
    with pytest.raises(AttributeError):
        plan.seed = 1  # type: ignore[misc]


def test_the_json_holds_only_plain_values():
    data = to_json(_plan())

    def plain(v) -> bool:
        if isinstance(v, dict):
            return all(isinstance(k, str) and plain(x) for k, x in v.items())
        if isinstance(v, list):
            return all(plain(x) for x in v)
        return v is None or isinstance(v, (bool, int, float, str))
    assert plain(data)
    assert data["format"] == 1


def test_an_unknown_format_is_refused():
    data = to_json(_plan())
    data["format"] = 99
    with pytest.raises(ValueError, match="format"):
        from_json(data)


def test_the_text_states_each_source_the_seed_and_the_counts():
    text = plan_text(_plan())
    assert text == ("x ~ U(0, 1), edges at p = .3; seed 20260718; "
                    "200 drawn (10 forced), 196 called")


def test_the_text_of_each_kind_of_source():
    plan = _plan(order=("x", "n", "b", "xs", "period", "z"), sources={
        "x": Source("normal", {"mean": 0.0, "sd": 2.0}),
        "n": Source("set", {"members": (1, 2, 3)}),
        "b": Source("bool", {}),
        "xs": Source("sequence", {}, element=Source(
            "uniform", {"lo": -10.0, "hi": 10.0}),
            length={"lo": 1, "hi": 8}, mix=(("holes", 0.15),)),
        "period": Source("held", {"value": "daily"}),
        "z": Source("integers", {"lo": -1000, "hi": 1000})})
    assert plan_text(plan) == "; ".join([
        "x ~ N(0, 2)", "n ~ U{1, 2, 3}", "b ~ U{False, True}",
        "xs ~ Seq(len 1 to 8; elements U(-10, 10)), holes at p = .15",
        "period held at 'daily'", "z ~ U{-1000, ..., 1000}",
        "seed 20260718", "200 drawn (10 forced), 196 called"])


class _Node:
    def __init__(self, child=None):
        self.child = child

    def __repr__(self):
        return f"Node({self.child!r})"


def test_a_value_too_deep_to_repr_is_named_by_its_type():
    deep = None
    for _ in range(100_000):
        deep = _Node(deep)
    plan = _plan(sources={"t": Source("held", {"value": deep})}, order=("t",))
    data = to_json(plan)
    assert data["sources"]["t"]["args"]["value"] == {"repr": "<_Node>"}
