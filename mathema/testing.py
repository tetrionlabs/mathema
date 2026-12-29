# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Helpers for tests that read how a claim was probed.

`regenerate(plan, fn, claim)` draws again the points a probe row's
sampling plan describes (`meta["mathema.sampling_plan"]`), in order,
with what became of each before the call: `"called"` for a point that
reached the function, else the reason it did not (`"path"`, `"domain"`,
`"placement"`, `"premise"`). The probe's own draw code makes the points,
from the claim's own stream, and the function is not called by the
probe's loop. A replay that does not match the plan exactly raises
`PlanMismatch`; it never returns other draws.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from ._sampling_plan import SamplingPlan, draws_identity, from_json, to_json

__all__ = ["Draws", "PlanMismatch", "regenerate"]


class PlanMismatch(Exception):  # :draft
    """The draws made again differ from the plan: another draw code, or
    another count of words, trials, calls or sources."""


@dataclasses.dataclass(frozen=True)
class Draws:  # :draft
    """Intent:
        The points a plan describes, one mapping of parameter to value
        per trial in order, and what became of each before the call.
    """
    points: tuple
    dispositions: tuple

    def called(self) -> tuple:
        """The points that reached the function, in order."""
        return tuple(p for p, d in zip(self.points, self.dispositions)
                     if d == "called")


class _Replay:
    def __init__(self, plan: SamplingPlan):
        self.plan = plan
        self.points: list = []
        self.dispositions: list = []
        self.found: "SamplingPlan | None" = None

    def record(self, point: dict, disposition: str) -> None:
        self.points.append(point)
        self.dispositions.append(disposition)


def _compared(plan: SamplingPlan) -> dict:
    data = to_json(plan)
    return {key: data[key] for key in ("draws", "seed", "stream", "order",
                                       "sources", "pinned", "budget",
                                       "lap_floor", "drawn", "forced",
                                       "called", "words")}


def regenerate(plan: "SamplingPlan | Mapping", fn, claim: Any,
               **check_kwargs) -> Draws:  # :draft
    """Intent:
        The points `plan` describes for `claim` on `fn`, drawn again by
        the probe's own draw code. `plan` is a `SamplingPlan` or its JSON
        form as a row's meta holds it; `check_kwargs` are the keywords
        the claim was checked with (`domain=`, `extensive=`, ...).

    Raises:
        PlanMismatch: the plan was made by other draw code, or the
            replay's stream, sources, trial, forced, call or word counts
            differ from the plan's.
    """
    from .conjecture import _REPLAY, check_conjectures
    if not isinstance(plan, SamplingPlan):
        plan = from_json(plan)
    if plan.draws != draws_identity():
        raise PlanMismatch(f"the plan was drawn by {plan.draws!r}, this is "
                           f"{draws_identity()!r}")
    replay = _Replay(plan)
    token = _REPLAY.set(replay)
    try:
        check_conjectures(fn, [claim], **check_kwargs)
    finally:
        _REPLAY.reset(token)
    if replay.found is None:
        raise PlanMismatch("the claim did not reach the generic probe")
    want, got = _compared(plan), _compared(replay.found)
    differ = [key for key in want if want[key] != got[key]]
    if differ:
        raise PlanMismatch("the replay differs from the plan in "
                           + ", ".join(f"{key} ({want[key]!r} planned, "
                                       f"{got[key]!r} drawn)" for key in differ))
    n = replay.found.drawn
    return Draws(points=tuple(replay.points[:n]),
                 dispositions=tuple(replay.dispositions[:n]))
