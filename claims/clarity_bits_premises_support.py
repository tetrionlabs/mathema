# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions the claims about premises read by region
(`mathema.scores.clarity.premises`) are stated over. Each builds a
small function's partition by hand, reads one verified claim row as a
premise, answers the queries with a fixed stand-in, and returns a
number a claim can compare."""
from __future__ import annotations

from types import SimpleNamespace

import sympy

from mathema.scores.clarity.evidence import Reading
from mathema.scores.clarity.premises import (
    FOLLOWS, UNDECIDED, Outcome, answer_queries, premises_of,
)
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.regions import Axis, PathRegion, Partition
from mathema.scores.clarity.score import score_claims, score_posed
from mathema.scores.clarity.types import REMAINDER

_X = sympy.Symbol("x", real=True)


def _kink(x: float) -> float:
    if x < 0:
        return -x
    return x


def _line(x: float) -> float:
    return 3 * x + 1


def _partition() -> Partition:
    """`_kink` on x in [-1, 1] by length: x < 0 and x >= 0, half each."""
    return Partition(
        regions=(PathRegion("path1", 0.5, 0.0, "x < 0", _X < 0),
                 PathRegion("path2", 0.5, 0.0, "x >= 0", _X >= 0),
                 PathRegion(REMAINDER, 0.0, 0.0, "", sympy.false)),
        refused=(), axes=(Axis("x", "length", -1, 1),))


def _row(statement, lo=None, hi=None, verdict="proven", n=0, meta=None):
    domain = None if lo is None else {"x": {"lo": lo, "hi": hi,
                                            "closed_lo": True,
                                            "closed_hi": True}}
    return SimpleNamespace(name="given", statement=statement,
                           verdict=verdict, route="derive", n=n,
                           domain=domain, meta=meta or {},
                           counterexample=None, note="")


def _interval(lo: float, hi: float) -> tuple[float, float]:
    if not (-1.0 <= lo <= hi <= 1.0):
        raise ValueError("a binding is an interval inside [-1, 1]")
    return float(lo), float(hi)


def covered_share(lo: float, hi: float) -> float:
    """The share of the region x >= 0 of `_kink` on [-1, 1] that a
    claim bound to x in [lo, hi] covers."""
    lo, hi = _interval(lo, hi)
    (p,) = premises_of([_row("f(x) == abs(x)", lo, hi)],
                       pose(_kink, single_region=False), _partition())
    return dict(p.covers)["path2"]


def _follows(answers):
    def check(premise, queries):
        return tuple(Outcome(FOLLOWS) if answers.get(q.question_id)
                     in q.holds and len(q.holds) == 1
                     else Outcome(UNDECIDED) for q in queries)
    return check


def form_settled_share(s: float) -> float:
    """The share of the posed bits of `_kink`'s form question settled by
    a proven claim bound to x in [0, s] from which "straight line"
    follows."""
    _, s = _interval(0.0, s)
    if s <= 0.0:
        raise ValueError("the binding has length")
    posed = pose(_kink, single_region=False)
    part = _partition()
    score = score_claims(_kink, posed, Reading(),
                         [_row("f(x) == x", 0.0, s)],
                         regions=part.regions, partition=part,
                         checker=_follows(
                             {"mapping.form[x]": "straight line"}),
                         queries=answer_queries(posed))
    g = next(g for g in score.groups
             if "mapping.form[x]" in g.question_ids)
    return g.figure.settled / g.figure.posed


def sampled_open(n: int) -> float:
    """Open bits of `_line`'s bounded-below question after a claim
    holding by n generated draws from which "no" follows."""
    if n != n or n < 0 or n != int(n):
        raise ValueError("n is a whole number no less than 0")
    n = int(n)
    posed = pose(_line)
    held = _row("f(x) >= -1e9", verdict="holds", n=n,
                meta={"mathema.sampling": f"x~U(-10,10), seed=1, n={n}"})
    score = score_claims(_line, posed, Reading(), [held],
                         checker=_follows({"mapping.bounded_below": "no"}),
                         queries=answer_queries(posed))
    g = next(g for g in score.groups
             if "mapping.bounded_below" in g.question_ids)
    return g.figure.open


def moved_by_nothing() -> float:
    """How far a claim implying no listed answer moves `_line`'s
    settled bits."""
    posed = pose(_line)
    score = score_claims(_line, posed, Reading(), [_row("f(x) == f(x)")],
                         checker=_follows({}),
                         queries=answer_queries(posed))
    return abs(score.settled - score_posed(posed, Reading()).settled)
