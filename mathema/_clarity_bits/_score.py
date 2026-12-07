# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Clarity of a function and of a set of functions, in bits.

For a function f with its questions posed (`_questions.pose`) and its
evidence read (`_evidence`), every group gets a posterior from the
evidence about it, and the function's figure is the roll-up of
`_questions.rollup`: the top groups add their figures, each gate adds
its parent's bits and its children weighted by the parent's posterior,
and each joint gate adds its children weighted by the product of the
parents' posteriors. Each group therefore enters the figure once, with
a weight: 1 for a top group, the posterior mass of the answers it is
posed under otherwise.

    clarity(f)    = settled(f) / posed(f)
    clarity(fs)   = sum_f settled(f) / sum_f posed(f)

with a function that poses nothing left out of the pooled figure.

The figure of each aspect is the sum over groups of the group's weight
times the aspect's Shapley share of the group (`shapley_shares`); the
shares of a group sum to its figure, so the aspect figures sum to the
function's. A settled share can be negative; each one is named in the
notes.

`score_posed` and `pool` are pure given the evidence; `score_function`
and `score_many` read the evidence through `_evidence.engine_reading`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from mathema._clarity_bits._evidence import Reading, engine_reading
from mathema._clarity_bits._measure import (
    ContradictoryEvidence, group_figure, posterior, shapley_shares, total,
)
from mathema._clarity_bits._questions import Implication, Posed, pose, rollup
from mathema._clarity_bits._types import ZERO, Evidence, Figure, Rules

ASPECTS = ("domain", "mapping", "character", "effects", "execution",
           "dependencies")
"""The aspects, in the order figures are listed."""

TOLERANCE = 1e-9
"""How far two sums of the same bits may differ in floating point."""


@dataclass(frozen=True)
class GroupScore:
    """One group of a function's questions under the evidence.

    `figure` is the group's own posed and open bits; `weight` the
    posterior mass of the parent answers it is posed under (1 for a
    group posed whatever any parent answers). `shares` gives each
    aspect's part of `figure` scaled by `weight`, and `evidence` the
    items about the group.
    """

    id: str
    question_ids: tuple[str, ...]
    aspects: tuple[str, ...]
    weight: float
    figure: Figure
    shares: tuple[tuple[str, Figure], ...]
    evidence: tuple[Evidence, ...]

    @property
    def weighted(self) -> Figure:
        """The group's figure scaled by its weight."""
        return self.figure.scaled(self.weight)


@dataclass(frozen=True)
class FunctionScore:
    """The clarity of one function: its figure, each group with its
    evidence, each aspect's figure, the finite sets its annotations fix,
    and notes on what was left out or read with less weight."""

    function: str
    version: str
    figure: Figure
    groups: tuple[GroupScore, ...]
    aspects: tuple[tuple[str, Figure], ...]
    finite_sets: tuple[tuple[str, tuple[str, ...]], ...]
    notes: tuple[str, ...]

    @property
    def posed(self) -> float:
        """Bits posed."""
        return self.figure.posed

    @property
    def open(self) -> float:
        """Bits left open."""
        return self.figure.open

    @property
    def settled(self) -> float:
        """Bits settled, posed minus open."""
        return self.figure.settled

    @property
    def clarity(self) -> float | None:
        """settled / posed; None when nothing is posed."""
        return None if self.posed <= 0.0 else self.settled / self.posed


@dataclass(frozen=True)
class Pooled:
    """The pooled figure of several functions: the sum of their
    figures over the functions that pose anything, with the functions
    left out named."""

    figure: Figure
    functions: tuple[FunctionScore, ...]
    left_out: tuple[str, ...]

    @property
    def clarity(self) -> float | None:
        """sum settled / sum posed; None when nothing is posed."""
        p = self.figure.posed
        return None if p <= 0.0 else self.figure.settled / p


def _parents(posed: Posed) -> list[str]:
    return [g.parent for g in posed.gates]


def group_weights(posed: Posed,
                  posteriors: Mapping[str, Sequence[float]]
                  ) -> dict[str, float]:
    """The weight each group enters the function's figure with: 1 for a
    top group, the parent's posterior mass at the answers a gated group
    is posed under, and the summed products of the parents' posteriors
    at the answer combinations a jointly gated group is posed under."""
    weights = {g.id: 0.0 for g in posed.groups}
    for gid in posed.top:
        weights[gid] += 1.0
    for gate in posed.gates:
        parent = posed.group(gate.parent)
        for a, p in zip(parent.allowed, posteriors[gate.parent]):
            for c in gate.children(a):
                weights[c] += p
    for jg in posed.joint_gates:
        for answers, ids in jg.children_by_answer:
            w = math.prod(posteriors[q][posed.group(q).index((a,))]
                          for q, a in zip(jg.parents, answers))
            for c in ids:
                weights[c] += w
    return weights


def _settle(posed: Posed, evidence: Sequence[Evidence], rules: Rules
            ) -> tuple[dict[str, tuple[float, ...]],
                       dict[str, tuple[Evidence, ...]], list[str]]:
    """Each group's posterior and the evidence it was built from. A
    group whose evidence rules out every answer is left at the uniform
    prior, its evidence dropped and named in a note."""
    posts: dict[str, tuple[float, ...]] = {}
    used: dict[str, tuple[Evidence, ...]] = {}
    notes: list[str] = []
    for g in posed.groups:
        mine = tuple(e for e in evidence if e.group_id == g.id)
        try:
            posts[g.id] = posterior(g, mine, rules)
            used[g.id] = mine
        except ContradictoryEvidence:
            posts[g.id] = posterior(g, (), rules)
            used[g.id] = ()
            notes.append(f"evidence on {g.id} rules out every answer, "
                         f"left open: " + "; ".join(e.source for e in mine))
    return posts, used, notes


def score_posed(posed: Posed, reading: Reading | Iterable[Evidence],
                rules: Rules = Rules()) -> FunctionScore:
    """The score of a posed function under the evidence given, without
    running anything.

    `reading` is a `Reading` (evidence, finite sets and notes) or the
    evidence alone.
    """
    if not isinstance(reading, Reading):
        reading = Reading(tuple(reading))
    posts, used, notes = _settle(posed, reading.evidence, rules)
    figures = {g.id: group_figure(g, used[g.id], rules)
               for g in posed.groups}
    whole = rollup(posed, {p: posts[p] for p in _parents(posed)}, figures)
    weights = group_weights(posed, posts)
    aspect_of = {q.id: q.aspect for q in posed.questions}

    groups = []
    by_aspect: dict[str, Figure] = {}
    for g in posed.groups:
        w = weights[g.id]
        shares = shapley_shares(g, {q: aspect_of[q] for q in g.question_ids},
                                posts[g.id])
        scaled = tuple((a, f.scaled(w)) for a, f in shares.items())
        for a, f in scaled:
            by_aspect[a] = by_aspect.get(a, ZERO) + f
            if f.settled < -TOLERANCE:
                notes.append(f"aspect {a} has a negative settled share "
                             f"{f.settled:.4f} in group {g.id}")
        groups.append(GroupScore(
            id=g.id, question_ids=g.question_ids,
            aspects=tuple(dict.fromkeys(aspect_of[q]
                                        for q in g.question_ids)),
            weight=w, figure=figures[g.id], shares=scaled,
            evidence=used[g.id]))

    summed = total(g.weighted for g in groups)
    if abs(summed.posed - whole.posed) > TOLERANCE \
            or abs(summed.open - whole.open) > TOLERANCE:
        raise AssertionError("group weights do not reproduce the roll-up")
    order = [a for a in ASPECTS if a in by_aspect] + sorted(
        a for a in by_aspect if a not in ASPECTS)
    return FunctionScore(
        function=posed.function, version=posed.version, figure=whole,
        groups=tuple(groups),
        aspects=tuple((a, by_aspect[a]) for a in order),
        finite_sets=reading.finite_sets,
        notes=tuple(posed.notes) + tuple(reading.notes) + tuple(notes))


def score_function(fn: Callable[..., object], rules: Rules = Rules(), *,
                   implications: Sequence[Implication] = ()
                   ) -> FunctionScore:
    """The score of `fn`: its questions posed as one region under the
    implication table given (empty by default), its evidence read from
    the engine and its annotations."""
    posed = pose(fn, implications)
    return score_posed(posed, engine_reading(fn, posed, rules), rules)


def pool(scores: Iterable[FunctionScore]) -> Pooled:
    """The pooled figure of the scores: sum of settled over sum of
    posed, a function with nothing posed left out."""
    kept: list[FunctionScore] = []
    out: list[FunctionScore] = []
    for s in scores:
        (kept if s.posed > 0.0 else out).append(s)
    return Pooled(total(s.figure for s in kept), tuple(kept),
                  tuple(s.function for s in out))


def score_many(fns: Iterable[Callable[..., object]],
               rules: Rules = Rules(), *,
               implications: Sequence[Implication] = ()) -> Pooled:
    """The pooled figure of the functions, each scored by
    `score_function`."""
    return pool(score_function(fn, rules, implications=implications)
                for fn in fns)


def _figure(f: Figure) -> dict[str, float]:
    return {"posed": f.posed, "open": f.open, "settled": f.settled}


def _evidence(e: Evidence) -> dict[str, object]:
    out: dict[str, object] = {"kind": e.kind, "source": e.source,
                              "likelihood": list(e.likelihood)}
    if e.n:
        out["n"] = e.n
    if e.region is not None:
        out["region"] = e.region
    if e.property_id:
        out["property"] = e.property_id
    return out


def profile(score: FunctionScore | Pooled) -> dict[str, object]:
    """The score as plain data (dicts, lists, strings and numbers)."""
    if isinstance(score, Pooled):
        return {
            "figure": _figure(score.figure), "clarity": score.clarity,
            "functions": [profile(s) for s in score.functions],
            "left_out": list(score.left_out),
        }
    return {
        "function": score.function,
        "version": score.version,
        "figure": _figure(score.figure),
        "clarity": score.clarity,
        "aspects": {a: _figure(f) for a, f in score.aspects},
        "groups": [{
            "id": g.id,
            "questions": list(g.question_ids),
            "aspects": list(g.aspects),
            "weight": g.weight,
            "figure": _figure(g.figure),
            "shares": {a: _figure(f) for a, f in g.shares},
            "evidence": [_evidence(e) for e in g.evidence],
        } for g in score.groups],
        "finite_sets": {p: list(v) for p, v in score.finite_sets},
        "notes": list(score.notes),
    }
