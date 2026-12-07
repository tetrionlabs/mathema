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
from mathema._clarity_bits._types import (
    GUARD, ZERO, Evidence, Figure, Group, Rules,
)

ASPECTS = ("domain", "mapping", "character", "effects", "execution",
           "dependencies")
"""The aspects, in the order figures are listed."""

TOLERANCE = 1e-9
"""How far two sums of the same bits may differ in floating point."""

DERIVED = "derived"
"""Settled by what mathema derives on every run: a seam from the
dependency chain, a likeness from a proven guard, anything read from the
region structure."""
CLAIM = "claim"
"""Settled by a check that could be written as a claim."""

_DERIVED_SOURCES = ("dependency chain", "region structure")


def origin(item: Evidence) -> str:
    """Whether an evidence item is derived by mathema on every run
    (`DERIVED`) or a check that could be written as a claim (`CLAIM`).
    A guard on a likeness question is derived; so is evidence whose source
    is the dependency chain or the region structure."""
    likeness_question = (item.group_id.startswith("domain.likeness[")
                     or item.group_id == "mapping.result_likeness")
    if item.kind == GUARD and likeness_question:
        return DERIVED
    if item.source.startswith(_DERIVED_SOURCES):
        return DERIVED
    return CLAIM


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
    group: Group | None = None

    @property
    def weighted(self) -> Figure:
        """The group's figure scaled by its weight."""
        return self.figure.scaled(self.weight)

    @property
    def settled_by(self) -> tuple[str, ...]:
        """`DERIVED`, `CLAIM` or both, by the origin of the evidence
        that settled the group; empty when nothing is settled."""
        if self.figure.settled <= TOLERANCE:
            return ()
        return tuple(sorted({origin(e) for e in self.evidence}))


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
            evidence=used[g.id], group=g))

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
                              "origin": origin(e),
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
            "settled_by": list(g.settled_by),
            "shares": {a: _figure(f) for a, f in g.shares},
            "evidence": [_evidence(e) for e in g.evidence],
        } for g in score.groups],
        "finite_sets": {p: list(v) for p, v in score.finite_sets},
        "notes": list(score.notes),
    }


# Held rows that moved nothing


REASONS = ("not asked", "already settled", "points only",
           "under an open likeness", "nearly settled")
"""Why a held claim or row did not move the function's open bits by its
full amount."""

NEARLY = 0.01
"""Bits below which a move counts as nearly nothing."""


@dataclass(frozen=True)
class Unmoved:
    """A held row and why it did not move the function's open bits by
    its full amount: `reason` is one of `REASONS`, `group` the group it
    is about (empty when not asked or points only), `weight` that
    group's weight, `moved` the open bits it removed from the group
    and `weighted` the same scaled by the weight."""

    row: str
    reason: str
    group: str = ""
    weight: float = 1.0
    moved: float = 0.0
    weighted: float = 0.0


def _row_name(row: object) -> str:
    return str(row if isinstance(row, str) else getattr(row, "name", ""))


def _mine(e: Evidence, name: str) -> bool:
    return f"row {name} (" in e.source


def unmoved(score: FunctionScore, held: Iterable[object],
            rules: Rules = Rules()) -> list[Unmoved]:
    """Each held claim or row (a record with a `name`, or a name) that
    did not move the function's open bits by its full amount, with one
    reason, checked in this order:

    - "not asked": it gave no evidence about any posed question (no
      table entry, a family the table does not map, a companion row),
      or only about questions of weight 0, posed under parent answers
      the evidence rules out;
    - "points only": it held at points that do not separate generated
      draws, which contradict no answer;
    - "already settled": removing it leaves its group's open bits as
      they are, the other evidence having said the same;
    - "nearly settled": it removed less than `NEARLY` bits;
    - "under an open likeness": its group's weight is below 1, because a
      parent is not settled, so it moved the function by weight times
      what it moved the group.

    A row whose groups all have weight 1 and which moved its group by
    `NEARLY` bits or more is not listed.
    """
    out: list[Unmoved] = []
    for row in held:
        name = _row_name(row)
        mine = [g for g in score.groups
                if any(_mine(e, name) for e in g.evidence)]
        if not mine:
            points = any(n.startswith(f"row {name} (")
                         and "read as points" in n for n in score.notes)
            out.append(Unmoved(name, "points only" if points
                               else "not asked"))
            continue
        if all(g.weight <= TOLERANCE for g in mine):
            g = mine[0]
            out.append(Unmoved(name, "not asked", g.id, g.weight))
            continue
        mine = [g for g in mine if g.weight > TOLERANCE]
        best: Unmoved | None = None
        for g in mine:
            if g.group is None:
                continue
            rest = [e for e in g.evidence if not _mine(e, name)]
            before = group_figure(g.group, rest, rules).open
            moved = before - g.figure.open
            if moved < TOLERANCE:
                reason = "already settled"
            elif moved < NEARLY:
                reason = "nearly settled"
            elif g.weight < 1.0 - TOLERANCE:
                reason = "under an open likeness"
            else:
                best = None
                break
            item = Unmoved(name, reason, g.id, g.weight, moved,
                           moved * g.weight)
            if best is None or item.weighted > best.weighted:
                best = item
        if best is not None:
            out.append(best)
    return out
