# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Clarity of a function and of a set of functions, in bits.

For a function f with its questions posed (`questions.pose`) and its
evidence read (`evidence`), every group gets a posterior from the
evidence about it, and the function's figure is the roll-up of
`questions.rollup`: the top groups add their figures, each gate adds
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
function's. No share is negative (`shapley_shares`).

`score_posed` and `pool` are pure given the evidence; `score_function`
and `score_many` read the evidence through `evidence.engine_reading`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from mathema.scores.clarity.evidence import (
    BUDGET_STEPS, CHECK_SECONDS, Reading, declared_likenesses,
    engine_reading, location_of, read_rows,
)
from mathema._timeout import _with_timeout
from mathema.scores.clarity.measure import (
    ContradictoryEvidence, evidence_in_region, group_figure, posterior,
    regional_figure, shapley_shares, total,
)
from mathema.scores.clarity.premises import (
    Checker, Query, evidence_from_premises, evidence_stated, once,
    premises_of, relocate, split_regions,
)
from mathema.scores.clarity.questions import (
    VERSION, Implication, Posed, pose, rollup,
)
from mathema.scores.clarity.types import (
    DRAWS, GUARD, POINTS, REMAINDER, WITNESS, ZERO, Evidence, Figure,
    Group, Region, Rules,
)

ASPECTS = ("domain", "mapping", "character", "effects", "execution",
           "dependencies")
"""The aspects, in the order figures are listed."""

DEFINITION = f"clarity@{VERSION}"  # :draft
"""The definition the score is computed under."""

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
    items about the group that entered its figure. A `regional` group is
    posed once per region: its figure is the sum over regions of the
    region's weight times the group's figure there.
    """

    id: str
    question_ids: tuple[str, ...]
    aspects: tuple[str, ...]
    weight: float
    figure: Figure
    shares: tuple[tuple[str, Figure], ...]
    evidence: tuple[Evidence, ...]
    group: Group | None = None
    regional: bool = False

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
    the regions Mapping is posed over (empty when it is posed for the
    whole function), notes on what was left out or read with less
    weight, the steps of the reading that stopped at a wall-clock cap
    (`capped`, empty when none did), whose evidence is missing from the
    figure, and the number of wall-clock caps that fired while it was
    read, the engine's own inner caps included (`caps_fired`), and the
    groups whose evidence ruled out every answer (`contradicted`, empty
    when none did), each left open."""

    function: str
    version: str
    figure: Figure
    groups: tuple[GroupScore, ...]
    aspects: tuple[tuple[str, Figure], ...]
    finite_sets: tuple[tuple[str, tuple[str, ...]], ...]
    notes: tuple[str, ...]
    regions: tuple[Region, ...] = ()
    capped: tuple[str, ...] = ()
    caps_fired: int = 0
    contradicted: tuple[str, ...] = ()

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


def reaches_regions(item: Evidence) -> bool:
    """Whether an item reaches the regions of a group posed once per
    region: one located in a returning region reaches that region; one
    over the whole domain reaches every region when it shows the answer
    lies in a set (a proof, a guard, a declaration, a policy run), since
    what holds on the domain holds on each part of it. A refutation over
    the whole domain (a witness, or a proof that the property fails) and
    draws or points not located reach none: they say nothing about any
    one region."""
    if item.region is not None:
        return item.region != REMAINDER
    if item.kind in (WITNESS, DRAWS, POINTS):
        return False
    return "(falsified" not in item.source


@dataclass(frozen=True)
class _Settled:
    figure: Figure
    posteriors: tuple[tuple[float, tuple[float, ...]], ...]
    used: tuple[Evidence, ...]


def _settle_group(g: Group, mine: Sequence[Evidence],
                  regions: Sequence[Region], rules: Rules,
                  notes: list[str],
                  faults: list[str] | None = None) -> _Settled:
    """A group's figure and its posteriors, each with the weight it
    enters with: one posterior at weight 1 for a group posed once, one
    per region for a group posed per region. Evidence that rules out
    every answer is dropped and named in a note, and the group's id is
    added to `faults`."""
    try:
        if not regions:
            post = posterior(g, mine, rules)
            return _Settled(group_figure(g, mine, rules), ((1.0, post),),
                            tuple(mine))
        posts = tuple((r.weight, posterior(
            g, evidence_in_region(mine, r.id), rules, per_region=True))
            for r in regions)
        return _Settled(regional_figure(g, regions, mine, rules), posts,
                        tuple(mine))
    except ContradictoryEvidence:
        notes.append(f"evidence on {g.id} rules out every answer, left "
                     f"open: " + "; ".join(e.source for e in mine))
        if faults is not None:
            faults.append(g.id)
        return _settle_group(g, (), regions, rules, [])


def _is_regional(posed: Posed, g: Group) -> bool:
    return all(posed.question(q).scope == "region" for q in g.question_ids)


def score_posed(posed: Posed, reading: Reading | Iterable[Evidence],
                rules: Rules = Rules(),
                regions: Sequence[Region] = ()) -> FunctionScore:
    """The score of a posed function under the evidence given, without
    running anything.

    `reading` is a `Reading` (evidence, finite sets and notes) or the
    evidence alone. `regions`, with the remainder and weights summing to
    1, are the regions the per-region questions are posed over; a group
    whose questions are all per-region then takes the evidence that
    reaches the regions (`reaches_regions`) and its figure is the sum
    over regions of w_r times its figure there. With no regions every
    group is posed once.
    """
    if not isinstance(reading, Reading):
        reading = Reading(tuple(reading))
    notes: list[str] = []
    faults: list[str] = []
    settled: dict[str, _Settled] = {}
    regional: dict[str, bool] = {}
    for g in posed.groups:
        mine = [e for e in reading.evidence if e.group_id == g.id]
        regional[g.id] = bool(regions) and _is_regional(posed, g)
        if regional[g.id]:
            for e in mine:
                if not reaches_regions(e):
                    notes.append(f"evidence on {g.id} not located in a "
                                 f"region, left out of it: {e.source}")
            mine = [e for e in mine if reaches_regions(e)]
        settled[g.id] = _settle_group(g, mine, regions if regional[g.id]
                                      else (), rules, notes, faults)
    figures = {gid: st.figure for gid, st in settled.items()}
    posts = {gid: st.posteriors[0][1] for gid, st in settled.items()}
    whole = rollup(posed, {p: posts[p] for p in _parents(posed)}, figures)
    weights = group_weights(posed, posts)
    aspect_of = {q.id: q.aspect for q in posed.questions}

    groups = []
    by_aspect: dict[str, Figure] = {}
    for g in posed.groups:
        w = weights[g.id]
        st = settled[g.id]
        mine_aspects = {q: aspect_of[q] for q in g.question_ids}
        shares: dict[str, Figure] = {}
        for rw, post in st.posteriors:
            for a, f in shapley_shares(g, mine_aspects, post).items():
                shares[a] = shares.get(a, ZERO) + f.scaled(rw)
        scaled = tuple((a, f.scaled(w)) for a, f in shares.items())
        for a, f in scaled:
            by_aspect[a] = by_aspect.get(a, ZERO) + f
        groups.append(GroupScore(
            id=g.id, question_ids=g.question_ids,
            aspects=tuple(dict.fromkeys(aspect_of[q]
                                        for q in g.question_ids)),
            weight=w, figure=st.figure, shares=scaled,
            evidence=st.used, group=g, regional=regional[g.id]))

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
        notes=tuple(posed.notes) + tuple(reading.notes) + tuple(notes),
        regions=tuple(regions), contradicted=tuple(faults))


def _partition(fn: Callable[..., object], rules: Rules,
               check_seconds: int) -> tuple[object, tuple[Region, ...], str]:
    """The engine's partition of `fn` (None when it is not read within
    `check_seconds` or fails), the regions Mapping is posed over, and a
    note saying why."""
    from mathema.scores.clarity.regions import partition
    try:
        part = _with_timeout(lambda: partition(fn, rules=rules),
                             check_seconds)
    except TimeoutError:
        return None, (), (f"Mapping posed for the whole function: the "
                          f"regions did not finish within {check_seconds} s")
    except Exception as exc:
        return None, (), (f"Mapping posed for the whole function: the "
                          f"regions were not read ({type(exc).__name__})")
    if part.unmeasured:
        return part, (), ("Mapping posed for the whole function: no "
                          "measure on " + ", ".join(part.unmeasured))
    returning = [r for r in part.regions
                 if r.id != REMAINDER and r.weight > 0.0]
    rest = [r for r in part.regions if r.id == REMAINDER]
    if not returning:
        cause = rest[0].cause if rest else "no region"
        return part, (), (f"Mapping posed for the whole function: all "
                          f"remainder ({cause})")
    left = rest[0].weight if rest else 0.0
    if len(returning) == 1 and left <= 0.0:
        return part, (), ("Mapping posed for the whole function: one "
                          "returning region")
    count = (f"{len(returning)} region" if len(returning) == 1
             else f"{len(returning)} regions")
    return part, tuple(part.regions), (
        f"Mapping posed over {count} and the remainder "  # :draft
        f"(remainder weight {left:.4f})")


def regions_for(fn: Callable[..., object], rules: Rules = Rules(),
                check_seconds: int = CHECK_SECONDS
                ) -> tuple[tuple[Region, ...], str]:
    """The regions Mapping's per-region questions are posed over, with
    the remainder, and a note saying why. Empty, so that Mapping is
    posed for the whole function, when the engine's partition has no
    measure on some parameter (text, collections), when it is all
    remainder, when its one returning region of positive weight is the
    whole accepted domain (a remainder of weight 0), or when the
    partition does not finish within `check_seconds`. One returning
    region beside a remainder of positive weight is posed with the
    remainder, which stays open. Refused input and the None case carry
    no weight."""
    _, regions, why = _partition(fn, rules, check_seconds)
    return regions, why


def score_claims(fn: Callable[..., object], posed: Posed,
                 reading: Reading, claims: Iterable[object],
                 rules: Rules = Rules(), *,
                 regions: Sequence[Region] = (), partition: object = None,
                 checker: Checker | None = None,
                 queries: Sequence[Query] | None = None,
                 check_seconds: int = CHECK_SECONDS,
                 deadline: float | None = None) -> FunctionScore:
    """The score of a posed function under `reading` and its verified
    claim rows. Proven claims, and claims holding by stated generated
    draws, are read as premises (`premises`): each region a premise
    covers in part is cut into the part it covers and the rest, the
    evidence located in a cut region reaches each of its parts, and
    every query is put to every premise by `checker` (the engine by
    default), and every listed answer a premise states outright
    (`premises.STATED_OUTRIGHT`) is read over its region with its
    strength; a fact a premise gives twice counts once (`once`). A
    falsified claim is read as an engine row
    (`evidence.read_rows`), a witness where its name maps to a
    question. Any other claim is named in the notes."""
    claims = list(claims)
    premises = premises_of(claims, posed, partition, rules)
    held = {id(p.record) for p in premises}
    falsified = [c for c in claims if id(c) not in held
                 and str(getattr(c, "verdict", "")).startswith("falsified")]
    notes = tuple(
        f"claim {getattr(c, 'name', '')} ({getattr(c, 'verdict', '')}) is "
        f"not a premise" for c in claims
        if id(c) not in held and c not in falsified)
    reading = reading + read_rows(posed, falsified, location_of(fn), rules,
                                  declared_likenesses(fn), regions)
    pieces = split_regions(regions, premises, partition, rules) \
        if regions else None
    reading = relocate(reading, pieces)
    used = pieces.regions if pieces is not None else tuple(regions)
    reading = reading + evidence_from_premises(
        fn, posed, premises, rules, regions=used, pieces=pieces,
        checker=checker, queries=queries, check_seconds=check_seconds,
        deadline=deadline)
    reading = reading + evidence_stated(posed, premises, used, pieces,
                                        location_of(fn), rules)
    reading = replace(reading, evidence=once(reading.evidence))
    return score_posed(posed, reading + Reading(notes=notes), rules, used)


CAPPED_WORDS = "did not finish within"
"""The words every note of a step stopped at its wall-clock cap holds."""

_STEP_OF_NOTE = (
    ("Mapping posed for the whole function: the regions", "regions"),
    ("engine check did not finish", "engine check"),
    ("the default properties did not finish", "default properties"),
)


def capped_steps(notes: Sequence[str]) -> tuple[str, ...]:
    """The steps named by the cap notes among `notes`, each once, in the
    order met: the regions, the engine check, the default properties,
    and each premise by name."""
    steps: list[str] = []
    for n in notes:
        if CAPPED_WORDS not in n:
            continue
        step = next((s for start, s in _STEP_OF_NOTE if n.startswith(start)),
                    None)
        if step is None and n.startswith("premise "):
            step = "premise " + n[len("premise "):].split(":", 1)[0]
        step = step or "a step of the reading"
        if step not in steps:
            steps.append(step)
    return tuple(steps)


def score_function(fn: Callable[..., object], rules: Rules = Rules(), *,
                   implications: Sequence[Implication] = (),
                   check_seconds: int = CHECK_SECONDS,
                   claims: Iterable[object] = (),
                   premise_checker: Checker | None = None,
                   budget_seconds: float | None = None) -> FunctionScore:
    """The score of `fn` under the implication table given (empty by
    default), its evidence read from the engine and its annotations.
    Mapping's per-region questions are posed over the regions
    `regions_for` gives, or once for the whole function when it gives
    none. `claims` are the function's verified claim rows, read by
    `score_claims` (none by default); `premise_checker` answers the
    queries put to its premises, the engine by default. The engine's
    check, partition and premise checks each run under a wall-clock cap
    of `check_seconds`; the steps that stopped at it are named in
    `capped` (`capped_steps`), and every cap that fired is counted in
    `caps_fired`. All of them together run within `budget_seconds`,
    `BUDGET_STEPS` caps by default: a step that would start after it is
    not run, and its queries are undecided and named in `capped`."""
    import time

    from mathema._timeout import _WallClockExpired
    fired = _WallClockExpired.fired
    budget = (BUDGET_STEPS * check_seconds if budget_seconds is None
              else budget_seconds)
    deadline = time.monotonic() + budget
    part, regions, why = _partition(fn, rules, check_seconds)
    posed = pose(fn, implications, single_region=not regions)
    reading = engine_reading(fn, posed, rules, regions, check_seconds,
                             deadline)
    reading = reading + Reading(notes=(why,))
    claims = list(claims)
    if not claims:
        fs = score_posed(posed, reading, rules, regions)
    else:
        fs = score_claims(fn, posed, reading, claims, rules, regions=regions,
                          partition=part, checker=premise_checker,
                          check_seconds=check_seconds, deadline=deadline)
    return replace(fs, capped=capped_steps(fs.notes),
                   caps_fired=_WallClockExpired.fired - fired)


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
            "regional": g.regional,
            "settled_by": list(g.settled_by),
            "shares": {a: _figure(f) for a, f in g.shares},
            "evidence": [_evidence(e) for e in g.evidence],
        } for g in score.groups],
        "finite_sets": {p: list(v) for p, v in score.finite_sets},
        "regions": [{"id": r.id, "weight": r.weight,
                     "weight_error": r.weight_error, "cause": r.cause}
                    for r in score.regions],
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
      table entry, a family the table does not map, a companion row, a
      premise from which no listed answer follows and none is ruled
      out), or only about questions of weight 0, posed under parent
      answers the evidence rules out;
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
            before = (regional_figure(g.group, score.regions, rest, rules)
                      if g.regional else group_figure(g.group, rest, rules)
                      ).open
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
