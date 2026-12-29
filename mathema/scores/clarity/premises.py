# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Claims people write, read as premises by region.

A verified claim row (what `mathema verify` and `mathema check` record:
statement, verdict, route, n, and the domain the claim binds) is a
premise when its verdict is proven, or when it holds by a stated number
of generated draws (`evidence.generated_draws`) of parameters whose
shapes were established (`evidence.assumed_shapes`); every other row is
not.

The claimed region is the claim's binding, measured against the
function's partition under the measure the region weights use
(`regions`): for each region, the share of it the binding covers. A
claim with no binding covers the whole domain. A binding that leaves
some returning region, or the remainder, partly uncovered does not
cover the whole accepted domain. A claim that carries its own `assuming`
clause covers only part of its binding, by an amount not measured here,
so it is read as covering none of it.

Each posed question is asked of each premise as queries
(`Query`): one per answer of the question ("is the answer a?"), and
one per default property of the function whose engine row answers the
question (`evidence.ENGINE_ROWS`: the property holds exactly under a
set of the question's answers). A checker answers each query with an
`Outcome`: the answer set follows from the premise, is ruled out by
it, or is undecided. `engine_checker` asks the engine, through a claim
resting on the premise: the property's own claim, bound like the
premise and stated `assuming <premise> is proven` (or `holds`, for a
sampled premise), in one batch with the premise. A query the claim
grammar has no statement for is undecided without running anything.

An outcome is read as evidence (`read_asked`):

- follows, from a proven premise: a proof that the answer lies in the
  set; from a sampled premise: draws with the premise's n;
- ruled out: a witness against the set (draws for its complement, from
  a sampled premise); but on a question about the values the function
  returns (`evidence.VALUE_STEMS`), a resting claim that failed where the
  function raises or gives no value (`Outcome.no_value`) rules out
  nothing, since it shows only that no value is returned there;
- undecided: nothing, named in the notes.

A property holding on part of the domain says nothing about the rest,
and a failure on part of it is a failure of the whole. So a premise
reaches a whole-function question only when its binding covers the
whole accepted domain; otherwise it gives only what it rules out, and,
for a property that one point decides (a raise, `universal` False),
what follows. It reaches a per-region question on the regions its
binding covers: a region the binding covers in part is split into the
part covered and the rest (`split_regions`), each weighed by its share
of the region. Draws from a premise that does not cover a region whole
are counted in proportion to the region's share of the binding. A
premise whose binding meets refused input gives no exclusion, since a
claim there fails at a raise rather than at a value.

A claim that states a listed answer outright (a bound on f, a raise, f
equal to a constant: `STATED_OUTRIGHT`) settles that answer with the
same reach and strength (`evidence_stated`), whatever the checker
returns. A fact one premise gives twice, through a query and stated
outright, counts once (`once`).

Every evidence item names the claim it came from in its source
(`premise, row <name> (...)`).
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import sympy

from mathema.scores.clarity.evidence import (
    CHECK_SECONDS, ROW_ANSWERS, Location, Reading, _base, _question_for,
    step_cap,
    VALUE_STEMS, _verdict, assumed_shapes, generated_draws, location_of,
    no_value_at, on_question, shape_defect,
)
from mathema.scores.clarity.questions import REGION, Posed
from mathema.scores.clarity.types import (
    DRAWS, PROOF, REMAINDER, WITNESS, Evidence, Region, Rules,
)
from mathema._timeout import _with_timeout

PROVEN = "proven"
"""A premise whose claim is proven."""
SAMPLED = "sampled"
"""A premise whose claim holds by n generated draws."""

FOLLOWS = "follows"
"""The queried answer set follows from the premise."""
RULED_OUT = "ruled out"
"""The queried answer set is ruled out by the premise."""
UNDECIDED = "undecided"
"""Neither could be decided."""

GIVEN = "given_premise"
"""The name the premise takes in the batch its resting claims run in."""

TOLERANCE = 1e-9
"""How close to 1 a covered share counts as the whole."""

Interval = tuple[float, float, bool, bool]
"""One interval of a binding: (lo, hi, closed_lo, closed_hi)."""


@dataclass(frozen=True)
class Premise:
    """A verified claim read as a premise.

    `strength` is `PROVEN` or `SAMPLED`, `n` the generated draws of a
    sampled one. `binding` gives the intervals each bound parameter is
    held to (an empty binding is the whole domain). `covers` gives, for
    each region of the partition, the share of it the binding covers;
    `share` is the binding's share of the accepted domain; `whole` says
    the binding covers every region and the remainder; `meets_refused`
    says it holds refused input. `guard` is the binding as a condition
    on the numeric parameters.
    """

    name: str
    statement: str
    strength: str
    n: int = 0
    binding: tuple[tuple[str, tuple[Interval, ...]], ...] = ()
    covers: tuple[tuple[str, float], ...] = ()
    share: float = 1.0
    whole: bool = True
    meets_refused: bool = False
    guard: Any = field(default=sympy.true, compare=False, repr=False)
    record: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Query:
    """One question put to a premise: does the answer of `question_id`
    lie in `holds`? `property` names it; `claim` is the engine's claim
    of a property true exactly under `holds`, None when there is none.
    `universal` says a failure at one point is a failure of the
    property: a property that holds on part of the domain then says
    nothing of the rest. When False, one point where the property holds
    settles it for the whole function (a raise)."""

    question_id: str
    holds: tuple[str, ...]
    property: str
    claim: object | None = None
    universal: bool = True


@dataclass(frozen=True)
class Outcome:
    """A checker's answer to one query: `verdict` is `FOLLOWS`,
    `RULED_OUT` or `UNDECIDED`, `note` what the checker said, `route`
    how it decided, and `point` where a ruled-out property failed, when
    known. `no_value` says what the function gave at the point a
    ruled-out property failed when it returned no value there (an
    exception named, or "no value"; `evidence.no_value_at`), None when
    it failed at a value returned or the checker does not say."""

    verdict: str
    note: str = ""
    route: str = ""
    point: Mapping[str, float] | None = None
    no_value: str | None = None


@dataclass(frozen=True)
class Asked:
    """One query put to one premise, and its outcome."""

    premise: Premise
    query: Query
    outcome: Outcome


Checker = Callable[[Premise, Sequence[Query]], Sequence[Outcome]]
"""Answers the queries put to one premise, one outcome per query."""


# Which rows are premises, and what they cover


def premise_strength(row: object) -> tuple[str, int] | None:
    """(`PROVEN`, 0) for a proven row, (`SAMPLED`, n) for a holding row
    whose record states n generated draws of established shapes, None
    for any other row: a holding row drawn under an assumed shape
    (`evidence.assumed_shapes`) or a row whose draws had the wrong shape
    (`evidence.shape_defect`) is not a premise."""
    verdict = _verdict(row)
    if shape_defect(row) is not None:
        return None
    if verdict == "proven":
        return PROVEN, 0
    if verdict == "holds":
        if assumed_shapes(row) is not None:
            return None
        n = generated_draws(row)
        return None if n is None else (SAMPLED, n)
    return None


def _number(v: object) -> float:
    return float(v)  # type: ignore[arg-type]


def _intervals_of(bound: object) -> tuple[Interval, ...] | None:
    """The intervals of one bound in the record's JSON form or as a
    parsed domain; None when it does not restrict the parameter."""
    if isinstance(bound, str):
        return None
    if isinstance(bound, Mapping):
        if "lo" in bound and "hi" in bound:
            return ((_number(bound["lo"]), _number(bound["hi"]),
                     bool(bound.get("closed_lo", True)),
                     bool(bound.get("closed_hi", True))),)
        if "pieces" in bound:
            out: list[Interval] = []
            for piece in bound["pieces"]:
                got = _intervals_of(piece)
                if got:
                    out += got
            return tuple(out)
        return ()
    pieces = getattr(bound, "pieces", None)
    if pieces is not None:
        out = []
        for piece in pieces:
            got = _intervals_of(piece)
            if got:
                out += got
        return tuple(out)
    if isinstance(bound, (tuple, list)) and len(bound) == 2:
        try:
            lo, hi = _number(bound[0]), _number(bound[1])
        except (TypeError, ValueError):
            return ()
        return ((lo, hi, bool(getattr(bound, "closed_lo", True)),
                 bool(getattr(bound, "closed_hi", True))),)
    return ()


def _domain_of(row: object) -> Mapping[str, object]:
    domain = getattr(row, "domain", None)
    if isinstance(domain, Mapping):
        return domain
    statement = str(getattr(row, "statement", "") or "")
    try:
        from mathema.claims import claim
        return dict(claim(statement).domain or {})
    except Exception:
        return {}


def binding_of(row: object, parameters: Sequence[str]
               ) -> tuple[tuple[str, tuple[Interval, ...]], ...]:
    """The intervals the claim holds each parameter of the function to,
    from the row's recorded domain (or its statement); a parameter left
    whole is not listed."""
    out = []
    for p, bound in _domain_of(row).items():
        if p not in parameters:
            continue
        got = _intervals_of(bound)
        if got is not None:
            out.append((p, got))
    return tuple(out)


def _has_own_premise(row: object) -> bool:
    statement = str(getattr(row, "statement", "") or "").lstrip()
    return statement.startswith("assuming ")


def binding_guard(binding: Iterable[tuple[str, Sequence[Interval]]],
                  symbols: Mapping[str, sympy.Symbol]) -> Any:
    """The binding as a condition on the numeric parameters: each bound
    parameter in one of its intervals. Parameters without a symbol are
    left out."""
    parts = []
    for p, intervals in binding:
        if p not in symbols:
            continue
        s = symbols[p]
        alts = []
        for lo, hi, closed_lo, closed_hi in intervals:
            conds = []
            if math.isfinite(lo):
                v = sympy.Rational(lo)
                conds.append(s >= v if closed_lo else s > v)
            if math.isfinite(hi):
                v = sympy.Rational(hi)
                conds.append(s <= v if closed_hi else s < v)
            alts.append(sympy.And(*conds))
        parts.append(sympy.Or(*alts))
    return sympy.And(*parts)


def _masses(guards: Sequence[Any], partition: Any,
            rules: Rules) -> list[float]:
    """mu of each guard over the numeric part of the domain, the guards
    disjoint and covering it, by the measure the region weights use."""
    from mathema.scores.clarity.regions import _shares, region_rules
    symbols = {a.name: sympy.Symbol(a.name, real=True)
               for a in partition.axes}
    shares = _shares(list(guards), partition.axes, symbols,
                     region_rules(rules))
    return [float(m) for m in shares.mass]


def _symbols(partition: Any) -> dict[str, sympy.Symbol]:
    return {a.name: sympy.Symbol(a.name, real=True) for a in partition.axes}


def _coverage(binding: tuple[tuple[str, tuple[Interval, ...]], ...],
              partition: Any, rules: Rules
              ) -> tuple[tuple[tuple[str, float], ...], float, bool, bool,
                         Any]:
    """(covers, share, whole, meets_refused, guard) of a binding."""
    if partition is None:
        return (), (1.0 if not binding else 0.0), not binding, False, \
            sympy.true
    refused = [r.guard for r in partition.refused if r.share > 0.0]
    symbols = _symbols(partition)
    if not binding:
        covers = tuple((r.id, 1.0) for r in partition.regions)
        return covers, 1.0, True, bool(refused), sympy.true
    unmeasured = any(p not in symbols for p, _ in binding)
    guard = binding_guard(binding, symbols)
    covers = []
    share = 0.0
    for r in partition.regions:
        g = getattr(r, "guard", None)
        if g is None or g is sympy.false:
            covers.append((r.id, 0.0))
            continue
        inside, outside, _ = _masses(
            [sympy.And(g, guard), sympy.And(g, sympy.Not(guard)),
             sympy.Not(g)], partition, rules)
        whole_r = inside + outside
        s = inside / whole_r if whole_r > 0.0 else 0.0
        covers.append((r.id, s))
        share += s * r.weight
    whole = not unmeasured and all(
        s >= 1.0 - TOLERANCE for (rid, s), r in zip(covers, partition.regions)
        if r.weight > 0.0)
    meets = False
    if refused:
        held = sympy.And(guard, sympy.Or(*refused))
        meets = _masses([held, sympy.Not(held)], partition, rules)[0] > 0.0
    return tuple(covers), share, whole, meets, guard


def premises_of(claims: Iterable[object], posed: Posed, partition: Any,
                rules: Rules = Rules()) -> tuple[Premise, ...]:
    """The premises among a function's verified claim rows, each with
    its claimed region: the share of each region of `partition` (a
    `regions.Partition`, or None when the function has none) its
    binding covers, under the measure the weights use. A row with no
    binding covers the whole domain; with no partition, a bound row
    covers none of it."""
    out = []
    for row in claims:
        strength = premise_strength(row)
        if strength is None:
            continue
        binding = binding_of(row, posed.parameters)
        if _has_own_premise(row):
            covers: tuple[tuple[str, float], ...] = ()
            share, whole, meets, guard = 0.0, False, False, sympy.false
        else:
            covers, share, whole, meets, guard = _coverage(
                binding, partition, rules)
        out.append(Premise(
            name=str(getattr(row, "name", "")),
            statement=str(getattr(row, "statement", "") or ""),
            strength=strength[0], n=strength[1], binding=binding,
            covers=covers, share=share, whole=whole, meets_refused=meets,
            guard=guard, record=row))
    return tuple(out)


# Regions split by what each premise covers


@dataclass(frozen=True)
class Pieces:
    """The regions a function's per-region questions are posed over,
    with each region a premise covers in part split into the part each
    combination of premises covers. `parents` maps a piece to the region
    it was cut from; `inside` names the premises covering each piece
    whole."""

    regions: tuple[Region, ...]
    parents: tuple[tuple[str, str], ...]
    inside: tuple[tuple[str, frozenset[str]], ...]

    def parent(self, piece_id: str) -> str:
        """The region a piece was cut from."""
        return dict(self.parents)[piece_id]

    def covering(self, piece_id: str) -> frozenset[str]:
        """The names of the premises covering a piece whole."""
        return dict(self.inside).get(piece_id, frozenset())

    def pieces_of(self, region_id: str) -> tuple[str, ...]:
        """The pieces cut from one region."""
        return tuple(p for p, r in self.parents if r == region_id)


def split_regions(regions: Sequence[Region], premises: Sequence[Premise],
                  partition: Any = None,
                  rules: Rules = Rules()) -> Pieces:
    """Each returning region a premise covers in part, cut into the
    parts each combination of those premises covers, each part weighing
    its share of the region under mu. A region covered whole or not at
    all is kept as it is, and so is the remainder. With no partition no
    region is cut, and a premise covering a region in part covers none
    of it."""
    from mathema.scores.clarity.regions import PathRegion
    out: list[Region] = []
    parents: list[tuple[str, str]] = []
    inside: list[tuple[str, frozenset[str]]] = []
    for r in regions:
        share = {p.name: dict(p.covers).get(r.id, 0.0) for p in premises}
        full = frozenset(p.name for p in premises
                         if share[p.name] >= 1.0 - TOLERANCE)
        partial = [p for p in premises
                   if TOLERANCE < share[p.name] < 1.0 - TOLERANCE]
        g = getattr(r, "guard", None)
        if r.id == REMAINDER or not partial or partition is None \
                or g is None:
            out.append(r)
            parents.append((r.id, r.id))
            inside.append((r.id, full))
            continue
        combos = list(itertools.product((True, False), repeat=len(partial)))
        guards = [sympy.And(g, *[p.guard if into else sympy.Not(p.guard)
                                 for p, into in zip(partial, combo)])
                  for combo in combos]
        masses = _masses(guards + [sympy.Not(g)], partition, rules)[:-1]
        whole = sum(masses)
        for combo, guard, m in zip(combos, guards, masses):
            if m <= 0.0 or whole <= 0.0:
                continue
            words = ", ".join(("in " if into else "outside ") + p.name
                              for p, into in zip(partial, combo))
            pid = f"{r.id} ({words})"
            out.append(PathRegion(
                pid, r.weight * m / whole, r.weight_error * m / whole,
                f"{r.cause}; {words}", guard, getattr(r, "value", None)))
            parents.append((pid, r.id))
            inside.append((pid, full | frozenset(
                p.name for p, into in zip(partial, combo) if into)))
    return Pieces(tuple(out), tuple(parents), tuple(inside))


def relocate(reading: Reading, pieces: Pieces | None) -> Reading:
    """The reading with each item located in a region that was cut
    located in every piece of it."""
    if pieces is None:
        return reading
    out: list[Evidence] = []
    for e in reading.evidence:
        if e.region is None or e.region == REMAINDER:
            out.append(e)
            continue
        ids = pieces.pieces_of(e.region) or (e.region,)
        out += [replace(e, region=pid) for pid in ids]
    return replace(reading, evidence=tuple(out))


# Queries


def answer_queries(posed: Posed) -> tuple[Query, ...]:
    """One query per answer of every posed question: is the answer
    this one?"""
    return tuple(Query(q.id, (a,), f"{q.id} is {a}")
                 for q in posed.questions for a in q.answers)


def property_queries(fn: Callable[..., object],
                     posed: Posed) -> tuple[Query, ...]:
    """One query per default property of `fn` (`suggest_claims`, which
    states them and runs nothing) whose engine row answers a posed
    question, carrying the property's claim."""
    from mathema.suggest import suggest_claims
    out = []
    for c in suggest_claims(fn):
        answer = ROW_ANSWERS.get(_base(str(c.name)))
        if answer is None:
            continue
        stated = SimpleNamespace(
            name=c.name, statement=f"{c.lhs} {c.relation} {c.rhs}")
        qid = _question_for(answer, stated, posed)
        if qid is None:
            continue
        out.append(Query(qid, answer.holds, str(c.name), c,
                         universal=answer.refutes))
    return tuple(out)


def queries_for(fn: Callable[..., object], posed: Posed,
                check_seconds: int = CHECK_SECONDS) -> tuple[Query, ...]:
    """The answer queries of every posed question and the property
    queries of `fn`, the properties stated under a wall-clock cap of
    `check_seconds`; the answer queries alone when stating them does not
    finish or fails."""
    try:
        stated = _with_timeout(lambda: property_queries(fn, posed),
                               check_seconds)
    except Exception:
        stated = ()
    return answer_queries(posed) + tuple(stated)


def queries_and_note(fn: Callable[..., object], posed: Posed,
                     check_seconds: int = CHECK_SECONDS,
                     deadline: float | None = None
                     ) -> tuple[tuple[Query, ...], tuple[str, ...]]:
    """`queries_for`, with a note when stating the properties stopped at
    its wall-clock cap, or was not run because `deadline` had passed."""
    cap = step_cap(check_seconds, deadline)
    if cap is None:
        return answer_queries(posed), (
            "the default properties did not finish within the clarity "
            "budget: not run, no property query asked",)
    check_seconds = cap
    try:
        stated = _with_timeout(lambda: property_queries(fn, posed),
                               check_seconds)
        note: tuple[str, ...] = ()
    except TimeoutError:
        stated = ()
        note = (f"the default properties did not finish within "
                f"{check_seconds} s: no property query asked",)
    except Exception:
        stated, note = (), ()
    return answer_queries(posed) + tuple(stated), note


# The engine as a checker


NO_STATEMENT = "no statement in the claim grammar"


def _outcome(row: object | None) -> Outcome:
    if row is None:
        return Outcome(UNDECIDED, "not run")
    verdict = _verdict(row)
    route = str(getattr(row, "route", "") or "")
    note = str(getattr(row, "note", "") or "")
    cx = getattr(row, "counterexample", None)
    meta = getattr(row, "meta", None) or {}
    if verdict == "proven":
        return Outcome(FOLLOWS, note, route)
    if verdict == "falsified":
        point = meta.get("mathema.witness_point")
        said = "; ".join(x for x in (note, f"counterexample {cx}"
                                     if cx else "") if x)
        return Outcome(RULED_OUT, said, route,
                       point if isinstance(point, Mapping) else None,
                       no_value_at(row))
    if verdict == "holds" and meta.get("mathema.capped_by") == GIVEN:
        return Outcome(FOLLOWS, note, route)
    return Outcome(UNDECIDED, f"{getattr(row, 'verdict', '')}: {note}",
                   route)


def engine_checker(fn: Callable[..., object],
                   check_seconds: int = CHECK_SECONDS,
                   deadline: float | None = None) -> Checker:
    """A checker asking the engine: the premise and, for each query with
    a claim, that claim bound like the premise and resting on it
    (`assuming given_premise is proven`, or `holds` for a sampled
    premise), adjudicated in one batch by `check_conjectures` under a
    wall-clock cap of `check_seconds`.

    What core returns for a resting claim is the verdict on the
    function's own code over the claim's binding: the premise gates it
    (a premise short of the strength asked leaves it unknown) and caps
    it (a sampled premise caps a proof at holds), and the premise's
    relation is lent to the proof where the bindings agree, but the
    verdict is decided from the code, the same as for the claim with
    no `assuming` clause.

    Each resting claim is checked a second time, bound the same, with no
    `assuming` clause and no premise, in a batch of its own under the
    same cap; when that batch does not finish every query is undecided.
    A resting claim proven follows; falsified is ruled out; holding
    because its premise was sampled (`mathema.capped_by` names it)
    follows; anything else, including a holding claim decided by
    sampling the function, is undecided. A verdict the claim reaches
    without the premise too follows from the code, not the premise, and
    is undecided (`OWN_FACT`). With a `deadline`, each batch's cap is no
    later than it, and a batch is not run once it has passed: its
    queries are undecided."""
    def out_of_budget(queries: Sequence[Query]) -> tuple[Outcome, ...]:
        why = "the engine did not finish within the clarity budget: not run"
        return tuple(Outcome(UNDECIDED, why) for _ in queries)

    def check(premise: Premise, queries: Sequence[Query]
              ) -> tuple[Outcome, ...]:
        from mathema.claims import check_conjectures, claim
        stated = [q for q in queries if q.claim is not None]
        if not stated:
            return tuple(Outcome(UNDECIDED, NO_STATEMENT) for _ in queries)
        try:
            given = claim(premise.statement, name=GIVEN)
        except Exception as exc:
            why = f"the premise does not parse ({type(exc).__name__})"
            return tuple(Outcome(UNDECIDED, why) for _ in queries)
        wanted = "is proven" if premise.strength == PROVEN else "holds"
        batch = [given]
        unrested: list[Any] = []
        names = {GIVEN}
        for q in stated:
            c: Any = q.claim
            if c.name in names:
                continue
            names.add(c.name)
            bound = {**(c.domain or {}), **(given.domain or {})}
            batch.append(replace(c, domain=bound,
                                 assuming=f"assuming {GIVEN} {wanted}"))
            unrested.append(replace(c, domain=bound))
        cap = step_cap(check_seconds, deadline)
        if cap is None:
            return out_of_budget(queries)
        try:
            rows = _with_timeout(lambda: check_conjectures(fn, batch), cap)
        except TimeoutError:
            why = f"the engine did not finish within {cap} s"
            return tuple(Outcome(UNDECIDED, why) for _ in queries)
        except Exception as exc:
            why = f"the engine raised {type(exc).__name__}"
            return tuple(Outcome(UNDECIDED, why) for _ in queries)
        cap = step_cap(check_seconds, deadline)
        if cap is None:
            return out_of_budget(queries)
        try:
            alone = _with_timeout(lambda: check_conjectures(fn, unrested),
                                  cap)
        except TimeoutError:
            why = (f"the claims without the premise did not finish within "
                   f"{cap} s")
            return tuple(Outcome(UNDECIDED, why) for _ in queries)
        except Exception as exc:
            why = f"the engine raised {type(exc).__name__} without the premise"
            return tuple(Outcome(UNDECIDED, why) for _ in queries)
        by = {str(r.name): r for r in rows}
        by_alone = {str(r.name): r for r in alone}
        return tuple(
            Outcome(UNDECIDED, NO_STATEMENT) if q.claim is None
            else _beyond_code(
                _outcome(by.get(str(q.claim.name))),  # type: ignore[attr-defined]
                _outcome(by_alone.get(str(q.claim.name))))  # type: ignore[attr-defined]
            for q in queries)
    return check


OWN_FACT = "the code's own fact: decided the same without the premise"


def _beyond_code(rested: Outcome, unrested: Outcome) -> Outcome:
    """The outcome of a resting claim as evidence from its premise: what
    the claim's verdict adds over the same claim checked without the
    premise. A verdict the claim also reaches without the premise is the
    function's own fact, read from the engine's check of the code, and is
    undecided here."""
    if rested.verdict != UNDECIDED and rested.verdict == unrested.verdict:
        return Outcome(UNDECIDED, OWN_FACT, rested.route)
    return rested


def asked(fn: Callable[..., object], posed: Posed,
          premises: Sequence[Premise], *, checker: Checker | None = None,
          queries: Sequence[Query] | None = None,
          check_seconds: int = CHECK_SECONDS,
          deadline: float | None = None) -> tuple[Asked, ...]:
    """Every query put to every premise with its outcome. `queries`
    defaults to `queries_for(fn, posed)` and `checker` to the engine,
    under `deadline` when given."""
    if not premises:
        return ()
    qs = tuple(queries) if queries is not None else queries_for(
        fn, posed, check_seconds)
    check = checker or engine_checker(fn, check_seconds, deadline)
    out = []
    for p in premises:
        outcomes = tuple(check(p, qs))
        if len(outcomes) != len(qs):
            raise ValueError("a checker gives one outcome per query")
        out += [Asked(p, q, o) for q, o in zip(qs, outcomes)]
    return tuple(out)


# Outcomes as evidence


def _source(a: Asked, where: Location) -> str:
    p = a.premise
    said = (p.strength if p.strength == PROVEN
            else f"{p.strength}, {p.n} generated draws")
    return (f"premise, row {p.name} ({said}), {a.query.property}: "
            f"{a.outcome.verdict}, {where.text()}")


def _covered_pieces(p: Premise, pieces: Pieces | None) -> list[Region]:
    if pieces is None:
        return []
    return [r for r in pieces.regions
            if r.id != REMAINDER and p.name in pieces.covering(r.id)]


def read_asked(posed: Posed, items: Iterable[Asked],
               regions: Sequence[Region] = (),
               pieces: Pieces | None = None,
               where: Location = Location()) -> Reading:
    """The evidence the outcomes give about the posed questions, by the
    rules in the module notes. `regions` are the regions per-region
    questions are posed over (empty when posed for the whole function),
    `pieces` how they were cut by the premises."""
    evidence: list[Evidence] = []
    notes: list[str] = []
    unstated: dict[str, int] = {}
    partial: dict[str, list[str]] = {}
    refused: dict[str, list[str]] = {}
    for a in items:
        p, q, o = a.premise, a.query, a.outcome
        try:
            question = posed.question(q.question_id)
        except KeyError:
            continue
        regional = bool(regions) and question.scope == REGION
        source = _source(a, where)
        holds = q.holds
        rest = tuple(x for x in question.answers if x not in holds)
        prop = f"premise {p.name}: {q.property}"

        def emit(inside: Sequence[str], region: str | None = None,
                 n: int | None = None, against: bool = False) -> None:
            if p.strength == PROVEN:
                kind = WITNESS if against else PROOF
                evidence.extend(on_question(posed, q.question_id, kind,
                                            inside, source, region=region))
            else:
                passing = (tuple(x for x in question.answers
                                 if x not in inside) if against else inside)
                evidence.extend(on_question(
                    posed, q.question_id, DRAWS, passing, source,
                    n=p.n if n is None else n, property_id=prop,
                    region=region))

        if o.verdict == FOLLOWS:
            if not regional:
                if p.whole:
                    emit(holds)
                elif not q.universal:
                    emit(rest, against=True)
                else:
                    partial.setdefault(p.name, []).append(q.property)
                continue
            if p.whole and p.strength == PROVEN:
                emit(holds)
                continue
            for r in _covered_pieces(p, pieces):
                n = None
                if p.strength == SAMPLED:
                    n = (math.floor(p.n * r.weight / p.share)
                         if p.share > 0.0 else 0)
                emit(holds, region=r.id, n=n)
        elif o.verdict == RULED_OUT:
            if o.no_value is not None \
                    and dict(posed.stem_of).get(q.question_id) in VALUE_STEMS:
                notes.append(f"{prop} on {q.question_id} rules out nothing: "
                             f"it failed where f gives no value "
                             f"({o.no_value}), not at a value f returned")
                continue
            if p.meets_refused:
                refused.setdefault(p.name, []).append(q.property)
                continue
            if not q.universal:
                continue
            if not regional:
                emit(holds, against=True)
                continue
            at = _locate(o.point, pieces)
            if at is not None and p.name in pieces.covering(at):  # type: ignore[union-attr]
                emit(holds, region=at, against=True)
        elif q.claim is None:
            unstated[p.name] = unstated.get(p.name, 0) + 1
        else:
            notes.append(f"{prop} on {q.question_id} undecided "
                         f"({o.note})")
    for name, k in unstated.items():
        notes.append(f"premise {name}: {k} answers undecided, {NO_STATEMENT}"
                     f" or not decided by the checker")
    for name, props in partial.items():
        notes.append(f"premise {name}: follows on its binding only, which "
                     f"does not cover the whole accepted domain: "
                     + ", ".join(props))
    for name, props in refused.items():
        notes.append(f"premise {name}: exclusions not read, its binding "
                     f"holds refused input: " + ", ".join(props))
    return Reading(tuple(evidence), (), tuple(notes))


def _locate(point: Mapping[str, float] | None,
            pieces: Pieces | None) -> str | None:
    if point is None or pieces is None:
        return None
    from mathema.scores.clarity.regions import locate
    try:
        at = locate(pieces.regions, {k: float(v) for k, v in point.items()})
    except (TypeError, ValueError):
        return None
    if isinstance(at, Region) and at.id != REMAINDER:
        return at.id
    return None


def evidence_from_premises(fn: Callable[..., object], posed: Posed,
                           premises: Sequence[Premise],
                           rules: Rules = Rules(), *,
                           regions: Sequence[Region] = (),
                           pieces: Pieces | None = None,
                           checker: Checker | None = None,
                           queries: Sequence[Query] | None = None,
                           check_seconds: int = CHECK_SECONDS,
                           deadline: float | None = None) -> Reading:
    """The evidence the premises give about the posed questions of `fn`:
    every query put to every premise (`asked`) and the outcomes read
    (`read_asked`). With per-region questions and no `pieces`, the
    regions are kept whole and a premise reaches only the regions it
    covers whole. Every engine step runs under `deadline` when given
    (`evidence.step_cap`)."""
    if regions and pieces is None:
        pieces = split_regions(regions, premises, None, rules)
    note: tuple[str, ...] = ()
    if premises and queries is None:
        queries, note = queries_and_note(fn, posed, check_seconds, deadline)
    items = asked(fn, posed, premises, checker=checker, queries=queries,
                  check_seconds=check_seconds, deadline=deadline)
    return read_asked(posed, items, regions, pieces,
                      location_of(fn)) + Reading(notes=note)


# Answers a claim states outright


@dataclass(frozen=True)
class Stated:
    """A listed answer a claim states outright: the answer of
    `question_id` lies in `holds`. `universal` as in `Query`; `rule`
    names the entry of `STATED_OUTRIGHT` that read it."""

    question_id: str
    holds: tuple[str, ...]
    rule: str
    universal: bool = True


STATED_OUTRIGHT: tuple[tuple[str, str, str, str, bool], ...] = (
    # (relation of f to a constant c, question stem, answer, rule, universal)
    ("<=", "mapping.bounded_above", "yes", "f <= c", True),
    ("<", "mapping.bounded_above", "yes", "f < c", True),
    (">=", "mapping.bounded_below", "yes", "f >= c", True),
    (">", "mapping.bounded_below", "yes", "f > c", True),
    ("==", "mapping.form", "constant", "f == c", True),
    ("raises", "domain.refuses", "refuses some", "f raises", False),
)
"""The claims that state a listed answer outright, each read only over
the claim's region:

- f <= c or f < c for a constant c: c is an upper bound of f there, so
  f is bounded above;
- f >= c or f > c: c is a lower bound, so f is bounded below;
- f == c: f takes one value there, so its form in each parameter is
  constant;
- f raises: f refuses every input of the region, so it refuses some
  input; one point settles this for the whole function (`universal`
  False).

Here f is called at its own parameters in order, and c is a number
written with constants and arithmetic alone. A claim in any other shape
states no listed answer."""

_FLIPPED = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "==": "=="}


def _is_constant(text: str) -> bool:
    import ast
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Call, ast.Attribute,
                             ast.Subscript, ast.Compare, ast.BoolOp)):
            return False
        if isinstance(node, ast.Constant) and not isinstance(
                node.value, (int, float)):
            return False
    return True


def _is_call_at_parameters(text: str, parameters: Sequence[str]) -> bool:
    import ast
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return False
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "f" and not node.keywords
            and [a.id if isinstance(a, ast.Name) else None
                 for a in node.args] == list(parameters))


def stated_outright(posed: Posed, premise: Premise) -> tuple[Stated, ...]:
    """The listed answers the premise's claim states outright, by
    `STATED_OUTRIGHT`, among the questions posed."""
    try:
        from mathema.claims import claim
        c = claim(premise.statement)
    except Exception:
        return ()
    links = list(c.links or ()) or [(c.lhs, c.relation, c.rhs)]
    stems = dict(posed.stem_of)
    out: list[Stated] = []
    for lhs, relation, rhs in links:
        lhs, rhs = str(lhs or ""), str(rhs or "")
        if relation == "raises":
            if not _is_call_at_parameters(lhs, posed.parameters):
                continue
        elif _is_call_at_parameters(lhs, posed.parameters) \
                and _is_constant(rhs):
            pass
        elif _is_call_at_parameters(rhs, posed.parameters) \
                and _is_constant(lhs) and relation in _FLIPPED:
            relation = _FLIPPED[relation]
        else:
            continue
        for rel, stem, answer, rule, universal in STATED_OUTRIGHT:
            if rel != relation:
                continue
            for qid, st in posed.stem_of:
                if st == stem and qid in stems:
                    out.append(Stated(qid, (answer,), rule, universal))
    return tuple(dict.fromkeys(out))


def evidence_stated(posed: Posed, premises: Sequence[Premise],
                    regions: Sequence[Region] = (),
                    pieces: Pieces | None = None,
                    where: Location = Location(),
                    rules: Rules = Rules()) -> Reading:
    """The evidence of the answers the premises state outright: each
    read as an answer that follows from its premise (`read_asked`), so
    it reaches the questions and regions a premise reaches, with the
    premise's strength."""
    if regions and pieces is None:
        pieces = split_regions(regions, premises, None, rules)
    items = []
    for p in premises:
        for st in stated_outright(posed, p):
            q = Query(st.question_id, st.holds,
                      f"stated outright ({st.rule})", None, st.universal)
            items.append(Asked(p, q, Outcome(FOLLOWS, "stated outright")))
    reading = read_asked(posed, items, regions, pieces, where)
    return replace(reading, notes=tuple(
        n for n in reading.notes if "undecided" not in n))


def once(evidence: Iterable[Evidence]) -> tuple[Evidence, ...]:
    """The evidence with each premise's repeated items kept once: items
    from the same claim on the same group, region and likelihood, of the
    same kind, are one fact read twice. The draws of one claim on one
    group and region are one set of draws, however many of the group's
    questions the claim bears on: they become one item holding on the
    tuples every one of them holds on, with the largest count among
    them and the property `premise <claim>`, so a tuple under which the
    claim fails takes the draws factor once. Items not from a premise
    are kept as they are."""
    out: list[Evidence] = []
    at: dict[tuple, int] = {}
    for e in evidence:
        if not e.source.startswith("premise, row "):
            out.append(e)
            continue
        claim_name = e.source.split("row ", 1)[1].split(" (", 1)[0]
        if e.kind == DRAWS:
            key: tuple = (claim_name, e.group_id, e.region, DRAWS)
            if key not in at:
                at[key] = len(out)
                out.append(replace(e, property_id=f"premise {claim_name}"))
                continue
            first = out[at[key]]
            out[at[key]] = replace(
                first, n=max(first.n, e.n),
                likelihood=tuple(min(a, b) for a, b in
                                 zip(first.likelihood, e.likelihood)))
            continue
        key = (claim_name, e.group_id, e.region, e.kind, e.likelihood)
        if key not in at:
            at[key] = len(out)
            out.append(e)
        elif e.n > out[at[key]].n:
            out[at[key]] = e
    return tuple(out)
