# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Engine results and annotations read as evidence about posed questions.

`ENGINE_ROWS` is the table from an engine row to the question it
answers: the row's base name, the stem of the question, the answers of
that question under which the row's property holds, and how the row
finds its question (the parameter in the row's brackets, the one
question posed for the function, or the only question of that stem
posed). A row with no entry in the table answers no question, and
neither does a row whose brackets name something other than a
parameter of the function (the float64 companion `name[float]`, whose
property is the float computation's, not the function's).

A row's verdict is read as a likelihood over the answers of the
question (`Evidence` from `types`), on every group that holds the
question:

- proven: a proof that the answer lies in the row's set;
- falsified: 0 on the row's set, 1 elsewhere; a witness when the row
  carries a counterexample, a proof of the complement when it does not;
  but on a question about the values the function returns (a row marked
  `value`), a row whose witness is an input where the function raises
  or gives no value (`no_value_at`) gives nothing, since it shows only
  that no value is returned there; where it raised (`raised_at`) at an
  input (`witness_input`) whose every parameter is of a likeness the
  parameter declares or a proven likeness guard admits, and nothing was
  drawn under an assumed shape, it is a witness against "accepts all"
  on `domain.refuses`, read once per function; where only its
  empty-input line falsified it, the claim's own finding over non-empty
  inputs (`non_empty_finding`) is read in its place by these rules, a
  falsified finding only with a witness;
- holds: draws, n the count of generated draws the record states
  (`generated_draws`); where the record does not separate generated
  draws from forced points, the row is points, read by exclusion only,
  and passing points contradict no answer, so they leave nothing;
- holds, where the probe drew a parameter under an assumed shape
  (`assumed_shapes`): nothing, since its draws are not of the function's
  input; a falsified row drawn so stays a witness when the function
  returned the value shown, with a note;
- any verdict, where a draw had the wrong shape or a parameter's shape
  is not established (`shape_defect`): nothing;
- holds, where the run covered every value the question asks about
  (every member of a finite parameter of a one-parameter function, or
  the one empty value of the sole parameter): a guard, read as a proof;
- unknown, skipped and every other verdict: nothing.

The executed missing inputs a row's record carries
(`meta["mathema.missing"]["behaviour"]`) are counterfactual policy runs:
a run that showed behaviour b leaves b and "mixed" of the six no-value
policies, and one that showed "mixed" leaves "mixed" alone.

The effects examining the source states for the function
(`mathema.effects` on the check's record: the sites a call with its
defaults reaches, and which of them write) are located witnesses on the
opening Effects question: a write site leaves "writes" alone, a site
that only reads rules out "nothing outside". The line "no side effects"
(no site at all), with `is_state_safe` and `is_deterministic` both
proven, is a proof of "nothing outside" (nothing written, nothing read
that can differ between calls). The line "no side effects with default
values" lists no site because its sites are reached only away from the
defaults; it gives nothing. The
record names no effect family, so the family questions get nothing.

Annotations are declarations: a parameter's annotation names the
likeness of the parameter (mathema's grouping of values), the return
annotation the likeness of the result. A
`Literal`, `Enum` or `bool` annotation also fixes a finite set of values for its
parameter, recorded in `Reading.finite_sets`. A row
`excluded_outside_domain` the engine proves is a guard: the function
refuses some input of its declared likeness. A row
`excluded_outside_likeness[p]` the engine proves is a guard on the
likeness of p: p is of one of the likenesses the guard admits (its
record's `admits`), or, when the record names none, of the likeness its
annotation declares. When the effects line says the record covers the
default arguments only, a proven `is_state_safe` or `is_deterministic`
is not read.

Where the function is posed over regions, a falsified row whose record
carries the point it failed at (`meta["mathema.witness_point"]`) is
located in the returning region that point falls in; any other
evidence is over the whole domain.

`engine_reading` and `evidence_for` are the only functions here that
run the engine; `read_rows` and `read_annotations` read records and
signatures and never call the function.
"""
from __future__ import annotations

import ast
import enum
import inspect
import re
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from mathema._timeout import BADGES_STEP_TIMEOUT_SECONDS, _with_timeout
from mathema.scores.clarity.measure import (
    declaration_likelihood, draws_indicator, policy_run_likelihood,
    proof_likelihood, witness_likelihood,
)
from mathema.scores.clarity.questions import LIKENESSES, POLICIES, Posed
from mathema.scores.clarity.types import (
    DECLARATION, DRAWS, GUARD, POLICY_RUN, PROOF, REMAINDER, WITNESS,
    Evidence, Group, Region, Rules,
)

# How a row finds its question.
PARAMETER = "parameter"
"""The question posed for the parameter the row's brackets name."""
FUNCTION = "function"
"""The question posed once for the function; any brackets are ignored."""
ONLY = "only"
"""The one question of the stem posed for the function, whatever
parameter it is posed for; where several are posed, the one for the
parameter the row's statement transforms (`g(p` or `f(-p`), and
nothing when that is not one parameter."""


@dataclass(frozen=True)
class RowAnswer:
    """One entry of the table from engine rows to questions.

    `row` is the base name of the engine row (the part before any
    brackets), `stem` the stem of the question it answers, `holds` the
    answers of that question under which the row's property holds, and
    `where` how the row finds its question (`PARAMETER`, `FUNCTION`,
    `ONLY`). A falsified row says nothing when `refutes` is False. When
    `exhaustive_alone` is set, a holding row of a one-parameter function
    covers every value the question asks about. A row whose statement
    contains `not_when` states another property and answers nothing.
    `value` marks a property of the values the function returns, which
    a witness where the function gives no value does not refute.
    """

    row: str
    stem: str
    holds: tuple[str, ...]
    where: str
    refutes: bool = True
    exhaustive_alone: bool = False
    not_when: str = ""
    value: bool = False


ENGINE_ROWS: tuple[RowAnswer, ...] = (
    # Domain
    RowAnswer("is_empty_safe", "domain.empty", ("safe",), PARAMETER,
              exhaustive_alone=True),
    RowAnswer("raises", "domain.refuses", ("refuses some",), FUNCTION,
              refutes=False),
    RowAnswer("excluded_outside_domain", "domain.refuses",
              ("refuses some",), FUNCTION, refutes=False),
    RowAnswer("is_language_defined", "domain.refuses", ("accepts all",),
              FUNCTION),
    # Mapping
    RowAnswer("affine", "mapping.form", ("constant", "straight line"),
              PARAMETER, value=True),
    RowAnswer("bounded_lower", "mapping.bounded_below", ("yes",), FUNCTION,
              value=True),
    RowAnswer("bounded_upper", "mapping.bounded_above", ("yes",), FUNCTION,
              value=True),
    # Character
    RowAnswer("monotonic_increasing", "character.direction",
              ("up", "both"), PARAMETER, value=True),
    RowAnswer("monotonic_decreasing", "character.direction",
              ("down", "both"), PARAMETER, value=True),
    RowAnswer("convex", "character.curvature", ("convex", "both"),
              PARAMETER, value=True),
    RowAnswer("concave", "character.curvature", ("concave", "both"),
              PARAMETER, value=True),
    RowAnswer("even", "character.mirrored", ("even", "both"), ONLY,
              value=True),
    RowAnswer("odd", "character.mirrored", ("odd", "both"), ONLY,
              value=True),
    RowAnswer("idempotent", "character.applied_twice", ("yes",), ONLY,
              value=True),
    RowAnswer("commutative", "character.order", ("does not matter",),
              FUNCTION, value=True),
    RowAnswer("scale_equivariant", "character.scaling", ("equivariant",),
              FUNCTION, not_when="scale_seq", value=True),
    RowAnswer("permutation_invariant", "character.list_order",
              ("invariant",), ONLY, value=True),
    RowAnswer("translation_equivariant", "character.shift",
              ("equivariant",), ONLY, value=True),
    # Effects
    RowAnswer("is_state_safe", "effects.opening",
              ("nothing outside", "reads only"), FUNCTION),
    RowAnswer("is_deterministic", "effects.determinism", ("same result",),
              FUNCTION),
    # Execution
    RowAnswer("is_numerically_stable", "execution.accurate", ("stable",),
              FUNCTION, value=True),
    RowAnswer("is_representation_safe", "execution.representable",
              ("safe",), PARAMETER),
    RowAnswer("is_recursion_safe", "execution.recursion_ends", ("ends",),
              FUNCTION),
)
"""The engine rows that answer a posed question, and how."""

ROW_ANSWERS: Mapping[str, RowAnswer] = {r.row: r for r in ENGINE_ROWS}

VALUE_STEMS = frozenset(r.stem for r in ENGINE_ROWS if r.value)
"""The stems of the questions about the values the function returns."""

GUARD_ROWS = frozenset({"excluded_outside_domain"})
"""Rows whose proof is a guard the engine proves."""

FORCED_MARKERS = ("lap first", "⊕crit", "truncated@")
"""Text in a row's sampling shorthand saying forced points were mixed
into its draws: degenerate shapes run first, critical points found
analytically, a capped pool of such points."""

_CORNERS = re.compile(r"ran at (\d+) points?: every corner and (\d+) "
                      r"interior points?")
_SAMPLED_N = re.compile(r"\bn=(\d+)\b")
_EVERY_MEMBER = re.compile(r"every member of (\w+) tried")


@dataclass(frozen=True)
class Location:
    """Where a function is written: its source file and the line of its
    definition, each None where unknown."""

    file: str | None = None
    line: int | None = None

    def text(self) -> str:
        """`file:line`, or what is known of it."""
        if self.file is None:
            return "location unknown"
        return self.file if self.line is None else f"{self.file}:{self.line}"


def location_of(fn: Callable[..., object]) -> Location:
    """The source file and definition line of `fn`, where known."""
    try:
        file = inspect.getsourcefile(inspect.unwrap(fn))
    except TypeError:
        file = None
    code = getattr(inspect.unwrap(fn), "__code__", None)
    return Location(file, getattr(code, "co_firstlineno", None))


@dataclass(frozen=True)
class Reading:
    """Evidence read for one function, with the finite sets its
    annotations fix and notes on rows read as points or not read."""

    evidence: tuple[Evidence, ...] = ()
    finite_sets: tuple[tuple[str, tuple[str, ...]], ...] = ()
    notes: tuple[str, ...] = ()

    def __add__(self, other: Reading) -> Reading:
        return Reading(self.evidence + other.evidence,
                       self.finite_sets + other.finite_sets,
                       self.notes + other.notes)


# Likelihoods on a question inside a group


def groups_holding(posed: Posed, question_id: str) -> tuple[Group, ...]:
    """Every posed group that holds the question."""
    return tuple(g for g in posed.groups if question_id in g.question_ids)


def _answers_where(group: Group, question_id: str,
                   answers: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    at = group.question_ids.index(question_id)
    keep = frozenset(answers)
    return tuple(a for a in group.allowed if a[at] in keep)


def on_question(posed: Posed, question_id: str, kind: str,
                answers: Sequence[str], source: str, n: int = 0,
                property_id: str = "",
                region: str | None = None) -> tuple[Evidence, ...]:
    """One item of evidence per group holding the question, its
    likelihood built from a set of the question's own answers.

    For a proof, a guard or a policy run `answers` is the set the
    answer lies in; for a witness the set it contradicts; for draws the
    set under which the drawn property holds. `region` locates the
    items in one region; None is the whole domain.
    """
    out = []
    for g in groups_holding(posed, question_id):
        inside = _answers_where(g, question_id, answers)
        if kind in (PROOF, GUARD):
            lik = proof_likelihood(g, inside)
        elif kind == POLICY_RUN:
            lik = policy_run_likelihood(g, inside)
        elif kind == WITNESS:
            lik = witness_likelihood(g, inside)
        elif kind == DRAWS:
            lik = draws_indicator(g, inside)
        else:
            raise ValueError(f"no set reading for evidence kind {kind!r}")
        out.append(Evidence(g.id, kind, lik, n=n, region=region,
                            source=source, property_id=property_id))
    return tuple(out)


def declared_on(posed: Posed, question_id: str, answer: str,
                source: str, rules: Rules = Rules()
                ) -> tuple[Evidence, ...]:
    """An unchecked declaration naming one answer of a question, on
    every group holding the question.

    Raises:
        ValueError: `rules.r_declared` is at or below 1/k, k (at least
            2) the number of the question's answers present in a group
            holding it. At 1/k the declaration says nothing and below it
            it counts against the answer it names.
    """
    q = posed.question(question_id)
    out = []
    for g in groups_holding(posed, question_id):
        at = g.question_ids.index(question_id)
        k = len({a[at] for a in g.allowed})
        if k >= 2 and rules.r_declared <= 1.0 / k:
            raise ValueError(
                f"a declaration on {question_id} with r_declared = "
                f"{rules.r_declared:g} at or below 1/k, k = {k}, counts "
                f"against the answer it names: r_declared must exceed "
                f"{1.0 / k:g}")
        if len(g.question_ids) == 1:
            lik = declaration_likelihood(g, (answer,), rules)
        else:
            lik = declaration_likelihood(g, answer, rules, question=q)
        out.append(Evidence(g.id, DECLARATION, lik, source=source))
    return tuple(out)


# Reading the engine's rows


def _base(name: str) -> str:
    return name.split("[", 1)[0]


def _bracket(name: str) -> str | None:
    if name.endswith("]") and "[" in name:
        return name[name.index("[") + 1:-1]
    return None


def _verdict(row: object) -> str:
    return str(getattr(row, "verdict", "") or "").split(":", 1)[0]


def generated_draws(row: object) -> int | None:
    """The number of generated draws a holding row's record states,
    forced points left out; None when the record does not separate
    them.

    A row whose note says it ran at N points, every corner and K
    interior points, has K generated draws. A row whose sampling
    shorthand (`meta["mathema.sampling"]`) gives its distributions and
    `n=` has n generated draws, unless the shorthand says forced points
    were mixed in (`FORCED_MARKERS`).
    """
    note = str(getattr(row, "note", "") or "")
    m = _CORNERS.search(note)
    if m:
        return int(m.group(2))
    meta = getattr(row, "meta", None) or {}
    sampling = meta.get("mathema.sampling")
    if isinstance(sampling, str):
        if any(mark in sampling for mark in FORCED_MARKERS):
            return None
        m = _SAMPLED_N.search(sampling)
        if m:
            return int(m.group(1))
    return None


_RAISED_CX = re.compile(r":\s+(?:f\s+)?raised\s+([A-Za-z_][\w.]*)")
_NO_VALUE_CX = re.compile(r",\s+no value\b")
_NO_VALUE_SKETCH = re.compile(
    r"\b(?:raises\s+([A-Za-z_][\w.]*)|has no value)\s+inside the "
    r"declared domain\b")


def no_value_at(row: object) -> str | None:
    """What a falsified row's witness shows when the function gave no
    value there, None when the witness is a value it returned.

    Read in order: the failure a certified witness names
    (`meta["mathema.witness_raises"]`, an exception or "no value"); a
    claim falsified by its empty-input line (`meta["mathema.empty_input"]`,
    where the line's call raised or returned no value); the probe's
    counterexample, worded `<point>: raised E, ...`, `<point>: f raised
    E, no value; ...` or `<point>: f ..., no value; ...`; and the
    derive sketch or note, worded `... raises E inside the declared
    domain` or `... has no value inside the declared domain`.
    """
    meta = getattr(row, "meta", None) or {}
    raised = meta.get("mathema.witness_raises")
    if raised:
        return str(raised)
    empty = meta.get("mathema.empty_input")
    if empty:
        return f"its empty-input line {empty}"
    cx = str(getattr(row, "counterexample", "") or "")
    m = _RAISED_CX.search(cx)
    if m:
        return m.group(1)
    if _NO_VALUE_CX.search(cx):
        return "no value"
    for text in (getattr(row, "sketch", None), getattr(row, "note", None)):
        m = _NO_VALUE_SKETCH.search(str(text or ""))
        if m:
            return m.group(1) or "no value"
    return None


_EMPTY_RAISE = re.compile(r"\braises\s+([A-Za-z_][\w.]*)\s+at\b")


def raised_at(row: object) -> str | None:
    """The exception a falsified row's witness raised, None when the
    witness is not a raise (a value returned, or no value returned).

    Read as `no_value_at` reads it, keeping raises only: a certified
    witness's `meta["mathema.witness_raises"]` other than "no value";
    for a claim falsified by its empty-input line, the line's words
    `raises E at` in the row's note; the probe's counterexample
    `<point>: raised E` or `<point>: f raised E`; the derive sketch or
    note `raises E inside the declared domain`.
    """
    meta = getattr(row, "meta", None) or {}
    named = meta.get("mathema.witness_raises")
    if named:
        return None if str(named) == "no value" else str(named)
    if meta.get("mathema.empty_input"):
        m = _EMPTY_RAISE.search(str(getattr(row, "note", "") or ""))
        return m.group(1) if m else None
    m = _RAISED_CX.search(str(getattr(row, "counterexample", "") or ""))
    if m:
        return m.group(1)
    for text in (getattr(row, "sketch", None), getattr(row, "note", None)):
        m = _NO_VALUE_SKETCH.search(str(text or ""))
        if m and m.group(1):
            return m.group(1)
    return None


def _literal(text: str) -> object:
    import ast
    from fractions import Fraction
    try:
        return ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return float(Fraction(text.strip()))


def _point_text(text: str) -> dict[str, object] | None:
    import ast
    cuts = [len(text)] + [i for i, ch in enumerate(text) if ch == ":"]
    for cut in sorted(cuts):
        try:
            call = ast.parse(f"dict({text[:cut]})", mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(call, ast.Call) or call.args:
            continue
        try:
            return {str(k.arg): ast.literal_eval(k.value)
                    for k in call.keywords}
        except (ValueError, SyntaxError):
            return None
    return None


def witness_input(row: object,
                  parameters: Sequence[str]) -> dict[str, object] | None:
    """The input a falsified row's witness names, parameter to value,
    None when it cannot be read: the certified point
    (`meta["mathema.witness_point"]`, exact values as text), else the
    arguments the probe recorded (`meta["mathema.counterexample_args"]`,
    in parameter order), else the counterexample's `p = value, ...`
    before its first colon, each value a Python literal."""
    meta = getattr(row, "meta", None) or {}
    point = meta.get("mathema.witness_point")
    if isinstance(point, Mapping):
        try:
            return {str(k): _literal(str(v)) for k, v in point.items()}
        except (ValueError, ZeroDivisionError):
            return None
    args = meta.get("mathema.counterexample_args")
    if isinstance(args, (list, tuple)) and len(args) == len(parameters):
        return dict(zip(parameters, args))
    cx = getattr(row, "counterexample", None)
    return _point_text(str(cx)) if cx else None


def _own_likenesses(rows: Sequence[object],
                    likenesses: Mapping[str, str]) -> dict[str, set[str]]:
    own = {p: {k} for p, k in likenesses.items()}
    for row in rows:
        name = str(getattr(row, "name", ""))
        if _base(name) == LIKENESS_GUARD and _verdict(row) == "proven":
            own.setdefault(_bracket(name) or "", set()).update(_admits(row))
    return own


REFUSES = "domain.refuses"


def _refusal(posed: Posed, row: object, own: Mapping[str, set[str]],
             where: Location) -> tuple[Evidence, ...]:
    """A witness against "accepts all" on `domain.refuses` when the row's
    witness raised at an input whose every parameter is of a likeness
    the parameter declares or a proven guard admits, and no parameter
    was drawn under an assumed shape; nothing otherwise."""
    if REFUSES not in dict(posed.stem_of) or assumed_shapes(row) is not None:
        return ()
    raised = raised_at(row)
    if raised is None:
        return ()
    point = witness_input(row, posed.parameters)
    if point is None or not posed.parameters:
        return ()
    for p in posed.parameters:
        if p not in point or likeness_of_annotation(type(point[p])) \
                not in own.get(p, set()):
            return ()
    return on_question(posed, REFUSES, WITNESS, ("accepts all",),
                       _row_source(row, where, f"falsified, raised {raised} "
                                               f"at an input of the "
                                               f"declared likeness"))


_OWN_FINDING_DROPS = ("mathema.empty_input", "mathema.mathematics",
                      "mathema.witness_executed", "mathema.missing")


def non_empty_finding(row: object) -> object | None:
    """The claim's own finding over non-empty inputs, as a row, when only
    its empty-input line falsified it; None otherwise.

    The engine keeps that finding in `meta["mathema.mathematics"]` with
    `verdict`, `route`, `note` and `n` (and a `counterexample` where it
    has one) beside `meta["mathema.empty_input"]`. The row returned has
    those fields, the route marked `non-empty inputs`, and the record's
    other keys (its sampling among them), without the empty-input keys
    and the executed missing inputs, which the claim's row already
    gives.
    """
    from types import SimpleNamespace
    meta = getattr(row, "meta", None) or {}
    found = meta.get("mathema.mathematics")
    if not meta.get("mathema.empty_input") or not isinstance(found, Mapping):
        return None
    verdict = str(found.get("verdict") or "")
    if not verdict:
        return None
    route = str(found.get("route") or getattr(row, "route", "") or "")
    return SimpleNamespace(
        name=getattr(row, "name", ""),
        statement=getattr(row, "statement", ""),
        verdict=verdict,
        route=f"{route}, non-empty inputs",
        n=int(found.get("n") or 0),
        note=str(found.get("note") or ""),
        counterexample=found.get("counterexample"),
        sketch="",
        meta={k: v for k, v in meta.items() if k not in _OWN_FINDING_DROPS})


ASSUMED_SOURCES = frozenset({"assumed", "none"})
"""The sources of a drawn shape (`meta["mathema.drawn_shapes"][p]
["source"]`) under which nothing established the parameter's shape."""

SHAPE_NOT_ESTABLISHED = "shape-not-established"
"""The probe gap (`meta["mathema.probe_gap"]`) of a row whose parameter
the probe did not draw because the evidence on its shape disagrees."""


def assumed_shapes(row: object) -> tuple[str, ...] | None:
    """The parameters a row's probe drew under an assumed shape, None
    when every drawn shape was established.

    A parameter is drawn under an assumed shape when it is named in
    `meta["mathema.assumed_shape"]` (drawn as a float because nothing
    says what it is) or its entry in `meta["mathema.drawn_shapes"]` has
    a source in `ASSUMED_SOURCES`. The assumed-shape key present with
    no parameter named still marks the row, as an empty tuple.
    """
    meta = getattr(row, "meta", None) or {}
    named: list[str] = []
    marked = False
    assumed = meta.get("mathema.assumed_shape")
    if isinstance(assumed, Mapping):
        marked = True
        named += [str(p) for p in assumed]
    drawn = meta.get("mathema.drawn_shapes")
    if isinstance(drawn, Mapping):
        for p, shape in drawn.items():
            if isinstance(shape, Mapping) \
                    and shape.get("source") in ASSUMED_SOURCES:
                marked = True
                named.append(str(p))
    return tuple(dict.fromkeys(named)) if marked else None


def shape_defect(row: object) -> str | None:
    """Why a row's draws are of the wrong shape, None when they are not:
    a draw that raised at an operation its drawn shape lacks
    (`meta["mathema.draw_defect"]`), or a parameter whose shape is not
    established (`meta["mathema.probe_gap"]` is
    `SHAPE_NOT_ESTABLISHED`)."""
    meta = getattr(row, "meta", None) or {}
    defect = meta.get("mathema.draw_defect")
    if defect:
        p = defect.get("param") if isinstance(defect, Mapping) else None
        return (f"the draw for {p} had the wrong shape" if p
                else "a draw had the wrong shape")
    if meta.get("mathema.probe_gap") == SHAPE_NOT_ESTABLISHED:
        return "a parameter's shape is not established"
    return None


def _parameters_text(params: Sequence[str]) -> str:
    return ", ".join(params) if params else "a parameter"


_WORKING_DOMAIN = "the working domain is"
"""The words of a row whose members are the function's own working
domain, narrower than the parameter's declared likeness."""


def _exhaustive(row: object, answer: RowAnswer, posed: Posed,
                qid: str | None = None,
                narrowed: frozenset[str] = frozenset()) -> bool:
    """Whether a holding row ran every value its question `qid` asks
    about. A row that tried every member of the one parameter did, except
    on refusal (`REFUSES`, asked of every input of the declared
    likeness) when those members are a domain narrower than the
    likeness: one a proven guard holds the parameter to (`narrowed`), or
    one the row names as the function's working domain."""
    if len(posed.parameters) != 1:
        return False
    meta = getattr(row, "meta", None) or {}
    m = _EVERY_MEMBER.search(str(meta.get("mathema.sampled", "")))
    if m and m.group(1) == posed.parameters[0]:
        if qid == REFUSES and (
                m.group(1) in narrowed
                or _WORKING_DOMAIN in str(getattr(row, "note", "") or "")):
            return False
        return True
    return answer.exhaustive_alone


_STRENGTH = {"falsified": 3, "proven": 2, "holds": 1}


def _strongest(rows: Iterable[object]) -> list[object]:
    """One row per name: a falsified one first, then a proven one, then
    the holding one with the most draws."""
    best: dict[str, object] = {}
    for row in rows:
        name = str(getattr(row, "name", ""))
        have = best.get(name)
        if have is None:
            best[name] = row
            continue
        key_new = (_STRENGTH.get(_verdict(row), 0),
                   int(getattr(row, "n", 0) or 0))
        key_old = (_STRENGTH.get(_verdict(have), 0),
                   int(getattr(have, "n", 0) or 0))
        if key_new > key_old:
            best[name] = row
    return list(best.values())


def _transformed(statement: str, parameters: Sequence[str]) -> list[str]:
    return [p for p in parameters
            if re.search(rf"(?:\bg\(|\bf\(-){re.escape(p)}\b", statement)]


def _question_for(answer: RowAnswer, row: object,
                  posed: Posed) -> str | None:
    stems = dict(posed.stem_of)
    name = str(getattr(row, "name", ""))
    statement = str(getattr(row, "statement", "") or "")
    if answer.not_when and answer.not_when in statement:
        return None
    p = _bracket(name)
    if p is not None and p not in posed.parameters:
        return None
    if answer.where == PARAMETER:
        qid = f"{answer.stem}[{p}]" if p is not None else None
        return qid if qid in stems else None
    if answer.where == FUNCTION:
        return answer.stem if answer.stem in stems else None
    hits = [q for q, s in posed.stem_of if s == answer.stem]
    if len(hits) == 1:
        return hits[0]
    moved = _transformed(statement, posed.parameters)
    if len(moved) == 1 and f"{answer.stem}[{moved[0]}]" in hits:
        return f"{answer.stem}[{moved[0]}]"
    return None


def _row_source(row: object, where: Location, said: str) -> str:
    route = getattr(row, "route", None) or "no route"
    return (f"engine {route}, row {getattr(row, 'name', '')} ({said}), "
            f"{where.text()}")


DEFAULTS_ONLY = "no side effects with default values"
"""The record's effects line when the function has effect sites that a
call with every defaulted parameter at its default does not reach."""

DEFAULT_ONLY_ROWS = ("is_state_safe", "is_deterministic")
"""The effect rows whose proof covers calls at the default arguments
only when the effects line is `DEFAULTS_ONLY`."""

LIKENESS_GUARD = "excluded_outside_likeness"
"""The engine row stating that a parameter refuses every value outside
the likeness its annotation declares."""


def _likeness_guard(posed: Posed, row: object,
                    likenesses: Mapping[str, str], where: Location,
                    notes: list[str]) -> tuple[Evidence, ...]:
    name = str(getattr(row, "name", ""))
    p = _bracket(name) or ""
    qid = f"domain.likeness[{p}]"
    if _verdict(row) != "proven" or qid not in dict(posed.stem_of):
        return ()
    admits = _admits(row) or (
        (likenesses[p],) if p in likenesses else ())
    if not admits:
        notes.append(f"row {name} (proven) guards no declared likeness")
        return ()
    return on_question(posed, qid, GUARD, admits,
                       _row_source(row, where, "proven, likeness guard "
                                   "admitting " + ", ".join(admits)))


def _admits(row: object) -> tuple[str, ...]:
    """The likenesses a likeness guard admits for its parameter, read
    from the row's record (`meta["mathema.likeness"]["admits"]`, or
    `meta["admits"]`); empty when the record names none. An `instance
    of C` entry, a class of the parameter's union, admits "other", the
    likeness of a value of no likeness of its own; an entry naming no
    likeness admits nothing the reader can name, so the guard settles
    nothing (empty)."""
    meta = getattr(row, "meta", None) or {}
    held = meta.get("mathema.likeness")
    found = (held.get("admits") if isinstance(held, Mapping) else None) \
        or meta.get("admits")
    if not isinstance(found, (list, tuple)):
        return ()
    admits: list[str] = []
    for entry in (str(x) for x in found):
        likeness = "other" if entry.startswith("instance of ") else entry
        if likeness not in LIKENESSES:
            return ()
        if likeness not in admits:
            admits.append(likeness)
    return tuple(admits)


# The likeness a refusal entails

_TYPE_LIKENESSES: Mapping[str, tuple[str, ...]] = {
    "bool": ("flag",),
    "int": ("number", "flag"),
    "float": ("number",),
    "complex": ("number",),
    "str": ("text",),
    "list": ("sequence",),
    "tuple": ("sequence",),
    "dict": ("mapping",),
}
"""The likenesses `isinstance(x, T)` admits for a builtin T: a bool is
an int, so `int` admits flags too."""


def _member_likenesses(value: object) -> tuple[str, ...]:
    """The likenesses of the values equal to `value` among the
    builtins: a bool equals 0 or 1, so 0, 1 and 1.0 have flags among
    their equals and True and False have numbers."""
    if isinstance(value, bool):
        return ("flag", "number")
    if isinstance(value, (int, float)):
        return ("number", "flag") if value in (0, 1) else ("number",)
    if isinstance(value, str):
        return ("text",)
    return ("other",)


def set_admits(members: Iterable[object], iterated: bool) -> tuple[str, ...]:
    """The likenesses a test of membership in `members` lets through:
    the likenesses of every value equal to a member, and `other` (an
    object of a user's type may define equality with anything). When the
    test is applied element by element to any iterable that is not text,
    bytes or a dict (`iterated`, `@enforce_domain` before its likeness
    guard), a sequence or a mapping other than a dict passes too."""
    found: set[str] = {"other"}
    for m in members:
        found |= set(_member_likenesses(m))
    if iterated:
        found |= {"sequence", "mapping"}
    return tuple(x for x in LIKENESSES if x in found)


def _guard_test(stmt: ast.stmt, params: Sequence[str]
                ) -> tuple[str, tuple[str, ...], str] | None:
    """`(parameter, admitted likenesses, spelling)` for a statement
    `if not isinstance(p, T): raise ...` or `if p not in {constants}:
    raise ...` whose body only raises; None for any other statement."""
    if not isinstance(stmt, ast.If) or stmt.orelse \
            or not all(isinstance(s, ast.Raise) for s in stmt.body):
        return None
    test = stmt.test
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) \
            and isinstance(test.operand, ast.Call) \
            and isinstance(test.operand.func, ast.Name) \
            and test.operand.func.id == "isinstance" \
            and len(test.operand.args) == 2 \
            and isinstance(test.operand.args[0], ast.Name) \
            and test.operand.args[0].id in params:
        kinds = test.operand.args[1]
        names = kinds.elts if isinstance(kinds, ast.Tuple) else [kinds]
        admitted: set[str] = set()
        for n in names:
            if not isinstance(n, ast.Name) or n.id not in _TYPE_LIKENESSES:
                return None
            admitted |= set(_TYPE_LIKENESSES[n.id])
        return (test.operand.args[0].id,
                tuple(x for x in LIKENESSES if x in admitted), "isinstance")
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and isinstance(test.ops[0], ast.NotIn) \
            and isinstance(test.left, ast.Name) and test.left.id in params \
            and isinstance(test.comparators[0], (ast.Set, ast.Tuple, ast.List)):
        try:
            members = [ast.literal_eval(e) for e in test.comparators[0].elts]
        except ValueError:
            return None
        hashed = isinstance(test.comparators[0], ast.Set)
        return (test.left.id, set_admits(members, iterated=False),
                "membership" if hashed else "membership in a sequence")
    return None


def leading_guards(fn: Callable[..., object]
                   ) -> dict[str, tuple[tuple[str, ...], int]]:
    """For each parameter a guard at the head of `fn`'s body refuses
    (each statement before the first that is not such a guard, after the
    docstring), the likenesses the guard admits and its line. A guard
    raises before anything else runs, so every accepted argument is of
    an admitted likeness."""
    import textwrap
    target = inspect.unwrap(fn)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(target)))
    except (OSError, TypeError, SyntaxError):
        return {}
    node = next((n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if node is None:
        return {}
    params = [a.arg for a in node.args.posonlyargs + node.args.args
              + node.args.kwonlyargs]
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    first = getattr(getattr(target, "__code__", None), "co_firstlineno", 1)
    out: dict[str, tuple[tuple[str, ...], int]] = {}
    for stmt in body:
        found = _guard_test(stmt, params)
        if found is None:
            break
        p, admitted, _spelling = found
        if p in out:
            admitted = tuple(x for x in admitted if x in out[p][0])
        out[p] = (admitted, first + stmt.lineno - node.lineno)
    return out


def refusal_likenesses(fn: Callable[..., object], posed: Posed,
                       rows: Sequence[object], where: Location
                       ) -> tuple[Evidence, ...]:
    """The likeness a refusal entails for each parameter, as a guard on
    `domain.likeness[p]`: from `@enforce_domain` holding p to a finite
    set (its proven `excluded_outside_domain[p]` row, and the set the
    wrapper holds in `__mathema_enforced_domain__`, which it tests member
    by member and element by element over iterables), and from a guard
    at the head of the body (`leading_guards`). An interval held by
    `@enforce_domain` entails no likeness: a value that is not a number
    passes it untested."""
    stems = dict(posed.stem_of)
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    proven = {_bracket(str(getattr(r, "name", ""))) for r in rows
              if _base(str(getattr(r, "name", ""))) in GUARD_ROWS
              and _verdict(r) == "proven"}
    evidence: list[Evidence] = []
    for p in posed.parameters:
        qid = f"domain.likeness[{p}]"
        bounds = enforced.get(p)
        if qid in stems and p in proven and isinstance(bounds, frozenset):
            admits = set_admits(bounds, iterated=True)
            if _let_through(rows, p) and "other" not in admits:
                admits = (*admits, "other")
            evidence += on_question(
                posed, qid, GUARD, admits,
                f"@enforce_domain holds {p} to a set of {len(bounds)}, "
                f"proven (excluded_outside_domain[{p}]): admits "
                f"{', '.join(admits)}, {where.text()}")
    for p, (admits, line) in leading_guards(fn).items():
        qid = f"domain.likeness[{p}]"
        if qid in stems and admits:
            evidence += on_question(
                posed, qid, GUARD, admits,
                f"guard on {p} at the head of the body, line {line}: admits "
                f"{', '.join(admits)}")
    return tuple(evidence)


# An enforced finite domain, run member by member

FINITE_RUN_LIMIT = 256
"""The most members of an enforced finite domain run one by one."""


def value_likeness(value: object) -> str:
    """The likeness of one value: a bool is a flag, an int or float a
    number, a str text, a list or tuple a sequence, a dict a mapping,
    anything else other."""
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, (list, tuple)):
        return "sequence"
    if isinstance(value, dict):
        return "mapping"
    return "other"


def _no_value(value: object) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _let_through(rows: Sequence[object], p: str) -> tuple[str, ...]:
    """What the `excluded_outside_domain[p]` row says the domain guard
    lets through whole besides the domain (`meta["mathema.excluded"]
    ["let_through"]`, e.g. `instance of Unset`); empty when it names
    none."""
    for r in rows:
        if str(getattr(r, "name", "")) == f"excluded_outside_domain[{p}]":
            held = (getattr(r, "meta", None) or {}).get("mathema.excluded")
            found = held.get("let_through") if isinstance(held, Mapping) \
                else None
            if isinstance(found, (list, tuple)):
                return tuple(str(x) for x in found)
    return ()


def finite_runs(fn: Callable[..., object], posed: Posed,
                rows: Sequence[object], where: Location,
                check_seconds: int = 60,
                deadline: float | None = None) -> Reading:
    """What running `fn` once at every member of its enforced finite
    domain settles, when that is every input it accepts: `fn` has one
    parameter, `@enforce_domain` holds it to a set of at most
    `FINITE_RUN_LIMIT` members (proven, `excluded_outside_domain[p]`),
    and the engine proved `fn` deterministic and free of state, so one
    call per member is the whole function. Over the members run, the
    result's likeness lies among the likenesses returned; no value is
    possible exactly when some call raised or gave None or nan; a result
    of numbers only is bounded above and below; and it is accurate when
    `mathema.f.accurate` holds at every member. Each is a proof over
    the accepted domain. The runs are capped at `check_seconds`, or at
    the whole seconds left before `deadline` when fewer (`step_cap`),
    and are not run when less than a second is left."""
    from mathema.f import accurate
    if len(posed.parameters) != 1:
        return Reading()
    p = posed.parameters[0]
    bounds = (getattr(fn, "__mathema_enforced_domain__", None) or {}).get(p)
    verdicts = {str(getattr(r, "name", "")): _verdict(r) for r in rows}
    if not isinstance(bounds, frozenset) or not bounds \
            or len(bounds) > FINITE_RUN_LIMIT \
            or verdicts.get(f"excluded_outside_domain[{p}]") != "proven":
        return Reading()
    let_through = _let_through(rows, p)
    if let_through:
        return Reading(notes=(f"enforced finite domain of {p} not run: the "
                              f"guard also lets {', '.join(let_through)} "
                              f"through, so the members are not every "
                              f"input",))
    if verdicts.get("is_deterministic") != "proven" \
            or verdicts.get("is_state_safe") != "proven":
        return Reading(notes=(f"enforced finite domain of {p} not run: f is "
                              f"not proven deterministic and free of state",))
    cap = step_cap(check_seconds, deadline)
    if cap is None:
        return Reading(notes=(f"enforced finite domain of {p}: the runs did "
                              f"not finish within the clarity budget: not "
                              f"run",))
    check_seconds = cap
    members = sorted(bounds, key=repr)

    def run() -> tuple[list[object], int, list[int]]:
        values, raised, exact = [], 0, []
        for m in members:
            try:
                out = fn(m)
            except Exception:
                raised += 1
                continue
            values.append(out)
            try:
                exact.append(accurate(fn, m))
            except Exception:
                pass
        return values, raised, exact
    try:
        values, raised, exact = _with_timeout(run, check_seconds)
    except TimeoutError:
        return Reading(notes=(f"enforced finite domain of {p}: the runs did "
                              f"not finish within {check_seconds} s",))
    stems = dict(posed.stem_of)
    said = (f"every member of the enforced domain of {p} run "
            f"({len(members)} members), {where.text()}")
    evidence: list[Evidence] = []

    def settle(qid: str, answers: tuple[str, ...]) -> None:
        if qid in stems:
            evidence.extend(on_question(posed, qid, PROOF, answers, said))
    returned = [v for v in values if not _no_value(v)]
    if returned:
        found = {value_likeness(v) for v in returned}
        settle("mapping.result_likeness",
               tuple(x for x in LIKENESSES if x in found))
    settle("mapping.no_value",
           ("yes",) if raised or len(returned) < len(values) else ("no",))
    if returned and all(value_likeness(v) == "number" for v in returned):
        settle("mapping.bounded_below", ("yes",))
        settle("mapping.bounded_above", ("yes",))
        if len(exact) == len(members):
            settle("execution.accurate",
                   ("stable",) if all(e == 1 for e in exact)
                   else ("not stable",))
    return Reading(tuple(evidence))


def _located(row: object, regions: Sequence[Region]) -> str | None:
    """The id of the returning region the point a falsified row failed
    at falls in; None when the row carries no point, the point is not
    read, or it falls in the remainder or in refused input."""
    if not regions:
        return None
    point = (getattr(row, "meta", None) or {}).get("mathema.witness_point")
    if not isinstance(point, Mapping):
        return None
    from mathema.scores.clarity.regions import locate
    try:
        at = locate(regions, {k: float(v) for k, v in point.items()})
    except (TypeError, ValueError):
        return None
    if isinstance(at, Region) and at.id != REMAINDER:
        return at.id
    return None


def read_rows(posed: Posed, rows: Iterable[object],
              where: Location = Location(),
              rules: Rules = Rules(),
              likenesses: Mapping[str, str] | None = None,
              regions: Sequence[Region] = (),
              effects_line: str | None = None) -> Reading:
    """The evidence a function's engine rows give about its posed
    questions.

    `rows` are the engine's records (each with `name`, `statement`,
    `verdict`, `route`, `n`, `note`, `counterexample` and `meta`). Nothing is
    run. Each row with an entry in `ENGINE_ROWS` whose question is
    posed is read by its verdict; the executed missing inputs any row
    carries are read as policy runs. The notes name every holding row
    read as points because its record does not separate generated
    draws from forced points, and every row that answers no posed
    question.

    `likenesses` gives the likeness each parameter's annotation declares,
    which a proven likeness guard settles when its record names no
    admitted set. `regions` are the regions the function is posed over,
    where a falsified row's point is located. `effects_line` is the
    record's effects line: when it is `DEFAULTS_ONLY` the record's
    effect rows cover calls at the default arguments only, so a proven
    `is_state_safe` or `is_deterministic` gives nothing (a falsified one
    still counts) and a note says so.
    """
    rows = list(rows)
    if effects_line == DEFAULTS_ONLY:
        kept = [r for r in rows if not (
            str(getattr(r, "name", "")) in DEFAULT_ONLY_ROWS
            and _verdict(r) == "proven")]
        if len(kept) != len(rows):
            rows = kept
            notes_first = [f"the engine's effects record covers default "
                           f"arguments only ({DEFAULTS_ONLY!r}): proven "
                           f"{' and '.join(DEFAULT_ONLY_ROWS)} not read"]
        else:
            notes_first = []
    else:
        notes_first = []
    evidence: list[Evidence] = []
    notes: list[str] = []
    own = _own_likenesses(rows, likenesses or {})
    narrowed = frozenset(
        p for r in rows if _base(str(getattr(r, "name", ""))) in GUARD_ROWS
        and _verdict(r) == "proven"
        and (p := _bracket(str(getattr(r, "name", "")))) is not None)
    refused = False
    for row in _strongest(rows):
        name = str(getattr(row, "name", ""))
        verdict = _verdict(row)
        if _base(name) == LIKENESS_GUARD:
            evidence += _likeness_guard(posed, row, likenesses or {}, where,
                                        notes)
            continue
        answer = ROW_ANSWERS.get(_base(name))
        if answer is None:
            continue
        qid = _question_for(answer, row, posed)
        if qid is None:
            if verdict in _STRENGTH:
                notes.append(f"row {name} ({verdict}) answers no posed "
                             f"question")
            continue
        q = posed.question(qid)
        defect = shape_defect(row)
        if defect is not None:
            notes.append(f"row {name} ({verdict}) earns nothing on {qid}: "
                         f"{defect}")
            continue
        assumed = assumed_shapes(row)
        if verdict == "proven":
            kind = GUARD if answer.row in GUARD_ROWS else PROOF
            evidence += on_question(
                posed, qid, kind, answer.holds,
                _row_source(row, where, "proven"))
        elif verdict == "falsified" and answer.refutes:
            gave = no_value_at(row) if answer.value else None
            if gave is not None:
                notes.append(
                    f"row {name} (falsified) gives nothing on {qid}: its "
                    f"witness is an input where f gives no value ({gave}), "
                    f"not a value f returned")
                if not refused:
                    found = _refusal(posed, row, own, where)
                    refused = bool(found)
                    evidence += found
                finding = non_empty_finding(row)
                if finding is None:
                    continue
                if _verdict(finding) == "falsified" \
                        and not getattr(finding, "counterexample", None):
                    notes.append(f"row {name}: its finding over non-empty "
                                 f"inputs is falsified with no witness, "
                                 f"read as nothing")
                    continue
                inner = read_rows(posed, [finding], where, rules, None,
                                  regions)
                evidence += inner.evidence
                notes += inner.notes
                continue
            cx = getattr(row, "counterexample", None)
            kind = WITNESS if cx else PROOF
            said = "falsified, witness" if cx else "falsified, no witness"
            at = _located(row, regions)
            if at is not None:
                said += f", located in {at}"
            if kind == WITNESS:
                if assumed is not None:
                    notes.append(
                        f"row {name} (falsified) witness on {qid} drawn "
                        f"under an assumed shape for "
                        f"{_parameters_text(assumed)}: f returned the value "
                        f"shown, at an input whose shape nothing "
                        f"established")
                evidence += on_question(posed, qid, WITNESS, answer.holds,
                                        _row_source(row, where, said),
                                        region=at)
            else:
                rest = tuple(a for a in q.answers if a not in answer.holds)
                evidence += on_question(posed, qid, PROOF, rest,
                                        _row_source(row, where, said),
                                        region=at)
        elif verdict == "holds":
            if assumed is not None:
                notes.append(
                    f"row {name} (holds) earns nothing on {qid}: drawn "
                    f"under an assumed shape for "
                    f"{_parameters_text(assumed)}, so its draws are not of "
                    f"the function's input")
                continue
            if _exhaustive(row, answer, posed, qid, narrowed):
                evidence += on_question(
                    posed, qid, GUARD, answer.holds,
                    _row_source(row, where, "holds, every value the "
                                            "question asks about run"))
                continue
            n = generated_draws(row)
            if n is None:
                notes.append(
                    f"row {name} (holds, n={getattr(row, 'n', 0)}) read "
                    f"as points: its record does not separate generated "
                    f"draws from forced points, and passing points "
                    f"contradict no answer of {qid}")
                continue
            evidence += on_question(
                posed, qid, DRAWS, answer.holds,
                _row_source(row, where, f"holds, {n} generated draws"),
                n=n, property_id=name)
    reading = Reading(tuple(evidence), (), tuple(notes_first + notes))
    return reading + _policy_runs(posed, rows, where)


def _policy_runs(posed: Posed, rows: Sequence[object],
                 where: Location) -> Reading:
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for row in rows:
        meta = getattr(row, "meta", None) or {}
        missing = meta.get("mathema.missing")
        if not isinstance(missing, Mapping):
            continue
        behaviour = missing.get("behaviour")
        admitted = missing.get("admitted") or {}
        if not isinstance(behaviour, Mapping):
            continue
        for p, members in behaviour.items():
            if not isinstance(members, Mapping):
                continue
            absent_ok = bool((admitted.get(p) or {}).get("absent"))
            for member, word in members.items():
                stem = ("domain.absent" if member == "None" and absent_ok
                        else "domain.missing")
                seen.setdefault((f"{stem}[{p}]", f"{member}={word}"),
                                (str(getattr(row, "name", "")), str(word)))
    evidence: list[Evidence] = []
    notes: list[str] = []
    for (qid, shown), (name, word) in seen.items():
        if qid not in dict(posed.stem_of):
            continue
        if word not in POLICIES:
            notes.append(f"policy run on {qid} showed {word!r}, not one of "
                         f"the six policies")
            continue
        left = ("mixed",) if word == "mixed" else (word, "mixed")
        source = (f"engine executed missing input, row {name} "
                  f"(meta mathema.missing: {shown}), {where.text()}")
        evidence += on_question(posed, qid, POLICY_RUN, left, source)
    return Reading(tuple(evidence), (), tuple(notes))


# Reading the effects the source states


OPENING = "effects.opening"

NO_SIDE_EFFECTS = "no side effects"
"""The record's effects line when examining finds no effect site at all.
Its other quiet line, "no side effects with default values", is written
when there are sites that a call with every defaulted parameter at its
default does not reach; its empty `sites` does not mean no effects."""


def read_effects(posed: Posed, said: Mapping[str, object] | None,
                 where: Location = Location(),
                 rows: Iterable[object] = ()) -> Reading:
    """The evidence the record's statement of a function's effects
    (`mathema.effects`: `line`, `sites`, `writes`) gives about the
    opening Effects question, read with the function's `is_state_safe`
    and `is_deterministic` rows. Nothing is run.

    "Nothing outside" means the function writes nothing and reads
    nothing that can differ between calls (a constant read counts as
    nothing outside). The line "no side effects" (no site at all), with
    `is_state_safe` and `is_deterministic` both proven, is a proof of
    it; "no side effects with default values" proves nothing.
    """
    if not said or OPENING not in dict(posed.stem_of):
        return Reading()
    sites = [str(x) for x in (said.get("sites") or [])]
    writes = {str(x) for x in (said.get("writes") or [])}
    evidence: list[Evidence] = []
    proven = {str(getattr(r, "name", "")) for r in rows
              if _verdict(r) == "proven"}
    if said.get("line") == NO_SIDE_EFFECTS and not sites and not writes \
            and {"is_state_safe", "is_deterministic"} <= proven:
        evidence += on_question(
            posed, OPENING, PROOF, ("nothing outside",),
            f"engine examine, no effect site stated, is_state_safe and "
            f"is_deterministic proven, {where.text()}")
    for site in dict.fromkeys(sites + sorted(writes - set(sites))):
        out = (("nothing outside", "reads only") if site in writes
               else ("nothing outside",))
        evidence += on_question(
            posed, OPENING, WITNESS, out,
            f"engine examine, effects stated ({site}), {where.text()}")
    return Reading(tuple(evidence), (), ())


# Reading the annotations


_NUMBER_TYPES = (int, float, complex)
_TEXT_TYPES = (str, bytes)
_SEQUENCE_ORIGINS = (list, tuple, set, frozenset)


def _strip_optional(tp: object) -> object:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        rest = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(rest) == 1:
            return rest[0]
    return tp


def _admits_none(tp: object) -> bool:
    return typing.get_origin(tp) in (typing.Union, types.UnionType) \
        and type(None) in typing.get_args(tp)


def finite_values(tp: object) -> tuple[str, ...] | None:
    """The values a `Literal`, `Enum` or `bool` annotation fixes, as
    text in their written order; None for any other annotation. A flag
    (`bool`) has True and False, and None where the annotation admits
    it."""
    if _strip_optional(tp) is bool:
        return ("True", "False") + (("None",) if _admits_none(tp) else ())
    tp = _strip_optional(tp)
    if typing.get_origin(tp) is typing.Literal:
        return tuple(repr(v) for v in typing.get_args(tp))
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return tuple(f"{tp.__name__}.{m.name}" for m in tp)
    return None


def likeness_of_annotation(tp: object) -> str | None:
    """The likeness an annotation names, one of `LIKENESSES`, or None
    when there is no annotation.

    Numbers are int, float, complex and the numbers ABCs; text is str
    and bytes; sequences are list, tuple, set and frozenset, typed or
    bare, and the collection ABCs that are not mappings; mappings are
    dict and the mapping ABCs. bool is a flag. A Literal takes the
    likeness of its values when they share one, and an Optional the
    likeness of what it wraps. A union names the likeness its members
    share, and None when they have several (`float | str`, `float |
    Unset`), since it declares no single likeness. None, an Enum and
    everything else are "other".
    """
    import collections.abc as cabc
    import numbers
    import types
    if tp is inspect.Parameter.empty or tp is inspect.Signature.empty:
        return None
    if isinstance(tp, str):
        return None
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        members = {likeness_of_annotation(m) for m in typing.get_args(tp)
                   if m is not type(None)}
        return members.pop() if len(members) == 1 else None
    if origin is typing.Literal:
        found = {likeness_of_annotation(type(v))
                 for v in typing.get_args(tp)}
        return found.pop() if len(found) == 1 else "other"
    base = origin if origin is not None else tp
    if base is bool:
        return "flag"
    if base is None or base is type(None):
        return "other"
    if not isinstance(base, type):
        return "other"
    if issubclass(base, enum.Enum):
        return "other"
    if issubclass(base, _NUMBER_TYPES) or issubclass(base, numbers.Number):
        return "number"
    if issubclass(base, _TEXT_TYPES):
        return "text"
    if issubclass(base, (dict, cabc.Mapping)):
        return "mapping"
    if issubclass(base, _SEQUENCE_ORIGINS) or (
            issubclass(base, cabc.Collection)
            and not issubclass(base, cabc.Mapping)):
        return "sequence"
    return "other"


def _hints(fn: Callable[..., object]) -> dict[str, object]:
    try:
        return typing.get_type_hints(fn, include_extras=False)
    except Exception:
        try:
            return dict(getattr(fn, "__annotations__", {}) or {})
        except Exception:
            return {}


def read_annotations(fn: Callable[..., object], posed: Posed,
                     rules: Rules = Rules()) -> Reading:
    """The declarations a function's annotations make about the likeness
    of each parameter and of the result, and the finite sets its `Literal`,
    `Enum` and `bool` annotations fix. `fn` is never called."""
    where = location_of(fn)
    hints = _hints(fn)
    evidence: list[Evidence] = []
    finite: list[tuple[str, tuple[str, ...]]] = []
    stems = dict(posed.stem_of)
    for p in posed.parameters:
        if p not in hints:
            continue
        likeness = likeness_of_annotation(hints[p])
        values = finite_values(hints[p])
        if values is not None:
            finite.append((p, values))
        qid = f"domain.likeness[{p}]"
        if likeness is None or qid not in stems \
                or likeness not in LIKENESSES:
            continue
        extra = (f", a finite set of {len(values)}" if values is not None
                 else "")
        evidence += declared_on(
            posed, qid, likeness,
            f"annotation, parameter {p} declared {likeness}{extra}, "
            f"{where.text()}", rules)
    if "return" in hints and "mapping.result_likeness" in stems:
        likeness = likeness_of_annotation(hints["return"])
        if likeness in LIKENESSES:
            evidence += declared_on(
                posed, "mapping.result_likeness", likeness,
                f"annotation, result declared {likeness}, {where.text()}",
                rules)
    return Reading(tuple(evidence), tuple(finite), ())


# The engine


def declared_likenesses(fn: Callable[..., object]) -> dict[str, str]:
    """The likeness each annotated parameter of `fn` declares."""
    out = {}
    for p, tp in _hints(fn).items():
        likeness = likeness_of_annotation(tp)
        if p != "return" and likeness is not None:
            out[p] = likeness
    return out


CHECK_SECONDS = BADGES_STEP_TIMEOUT_SECONDS
"""The wall-clock cap on one function's engine check, the cap on each
per-function step of a badges run (MATHEMA_BADGES_STEP_TIMEOUT)."""

BUDGET_STEPS = 3
"""A function's clarity budget in step caps: the regions, the engine
check, and every premise query together."""


def step_cap(check_seconds: int, deadline: float | None) -> int | None:
    """The cap on the next step: `check_seconds`, or the whole seconds
    left before `deadline` when fewer; None when less than a second is
    left. With no deadline, `check_seconds`."""
    if deadline is None:
        return check_seconds
    import time
    left = deadline - time.monotonic()
    if left < 1.0:
        return None
    return min(check_seconds, int(left))


def engine_reading(fn: Callable[..., object], posed: Posed,
                   rules: Rules = Rules(),
                   regions: Sequence[Region] = (),
                   check_seconds: int = CHECK_SECONDS,
                   deadline: float | None = None) -> Reading:
    """The evidence the engine and the annotations give about the
    posed questions of `fn`: the annotations read, and `mathema.check`
    run once with its default claims, its rows and its statement of
    the function's effects read, a falsified row's point located in
    `regions`. The check runs under a wall-clock cap of `check_seconds`
    (a probe calls the function, and a call need not return). When the
    check raises or does not finish, the annotations alone are read
    and a note says so. With a `deadline` the cap is no later than it,
    and the check is not run when it has passed."""
    import mathema
    reading = read_annotations(fn, posed, rules)
    cap = step_cap(check_seconds, deadline)
    if cap is None:
        return reading + Reading(notes=(
            "engine check did not finish within the clarity budget: not "
            "run, no engine evidence",))
    check_seconds = cap
    try:
        record = _with_timeout(lambda: mathema.check(fn), check_seconds)
        rows = list(record.probes)
    except TimeoutError:
        return reading + Reading(notes=(
            f"engine check did not finish within {check_seconds} s: no "
            f"engine evidence",))
    except Exception as exc:
        return reading + Reading(notes=(
            f"engine check raised {type(exc).__name__}: no engine "
            f"evidence",))
    where = location_of(fn)
    said = (getattr(record, "meta", None) or {}).get("mathema.effects")
    line = said.get("line") if isinstance(said, Mapping) else None
    return (reading + read_rows(posed, rows, where, rules,
                                declared_likenesses(fn), regions, line)
            + read_effects(posed, said, where, rows)
            + Reading(refusal_likenesses(fn, posed, rows, where))
            + finite_runs(fn, posed, rows, where, check_seconds, deadline))


def evidence_for(fn: Callable[..., object], posed: Posed,
                 rules: Rules = Rules()) -> tuple[Evidence, ...]:
    """The evidence about each posed question of `fn`: engine verdicts
    read by `ENGINE_ROWS`, executed missing inputs as policy runs, and
    annotations as declarations."""
    return engine_reading(fn, posed, rules).evidence
