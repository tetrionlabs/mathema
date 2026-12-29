# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The gate's verdict on a change, from two measurements: the base's and
    the head's. Everything here is pure: the measurements and the policy
    come in as values and the verdict goes out as one.

Notes:
    Every function is classified by identity (`classify`):

    - `new`: a key only the head has, with no base function of its form
      to have moved from;
    - `removed`: a key only the base has, with no head function of its
      form to have moved to;
    - `moved`: a key only the head has whose form no other key only the
      head has, paired with the one key only the base has with that
      form, when exactly one does;
    - `edited`: a key on both sides whose form differs;
    - `affected`: a key on both sides whose form is the same while a
      function or constant it depends on differs (a function's form, a
      constant's value, or one depended on by one side only);
    - `claims changed`: a key on both sides with the same form and the
      same dependencies whose claims differ by name or statement, or
      whose retirement rows differ;
    - `untouched`: a key on both sides with the same form, dependencies,
      claims and retirement rows.

    When the base and the head were measured over different targets,
    moves are paired over both sides' whole populations, a base key
    being the source of a move only when it lies under the head's
    targets (`_can_move_from`), and then only the functions under
    targets both sides covered are graded (`shared`, `in_scope`), with
    a move graded when its base key or its head key lies there
    (`_scoped`): a target set of None covers every key. Each
    other function outside that shared scope is listed in the verdict's
    `outside_scope` with the side that had it (`base`, `head` or
    `both`), and is never removed, new or moved. With the same targets
    on both sides, or the whole root on both, every function is in scope.
    When the targets differ, no score is compared: each score reads not
    compared with both target lists as its reason (`_scope_unlike`), and
    the verdict counts the keys in the shared scope on each side
    (`compared`).

    compare refuses (`could not run`, exit 2) when the base measurement
    is not of the tree asked for; when a side holds a function row that
    does not lie under its own targets, naming the side and the keys
    (`_outside_own`), read on each side before the two are compared;
    when the two sides' targets have nothing in common, naming both
    target lists (`_overlap`), whether or not either side has functions;
    when one side lists a module in the
    compared scope under `could not import` (it, or a package holding
    it) and the other side does not (`unenumerated`), whether or not
    either side has functions under it, naming the module, the side that
    could not import it and its error: that side could not enumerate the
    module, so a function the other side has there is not known to be
    removed or new; or when a function it would grade (new,
    edited, moved, affected or claims changed) is not current on the
    head or verify failed on it in the head's own run, naming each, and
    naming a function verify failed on as such with verify's error.

    A module in the compared scope that both sides list under `could not
    import` is left out of the comparison and named in the verdict's
    `left_out` with the head's error, and the base's when it differs
    (`left_out`). It changes neither the result nor the exit code.

    A graded function that could not import on the head is a finding:
    the import error is its row's `error` and its claims and clarity are
    not read.

    A claim fails when it blocks on the head (its meaning is falsified
    or unknown, or an open transition on it is one verify's lenient gate
    fails) and the base did not have it blocking the same way: graded by
    a transition the base did not carry (`newly regressed (was proven,
    now falsified)`), else by its meaning (`newly falsified`, `new
    unknown`). Claims are graded on new, edited, moved and affected
    functions; a moved function is read against its base key. On a
    function whose claims changed, a claim added or restated is graded
    as if the base had no such claim, and a claim with the same name and
    statement on both sides is counted as debt like a claim on an
    untouched function. A claim blocking the same way on the base is
    carried debt. Claims on untouched functions are counted as debt and
    never fail.

    On an edited, moved, affected or claims-changed function, a claim
    the base has and the head does not fails unless the head retires it
    (a retirement row of that name an acceptance wrote, which the base
    did not have: `accept --as historical`, `superseded` or
    `discovery`), and a retirement row the base has and the head does
    not fails, as `mathema review` and mathema-language's review gate
    read them. A removed function's claims and rows go with it: it is
    listed with the number of claims it had on the base and is never a
    finding.

    Clarity of an edited function is reported against its base: `lower`,
    `same` or `higher` where both sides measured it under the same
    definition and settings. A new function's clarity is reported with
    the grade `new function`.

    Each score is compared only when both sides have the same definition
    tag and settings for it and both measured it. Overall has no tag of
    its own: it is compared only when coverage, intent and clarity have
    the same tags and settings on both sides, and an `overall` entry in a
    measurement's tags is not read. A score whose definition or settings
    differ is listed in `rescore`: the base needs re-scoring under the
    head's definition before it can be compared; overall is compared
    again once its inputs are. Scores, floors and the goal are reported
    and never change the result or the exit code.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..identity import namespaced_form, same_form
from .measurement import (
    BLOCKING,
    SCORES,
    Claim,
    ConstantDependency,
    Dependency,
    FunctionRow,
    Measurement,
    Score,
    Transition,
    in_scope,
    thawed,
)

KINDS = ("new", "removed", "moved", "edited", "affected", "claims changed", "untouched")
GRADED = ("new", "edited", "moved", "affected", "claims changed")
INPUTS = ("coverage", "intent", "clarity")
RESCORE = "base needs re-scoring under the head's definition"


@dataclass(frozen=True)
class Policy:
    """Intent:
        What the verdict reports beyond the comparison: a `floor` per
        score (0 to 1), reported as met or not on the head, and a `goal`
        for overall, reported as reached or not. Neither changes the
        result.
    """
    floors: Mapping[str, float] = field(default_factory=dict)
    goal: float | None = None

    def __post_init__(self) -> None:
        for name, value in self.floors.items():
            if name not in SCORES:
                raise ValueError(f"a floor names {name!r}, which is not one of "
                                 f"{', '.join(SCORES)}")
            if not 0 <= value <= 1:
                raise ValueError(f"the {name} floor {value} is not between 0 and 1")
        if self.goal is not None and not 0 <= self.goal <= 1:
            raise ValueError(f"the goal {self.goal} is not between 0 and 1")


@dataclass(frozen=True)
class Change:
    """Intent:
        How a function changed: its `kind`, the key it had on the base
        when it moved (`base_key`), and each dependency that differs, in
        plain words (`reasons`).
    """
    kind: str
    base_key: str | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimGrade:
    """Intent:
        A claim the change made block: its meaning on the base (None
        when the base had no such claim) and on the head, its grade, the
        transition the grade names (None when it names the meaning), and
        its refutation mark on the head.
    """
    name: str
    base: str | None
    head: str
    grade: str
    fails: bool = True
    transition: Transition | None = None
    refutation: str | None = None

    def to_dict(self) -> dict:
        """The grade as the verdict document states it."""
        return {"name": self.name, "base": self.base, "head": self.head,
                "grade": self.grade, "fails": self.fails,
                "transition": self.transition.to_dict() if self.transition else None,
                "refutation": self.refutation}


@dataclass(frozen=True)
class ClarityGrade:
    """Intent:
        A function's clarity on each side (None where not measured), the
        difference head minus base when compared, and the grade in plain
        words.
    """
    base: float | None
    head: float | None
    difference: float | None
    grade: str

    def to_dict(self) -> dict:
        """The grade as the verdict document states it."""
        return {"base": self.base, "head": self.head, "difference": self.difference,
                "grade": self.grade}


@dataclass(frozen=True)
class FunctionGrade:
    """Intent:
        A function the change touched: its key, kind and base key when
        moved, its state on the head (None when removed), why it was
        classified as it was and anything else to say about it
        (`reasons`), the import error when it could not import
        (`error`), the claims the change made block, its clarity grade
        (None where clarity is not graded), the base's claims the head
        neither has nor retires (`claims_removed`), the base's
        retirement rows the head does not have, as `section:name`
        (`retirements_dropped`), and for a removed function the number
        of claims it had on the base (`claim_count`, None for any other
        kind).
    """
    key: str
    kind: str
    base_key: str | None
    head_state: str | None
    reasons: tuple[str, ...] = ()
    claims: tuple[ClaimGrade, ...] = ()
    clarity: ClarityGrade | None = None
    error: str | None = None
    claims_removed: tuple[str, ...] = ()
    retirements_dropped: tuple[str, ...] = ()
    claim_count: int | None = None

    @property
    def fails(self) -> bool:
        """Whether the row is a finding: it could not import, a claim on
        it fails, a claim was removed without a retirement, or a
        retirement row was dropped."""
        return (self.error is not None or any(c.fails for c in self.claims)
                or bool(self.claims_removed) or bool(self.retirements_dropped))

    def to_dict(self) -> dict:
        """The row as the verdict document states it."""
        return {"key": self.key, "kind": self.kind, "base_key": self.base_key,
                "head_state": self.head_state, "reasons": list(self.reasons),
                "error": self.error, "claims": [c.to_dict() for c in self.claims],
                "clarity": self.clarity.to_dict() if self.clarity else None,
                "claims_removed": list(self.claims_removed),
                "retirements_dropped": list(self.retirements_dropped),
                "claim_count": self.claim_count,
                "fails": self.fails}


@dataclass(frozen=True)
class ScoreGrade:
    """Intent:
        One score on each side, whether it was compared and if not why,
        its grade and difference when compared, the floor the policy set
        for it, and whether the head is under that floor (None when no
        floor is set or the head did not measure the score).
    """
    name: str
    base: Score
    head: Score
    compared: bool
    why: str | None = None
    grade: str | None = None
    difference: float | None = None
    floor: float | None = None
    under_floor: bool | None = None

    def to_dict(self) -> dict:
        """The score's grade as the verdict document states it."""
        return {"base": self.base.to_dict(), "head": self.head.to_dict(),
                "compared": self.compared, "why": self.why, "grade": self.grade,
                "difference": self.difference, "floor": self.floor,
                "under_floor": self.under_floor}


@dataclass(frozen=True)
class GoalGrade:
    """Intent:
        The policy's goal for overall, overall on the head (None when not
        measured), its state there, the upper bound on it (`upper`: the
        value itself when measured, None when not measured), whether the
        head reached it, and why the reading is undecided when `reached`
        is None (`why`). Reached when overall, or its lower bound, meets
        the goal; not reached when the upper bound is below it; None
        when the goal lies within the bounds or overall was not
        measured.
    """
    goal: float
    overall: float | None
    reached: bool | None
    state: str = "measured"
    upper: float | None = None
    why: str | None = None

    def to_dict(self) -> dict:
        """The goal as the verdict document states it."""
        return {"goal": self.goal, "overall": self.overall, "state": self.state,
                "upper": self.upper, "reached": self.reached, "why": self.why}


@dataclass(frozen=True)
class Debt:
    """Intent:
        What does not block: falsified and unknown claims, open
        transitions, and claims that block on the head and did not block
        that way on the base, all on untouched functions and among the
        unchanged claims of functions whose claims changed; and claims on
        graded functions blocking the same way on the base (`carried`).
    """
    untouched_falsified: int = 0
    untouched_unknown: int = 0
    untouched_transitions: int = 0
    untouched_newly_blocking: int = 0
    carried: int = 0

    def to_dict(self) -> dict:
        """The debt as the verdict document states it."""
        return {"untouched_falsified": self.untouched_falsified,
                "untouched_unknown": self.untouched_unknown,
                "untouched_transitions": self.untouched_transitions,
                "untouched_newly_blocking": self.untouched_newly_blocking,
                "carried": self.carried}


@dataclass(frozen=True)
class OutsideScope:
    """Intent:
        A function outside the compared scope: its `key` and the side
        that had it (`base`, `head` or `both`).
    """
    key: str
    side: str

    def to_dict(self) -> dict:
        """The entry as the verdict document states it."""
        return {"key": self.key, "side": self.side}  # :draft


@dataclass(frozen=True)
class ImportGap:
    """Intent:
        A module in the compared scope one side could not import and the
        other could: its name, the `side` that could not (`base` or
        `head`), its error there, and the keys, sorted, the other side
        has under it and that side does not.
    """
    module: str
    side: str
    error: str
    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class LeftOut:
    """Intent:
        A module in the compared scope neither side could import: its
        name, the head's import error, and the base's when it differs
        (else None).
    """
    module: str
    head_error: str
    base_error: str | None = None

    def to_dict(self) -> dict:
        """The entry as the verdict document states it."""
        return {"module": self.module, "head_error": self.head_error,
                "base_error": self.base_error}  # :draft


@dataclass(frozen=True)
class Verdict:
    """Intent:
        The gate's verdict: `result` (`passes`, `fails` or `could not
        run`), the `exit` code (0, 1 or 2), the `reasons` it fails or
        could not run, a row per function the change touched (untouched
        functions are counted in `debt` only), each score's grade, the
        scores not compared, the scores whose base needs re-scoring under
        the head's definition (`rescore`), the goal when the policy set
        one, each function outside the compared scope (`outside_scope`),
        each module in it neither side could import (`left_out`), and,
        when the sides were measured over different targets, the number
        of function keys in the shared scope on each side (`compared`,
        `{"base": n, "head": m}`; None when the targets are the same).
    """
    result: str
    exit: int
    reasons: tuple[str, ...]
    functions: tuple[FunctionGrade, ...]
    scores: Mapping[str, ScoreGrade]
    not_compared: tuple[str, ...]
    goal: GoalGrade | None
    debt: Debt
    rescore: tuple[str, ...] = ()
    outside_scope: tuple[OutsideScope, ...] = ()
    left_out: tuple[LeftOut, ...] = ()
    compared: Mapping[str, int] | None = None

    def to_dict(self) -> dict:
        """The verdict as its JSON document."""
        return {"result": self.result, "exit": self.exit, "reasons": list(self.reasons),
                "functions": [f.to_dict() for f in self.functions],
                "scores": {k: v.to_dict() for k, v in self.scores.items()},
                "not_compared": list(self.not_compared),
                "rescore": {name: RESCORE for name in self.rescore},
                "goal": self.goal.to_dict() if self.goal else None,
                "debt": self.debt.to_dict(),
                "outside_scope": [o.to_dict() for o in self.outside_scope],  # :draft
                "left_out": [m.to_dict() for m in self.left_out],  # :draft
                "compared": dict(self.compared) if self.compared is not None
                else None}  # :draft


# --- classification ------------------------------------------------------


def _shown(value: Any) -> str:
    """Intent:
        A constant's value as its JSON text, the canonical form two
        values are compared by.
    """
    return json.dumps(thawed(value), sort_keys=True)


def _indexed(depends: tuple[Dependency, ...]) -> dict[tuple[str, str], str]:
    """Intent:
        Each dependency by `("constant", name)` or `("function", key)`,
        mapped to the constant's value as JSON text or the function's
        form.
    """
    out: dict[tuple[str, str], str] = {}
    for d in depends:
        if isinstance(d, ConstantDependency):
            out[("constant", d.name)] = _shown(d.value)
        else:
            out[("function", d.key)] = namespaced_form(d.form) or ""
    return out


def _named(dep: tuple[str, str]) -> str:
    """Intent:
        A dependency as plain words: `constant NAME` or the function key.
    """
    kind, name = dep
    return f"constant {name}" if kind == "constant" else name


def dependency_changes(base: FunctionRow, head: FunctionRow) -> tuple[str, ...]:
    """The dependencies that differ between a function's `base` and
    `head` rows, in plain words: those of the head in its order, then
    those only the base has."""
    was, now = _indexed(base.depends), _indexed(head.depends)
    out = []
    for dep, value in now.items():
        if dep not in was:
            out.append(f"now depends on {_named(dep)}")
        elif was[dep] != value:
            out.append(f"constant {dep[1]} changed from {was[dep]} to {value}"
                       if dep[0] == "constant" else f"{dep[1]} changed form")
    out += [f"no longer depends on {_named(dep)}" for dep in was if dep not in now]
    return tuple(out)


def _stated(row: FunctionRow) -> set[tuple[str, str]]:
    """Intent:
        A function's claims as `(name, statement)` pairs.
    """
    return {(c.name, c.statement) for c in row.claims}


def _retired(row: FunctionRow) -> set[tuple[str, str, bool]]:
    """Intent:
        A function's retirement rows as `(section, name, accepted)`.
    """
    return {(r.section, r.name, r.accepted) for r in row.retired}


def removals(base: FunctionRow, head: FunctionRow) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Intent:
        The claims `base` has and `head` neither has nor retires, and
        the retirement rows (`section:name`) `base` has and `head` does
        not, each sorted. A claim is retired on the head by an accepted
        retirement row of its name the base did not have.
    """
    had = {r.label for r in base.retired}
    newly_retired = {r.name for r in head.retired if r.accepted and r.label not in had}
    gone = {c.name for c in base.claims} - {c.name for c in head.claims} - newly_retired
    dropped = had - {r.label for r in head.retired}
    return tuple(sorted(gone)), tuple(sorted(dropped))


def _can_move_from(key: str, head: Measurement) -> bool:
    """Intent:
        Whether the base key `key` can be the source of a move: it lies
        under a target the head measured (`in_scope`).
    """
    return in_scope(key, head.population.targets)


def _alone_by_form(keys: set[str], rows: Mapping[str, FunctionRow]) -> dict[str, str]:
    """Intent:
        Each form exactly one of `keys` has, mapped to that key.
    """
    seen: dict[str, list[str]] = {}
    for key in keys:
        seen.setdefault(namespaced_form(rows[key].form) or "", []).append(key)
    return {form: found[0] for form, found in seen.items() if len(found) == 1}


def classify(base: Measurement, head: Measurement) -> dict[str, Change]:
    """Every function of `base` and `head` by key (a moved function by
    its head key) mapped to how the change touched it."""
    out: dict[str, Change] = {}
    for key in base.functions.keys() & head.functions.keys():
        was, now = base.functions[key], head.functions[key]
        if not same_form(was.form, now.form):
            out[key] = Change("edited")
        elif reasons := dependency_changes(was, now):
            out[key] = Change("affected", reasons=reasons)
        elif _stated(was) != _stated(now) or _retired(was) != _retired(now):
            out[key] = Change("claims changed")
        else:
            out[key] = Change("untouched")
    gone = set(base.functions) - set(head.functions)
    fresh = set(head.functions) - set(base.functions)
    from_ = _alone_by_form({k for k in gone if _can_move_from(k, head)}, base.functions)
    to = _alone_by_form(fresh, head.functions)
    for form in from_.keys() & to.keys():
        old, new = from_[form], to[form]
        out[new] = Change("moved", base_key=old,
                          reasons=dependency_changes(base.functions[old],
                                                     head.functions[new]))
        gone.discard(old)
        fresh.discard(new)
    for key in gone:
        out[key] = Change("removed")
    for key in fresh:
        out[key] = Change("new")
    return out


# --- scope ---------------------------------------------------------------


def shared(key: str, base: Measurement, head: Measurement) -> bool:
    """Intent:
        Whether `key` lies under some target of the base and some target
        of the head (`in_scope`), a side measured over the whole root
        covering every key.
    """
    return (in_scope(key, base.population.targets)
            and in_scope(key, head.population.targets))


def outside_scope(base: Measurement, head: Measurement) -> tuple[OutsideScope, ...]:
    """Intent:
        Each key of `base` or `head` outside the shared scope (`shared`),
        sorted, with the side that had it.
    """
    out = []
    for key in sorted(set(base.functions) | set(head.functions)):
        if shared(key, base, head):
            continue
        side = ("both" if key in base.functions and key in head.functions
                else "base" if key in base.functions else "head")
        out.append(OutsideScope(key, side))
    return tuple(out)


def _nested(a: str, b: str) -> bool:
    """Intent:
        Whether one of the dotted names `a` and `b` lies under the other
        or equals it; the empty name, the whole root, holds every name.
    """
    return (not a or not b or a == b or a.startswith(b + ".")
            or b.startswith(a + "."))


def _names(m: Measurement) -> tuple[str, ...]:
    """Intent:
        The targets of `m` as dotted names, `module:qualname` read as the
        dotted name; the whole root, the empty name, when it has none.
    """
    targets = m.population.targets
    return tuple(t.replace(":", ".") for t in targets) if targets else ("",)


def module_shared(module: str, base: Measurement, head: Measurement) -> bool:
    """Intent:
        Whether some key under `module` can lie in the shared scope: for
        some base target and some head target (`_names`), the module and
        the two targets lie each under or over the others.
    """
    return any(_nested(module, b) and _nested(module, h) and _nested(b, h)
               for b in _names(base) for h in _names(head))


def _overlap(base: Measurement, head: Measurement) -> bool:
    """Intent:
        Whether some base target and some head target (`_names`) lie one
        under the other or are the same, so the two scopes share some
        key.
    """
    return any(_nested(b, h) for b in _names(base) for h in _names(head))


def _outside_own(m: Measurement) -> tuple[str, ...]:
    """Intent:
        The keys of `m`'s function rows that do not lie under its own
        targets (`in_scope`), sorted.
    """
    return tuple(sorted(k for k in m.functions if not in_scope(k, m.population.targets)))


def _scoped(changes: Mapping[str, Change], base: Measurement, head: Measurement
           ) -> dict[str, Change]:
    """Intent:
        The entries of `changes` (`classify` of the whole populations)
        compare grades: a key in the shared scope (`shared`), and a move
        whose head key or base key is.
    """
    return {k: ch for k, ch in changes.items()
            if shared(k, base, head)
            or (ch.kind == "moved" and shared(ch.base_key or k, base, head))}


def _targets_words(targets: tuple[str, ...] | None) -> str:
    """Intent:
        A target set in plain words: its names, or the whole root.
    """
    return ", ".join(targets) if targets else "the whole root"  # :draft


def _scope_unlike(base: Measurement, head: Measurement) -> str | None:
    """Intent:
        How the targets the sides were measured over differ, in plain
        words; None when they are the same.
    """
    was, now = base.population.targets, head.population.targets
    if was == now:
        return None
    return (f"the base was measured over {_targets_words(was)} and the head "
            f"over {_targets_words(now)}")  # :draft


def within_scope(base: Measurement, head: Measurement,
                 changes: Mapping[str, Change] | None = None
                 ) -> tuple[Measurement, Measurement]:
    """Intent:
        `base` and `head` with only the functions in the shared scope
        (`shared`) and the two keys of each move in `changes`;
        everything else about each is as it was.
    """
    moves = [(ch.base_key or k, k) for k, ch in (changes or {}).items()
             if ch.kind == "moved"]

    def kept(m: Measurement, ends: set[str]) -> Measurement:
        return replace(m, functions={k: r for k, r in m.functions.items()
                                     if shared(k, base, head) or k in ends})
    return kept(base, {b for b, _ in moves}), kept(head, {h for _, h in moves})


# --- refusal -------------------------------------------------------------


def _failed(m: Measurement) -> Mapping[str, Any]:
    """Intent:
        The modules `m` lists under `could not import`, each to its
        error.
    """
    return m.population.excluded.get("could not import") or {}


def could_not_import(module: str, failed: Mapping[str, Any]) -> tuple[str, str] | None:
    """Intent:
        The module of `failed` that is `module` or the nearest package
        holding it, with its error; None when there is none.
    """
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        name = ".".join(parts[:end])
        if name in failed:
            return name, str(failed[name])
    return None


def _unimported(base: Measurement, head: Measurement
                ) -> list[tuple[str, tuple[str, str] | None, tuple[str, str] | None]]:
    """Intent:
        Each module either side lists under `could not import` that lies
        in the shared scope (`module_shared`), sorted, with what each
        side, base then head, could not import of it
        (`could_not_import`).
    """
    b_failed, h_failed = _failed(base), _failed(head)
    return [(module, could_not_import(module, b_failed), could_not_import(module, h_failed))
            for module in sorted(set(b_failed) | set(h_failed))
            if module_shared(module, base, head)]


def unenumerated(base: Measurement, head: Measurement) -> tuple[ImportGap, ...]:
    """Intent:
        Each module in the shared scope one side could not import and
        the other could (`_unimported`), with the keys in the shared
        scope the other side has under it and that side does not.
    """
    out = []
    for module, on_base, on_head in _unimported(base, head):
        if (on_base is None) == (on_head is None):
            continue
        if on_base is not None:
            side, error, had, lacks = "base", on_base[1], head, base
        else:
            assert on_head is not None
            side, error, had, lacks = "head", on_head[1], base, head
        keys = tuple(sorted(k for k in had.functions
                            if k.startswith(module + ".") and k not in lacks.functions
                            and shared(k, base, head)))
        out.append(ImportGap(module, side, error, keys))
    return tuple(out)


def left_out(base: Measurement, head: Measurement) -> tuple[LeftOut, ...]:
    """Intent:
        Each module in the shared scope neither side could import
        (`_unimported`), with the head's error and the base's when it
        differs.
    """
    out = []
    for module, on_base, on_head in _unimported(base, head):
        if on_base is None or on_head is None:
            continue
        out.append(LeftOut(module, on_head[1],
                           on_base[1] if on_base[1] != on_head[1] else None))
    return tuple(out)


def _gap(gap: ImportGap) -> str:
    """Intent:
        Why compare cannot run while the `gap.side` could not import
        `gap.module` and the other side could, naming the functions the
        other side has there, and what to do.
    """
    other = "head" if gap.side == "base" else "base"
    read = "new" if gap.side == "base" else "removed"
    so = (f"{', '.join(gap.keys)} cannot be read as {read}" if gap.keys
          else "the functions under it cannot be compared")
    then = ("fix the import on the head, then compare again" if gap.side == "head"
            else "compare against a base that imports it")
    return (f"the {gap.side} could not import {gap.module} ({gap.error}) and the "
            f"{other} did not fail on it, so {so}: {then}")  # :draft


def _not_current(key: str, row: FunctionRow) -> str:
    """Intent:
        Why the function `key` cannot be graded on the head, and what to
        run.
    """
    if row.verify_failed:
        return f"{key}: verify failed here: {row.verify_failed}"  # :draft
    why = f" ({', '.join(row.why)})" if row.why else ""
    return f"{key} is not current{why}: run mathema verify on the head, then compare again"


def _refused(reasons: list[str], functions: tuple[FunctionGrade, ...] = (),
             outside: tuple[OutsideScope, ...] = (),
             skipped: tuple[LeftOut, ...] = (),
             counted: Mapping[str, int] | None = None) -> Verdict:
    """Intent:
        The verdict `could not run`, exit 2, with its `reasons`, the rows
        `functions`, the functions outside the compared scope, the
        modules neither side could import and the count of keys in the
        shared scope on each side.
    """
    return Verdict("could not run", 2, tuple(reasons), functions, {}, (), None, Debt(),
                   outside_scope=outside, left_out=skipped, compared=counted)


# --- claims --------------------------------------------------------------


def _newly(state: Claim, then: Claim | None) -> tuple[str, Transition | None] | None:
    """Intent:
        How a claim blocking on the head is new against its state on the
        base, `then`: its grade and the transition the grade names. A
        transition the base did not carry names the grade, a failing one
        first; else a blocking meaning the base did not have does. None
        when the claim blocked the same way on the base. A refutation
        nothing reproduced is said after the grade.
    """
    seen = {t.move for t in then.transitions} if then else set()
    fresh = sorted((t for t in state.transitions if t.move not in seen),
                   key=lambda t: t.action != "fail")
    newly_failing = any(t.action == "fail" for t in fresh)
    new_meaning = state.meaning in BLOCKING and (then is None or then.meaning != state.meaning)
    if not (newly_failing or new_meaning):
        return None
    if fresh:
        t: Transition | None = fresh[0]
        grade = f"newly {fresh[0].kind} (was {fresh[0].frm}, now {fresh[0].to})"
    else:
        t = None
        grade = "new unknown" if state.meaning == "unknown" else f"newly {state.meaning}"
    if state.refutation == "not reproduced":
        grade += ", refutation not reproduced"
    return grade, t


def _claim_grades(claims: tuple[Claim, ...], before: Mapping[str, Claim]
                  ) -> tuple[tuple[ClaimGrade, ...], int]:
    """Intent:
        The `claims` the change made block against the base's claims by
        name (`before`), and how many block the same way as on the base.
    """
    grades, carried = [], 0
    for state in sorted(claims, key=lambda c: c.name):
        if not state.blocks:
            continue
        then = before.get(state.name)
        new = _newly(state, then)
        if new is None:
            carried += 1
            continue
        grades.append(ClaimGrade(state.name, then.meaning if then else None,
                                 state.meaning, new[0], transition=new[1],
                                 refutation=state.refutation))
    return tuple(grades), carried


def _by_name(row: FunctionRow | None) -> dict[str, Claim]:
    """Intent:
        A function's claims by name; empty for no function.
    """
    return {c.name: c for c in row.claims} if row else {}


# --- clarity -------------------------------------------------------------


def _clarity_value(row: FunctionRow | None) -> float | None:
    """Intent:
        A function's own clarity when measured, else None.
    """
    score = row.scores.get("clarity") if row else None
    return score.value if score is not None and score.measured else None


def _unmeasured_clarity(row: FunctionRow | None, side: str) -> str:
    """Intent:
        The grade of a function whose clarity `side` did not measure:
        stopped at the wall-clock cap, with the steps, when its reading
        did; else not measured.
    """
    from .measure import CAPPED_REASON
    score = row.scores.get("clarity") if row else None
    reason = (score.reason or "") if score is not None else ""
    if reason.startswith(CAPPED_REASON):
        return f"{CAPPED_REASON} on the {side}{reason[len(CAPPED_REASON):]}"  # :draft
    return f"not measured on the {side}"


def _clarity_grade(kind: str, base_row: FunctionRow | None, head_row: FunctionRow,
                   unlike: str | None) -> ClarityGrade | None:
    """Intent:
        The clarity grade of an edited or new function; None for any
        other kind. `unlike` says how clarity's definition or settings
        differ between the sides, None when they do not.
    """
    head = _clarity_value(head_row)
    if kind == "new":
        return ClarityGrade(None, head, None,
                            "new function" if head is not None else "not measured on the head")
    if kind != "edited":
        return None
    base = _clarity_value(base_row)
    if unlike is not None:
        return ClarityGrade(base, head, None, f"{unlike}, not compared")
    if head is None:
        return ClarityGrade(base, None, None, _unmeasured_clarity(head_row, "head"))
    if base is None:
        return ClarityGrade(None, head, None, _unmeasured_clarity(base_row, "base"))
    grade = "lower" if head < base else "same" if head == base else "higher"
    return ClarityGrade(base, head, head - base, grade)


# --- scores --------------------------------------------------------------


def _unlike(name: str, base: Measurement, head: Measurement) -> str | None:
    """Intent:
        How the definition version or settings of the score `name`
        differ between the sides, or for clarity the budget its reading
        ran under (`Identity.budget`), in plain words; None when they do
        not.
    """
    was = base.identity.definitions.get(name)
    now = head.identity.definitions.get(name)
    if was is None or now is None:
        return "no definition version recorded"
    if was != now:
        return f"definition changed ({was} on the base, {now} on the head)"
    s_was, s_now = base.identity.settings_of(name), head.identity.settings_of(name)
    if s_was != s_now:
        return f"settings changed ({s_was.said()} on the base, {s_now.said()} on the head)"
    b_was, b_now = base.identity.budget, head.identity.budget
    if name == "clarity" and b_was != b_now:
        return (f"budget changed ({_budget_words(b_was)} on the base, "
                f"{_budget_words(b_now)} on the head)")  # :draft
    return None


def _budget_words(budget) -> str:
    """Intent:
        A recorded clarity budget in plain words, `none recorded` when
        there is none.
    """
    if budget is None:
        return "none recorded"
    return ", ".join(f"{k} {v}" for k, v in sorted(dict(budget).items()))


def _absent(side: str) -> Score:
    """Intent:
        The score a measurement that lacks one is read as.
    """
    return Score(None, "not measured", f"not in the {side} measurement")


def _unmeasured(score: Score, side: str) -> str:
    """Intent:
        Why a score is not measured on `side`, in plain words.
    """
    if score.state == "not current":
        return f"not current on the {side}"
    if score.state == "at least":
        return f"only a lower bound on the {side}: {score.reason}"
    return f"not measured on the {side}: {score.reason}"


def _score_grade(name: str, base: Measurement, head: Measurement, policy: Policy,
                 changed_inputs: tuple[str, ...]) -> ScoreGrade:
    """Intent:
        The grade of the score `name`: compared or not and why, and the
        head against the policy's floor. Not compared when the sides
        were measured over different targets (`_scope_unlike`).
    """
    was = base.scores.get(name) or _absent("base")
    now = head.scores.get(name) or _absent("head")
    why: str | None
    if (scope := _scope_unlike(base, head)) is not None:
        why = scope
    elif name == "overall":
        why = (f"an input's definition or settings changed: {', '.join(changed_inputs)}"
               if changed_inputs else None)
    else:
        why = _unlike(name, base, head)
    if why is None and not was.measured:
        why = _unmeasured(was, "base")
    if why is None and not now.measured:
        why = _unmeasured(now, "head")
    grade = difference = None
    if why is None and was.value is not None and now.value is not None:
        difference = now.value - was.value
        grade = ("lower" if now.value < was.value
                 else "same" if now.value == was.value else "higher")
    floor = policy.floors.get(name)
    under = (now.value < floor
             if floor is not None and now.measured and now.value is not None else None)
    return ScoreGrade(name, was, now, why is None, why, grade, difference, floor, under)


def _upper(head: Measurement) -> float:
    """Intent:
        The upper bound on the head's overall when it is only a lower
        bound: overall of its inputs with each input that is only a
        lower bound at 1; 1 when an input has no value.
    """
    from .overall import area
    values = []
    for name in INPUTS:
        score = head.scores.get(name)
        if score is None or score.value is None:
            return 1.0
        values.append(1.0 if score.state == "at least" else score.value)
    return area(*values)


def _goal_grade(goal: float, head: Measurement) -> GoalGrade:
    """Intent:
        The head's overall against `goal`, read on the interval from its
        value to its upper bound (`_upper`) when it is only a lower
        bound.
    """
    score = head.scores.get("overall") or _absent("head")
    if score.value is None:
        return GoalGrade(goal, None, None, score.state,
                         why=f"overall is {score.state} on the head")  # :draft
    upper = score.value if score.measured else max(score.value, _upper(head))
    if score.value >= goal:
        return GoalGrade(goal, score.value, True, score.state, upper)
    if upper < goal:
        return GoalGrade(goal, score.value, False, score.state, upper)
    return GoalGrade(goal, score.value, None, score.state, upper,
                     f"undecided: overall is at least {score.value:.4g} and at most "
                     f"{upper:.4g}, and the goal {goal:g} lies between")  # :draft


# --- the verdict ---------------------------------------------------------


def compare(base: Measurement, head: Measurement, policy: Policy, *,
            base_tree: str) -> Verdict:
    """The gate's verdict on the change from `base` to `head` under
    `policy`, where `base_tree` is the tree digest of the base asked
    for; see the module notes for every rule."""
    if base.identity.tree != base_tree:
        return _refused([f"the base measurement is of tree {base.identity.tree}, "
                         f"not of the base asked for, tree {base_tree}"])
    stray = [f"the {side} measurement holds {', '.join(keys)}, not under its own "
             f"targets ({_targets_words(m.population.targets)})"  # :draft
             for side, m in (("base", base), ("head", head))
             if (keys := _outside_own(m))]
    if stray:
        return _refused(stray)
    if not _overlap(base, head):
        return _refused([f"{_scope_unlike(base, head)}, which have no target in "
                         f"common: measure both over targets that overlap, then "
                         f"compare again"])  # :draft
    changes = _scoped(classify(base, head), base, head)
    paired = {end for k, ch in changes.items() if ch.kind == "moved"
              for end in (k, ch.base_key or k)}
    outside = tuple(o for o in outside_scope(base, head) if o.key not in paired)
    gaps = unenumerated(base, head)
    skipped = left_out(base, head)
    unlisted = {k for gap in gaps for k in gap.keys}
    base, head = within_scope(base, head, changes)
    counted = ({"base": len(base.functions), "head": len(head.functions)}
               if _scope_unlike(base, head) is not None else None)
    refusals = [_gap(gap) for gap in gaps] + [_not_current(key, head.functions[key])
                for key, ch in sorted(changes.items())
                if ch.kind in GRADED and (head.functions[key].state == "not current"
                                          or head.functions[key].verify_failed)]
    if refusals:
        rows = tuple(FunctionGrade(key, ch.kind, ch.base_key,
                                   head.functions[key].state if key in head.functions
                                   else None, ch.reasons)
                     for key, ch in sorted(changes.items())
                     if ch.kind != "untouched" and key not in unlisted)
        return _refused(refusals, rows, outside, skipped, counted)

    clarity_unlike = _unlike("clarity", base, head)
    if clarity_unlike and clarity_unlike.startswith("definition"):
        clarity_unlike = "definition changed"
    elif clarity_unlike and clarity_unlike.startswith("settings"):
        clarity_unlike = "settings changed"
    rows_out: list[FunctionGrade] = []
    carried = 0
    falsified = unknown = transitions = newly_blocking = 0

    def as_debt(claims: tuple[Claim, ...], before: Mapping[str, Claim]) -> None:
        nonlocal falsified, unknown, transitions, newly_blocking
        for state in claims:
            falsified += state.meaning == "falsified"
            unknown += state.meaning == "unknown"
            transitions += len(state.transitions)
        newly_blocking += len(_claim_grades(claims, before)[0])

    for key, ch in sorted(changes.items()):
        if ch.kind == "removed":
            rows_out.append(FunctionGrade(key, "removed", None, None,
                                          claim_count=len(base.functions[key].claims)))
            continue
        now = head.functions[key]
        was = None if ch.kind == "new" else base.functions[ch.base_key or key]
        before = _by_name(was)
        if ch.kind == "untouched":
            as_debt(now.claims, before)
            continue
        notes = ch.reasons
        if now.state in ("unrecorded", "unresolvable"):
            notes += (f"{now.state}: {now.reason}" if now.reason else now.state,)
        if now.state == "could not import":
            rows_out.append(FunctionGrade(key, ch.kind, ch.base_key, now.state, notes,
                                          error=now.reason or "no error recorded"))
            continue
        removed, dropped = removals(was, now) if was is not None else ((), ())
        graded = now.claims
        if ch.kind == "claims changed" and was is not None:
            kept = _stated(was)
            graded = tuple(c for c in now.claims if (c.name, c.statement) not in kept)
            as_debt(tuple(c for c in now.claims if (c.name, c.statement) in kept), before)
            before = {}
        claims, same = _claim_grades(graded, before)
        carried += same
        rows_out.append(FunctionGrade(key, ch.kind, ch.base_key, now.state, notes, claims,
                                      _clarity_grade(ch.kind, was, now, clarity_unlike),
                                      claims_removed=removed, retirements_dropped=dropped))

    unlike = {n: _unlike(n, base, head) for n in INPUTS}
    changed_inputs = tuple(n for n in INPUTS if unlike[n] is not None)
    scores = {name: _score_grade(name, base, head, policy, changed_inputs)
              for name in SCORES}
    goal = _goal_grade(policy.goal, head) if policy.goal is not None else None
    rescore = tuple(n for n in INPUTS
                    if unlike[n] is not None and unlike[n] != "no definition version recorded")

    reasons: list[str] = []
    for r in rows_out:
        if r.error is not None:
            reasons.append(f"{r.key} could not import: {r.error}")
        reasons += [f"{r.key}: claim {c.name} {c.grade}" for c in r.claims if c.fails]
        reasons += [f"{r.key}: claim {name} removed without a retirement"  # :draft
                    for name in r.claims_removed]
        reasons += [f"{r.key}: retirement row {label} dropped"  # :draft
                    for label in r.retirements_dropped]
    fails = bool(reasons)
    return Verdict("fails" if fails else "passes", 1 if fails else 0, tuple(reasons),
                   tuple(rows_out), scores,
                   tuple(n for n in SCORES if not scores[n].compared), goal,
                   Debt(falsified, unknown, transitions, newly_blocking, carried),
                   rescore, outside, skipped, counted)
