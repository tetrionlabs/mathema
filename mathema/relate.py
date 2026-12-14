# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Relations between two languages of JSON values, `A subset B`,
`A not subset B`, `A disjoint B`, `A = B` and `A != B`, decided from
the terms the languages state and held to each language's own
membership.

Draft: every public name here is provisional.

A `Question` relates two definitions. A definition is a record-language
definition (`mathema.record_term`), a regular-language definition
(`mathema.regular`, read as the language of the texts it holds), or a
declined term, `{"kind": "term_declined", "of": ..., "reason": ...}`,
which names why its language states none. `decide` answers a question
given each side's membership (`Side`): the language's `contains`, the
values its sampler drew, and every member when the language lists them.
`relate` asks it of two languages (`mathema.languages.Language`), each
stating its term under the key `term` of its persisted form, or a
declined one under `term_declined`.

The verdicts:

- A relation is broken by a value: for `subset`, one in A and outside
  B; for `disjoint`, one in both; for `=`, one in either and outside
  the other. `not subset` and `!=` hold exactly when `subset` and `=`
  are broken. A value counts as breaking only when both languages' own
  `contains` place it so; it is then the witness, and the relation is
  `falsified` (`proven` for `not subset` and `!=`).
- A universal relation (`subset`, `disjoint`, `=`) is `proven` (`not
  subset` and `!=` `falsified`) when the solver finds no value
  breaking it between the terms' bounds, and every check of the terms
  against the languages agrees: each value drawn from a language lies
  inside its term's `at_least`, and outside its `at_most` when it is no
  member; each value the solver draws from a term's `at_most`, one for
  each kind at each place of the question and one for each length its
  text nodes bound, is a member, and each it draws from outside its
  `at_least` is not; and no value drawn from either language or either
  term breaks the relation. A language that lists every member has every
  member checked. Any disagreement leaves the relation `unknown`, naming
  it. The assumptions a proof rests on are listed with it.
- Otherwise the relation is `unknown`, with the reason: a declined
  term (its own reason), a term the format refuses, a term this version
  has no membership for, bounds that leave the relation open, no
  solver, a spent budget or the backstop.

Texts are read by a text reading (`TEXT_READINGS`). `PYTHON`, the
default, reads a text as Python's decoded string: a surrogate pair
escape is the one character it encodes, so no text holds a high
surrogate followed by a low one, and a length is counted in code
points, as `re` counts it. A value holding such a pair is no value
under this reading, so it is never a witness; a relation that only
such values break is `unknown`.

The solver's work is bounded by a `budget` in z3's resource units (its
`rlimit` count), spent across the whole decision, so a question stops
at the same point on every machine. A wall-clock backstop, by default
the extensive proof cap, applies on top: a decision it stops is
`unknown` with a reason naming the backstop, and a `RuntimeWarning`
reports it, since where it stops depends on the machine. Each decision
builds its formulas in its own z3 context. The `z3` dependency is the
optional `mathema[smt]` extra; with no solver, a value drawn from a
language can still falsify a relation, and nothing is proven.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import record_term, regular
from .domain_relations import (GUARD_DRAWS, GUARD_ENUMERATED, Decision, _said,
                               corroboration_record)

WORDS = ("subset", "not subset", "disjoint", "=", "!=")  # :draft
_UNIVERSAL = {"subset": "subset", "not subset": "subset", "disjoint": "disjoint",
              "=": "=", "!=": "="}
#: the kind of a declined term
DECLINED = "term_declined"  # :draft
#: the route a decision made here carries
ROUTE = "relate"  # :draft

#: the default text reading: Python's decoded strings
PYTHON = "python"  # :draft


@dataclass(frozen=True)
class TextReading:  # :draft
    """How a text reading reads the texts of a question: its `name`,
    whether a text may hold a high surrogate followed by a low one
    (`pairs`), the unit a length is counted in, and the statement a
    verdict under it assumes."""
    name: str
    pairs: bool
    length_unit: str
    statement: str


#: every text reading built, by name
TEXT_READINGS = {  # :draft
    PYTHON: TextReading(PYTHON, False, "code point",
                        "a text is Python's decoded string: a surrogate pair escape is the "
                        "character it encodes, and a length counts code points"),
}

#: the resource units a decision may spend by default
DEFAULT_BUDGET = 400_000  # :draft

NO_Z3 = "z3 is not installed (the mathema[smt] extra)"  # :draft
ONLY_PAIRS = ("every value the terms say breaks the relation holds a surrogate pair, which "
              "the Python text reading does not hold as a text")  # :draft


@dataclass(frozen=True)
class Question:  # :draft
    """`left <word> right` between two definitions, texts read by the
    reading named `text`."""
    word: str
    left: dict
    right: dict
    text: str = PYTHON


@dataclass(frozen=True)
class Side:  # :draft
    """One side's own membership: its `name` as a verdict states it,
    `contains`, the values its sampler drew (`draws`, members or not,
    with the `seed` they were drawn with), and every member when the
    language lists them (`members`, else None)."""
    name: str
    contains: Callable
    draws: tuple = ()
    members: "tuple | None" = None
    seed: "int | None" = None

    def holds(self, value) -> bool:
        try:
            return bool(self.contains(value))
        except Exception:
            return False


class _Unknown(Exception):
    """A decision that stops here, `unknown` with the reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---- values -----------------------------------------------------------

def _holds_pair(text: str) -> bool:
    return any("\ud800" <= a <= "\udbff" and "\udc00" <= b <= "\udfff"
               for a, b in zip(text, text[1:]))


def is_value(value, text: str = PYTHON) -> bool:  # :draft
    """Whether `value` is a JSON value under the text reading `text`:
    null, a truth value, a finite number, a text, a list of values, or a
    map from texts to values, every text as the reading holds it."""
    reading = TEXT_READINGS[text]
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return reading.pairs or not _holds_pair(value)
    if isinstance(value, list):
        return all(is_value(v, text) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and is_value(k, text) and is_value(v, text)
                   for k, v in value.items())
    return False


# ---- reading a definition --------------------------------------------

def _as_record_definition(definition: dict) -> dict:
    """A regular-language definition as the record-language definition
    of the texts it holds; a record-language definition as it is.

    Raises:
        regular.InvalidTerm: the definition is of neither kind, or not of
            its schema.
    """
    if isinstance(definition, dict) and definition.get("kind") == regular.KIND:
        at_most, at_least = regular.bounds(definition)
        if definition.get("exact") is True:
            return {"kind": record_term.KIND, "version": record_term.VERSION, "exact": True,
                    "language": {"op": "text", "language": at_most}}
        return {"kind": record_term.KIND, "version": record_term.VERSION, "exact": False,
                "at_most": {"op": "text", "language": at_most},
                "at_least": {"op": "text", "language": at_least}}
    if isinstance(definition, dict) and definition.get("kind") == record_term.KIND:
        return definition
    raise regular.InvalidTerm(
        f"a definition is a {record_term.KIND} or {regular.KIND} one, or {DECLINED}")


def _term_hash(definition: dict) -> str:
    if definition.get("kind") == regular.KIND:
        return regular.term_hash(definition)
    return record_term.term_hash(definition)


def _read(definition, name: str) -> tuple:
    """`(record definition, (at_most, at_least) membership documents,
    hash)` of one side.

    Raises:
        _Unknown: the term is declined, refused by its format, or has no
            membership in this version.
    """
    from .koine import record_membership
    if isinstance(definition, dict) and definition.get("kind") == DECLINED:
        of = definition.get("of")
        said = f" ({of})" if of else ""
        raise _Unknown(f"{name} declines to state a term{said}: {definition.get('reason')}")
    try:
        record = _as_record_definition(definition)
        documents = record_membership.membership_documents(record)
        return record, documents, _term_hash(definition)
    except record_membership.Declined as e:
        raise _Unknown(f"the term of {name} has no membership in this version: {e}") from None
    except (regular.InvalidTerm, TypeError, ValueError, RecursionError) as e:
        raise _Unknown(f"the term of {name} is refused: {e}") from None


def _repeat_lengths(node, into: set) -> None:
    """The lengths the bounded repeats of a node's regular languages
    name: each repeat's least count, and its greatest and one past it
    when it has one, collected into `into`."""
    if isinstance(node, dict):
        if node.get("op") == "repeat":
            into.add(node["min"])
            if node["max"] is not None:
                into.update((node["max"], node["max"] + 1))
        for value in node.values():
            _repeat_lengths(value, into)
    elif isinstance(node, list):
        for value in node:
            _repeat_lengths(value, into)


# ---- the solver -------------------------------------------------------

class _Solving:
    """One decision's solver: its context, the formulas every value
    meets, and the budget and backstop every check is bounded by."""

    def __init__(self, z3, ctx, reading, base: list, budget: int, backstop: float) -> None:
        self.z3, self.ctx, self.reading = z3, ctx, reading
        self.budget, self.backstop = budget, backstop
        self.spent = 0
        self.started = time.monotonic()
        self.solver = z3.Solver(ctx=ctx)
        self.solver.add(*base)

    def _count(self) -> int:
        try:
            return int(self.solver.statistics().get_key_value("rlimit count"))
        except Exception:
            return self.spent

    def check(self, *constraints) -> "object | None":
        """The model of a value meeting `constraints` beside the base
        formulas, or None when no value does.

        Raises:
            _Unknown: the budget or the backstop stops the check, or the
                solver gives no answer.
        """
        z3 = self.z3
        left = self.backstop - (time.monotonic() - self.started)
        if left <= 0:
            self._backstop_fired()
        if self.spent >= self.budget:
            raise _Unknown(self._spent())
        before = self._count()
        self.solver.push()
        try:
            self.solver.add(*constraints)
            self.solver.set("rlimit", int(self.budget - self.spent))
            self.solver.set("timeout", max(1, int(left * 1000)))
            interrupted = threading.Event()

            def interrupt() -> None:
                interrupted.set()
                self.ctx.interrupt()
            watchdog = threading.Timer(left + 1.0, interrupt)
            watchdog.daemon = True
            watchdog.start()
            try:
                outcome = self.solver.check()
            finally:
                watchdog.cancel()
            self.spent += max(0, self._count() - before)
            if outcome == z3.sat:
                return self.solver.model()
            if outcome == z3.unsat:
                return None
            why = self.solver.reason_unknown()
            elapsed = time.monotonic() - self.started
            if interrupted.is_set() or why == "timeout" or elapsed >= self.backstop:
                self._backstop_fired()
            # z3 reports a spent resource limit as a cancellation
            if self.spent >= self.budget or "resource limit" in why or why == "canceled":
                raise _Unknown(self._spent())
            raise _Unknown(f"the solver gave no answer ({why})")
        finally:
            self.solver.pop()

    def value(self, model):
        """The JSON value a model gives the question's variables.

        Raises:
            _Unknown: the solver's value cannot be read back.
        """
        try:
            return self.reading.read(model)
        except regular.InvalidTerm as e:
            raise _Unknown(f"the solver's value could not be read back: {e}") from None

    def _spent(self) -> str:
        return (f"the solver spent its budget of {self.budget} resource units before it "
                f"answered")

    def _backstop_fired(self):
        import warnings
        warnings.warn(f"mathema.relate: the wall-clock backstop of {self.backstop} s stopped "
                      f"the solver after {self.spent} of a budget of {self.budget} resource "
                      f"units; the budget is too large for the backstop, or the solver did not "
                      f"keep to it", RuntimeWarning, stacklevel=4)
        raise _Unknown(f"the wall-clock backstop of {self.backstop} s stopped the solver before "
                       f"it answered; where it stops depends on the machine")


def _places(reading) -> list:
    """Every place of the question as `(place, conditions)`: the value
    itself, and the value under each key a term names, each with the
    conditions under which it is a value (its map is a map and holds
    the key)."""
    out: list = []

    def walk(place, conditions):
        out.append((place, conditions))
        for _, (is_set, inner) in sorted(place.keys.items()):
            walk(inner, [*conditions, place.is_("kind::dict"), is_set])
    walk(reading.root, [])
    return out


# ---- deciding ---------------------------------------------------------

def _breaks(universal: str, left: Side, right: Side, value) -> bool:
    a, b = left.holds(value), right.holds(value)
    if universal == "subset":
        return a and not b
    if universal == "disjoint":
        return a and b
    return a != b


def _witness(universal: str, left: Side, right: Side, value) -> dict:
    a = left.holds(value)
    if universal == "disjoint":
        inside, outside = [left.name, right.name], []
    elif a:
        inside, outside = [left.name], [right.name]
    else:
        inside, outside = [right.name], [left.name]
    return {"value": repr(value), "member": value, "in": inside, "not in": outside,
            "executed": True}


def _nothing_breaks(word: str, left: str, right: str) -> str:
    return {"subset": f"no member of {left} is outside {right}",
            "not subset": f"every member of {left} is in {right}",
            "=": f"{left} and {right} hold the same members",
            "!=": f"{left} and {right} hold the same members",
            "disjoint": f"{left} and {right} share no member"}[word]


def _questions(universal: str, left: tuple, right: tuple) -> list:
    """The questions whose values break `universal`, each `(widest,
    narrowest)`, a question `(inside, outside)` over the `(at_most,
    at_least)` documents of each side: no value of the widest is a proof
    for every language between the bounds, and a value of the narrowest
    breaks the relation for every one of them."""
    (a_most, a_least), (b_most, b_least) = left, right
    if universal == "disjoint":
        return [(([a_least, b_least], []), ([a_most, b_most], []))]
    forward = (([a_least], [b_most]), ([a_most], [b_least]))
    if universal == "subset":
        return [forward]
    return [forward, (([b_least], [a_most]), ([b_most], [a_least]))]


class _Decision:
    """The state of one decision while it is made."""

    def __init__(self, question: Question, left: Side, right: Side, budget: int,
                 backstop: float) -> None:
        self.q, self.left, self.right = question, left, right
        self.universal = _UNIVERSAL[question.word]
        self.budget, self.backstop = budget, backstop
        self.reading = TEXT_READINGS[question.text]
        self.solving: "_Solving | None" = None
        self.hashes: dict = {}
        self.read: dict = {}

    def decision(self, verdict: str, reason: str, witness=None, assumptions=None) -> Decision:
        spent = self.solving.spent if self.solving is not None else 0
        record = {"unit": "z3 resource units", "budget": self.budget, "spent": spent,
                  "backstop seconds": self.backstop}
        return Decision(verdict, reason, witness, ROUTE, dict(self.hashes) or None,
                        assumptions, None, record)

    def broken(self, witness: dict) -> Decision:
        holds, breaks = self._verdicts()
        return self.decision(breaks, _said(witness), witness)

    def _verdicts(self) -> tuple:
        return (("proven", "falsified") if self.q.word == self.universal
                else ("falsified", "proven"))

    def value_breaking(self, values) -> "dict | None":
        for value in values:
            if is_value(value, self.q.text) and _breaks(self.universal, self.left, self.right,
                                                        value):
                return _witness(self.universal, self.left, self.right, value)
        return None

    def drawn(self) -> list:
        return [*self.left.draws, *(self.left.members or ()), *self.right.draws,
                *(self.right.members or ())]


def _membership_of(document, value) -> "bool | None":
    from .koine import solver_question
    return solver_question._outcome(document, value)


def _check_side(d: _Decision, side: Side, documents: tuple, truths: dict, places: list,
                lengths: list, found: list) -> "tuple[str | None, dict]":
    """Intent:
        Hold one side's term to its language: every value drawn from the
        language lies between the term's bounds, and the solver's values
        of the term's `at_most` are members and of outside its
        `at_least` are not. Returns `(disagreement or None, counts)`;
        each value the solver gives is put in `found`.

    Raises:
        _Unknown: the solver stops.
    """
    z3 = d.solving.z3 if d.solving is not None else None
    most, least = documents
    compared = skipped = 0
    for value in [*side.draws, *(side.members or ())]:
        if not is_value(value, d.q.text):
            skipped += 1
            continue
        member = side.holds(value)
        in_most, in_least = _membership_of(most, value), _membership_of(least, value)
        if in_most is None or in_least is None:
            skipped += 1
            continue
        compared += 1
        if member and not in_least:
            return (f"{value!r} is a member of {side.name} and outside its term", {})
        if not member and in_most:
            return (f"{value!r} is in the term of {side.name} and is not a member", {})
    term_draws = 0
    if d.solving is not None and z3 is not None:
        wanted = [(truths[id(most)], True), (truths[id(least)], False)]
        for truth, inside in wanted:
            said = truth.formula if inside else z3.Not(truth.formula)
            for place, conditions in places:
                shapes = [[place.is_(kind)] for kind in _kinds()]
                shapes += [[place.is_("kind::string"), z3.Length(place.text) == n]
                           for n in lengths]
                for shape in shapes:
                    model = d.solving.check(truth.defined, said, *conditions, *shape)
                    if model is None:
                        continue
                    value = d.solving.value(model)
                    term_draws += 1
                    found.append(value)
                    if not is_value(value, d.q.text):
                        continue
                    if _membership_of(most if inside else least, value) is not inside:
                        continue
                    if side.holds(value) is not inside:
                        where = "in the term" if inside else "outside the term"
                        held = "is not a member" if inside else "is a member"
                        return (f"{value!r} is {where} of {side.name} and {held}", {})
    return None, {"compared": compared, "skipped": skipped, "term draws": term_draws}


def _kinds() -> tuple:
    from .koine import solver_question
    return solver_question._KINDS


def _assumption(d: _Decision, side: Side, record: dict, documents, counts: dict) -> dict:
    name = side.name
    statement = f"{name} == its stated term"  # :draft
    entry: dict = {"language": name, "statement": statement, "status": "assumed",
             "artefact": {"term": d.hashes.get(name), "seed": side.seed,
                          "values drawn": len(side.draws),
                          "every member checked": side.members is not None,
                          "term draws": counts.get("term draws", 0)}}
    nodes = [record_term.canonical_text(record)]
    entry = {**entry, "axiom": {"statement": statement, "id": "ax-" + hashlib.sha256(
        "\n".join([statement, *nodes]).encode("utf-8", "surrogatepass")).hexdigest()[:16]}}
    entry["corroboration"] = corroboration_record(  # :draft
        counts.get("compared", 0), counts.get("skipped", 0), side.seed, draws=len(side.draws),
        **{"draws cap": GUARD_DRAWS, "enumerated cap": GUARD_ENUMERATED})  # :draft
    return entry


def decide(question: Question, left: Side, right: Side, *,  # :draft
           budget: "int | None" = None, backstop_seconds: "float | None" = None) -> Decision:
    """Intent:
        Decide `question` as the module states, each side's term held to
        `left` and `right`, the solver's work bounded by `budget`
        resource units (`DEFAULT_BUDGET` when None) and the wall clock
        by `backstop_seconds` (the extensive proof cap when None). Never
        raises for a side's term: a declined or refused term, or one with
        no membership in this version, is `unknown` with the reason.

    Raises:
        ValueError: the word is not one of `WORDS`.
    """
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS
    if question.word not in WORDS:
        raise ValueError(f"a relation word is one of {', '.join(WORDS)}, not "
                         f"{question.word!r}")
    budget = DEFAULT_BUDGET if budget is None else int(budget)
    backstop = float(EXTENSIVE_TIMEOUT_SECONDS if backstop_seconds is None else backstop_seconds)
    if question.text not in TEXT_READINGS:
        return Decision("unknown", f"the text reading {question.text!r} is not built; the "
                                   f"readings are {', '.join(TEXT_READINGS)}", route=ROUTE)
    d = _Decision(question, left, right, budget, backstop)
    try:
        return _decide(d)
    except _Unknown as e:
        return d.decision("unknown", e.reason)


def _decide(d: _Decision) -> Decision:
    sides = ((d.q.left, d.left), (d.q.right, d.right))
    read = []
    for definition, side in sides:
        record, documents, digest = _read(definition, side.name)
        d.hashes[side.name] = digest
        read.append((record, documents))
    # a value drawn from a language breaks the relation with no solver
    witness = d.value_breaking(d.drawn())
    if witness is not None:
        return d.broken(witness)
    try:
        import z3
    except ImportError:
        raise _Unknown(NO_Z3) from None
    from .koine import solver_question
    documents = [doc for _, pair in read for doc in pair]
    unique = list({id(doc): doc for doc in documents}.values())
    ctx = z3.Context()
    try:
        reading = solver_question._Reading(z3, unique, ctx=ctx)
    except (solver_question.NoReading, regular.InvalidTerm) as e:
        raise _Unknown(f"a term has no solver reading: {e}") from None
    truths = {id(doc): truth for doc, truth in zip(unique, reading.truths)}
    base = reading.shape()
    pair_free = None if d.reading.pairs else reading.no_pair()
    d.solving = _Solving(z3, ctx, reading, base, d.budget, d.backstop)
    holds, breaks = d._verdicts()
    found: list = []
    open_reason = ""
    proof = True

    def asked(question):
        """A value breaking the relation by the question's documents, or
        a point where one of them has no value."""
        inside, outside = question
        docs = [*inside, *outside]
        valueless = z3.Or(*[z3.Not(truths[id(doc)].defined) for doc in docs])
        breaking = z3.And(*[truths[id(doc)].formula for doc in inside],
                          *[z3.Not(truths[id(doc)].formula) for doc in outside])
        return z3.Or(valueless, breaking), docs

    def solved(question, *rules):
        formula, docs = asked(question)
        model = d.solving.check(*rules, formula)
        if model is None:
            return None
        value = d.solving.value(model)
        if any(not z3.is_true(model.eval(truths[id(doc)].defined, model_completion=True))
               for doc in docs):
            raise _Unknown(f"a term has no value at {value!r}, so it is neither true nor "
                           f"false there")
        return value
    pair_rule = [pair_free] if pair_free is not None else []
    for widest, narrowest in _questions(d.universal, read[0][1], read[1][1]):
        value = solved(widest, *pair_rule)
        if value is None:
            if pair_free is not None and solved(widest) is not None:
                proof, open_reason = False, open_reason or ONLY_PAIRS
            continue
        proof = False
        found.append(value)
        candidate = d.value_breaking([value])
        if candidate is None and narrowest != widest:
            value = solved(narrowest, *pair_rule)
            if value is not None:
                found.append(value)
                candidate = d.value_breaking([value])
            else:
                open_reason = open_reason or ("the bounds of a term that is not exact leave "
                                              "the relation open")
        if candidate is not None:
            return d.broken(candidate)
        open_reason = open_reason or (f"the solver's value {value!r} breaks the relation by "
                                      f"the terms and not by the languages' own membership")
    # every term is held to its language, and every value the solver
    # draws from the terms is tried as a breaking value
    places = _places(reading)
    lengths_found: set = {0}
    for record, _ in read:
        _repeat_lengths(record, lengths_found)
    lengths = sorted(lengths_found)
    assumptions = []
    disagreement = None
    for (record, documents), (_, side) in zip(read, sides):
        why, counts = _check_side(d, side, documents, truths, places, lengths, found)
        if why is not None:
            disagreement = disagreement or why
            continue
        assumptions.append(_assumption(d, side, record, documents, counts))
    witness = d.value_breaking(found)
    if witness is not None:
        return d.broken(witness)
    if disagreement is not None:
        return d.decision("unknown", f"{disagreement}, so the terms decide nothing here")
    if not proof:
        return d.decision("unknown", open_reason)
    # a proof is tried against members drawn from each language it is
    # about: A for a subset, both for a disjointness or an equality
    quantified = [d.left] if d.universal == "subset" else [d.left, d.right]
    for side in quantified:
        if not any(is_value(v, d.q.text) and side.holds(v)
                   for v in [*side.draws, *(side.members or ())]):
            return d.decision("unknown", f"no member of {side.name} was drawn to try the "
                                         f"terms' answer against, so it is not confirmed")
    reason = _nothing_breaks(d.q.word, d.left.name, d.right.name)
    return d.decision(holds, reason, None, assumptions)


# ---- languages --------------------------------------------------------

def side_of(language, name: "str | None" = None) -> tuple:  # :draft
    """Intent:
        `(definition or None, Side)` of a language: the term its
        persisted form states under `term` (or the declined term under
        `term_declined`, as a definition of kind `term_declined`), and
        its membership, with `GUARD_DRAWS` values its sampler draws, a
        seed fixed by its name, and every member when it lists at most
        `GUARD_ENUMERATED`.
    """
    from .domain_relations import _guard_seed
    shown = name or f"L[{getattr(language, 'name', language)}]"
    try:
        form = language.to_json()
    except Exception:
        form = None
    definition = None
    if isinstance(form, dict):
        if isinstance(form.get(DECLINED), dict):
            definition = {"kind": DECLINED, **form[DECLINED]}
        elif "term" in form:
            definition = form["term"]
    seed = _guard_seed(shown)
    rng = random.Random(seed)
    draws: list = []
    for _ in range(GUARD_DRAWS):
        try:
            draws.append(language.sample(rng))
        except Exception:
            break
    for _ in range(GUARD_DRAWS):
        try:
            value = language.outside(rng)
        except Exception:
            break
        if value is None:
            break
        draws.append(value)
    try:
        draws.extend(h.value for h in language.hazards())
    except Exception:
        pass
    try:
        members = language.members(GUARD_ENUMERATED)
    except Exception:
        members = None
    unique = list({_key(v): v for v in draws}.values())
    return definition, Side(shown, language.contains, tuple(unique),
                            None if members is None else tuple(members), seed)


def _key(value) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=repr) + type(value).__name__
    except (TypeError, ValueError):
        return repr(value)


def relate(word: str, left, right, *, text: str = PYTHON,  # :draft
           budget: "int | None" = None, backstop_seconds: "float | None" = None) -> Decision:
    """Intent:
        Decide `left <word> right` for two languages, each read by
        `side_of`: `unknown` naming the language when one states no
        term, else as `decide` decides it.

    Raises:
        ValueError: the word is not one of `WORDS`.
    """
    (a_term, a), (b_term, b) = side_of(left), side_of(right)
    for term, side in ((a_term, a), (b_term, b)):
        if term is None:
            return Decision("unknown", f"{side.name} states no term", route=ROUTE)
    return decide(Question(word, a_term, b_term, text), a, b, budget=budget,
                  backstop_seconds=backstop_seconds)


def standard_assumptions(text: str = PYTHON) -> dict:  # :draft
    """Intent:
        The assumptions every proof made here rests on, named once with
        their versions: the solver's answer, the canonical form of a
        record-language term, and the text reading.
    """
    try:
        import z3
        solver = z3.get_version_string()
    except ImportError:
        solver = None
    return {"z3": {"statement": "z3 answers 'no value exists' only when none does",  # :draft
                   "version": solver, "status": "assumed"},
            "canonical form": {"statement": "the canonical form of a term holds the values "  # :draft
                                            "the term holds",
                               "version": f"{record_term.KIND} {record_term.VERSION}",
                               "status": "assumed"},
            "text reading": {"statement": TEXT_READINGS[text].statement,  # :draft
                             "version": text, "status": "assumed"}}


__all__ = ["DECLINED", "DEFAULT_BUDGET", "NO_Z3", "ONLY_PAIRS", "PYTHON", "Question", "ROUTE",
           "Side", "TEXT_READINGS", "TextReading", "WORDS", "decide", "is_value", "relate",
           "side_of", "standard_assumptions"]
