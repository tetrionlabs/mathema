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
values its sampler drew, every member when the language lists them, and
the boundary values its persisted form names. `relate` asks it of two
languages (`mathema.languages.Language`), each stating its term under
the key `term` of its persisted form, or a declined one under
`term_declined`.

The verdicts:

- A relation is broken by a value: for `subset`, one in A and outside
  B; for `disjoint`, one in both; for `=`, one in either and outside
  the other. `not subset` and `!=` hold exactly when `subset` and `=`
  are broken. A value counts as breaking only when both languages' own
  `contains` place it so; it is then the witness, and the relation is
  `falsified` (`proven` for `not subset` and `!=`).
- The terms decide a universal relation (`subset`, `disjoint`, `=`)
  when the solver finds no value breaking it between the terms' bounds,
  each term agrees with its language at every probe (the definition
  check, below), and a member of each language the relation is about
  was drawn. It is then `proven` (`not subset` and `!=` `falsified`)
  only where every side's term is its language from one source checked
  here when the relation is decided: its `contains` is `term_contains`
  of that very term (a finite set written in claim text is read so);
  or it is the own, unreplaced `contains` of a core `StringLanguage` of
  a per-character test whose term is every text over exactly the
  characters the test admits, checked at every code point when the
  relation is decided, the test taken to give a character the same
  answer each time it is asked; or it is the
  own `contains` of a core `StringLanguage` of a whole-text test that
  is one pattern match (`read_validator`), which the registered
  predicate word reading the match states over every text, and the
  solver finds no value apart between that lifted definition and the
  exact stated term, either way. The word's reading is assumed, and
  the test and its pattern must be unchanged when the decision ends.
  Each such side's entry among the assumptions says which, with status
  `by construction` or `lifted`, and its artefact names what is
  `assumed`. What a caller or a persisted form says
  of a term is no basis. Where a side's term is stated beside its code,
  the relation `holds` (`not subset` and `!=` are `unknown`): its
  reason says how many comparisons of the stated terms with their
  languages' own membership were made and how far the length check
  reached, and
  each such side carries an assumption of kind `definition`, `assumed`,
  that the term holds the language's members beyond the probes. A
  disagreement at any probe, or a value the lift and the stated term
  place apart that the language's `contains` bears out, leaves the
  relation `unknown`, naming the value; every such value is also tried
  as a breaking value.
- Otherwise the relation is `unknown`, with the reason: a declined
  term (its own reason), a term the format refuses, a term this version
  has no membership for, bounds that leave the relation open, no
  solver, a spent budget or the backstop.

The definition check compares a term with its language's `contains` on:
every value the language's sampler draws and every member it lists, as
many as it lists; a value the solver gives of the term's `at_most` and
of outside its `at_least`, of each kind, at each place of the question
(the value, and the value under each key a term names); each of those
values with the value at one place replaced by a probe: the texts of
`PROBE_TEXTS` (lone surrogates, and a member of each Unicode general
category, digits and letters beyond ASCII among them), the scalars of
`PROBE_SCALARS` (null, both truth values, the numbers a truth value is
confused with, and fractions no small step divides), one character of
each class the terms' character sets cut the texts into, each repeated
to every length a term bounds, each scalar and literal a term states,
every probe text and literal with its case changed and with a final
newline, each literal with the case of one character changed, and the
boundary values of the JSON Schema keywords the persisted form states
(`schema_probes`: each `const`, `enum` and `not` value, objects and
lists among them, the lengths and number bounds and their neighbours,
values `multipleOf` does and does not divide, a member of each `format`
and a text just outside it, and the texts each `pattern`'s literals
make and the lengths its repeats bound); the values a form's `const`
and `enum` keywords name under property names, all at their places
together; and, where a side's term is stated, a text of every length
from zero, at each place that holds a text, for as long as its share of
the budget lasts (`LENGTH_SHARE`). Where the share runs out first, the
reason of a relation that holds says so, with the longest length
checked, and the record's `length check` carries `unfinished`, that
sentence. No probe text is longer than `LONGEST_PROBE` code points. A relation the terms decide is `unknown` when the persisted form
names a length past that, holds a pattern that sets an inline flag
(`(?i)`), which a term does not state, or holds a pattern that ends a
match at `$`, which also matches before a final newline.

Texts are read by a text reading (`TEXT_READINGS`). `PYTHON`, the
default, reads a text as Python's decoded string: a surrogate pair
escape is the one character it encodes, so no text holds a high
surrogate followed by a low one, and a length is counted in code
points, as `re` counts it. A value holding such a pair is no value
under this reading, so it is never a witness; a relation that only
such values break is `unknown`.

The solver's work is bounded by a `budget` in z3's resource units (its
`rlimit` count), spent across the whole decision, so a question stops
at the same point on every machine. z3 stops at the first step past
the limit it is given, and asserting a check's constraints is work the
limit does not bound, so the budget, and the length check's share of
it, can each be passed by that one step. A wall-clock backstop, by
default the extensive proof cap, bounds the whole decision, the
languages' own calls included: a decision it stops, or one that returns
past it, is `unknown` with a reason naming the backstop given, and a
`RuntimeWarning` reports it, since where it stops depends on the
machine. On the main thread it is a hard stop for any step that returns
to Python. While z3's own Python code runs it holds back, for at most
two seconds past the backstop: a step that leaves z3 within that time
is stopped outside it, with the solver's state whole, and a step still
inside z3 then is stopped there, where that state is not assured. On
another thread it interrupts the solver and is checked between steps,
so a language's own call that runs on is seen only when it returns, and
the reason and the record say the backstop is not guaranteed there.
Each decision builds its formulas in its own z3 context. The `z3`
dependency is the optional `mathema[smt]` extra; with
no solver, a value drawn from a language can still falsify a relation,
and nothing is proven.
"""
from __future__ import annotations

import copy
import functools
import inspect
import hashlib
import json
import math
import random
import re
import signal
import sys
import threading
import time
import types
from dataclasses import dataclass
from typing import Callable

from . import record_term, regular
from .domain_relations import Decision, _said, corroboration_record
from .languages import StringLanguage as _StringLanguage

#: the membership test of a core `StringLanguage` as this module found it
_STRING_CONTAINS = _StringLanguage.__dict__["contains"]
#: the names `StringLanguage.contains` and the basis checks read from a
#: language, and the lookups that could answer for them
_STRING_READS = ("contains", "accepts", "char_ok", "__getattribute__", "__getattr__")
#: the code of the field assignment and deletion of a core `StringLanguage`
_FROZEN_CODE = {name: _StringLanguage.__dict__[name].__code__.co_code
                for name in ("__setattr__", "__delattr__")}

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
#: the obols a language's sampler may spend in `side_of`, one draw an
#: obol, and as many its `outside` may; the wall-clock backstop bounds
#: both
SAMPLING_BUDGET = 48  # :draft
#: the part of a decision's budget the length check may spend
LENGTH_SHARE = 0.25  # :draft
#: the longest text, in code points, a probe is built as; a length the
#: persisted form names past it is not probed
LONGEST_PROBE = 65_536  # :draft

#: the texts the definition check puts at each place: lone surrogates,
#: and members of the Unicode general categories, beyond ASCII among them
PROBE_TEXTS = (  # :draft
    "\ud800", "\udbff", "\udc00", "\udfff", "a\ud800", "\udc00a",
    "0", "٣", "१", "１", "\U0001d7ce",
    "a", "Z", "é", "ß", "Ω", "Я", "漢", "ǅ", "ʰ",
    "\U00010400", "Ⅷ", "²", "_", "‿", "́", "ः", "⃝",
    " ", " ", " ", "　", " ", " ", "​", "﻿",
    "\x00", "\t", "\n", "\r", "\x0b", "\x0c", "\x1c", "\x85", "\x7f",
    "\U0001f600", "$", "!", "-", ".", "@", "\\",
)

#: the scalars the definition check puts at each place: null, both truth
#: values, the numbers a truth value is read as or confused with, and
#: fractions no small step divides
PROBE_SCALARS = (None, True, False, 0, 1, -1, 1.0, -0.0, 0.5, 0.3, 0.25, 0.1, 1 / 3, 1e-9,  # :draft
                 1e15 + 0.5, "")

#: for each JSON Schema `format`, a member of it and a text just outside it
FORMAT_PROBES = {  # :draft
    "email": ("a@b.co", "a@"), "idn-email": ("a@b.co", "a@"),
    "hostname": ("a.b", "a..b"), "idn-hostname": ("a.b", "a..b"),
    "ipv4": ("1.2.3.4", "1.2.3.256"), "ipv6": ("::1", ":::1"),
    "uri": ("http://a/b", "a b"), "uri-reference": ("/a", "a b"), "iri": ("http://a/b", "a b"),
    "iri-reference": ("/a", "a b"), "uri-template": ("/a/{b}", "/a/{b"),
    "date": ("2020-01-31", "2020-02-31"), "time": ("12:00:00Z", "25:00:00Z"),
    "date-time": ("2020-01-31T12:00:00Z", "2020-01-31 12:00"), "duration": ("P1D", "P"),
    "uuid": ("12345678-1234-1234-1234-123456789abc", "12345678-1234"),
    "regex": ("a+", "("), "json-pointer": ("/a", "a"), "relative-json-pointer": ("0/a", "/a"),
}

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
    with the `seed` they were drawn with), every member when the
    language lists them (`members`, else None), and the boundary values
    and lengths its persisted form names (`probes`, `lengths`), and the
    obols its sampler and its `outside` spent drawing them (`obols`)."""
    name: str
    contains: Callable
    draws: tuple = ()
    members: "tuple | None" = None
    seed: "int | None" = None
    probes: tuple = ()
    lengths: tuple = ()
    #: the obols its sampler and its `outside` spent
    obols: tuple = (0, 0)
    #: the patterns its persisted form states
    patterns: tuple = ()
    #: each `const` and `enum` value its persisted form states, with the
    #: property names that lead to it
    placed: tuple = ()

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


class _Spent(_Unknown):
    """The budget ran out before the solver answered."""


def _definition_text(definition) -> "str | None":
    """The canonical text of an exact definition, as the record-language
    definition of what it holds, or None for any other."""
    try:
        record = _as_record_definition(definition)
        if record.get("exact") is not True:
            return None
        return record_term.canonical_text(record)
    except Exception:
        return None


@functools.lru_cache(maxsize=256)
def _membership_document(text: str):
    """The membership document of the exact definition whose canonical
    text is `text`."""
    from .koine import record_membership
    record = {"kind": record_term.KIND, **json.loads(text)}
    return record_membership.membership_documents(record)[0]


class _TermContains:
    """The membership of an exact definition: a value is a member
    exactly when it is a JSON value the definition's term holds. It
    holds only the definition's canonical text, which nothing may set
    after it is built, and reads membership from that text alone."""
    __slots__ = ("_text",)

    def __init__(self, text: str) -> None:
        object.__setattr__(self, "_text", text)

    def __setattr__(self, name, value):
        raise AttributeError("a term's membership test is not changed once built")

    def __delattr__(self, name):
        raise AttributeError("a term's membership test is not changed once built")

    def __call__(self, value) -> bool:
        return is_value(value) and _membership_of(_membership_document(self._text),
                                                  value) is True


def term_contains(definition: dict) -> Callable:  # :draft
    """Intent:
        The membership test of an exact record-language or
        regular-language definition: true of a value exactly when it is
        a JSON value the term holds. A language whose `contains` is this
        test, built of the term its persisted form states, has that term
        by construction.

    Raises:
        regular.InvalidTerm: the definition is not exact, or has no
            membership in this version.
    """
    text = _definition_text(definition)
    if text is None:
        raise regular.InvalidTerm("only an exact record-language or regular-language "
                                  "definition is a membership test")
    try:
        _membership_document(text)
    except Exception as e:
        raise regular.InvalidTerm(f"the definition has no membership: {e}") from None
    return _TermContains(text)


def _per_character_ranges(definition) -> "list | None":
    """The character ranges of an exact regular-language definition of
    every text over them (`repeat` of `chars`, from zero, unbounded,
    over the whole alphabet; a single character is read in canonical
    form as a one-character `literal`), or None for any other
    definition."""
    if not isinstance(definition, dict) or definition.get("kind") != regular.KIND \
            or definition.get("exact") is not True:
        return None
    try:
        regular.validate(definition)
        node = regular.canonical(definition["language"])
        alphabet = regular.alphabet_of(definition)
    except Exception:
        return None
    if [list(r) for r in alphabet] != [[0, regular.MAX_CODE_POINT]] \
            or node.get("op") != "repeat" \
            or node.get("min") != 0 or node.get("max") is not None:
        return None
    arg = node.get("arg", {})
    if arg.get("op") == "literal" and len(arg.get("codes") or ()) == 1:
        return [[arg["codes"][0], arg["codes"][0]]]
    if arg.get("op") != "chars":
        return None
    return [list(r) for r in arg["ranges"]]


def _every_code_point_agrees(char_ok, ranges: list) -> bool:
    """Whether `char_ok` admits exactly the code points of `ranges`, at
    every code point from 0 to U+10FFFF."""
    bounds = sorted((lo, hi) for lo, hi in ranges)
    at = 0
    for code in range(regular.MAX_CODE_POINT + 1):
        while at < len(bounds) and bounds[at][1] < code:
            at += 1
        inside = at < len(bounds) and bounds[at][0] <= code
        try:
            if bool(char_ok(chr(code))) is not inside:
                return False
        except Exception:
            return False
    return True


def _frozen_as_core(cls) -> bool:
    """Whether `cls` leaves assigning and deleting attributes to the
    classes after it, or does both with functions of the code the frozen
    dataclass `StringLanguage` was given for them, which refuse to
    assign or delete a field."""
    own = {name: cls.__dict__.get(name) for name in _FROZEN_CODE}
    return all(function is None for function in own.values()) or all(
        type(function) is types.FunctionType and function.__code__.co_code == _FROZEN_CODE[name]
        for name, function in own.items())


def _string_language_of(contains):
    """The `StringLanguage` of which `contains` is the membership test
    core's `StringLanguage` defines, as this module found it when it was
    imported, or None. A subclass is one only where every class its
    instances look a name up in before `StringLanguage` is made by
    `type`, defines none of `_STRING_READS` and is `_frozen_as_core`,
    and `StringLanguage` and `object` are the last two, so that
    `contains` reads `accepts` and `char_ok` from the fields the
    language holds."""
    if not inspect.ismethod(contains) or contains.__func__ is not _STRING_CONTAINS:
        return None
    language = contains.__self__
    if type(type(language)) is not type:
        return None
    order = type(language).__mro__
    if len(order) < 2 or order[-2] is not _StringLanguage or order[-1] is not object:
        return None
    for cls in order[:-2]:
        if type(cls) is not type or any(name in cls.__dict__ for name in _STRING_READS) \
                or not _frozen_as_core(cls):
            return None
    return language


def _basis_of(contains, definition) -> "str | None":
    """How a membership test is the exact `definition` by construction,
    checked here: `interpreter` when it is `term_contains` of that
    definition, `code points` when it is the own `contains` of a core
    `StringLanguage` of a per-character test that admits exactly the
    characters of a definition of every text over them, checked at
    every code point; else None."""
    if type(contains) is _TermContains:
        text = _definition_text(definition)
        return "interpreter" if text is not None and contains._text == text else None
    language = _string_language_of(contains)
    if language is None or language.accepts is not None or language.char_ok is None:
        return None
    ranges = _per_character_ranges(definition)
    if ranges is None:
        return None
    return "code points" if _every_code_point_agrees(language.char_ok, ranges) else None


def _lift_of(contains) -> "dict | None":
    """The exact regular-language definition a membership test lifts to,
    or None: the own `contains` of a core `StringLanguage` of a
    whole-text test that `read_validator` reads as a predicate of one
    pattern match, stated over every text by the registered predicate
    word that reads the match. The word's reading is trusted. The lift
    keeps what it was read from, for `_lift_unchanged`."""
    language = _string_language_of(contains)
    if language is None or language.accepts is None:
        return None
    try:
        from ._validators import read_validator
        from .conjecture import _every_text_language
        from .languages import _term_of, word_reading_call
        test = language.accepts
        validator = read_validator(test)
        if isinstance(validator, str) or validator.raises is not None or validator.negated \
                or validator.or_empty:
            return None
        reading = word_reading_call(validator.accepts)
        if reading is None:
            return None
        word, arguments = reading
        every = _every_text_language()
        if word.applies is not None and not word.applies(every):
            return None
        document = _term_of(word.refine(every, arguments, False))
        if not regular.is_definition(document) or document.get("exact") is not True:
            return None
        pattern = validator.pattern
        return {"definition": document, "read": validator.described(), "read by": word.word,
                "language": language, "test": test, "pattern": pattern,
                "source": (pattern.pattern, pattern.flags)}
    except Exception:
        return None


def _lift_unchanged(lift: dict) -> bool:
    """Whether the test a lift was read from is still the one its
    language calls, matching the same pattern object, pattern and
    flags."""
    try:
        from ._validators import read_validator
        if lift["language"].accepts is not lift["test"]:
            return False
        validator = read_validator(lift["test"])
        return (not isinstance(validator, str) and validator.pattern is lift["pattern"]
                and (validator.pattern.pattern, validator.pattern.flags) == lift["source"])
    except Exception:
        return False


def _basis_entry(name: str, term: "str | None", basis: str,
                 lift: "dict | None" = None) -> dict:
    """The entry of a language whose term is its language: by
    construction (`interpreter`, `code points`), or `lifted`, its
    membership code lifted to a definition the stated term agrees
    with."""
    artefact: dict = {"term": term}
    if basis == "lifted":
        assert lift is not None
        artefact.update({"lifted from": lift["read"], "read by": lift["read by"],  # :draft
                         "lifted term": _term_hash(lift["definition"]),  # :draft
                         "assumed": f"the predicate word {lift['read by']} states the texts "
                                    f"the match accepts"})  # :draft
    else:
        artefact["by construction"] = basis  # :draft
        if basis == "code points":
            artefact["assumed"] = ("the character test gives a character the same answer "
                                   "each time it is asked")  # :draft
    return {"language": name, "kind": "definition", "statement": f"{name} == its stated term",
            "status": "lifted" if basis == "lifted" else "by construction",  # :draft
            "artefact": artefact}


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


def same(a, b) -> bool:  # :draft
    """JSON equality: by kind, then by value. A truth value is never a
    number, a number is read by its value (`1` and `1.0` are one), and
    maps and lists are compared item by item."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    numbers = (int, float)
    if isinstance(a, numbers) or isinstance(b, numbers):
        return isinstance(a, numbers) and isinstance(b, numbers) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _scalar(value) -> bool:
    return (value is None or isinstance(value, (bool, int, str))
            or (isinstance(value, float) and math.isfinite(value)))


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


def _term_boundaries(node, lengths: set, scalars: list, chars: list) -> None:
    """What a term's nodes name: each bounded repeat's least count, one
    short of it, its greatest and one past it into `lengths`; each scalar
    a choice lists into `scalars`; each character set and literal into
    `chars`, as the regular nodes they are."""
    if isinstance(node, dict):
        op = node.get("op")
        if op == "repeat" and isinstance(node.get("min"), int):
            lengths.update(n for n in (node["min"] - 1, node["min"]) if n >= 0)
            if isinstance(node.get("max"), int):
                lengths.update((node["max"], node["max"] + 1))
        if op == "choice" and isinstance(node.get("values"), list):
            scalars.extend(v for v in node["values"] if _scalar(v))
        if op in ("chars", "literal"):
            chars.append(node)
        for value in node.values():
            _term_boundaries(value, lengths, scalars, chars)
    elif isinstance(node, list):
        for value in node:
            _term_boundaries(value, lengths, scalars, chars)


def _computed(*steps) -> list:
    """The values the steps compute, each step that overflows or has no
    value left out."""
    out: list = []
    for step in steps:
        try:
            out.append(step())
        except (ArithmeticError, ValueError):
            continue
    return out


def _number_neighbours(value) -> list:
    return _computed(lambda: value - 1, lambda: value - 0.5, lambda: value,
                     lambda: value + 0.5, lambda: value + 1)


def schema_probes(form) -> tuple:  # :draft
    """Intent:
        `(values, lengths, patterns, placed)` the JSON Schema keywords of
        a persisted form name, at any depth and outside its `term` and
        `name`, `placed` holding each `const` and `enum` value with the
        property names that lead to it: each `const` and `enum` value, objects and lists among
        them, and those inside a `not`; `maxLength` and one past it,
        `minLength` and one short of it; each number bound and its
        neighbours a half and one away; `multipleOf`, twice it, their
        neighbours one away, and one and a half times it and a third of
        it, which it does not divide; a member of each `format` and a
        text just outside it (`FORMAT_PROBES`); and each `pattern`, with
        the texts its literals make (`pattern_texts`) and the lengths its
        repeats bound. Each value is kept once, in
        the order the form is read (its keys sorted).
    """
    values: list = []
    lengths: set = set()
    patterns: list = []
    placed: list = []

    def walk(node, path: tuple) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, path)
            return
        if not isinstance(node, dict):
            return
        for key in sorted(node, key=str):
            item = node[key]
            if key in ("term", DECLINED, "name") and node is form:
                continue
            if key == "properties" and isinstance(item, dict):
                for name in sorted(item, key=str):
                    if isinstance(name, str):
                        walk(item[name], (*path, name))
                continue
            if key == "const":
                values.append(item)
                placed.append((path, item))
            elif key == "enum" and isinstance(item, list):
                values.extend(item)
                placed.extend((path, v) for v in item)
            elif key in ("maxLength", "minLength") and isinstance(item, int) \
                    and not isinstance(item, bool):
                lengths.update(n for n in (item - 1, item, item + 1) if n >= 0)
            elif key in ("maximum", "minimum", "exclusiveMaximum", "exclusiveMinimum") \
                    and isinstance(item, (int, float)) and not isinstance(item, bool):
                values.extend(_number_neighbours(item))
            elif key == "multipleOf" and isinstance(item, (int, float)) \
                    and not isinstance(item, bool):
                values.extend(_computed(lambda: item - 1, lambda: item, lambda: item + 1,
                                        lambda: 2 * item - 1, lambda: 2 * item,
                                        lambda: 2 * item + 1, lambda: 1.5 * item,
                                        lambda: item / 3))
            elif key == "format" and isinstance(item, str):
                values.extend(FORMAT_PROBES.get(item, ()))
            elif key == "pattern" and isinstance(item, str):
                patterns.append(item)
                read = _read_pattern(item)
                values.extend(read["texts"])
                lengths.update(read["lengths"])
            walk(item, path)
    try:
        walk(form, ())
    except RecursionError:
        pass
    kept: list = []
    for value in values:
        if is_value(value) and not any(same(value, k) and type(value) is type(k) for k in kept):
            kept.append(value)
    joint = tuple((path, v) for path, v in placed if is_value(v))
    return tuple(kept), tuple(sorted(lengths)), tuple(dict.fromkeys(patterns)), joint


def _cased(text: str) -> list:
    """`text` with its case swapped, upper and lower."""
    return [text.swapcase(), text.upper(), text.lower()]


def _flips(text: str) -> list:
    """`text` with the case of each one of its characters changed."""
    return [text[:i] + c.swapcase() + text[i + 1:] for i, c in enumerate(text) if c.swapcase() != c]


def _parser():
    try:
        from re import _parser as parser  # type: ignore[attr-defined]
    except ImportError:  # pragma: no cover - Python before 3.11
        import sre_parse as parser  # type: ignore[no-redef]
    return parser


def _one_of(op, arg) -> "str | None":
    """A character one item of a pattern matches on its own, or None for
    an item that matches no one character."""
    name = str(op)
    if name == "LITERAL":
        return chr(arg)
    if name == "ANY":
        return "a"
    if name == "IN":
        for inner_op, inner in arg:
            inner_name = str(inner_op)
            if inner_name == "NEGATE":
                return None
            if inner_name == "LITERAL":
                return chr(inner)
            if inner_name == "RANGE":
                return chr(inner[0])
            if inner_name == "CATEGORY":
                return {"CATEGORY_DIGIT": "0", "CATEGORY_SPACE": " "}.get(str(inner), "a")
    return None


def _read_pattern(pattern: str) -> dict:
    """Intent:
        What a pattern names for probes, as `re` reads it: `texts`, the
        texts its literals make (`pattern_texts`); `lengths`, each bounded
        repeat's least count and one short of it, its greatest and one
        past it; and `dollar`, whether it ends a match at `$`, which also
        matches before a final newline. Nothing when `re` does not read
        the pattern.
    """
    parser = _parser()
    out: dict = {"texts": [], "lengths": set(), "dollar": False}
    try:
        tree = parser.parse(pattern)
    except Exception:
        return out
    runs: list = []
    joined: list = []

    def walk(items) -> None:
        run: list = []
        joint: list = []

        def close() -> None:
            if run:
                runs.append("".join(run))
            if joint and any(joint) and "".join(joint) not in runs:
                joined.append("".join(joint))
            run.clear()
            joint.clear()
        for op, arg in items:
            name = str(op)
            if name == "LITERAL":
                run.append(chr(arg))
                joint.append(chr(arg))
                continue
            if name == "AT":
                if str(arg) == "AT_END":
                    out["dollar"] = True
                continue
            one = _one_of(op, arg)
            if one is not None:
                if run:
                    runs.append("".join(run))
                    run.clear()
                joint.append(one)
                continue
            if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                lo, hi, inner = arg
                out["lengths"].update(n for n in (lo - 1, lo) if n >= 0)
                if hi != parser.MAXREPEAT:
                    out["lengths"].update((hi, hi + 1))
                items_ = list(inner)
                single = _one_of(*items_[0]) if len(items_) == 1 else None
                if single is not None:
                    if run:
                        runs.append("".join(run))
                        run.clear()
                    joint.append(single * max(lo, 1))
                    continue
                close()
                walk(inner)
                continue
            close()
            for part in (arg if isinstance(arg, (list, tuple)) else (arg,)):
                if isinstance(part, parser.SubPattern):
                    walk(part)
                elif isinstance(part, (list, tuple)):
                    for piece in part:
                        if isinstance(piece, parser.SubPattern):
                            walk(piece)
        close()
    try:
        walk(tree)
    except Exception:
        return out
    texts: list = []
    for run in dict.fromkeys([*runs, *joined]):
        if len(run) > LONGEST_PROBE // 2:
            continue
        for text in (run, "a" + run, run + "a", " " + run, run + run, run[:-1], run[1:]):
            texts.extend([text, *_cased(text)])
        # one flipped text for each character: their length together is
        # the square of the run's
        if len(run) ** 2 <= LONGEST_PROBE:
            texts.extend(_flips(run))
    out["texts"] = list(dict.fromkeys(t for t in texts if t and len(t) <= LONGEST_PROBE))
    return out


def pattern_texts(pattern: str) -> list:  # :draft
    """Intent:
        The texts a pattern's literals make, to probe a term with: each
        run of literal characters `re` reads in the pattern, and each run
        joined through the one-character items between them (any
        character, a class, a repeat of one), each alone, with a
        character before and after it, twice over, short of its last or
        first character, with its case changed, and, while their length
        together is within `LONGEST_PROBE`, with the case of each one
        character changed. A run longer than half of `LONGEST_PROBE` makes
        none. Empty when `re` does not read the pattern.
    """
    return list(_read_pattern(pattern)["texts"])


def pattern_ends_at_dollar(pattern: str) -> bool:  # :draft
    """Whether a pattern ends a match at `$`, which matches at the end
    of a text and before a final newline."""
    return bool(_read_pattern(pattern)["dollar"])


_INLINE_FLAG = re.compile(r"\(\?[aiLmsux]+[:)]|\(\?[aiLmsux]*-[imsx]+:")


def pattern_flags(pattern: str) -> str:  # :draft
    """The inline flags a pattern sets (`(?i)`, `(?s:...)`), as written
    in it, or the empty text when it sets none."""
    return "".join(m.group(0) for m in _INLINE_FLAG.finditer(pattern))


# ---- the solver -------------------------------------------------------

class _Solving:
    """One decision's solver: its context, the formulas every value
    meets, and the budget and deadline every check is bounded by."""

    def __init__(self, z3, ctx, reading, base: list, d: "_Decision") -> None:
        self.z3, self.ctx, self.reading, self.d = z3, ctx, reading, d
        self.solver = z3.Solver(ctx=ctx)
        self.solver.add(*base)

    def _count(self) -> int:
        try:
            return int(self.solver.statistics().get_key_value("rlimit count"))
        except Exception:
            return self.d.spent

    def check(self, *constraints) -> "object | None":
        """The model of a value meeting `constraints` beside the base
        formulas, or None when no value does. A watchdog interrupts the
        context one second past the time left, and none reaches it after
        the check returns.

        Raises:
            _Spent: the budget runs out before the solver answers.
            _Unknown: the backstop stops the check, or the solver gives
                no answer.
        """
        z3, d = self.z3, self.d
        left = d.left_seconds()
        if left <= 0:
            d.backstop_fired()
        cap = d.budget if d.ceiling is None else min(d.budget, d.ceiling)
        if d.spent >= cap:
            raise _Spent(d.spent_reason())
        before = self._count()
        self.solver.push()
        try:
            self.solver.add(*constraints)
            self.solver.set("rlimit", int(cap - d.spent))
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
                watchdog.join()
            d.spent += max(0, self._count() - before)
            if outcome == z3.sat:
                return self.solver.model()
            if outcome == z3.unsat:
                return None
            why = self.solver.reason_unknown()
            if interrupted.is_set() or why == "timeout" or d.left_seconds() <= 0:
                d.backstop_fired()
            # z3 reports a spent resource limit as a cancellation
            if d.spent >= cap or "resource limit" in why or why == "canceled":
                raise _Spent(d.spent_reason())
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


def _places(reading) -> list:
    """Every place of the question as `(place, conditions, path)`: the
    value itself, and the value under each key a term names, each with
    the conditions under which it is a value (its map is a map and holds
    the key) and the keys that lead to it."""
    out: list = []

    def walk(place, conditions, path):
        out.append((place, conditions, path))
        for name, (is_set, inner) in sorted(place.keys.items()):
            walk(inner, [*conditions, place.is_("kind::dict"), is_set], (*path, name))
    walk(reading.root, [], ())
    return out


#: what `_put` gives for a value holding no place the keys lead to
_NO_PLACE = object()


def _place_text(path: tuple) -> str:
    """A place as text: `value`, then each key that leads to it."""
    return "value" + "".join(f"[{key!r}]" for key in path)


def _set(value, path: tuple, probe):
    """`value` with `probe` at the place the keys `path` lead to, each map
    on the way made where it is missing; `value` itself where it is no
    map and a key leads on."""
    if not path:
        return probe
    if not isinstance(value, dict):
        return value
    out = copy.copy(value)
    out[path[0]] = _set(value.get(path[0], {}), path[1:], probe)
    return out


def _put(value, path: tuple, probe):
    """`value` with the value the keys `path` lead to replaced by
    `probe`, or `_NO_PLACE` when `value` holds no such place."""
    if not path:
        return probe
    if not isinstance(value, dict) or path[0] not in value:
        return _NO_PLACE
    inner = _put(value[path[0]], path[1:], probe)
    if inner is _NO_PLACE:
        return _NO_PLACE
    out = copy.copy(value)
    out[path[0]] = inner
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
                 backstop: float, deadline: float) -> None:
        self.q, self.left, self.right = question, left, right
        self.universal = _UNIVERSAL[question.word]
        self.budget, self.backstop, self.deadline = budget, backstop, deadline
        self.reading = TEXT_READINGS[question.text]
        self.solving: "_Solving | None" = None
        self.spent = 0
        self.hashes: dict = {}
        #: the most the budget may be spent to while a share of it is used
        self.ceiling: "int | None" = None
        #: what the length check spent of its share, and how far it reached
        self.length_record: "dict | None" = None

    def left_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def spent_reason(self) -> str:
        return (f"the solver spent its budget of {self.budget} resource units before it "
                f"answered")

    def backstop_fired(self):
        raise _Unknown(_backstop_reason(self.backstop, self.spent, self.budget,
                                        time.monotonic() - (self.deadline - self.backstop)))

    def decision(self, verdict: str, reason: str, witness=None, assumptions=None) -> Decision:
        record = {**_record(self.budget, self.backstop, self.spent),
                  "sampling": {"unit": "obols", "budget": SAMPLING_BUDGET,
                               "spent": {self.left.name: self.left.obols[0],
                                         self.right.name: self.right.obols[0]},
                               "outside": {self.left.name: self.left.obols[1],
                                           self.right.name: self.right.obols[1]}}}
        if self.length_record is not None:
            record["length check"] = dict(self.length_record)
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


def _hard_stop() -> bool:
    """Whether the backstop stops a decision wherever it is, a language's
    own call included (held back for at most two seconds past the
    backstop while z3's own Python code runs): on the main thread of a
    process with SIGALRM. On any other thread it stops the solver and is
    checked between steps, and a step that runs on is seen only once it
    returns."""
    return hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()


def _record(budget: int, backstop: float, spent: int = 0) -> dict:
    """The budget record of a decision that spent nothing of its sampling
    or its length share."""
    return {"unit": "z3 resource units", "budget": budget, "spent": spent,
            "backstop seconds": backstop, "backstop guaranteed": _hard_stop()}


def _backstop_reason(backstop: float, spent: int, budget: int, ran: "float | None" = None) -> str:
    import warnings
    warnings.warn(f"mathema.relate: the wall-clock backstop of {backstop} s stopped the "
                  f"decision after {spent} of a budget of {budget} resource units; the budget "
                  f"is too large for the backstop, or a step did not keep to it",
                  RuntimeWarning, stacklevel=3)
    if _hard_stop():
        return (f"the wall-clock backstop of {backstop} s stopped the decision before it was "
                f"made; where it stops depends on the machine")
    ran_for = f"ran {ran:.1f} s, " if ran is not None else "ran "
    return (f"the decision {ran_for}past its wall-clock backstop of {backstop} s, which is not "
            f"a hard stop off the main thread; where it ends depends on the machine")


def _membership_of(document, value) -> "bool | None":
    from .koine import solver_question
    return solver_question._outcome(document, value)


class _SideCheck:
    """The definition check of one side: its term held to its language at
    every probe, each probe also kept as a candidate breaking value."""

    def __init__(self, d: _Decision, side: Side, documents: tuple, found: list) -> None:
        self.d, self.side, self.found = d, side, found
        self.most, self.least = documents
        self.compared = self.skipped = self.term_draws = self.probes = 0
        self.longest = -1
        #: the longest text length the length check completed at each place
        self.completed: dict = {}

    def compare(self, value) -> "str | None":
        """The disagreement of the term and the language at `value`, or
        None."""
        if not is_value(value, self.d.q.text):
            self.skipped += 1
            return None
        member = self.side.holds(value)
        in_most, in_least = _membership_of(self.most, value), _membership_of(self.least, value)
        if in_most is None or in_least is None:
            self.skipped += 1
            return None
        self.compared += 1
        if member and not in_least:
            return f"{value!r} is a member of {self.side.name} and outside its term"
        if not member and in_most:
            return f"{value!r} is in the term of {self.side.name} and is not a member"
        return None

    def counts(self) -> dict:
        return {"compared": self.compared, "skipped": self.skipped,
                "term draws": self.term_draws, "probes": self.probes,
                "longest text completed": dict(self.completed)}


def _check_language_values(check: _SideCheck) -> "str | None":
    side = check.side
    for value in [*side.draws, *(side.members or ())]:
        why = check.compare(value)
        if why is not None:
            return why
    return None


def _check_term_values(check: _SideCheck, truths: dict, places: list, probes: list,
                       joint: "dict | None" = None) -> "str | None":
    """Intent:
        Hold a term to its language at values the solver gives of its
        `at_most` and of outside its `at_least`, one of each kind at each
        place, and at each of those values with the value at its place
        replaced by each probe, and at each value of the whole with every
        place `joint` names set together to its values, the first of each,
        then the second, as far as the longest list goes. Returns the
        first disagreement, or None.

    Raises:
        _Unknown: the solver stops.
    """
    d = check.d
    solving = d.solving
    if solving is None:
        return None
    z3 = solving.z3
    from .koine import solver_question
    for doc, inside in ((check.most, True), (check.least, False)):
        truth = truths[id(doc)]
        said = truth.formula if inside else z3.Not(truth.formula)
        for place, conditions, path in places:
            bases = []
            for kind in solver_question._KINDS:
                model = solving.check(truth.defined, said, *conditions, place.is_(kind))
                if model is None:
                    continue
                value = solving.value(model)
                check.term_draws += 1
                check.found.append(value)
                bases.append(value)
                why = check.compare(value)
                if why is not None:
                    return why
            for base in bases[:1] + bases[-1:]:
                for probe in probes:
                    probed = _put(base, path, probe)
                    if probed is _NO_PLACE:
                        continue
                    check.probes += 1
                    check.found.append(probed)
                    why = check.compare(probed)
                    if why is not None:
                        return why
            if path or not joint:
                continue
            rounds = max(len(values) for values in joint.values())
            for base in bases[:1] + bases[-1:]:
                for i in range(rounds):
                    probed = base
                    for at, values in joint.items():
                        probed = _set(probed, at, values[i % len(values)])
                    check.probes += 1
                    check.found.append(probed)
                    why = check.compare(probed)
                    if why is not None:
                        return why
    return None


def _enumerate_lengths(checks: list, truths: dict, places: list) -> tuple:
    """Intent:
        Hold each term to its language at a text of every length from
        zero, at each place that holds a text, in the term's `at_most`
        and outside its `at_least`, length by length across every side
        and place, for as long as its share of the budget lasts
        (`LENGTH_SHARE`). Returns `(disagreement, finished)`: the first
        disagreement or None, and whether the check finished, by a
        disagreement or by closing every ask. It records the share,
        what it spent and the longest text reached, and for a check its
        share cut short, `unfinished`, the sentence saying so. A check
        with nothing to ask has not finished.

    Raises:
        _Unknown: the backstop stops it, or the solver gives no answer.
    """
    if not checks or checks[0].d.solving is None:
        return None, False
    solving = checks[0].d.solving
    z3 = solving.z3
    asks = []
    for check in checks:
        for doc, inside in ((check.most, True), (check.least, False)):
            truth = truths[id(doc)]
            said = truth.formula if inside else z3.Not(truth.formula)
            for place, conditions, path in places:
                asks.append([check, [truth.defined, said, *conditions,
                                     place.is_("kind::string")], place, True, -1,
                             _place_text(path)])
    d = checks[0].d
    share = int(LENGTH_SHARE * d.budget)
    started = d.spent
    d.ceiling = started + share
    try:
        disagreement, finished = _lengths_until_spent(asks, solving, z3)
    finally:
        d.ceiling = None
        # at each place, the length every ask there completed: an ask
        # closed at a length holds no longer text, so it bounds nothing
        seen: dict = {}
        for check, _, _, open_, done, where in asks:
            seen.setdefault(id(check), {}).setdefault(where, []).append((open_, done))
        completed: dict = {}
        for check in checks:
            check.completed = {}
            for where, entries in seen.get(id(check), {}).items():
                still_open = [done for open_, done in entries if open_]
                check.completed[where] = (min(still_open) if still_open
                                          else max(done for _, done in entries))
            completed[check.side.name] = check.completed
        d.length_record = {"share": share, "spent": d.spent - started,
                           "completed": completed,
                           "longest": max((n for check in checks for n in check.completed.values()),
                                          default=-1)}
    if not finished:
        d.length_record["unfinished"] = _unfinished(d.budget, share, d.spent,
                                                    d.length_record["longest"])
    return disagreement, finished


def _unfinished(budget: int, share: int, spent: int, longest: int) -> str:
    """The sentence for a length check the budget cut short: the limit
    it reached, and the longest text length it checked."""
    limit = (f"ran out of the budget of {budget} resource units before its share of {share} "
             f"was spent" if spent >= budget else
             f"ran out of its share of {share} of the budget of {budget} resource units")
    reached = (f"after checking texts to length {longest}" if longest >= 0 else
               "before it checked a text of any length")
    return f"the length check {limit} {reached}"  # :draft


def _lengths_until_spent(asks: list, solving, z3) -> tuple:
    """The length check's loop: each length from zero across every ask,
    until a disagreement, every ask is closed, or the share is spent.
    Returns `(disagreement, finished)`, `finished` False where the share
    ran out first."""
    n = 0
    try:
        while any(ask[3] for ask in asks):
            for ask in asks:
                check, constraints, place, open_ = ask[:4]
                if not open_:
                    continue
                model = solving.check(*constraints, z3.Length(place.text) == n)
                if model is None:
                    # a text of this length rules out every longer one only
                    # where no text of this place is longer; the solver says
                    # whether one is
                    longer = solving.check(*constraints, z3.Length(place.text) > n)
                    ask[3] = longer is not None
                    ask[4] = n
                    continue
                value = solving.value(model)
                check.found.append(value)
                ask[4] = n
                check.longest = max(check.longest, n)
                why = check.compare(value)
                if why is not None:
                    return why, True
            n += 1
    except _Spent:
        return None, False
    return None, True


def _sampled_reason(d: _Decision, checks: list, bases: list) -> str:
    """Why a relation the terms decide reads `holds` and not `proven`:
    how many comparisons of a stated term with its language were made,
    how far the length check reached, and which terms are stated beside
    their code."""
    stated = [check for check, basis in zip(checks, bases) if basis is None]
    compared = sum(check.compared for check in stated)
    lengths = d.length_record
    if lengths is None:
        reached = "no length check ran"
    elif "unfinished" in lengths:
        reached = lengths["unfinished"]
    else:
        reached = f"the length check closed every place by length {lengths['longest']}"
    names = " and ".join(check.side.name for check in stated)
    of = (f"the term of {names} with its language's" if len(stated) == 1 else
          f"the terms of {names} with their languages'")
    return (f"{_nothing_breaks(d.q.word, d.left.name, d.right.name)} at every value sampled, "
            f"{compared} comparisons of {of} own membership, and {reached}; "
            f"{'it is' if len(stated) == 1 else 'they are'} stated beside the code, so this "
            f"is not a proof")  # :draft


def _assumption(d: _Decision, check: _SideCheck, record: dict, term: "str | None") -> dict:
    side = check.side
    name = side.name
    statement = f"{name} == its stated term beyond the probes"  # :draft
    entry: dict = {"language": name, "kind": "definition", "statement": statement,
                   "status": "assumed",
                   "artefact": {"term": term, "seed": side.seed,
                                "values drawn": len(side.draws),
                                "every member checked": side.members is not None,
                                "term draws": check.term_draws, "probes": check.probes,
                                "longest text completed": dict(check.completed)}}
    nodes = [record_term.canonical_text(record)]
    entry["axiom"] = {"statement": statement, "id": "ax-" + hashlib.sha256(
        "\n".join([statement, *nodes]).encode("utf-8", "surrogatepass")).hexdigest()[:16]}
    entry["corroboration"] = corroboration_record(  # :draft
        check.compared, check.skipped, side.seed, draws=len(side.draws),
        **{"sampling budget": SAMPLING_BUDGET})  # :draft
    return entry


def _amount_problem(budget, backstop) -> "str | None":
    if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool)
                               or budget < 0):
        return f"a budget is a whole number of resource units, not {budget!r}"
    if backstop is not None and (not isinstance(backstop, (int, float))
                                 or isinstance(backstop, bool) or not math.isfinite(backstop)
                                 or backstop < 0):
        return f"a backstop is a finite number of seconds, not {backstop!r}"
    return None


def _bounded(func, backstop: float, budget: int, started: float):
    """Intent:
        `func()` under what is left of a wall-clock backstop of
        `backstop` seconds from `started`. A run the backstop stops, and a
        run that returns past it, is a decision `unknown` naming the
        backstop given.
    """
    from ._timeout import _with_timeout

    def stopped() -> Decision:
        return Decision("unknown", _backstop_reason(backstop, 0, budget,
                                                    time.monotonic() - started), route=ROUTE,
                        budget=_record(budget, backstop))
    left = backstop - (time.monotonic() - started)
    if left <= 0:
        return stopped()
    try:
        out = _with_timeout(func, left)  # type: ignore[arg-type]
    except TimeoutError:
        return stopped()
    if time.monotonic() - started > backstop:
        return stopped()
    return out


def decide(question: Question, left: Side, right: Side, *,  # :draft
           budget: "int | None" = None, backstop_seconds: "float | None" = None) -> Decision:
    """Intent:
        Decide `question` as the module states, each side's term held to
        `left` and `right`, the solver's work bounded by `budget`
        resource units (`DEFAULT_BUDGET` when None) and the whole
        decision by `backstop_seconds` of wall clock (the extensive proof
        cap when None). Never raises for a side's term or an amount: a
        declined or refused term, a term with no membership in this
        version, a text reading not built, and a budget or backstop that
        is no amount are each `unknown` with the reason.

    Raises:
        ValueError: the word is not one of `WORDS`.
    """
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS
    if question.word not in WORDS:
        raise ValueError(f"a relation word is one of {', '.join(WORDS)}, not "
                         f"{question.word!r}")
    problem = _amount_problem(budget, backstop_seconds)
    if problem is not None:
        return Decision("unknown", problem, route=ROUTE)
    if not isinstance(question.text, str) or question.text not in TEXT_READINGS:
        return Decision("unknown", f"the text reading {question.text!r} is not built; the "
                                   f"readings are {', '.join(TEXT_READINGS)}", route=ROUTE)
    spend = DEFAULT_BUDGET if budget is None else budget
    backstop = float(EXTENSIVE_TIMEOUT_SECONDS if backstop_seconds is None else backstop_seconds)
    return _decide_from(question, left, right, spend, backstop, time.monotonic())


def _decide_from(question: Question, left: Side, right: Side, spend: int, backstop: float,
                 started: float) -> Decision:
    """`decide`'s decision, its backstop counted from `started`."""
    d = _Decision(question, left, right, spend, backstop, started + backstop)

    def run() -> Decision:
        try:
            return _decide(d)
        except _Unknown as e:
            return d.decision("unknown", e.reason)
    decided = _bounded(run, backstop, spend, started)
    if decided.verdict == "unknown" and decided.definitions is None and d.hashes:
        return d.decision("unknown", decided.reason)
    return decided


def _decide(d: _Decision) -> Decision:
    sides = ((d.q.left, d.left), (d.q.right, d.right))
    read = []
    digests = []
    for definition, side in sides:
        record, documents, digest = _read(definition, side.name)
        digests.append(digest)
        read.append((record, documents))
    names = [side.name for _, side in sides]
    if names[0] == names[1] and digests[0] != digests[1]:
        d.hashes.update({f"{names[0]} (left)": digests[0], f"{names[1]} (right)": digests[1]})
    else:
        d.hashes.update(zip(names, digests))
    # each side's basis, by position: its term is its language by
    # construction, or its membership code lifts to a definition read now
    bases: list = [_basis_of(side.contains, definition) for definition, side in sides]
    lift_of = [None if basis is not None else _lift_of(side.contains)
               for basis, (_, side) in zip(bases, sides)]
    lifts = []
    for side, lift in zip((d.left, d.right), lift_of):
        lifted = None
        if lift is not None:
            try:
                lifted = _read(lift["definition"], f"the lift of {side.name}")[1]
            except _Unknown:
                lifted = None
        lifts.append(lifted)
    # a value drawn from a language breaks the relation with no solver
    witness = d.value_breaking(d.drawn())
    if witness is not None:
        return d.broken(witness)
    try:
        import z3
    except ImportError:
        raise _Unknown(NO_Z3) from None
    from .koine import solver_question
    lengths: set = {0}
    scalars: list = []
    char_nodes: list = []
    for record, _ in read:
        _term_boundaries(record, lengths, scalars, char_nodes)
    for _, side in sides:
        scalars.extend(v for v in side.probes if is_value(v))
        lengths.update(n for n in side.lengths if isinstance(n, int) and n >= 0)
    representatives = regular._representatives(char_nodes) if char_nodes else []
    literals = ["".join(chr(c) for c in node["codes"]) for node in char_nodes
                if node.get("op") == "literal" and isinstance(node.get("codes"), list)
                and all(isinstance(c, int) and 0 <= c <= regular.MAX_CODE_POINT
                        for c in node["codes"])]
    too_long = sorted(n for n in lengths if n > LONGEST_PROBE)
    lengths = {n for n in lengths if n <= LONGEST_PROBE}
    written = [*PROBE_TEXTS, *literals, *(v for v in scalars if isinstance(v, str))]
    written = [*written, *(t + "\n" for t in written)]
    texts = list(dict.fromkeys([*written, *(c for t in written for c in _cased(t)),
                                *(c for t in literals for c in _flips(t)),
                                *representatives,
                                *(c * n for c in representatives for n in sorted(lengths))]))
    probes = [*texts, *PROBE_SCALARS, *(v for v in scalars if not isinstance(v, str))]
    joint: dict = {}
    for _, side in sides:
        for at, value in side.placed:
            if isinstance(at, tuple) and not any(same(value, v) for v in joint.get(at, [])):
                joint.setdefault(at, []).append(value)
    documents = [doc for _, pair in read for doc in pair] + [
        doc for pair in lifts if pair is not None for doc in pair]
    unique = list({id(doc): doc for doc in documents}.values())
    ctx = z3.Context()
    try:
        reading = solver_question._Reading(z3, unique, ctx=ctx)
    except (solver_question.NoReading, regular.InvalidTerm) as e:
        raise _Unknown(f"a term has no solver reading: {e}") from None
    truths = {id(doc): truth for doc, truth in zip(unique, reading.truths)}
    base = reading.shape()
    pair_free = None if d.reading.pairs else reading.no_pair()
    d.solving = _Solving(z3, ctx, reading, base, d)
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
    # every term is held to its language, and every value the checks
    # reach is tried as a breaking value
    places = _places(reading)
    checks = [_SideCheck(d, side, documents, found) for (_, documents), (_, side)
              in zip(read, sides)]
    disagreement = None
    # a lift agrees with a stated exact term where no value is in one and
    # outside the other; a value that is, is held to the language as a
    # probe is
    for at, (check, (record, (most, least)), pair) in enumerate(zip(checks, read, lifts)):
        if pair is None or record.get("exact") is not True:
            continue
        lift_most, lift_least = pair
        apart = False
        for question in (([most], [lift_least]), ([lift_most], [least])):
            value = solved(question, *pair_rule)
            if value is None:
                continue
            apart = True
            found.append(value)
            disagreement = disagreement or check.compare(value)
        if not apart:
            bases[at] = "lifted"
    witness = d.value_breaking(found)
    if witness is not None:
        return d.broken(witness)
    every = all(bases)
    for check in checks:
        disagreement = (disagreement or _check_language_values(check)
                        or _check_term_values(check, truths, places, probes, joint))
        witness = d.value_breaking(found)
        if witness is not None:
            return d.broken(witness)
    if disagreement is None and proof and not every:
        disagreement, _ = _enumerate_lengths(checks, truths, places)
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
    if too_long:
        named = ", ".join(str(n) for n in too_long)
        return d.decision("unknown", f"the persisted form names the text lengths {named}, "
                                     f"past the longest probe text of {LONGEST_PROBE} code "
                                     f"points, so the term is not probed there and the terms' "
                                     f"answer is not taken as a proof")
    dollars = [(side.name, pattern) for _, side in sides for pattern in side.patterns
               if pattern_ends_at_dollar(pattern)]
    if dollars:
        name, pattern = dollars[0]
        return d.decision("unknown", f"the pattern {pattern!r} of {name} ends a match at $, "
                                     f"which also matches before a final newline, so the terms' "
                                     f"answer is not taken as a proof")
    flagged = [(side.name, pattern) for _, side in sides for pattern in side.patterns
               if pattern_flags(pattern)]
    if flagged:
        name, pattern = flagged[0]
        return d.decision("unknown", f"the pattern {pattern!r} of {name} sets the flag "
                                     f"{pattern_flags(pattern)}, which a term does not state, so "
                                     f"the terms' answer is not taken as a proof")
    # a lift stands only where the test it was read from is unchanged
    bases = [None if basis == "lifted" and not _lift_unchanged(lift) else basis
             for basis, lift in zip(bases, lift_of)]
    every = all(bases)
    assumptions = [_basis_entry(check.side.name, digest, basis, lift) if basis
                   else _assumption(d, check, record, digest)
                   for check, (record, _), basis, lift, digest
                   in zip(checks, read, bases, lift_of, digests)]
    if every:
        return d.decision(holds, _nothing_breaks(d.q.word, d.left.name, d.right.name), None,
                          assumptions)
    return d.decision("holds" if holds == "proven" else "unknown",
                      _sampled_reason(d, checks, bases), None, assumptions)


# ---- languages --------------------------------------------------------

def _listed(language) -> "tuple | None":
    """Every member a language lists, as many as it lists, or None when
    it lists none or what it gives is no listing."""
    try:
        members = language.members(sys.maxsize)
    except Exception:
        return None
    if members is None:
        return None
    try:
        return tuple(members)
    except TypeError:
        return None


def side_of(language, name: "str | None" = None) -> tuple:  # :draft
    """Intent:
        `(definition or None, Side)` of a language: the term its
        persisted form states under `term` (or the declined term under
        `term_declined`, as a definition of kind `term_declined`), and
        its membership, with the values its sampler draws and those it
        offers from `outside`, each within `SAMPLING_BUDGET` obols, its hazards, a seed fixed by
        its name, every member it lists, and the boundary values of the
        schema its persisted form states (`schema_probes`).
    """
    from .domain_relations import _guard_seed
    shown = name or f"L[{getattr(language, 'name', language)}]"
    try:
        form = language.to_json()
    except Exception:
        form = None
    definition = None
    probes: tuple = ()
    lengths: tuple = ()
    patterns: tuple = ()
    placed: tuple = ()
    if isinstance(form, dict):
        if isinstance(form.get(DECLINED), dict):
            definition = {"kind": DECLINED, **form[DECLINED]}
        elif "term" in form:
            definition = form["term"]
        probes, lengths, patterns, placed = schema_probes(form)
    seed = _guard_seed(shown)
    rng = random.Random(seed)
    draws: list = []
    sampled = offered = 0
    for _ in range(SAMPLING_BUDGET):
        try:
            draws.append(language.sample(rng))
        except Exception:
            break
        sampled += 1
    for _ in range(SAMPLING_BUDGET):
        try:
            value = language.outside(rng)
        except Exception:
            break
        if value is None:
            break
        draws.append(value)
        offered += 1
    try:
        draws.extend(h.value for h in language.hazards())
    except Exception:
        pass
    unique = list({_key(v): v for v in draws}.values())
    return definition, Side(shown, language.contains, tuple(unique), _listed(language), seed,
                            probes, lengths, (sampled, offered), patterns, placed)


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
        term, else as `decide` decides it. The backstop bounds the
        reading of both languages and the decision together.

    Raises:
        ValueError: the word is not one of `WORDS`.
    """
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS
    if word not in WORDS:
        raise ValueError(f"a relation word is one of {', '.join(WORDS)}, not {word!r}")
    problem = _amount_problem(budget, backstop_seconds)
    if problem is not None:
        return Decision("unknown", problem, route=ROUTE)
    backstop = float(EXTENSIVE_TIMEOUT_SECONDS if backstop_seconds is None else backstop_seconds)
    spend = DEFAULT_BUDGET if budget is None else budget
    started = time.monotonic()
    read = _bounded(lambda: (side_of(left), side_of(right)), backstop, spend, started)
    if isinstance(read, Decision):
        return read
    (a_term, a), (b_term, b) = read
    for term, side in ((a_term, a), (b_term, b)):
        if term is None:
            return Decision("unknown", f"{side.name} states no term", route=ROUTE)
    question = Question(word, a_term, b_term, text)
    if not isinstance(text, str) or text not in TEXT_READINGS:
        return decide(question, a, b, budget=budget, backstop_seconds=backstop)
    return _decide_from(question, a, b, spend, backstop, started)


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


__all__ = ["DECLINED", "DEFAULT_BUDGET", "FORMAT_PROBES", "LONGEST_PROBE", "NO_Z3", "ONLY_PAIRS", "PROBE_SCALARS", "PROBE_TEXTS",
           "PYTHON",
           "LENGTH_SHARE", "Question", "ROUTE", "SAMPLING_BUDGET", "Side", "TEXT_READINGS", "TextReading", "WORDS",
           "decide", "is_value", "pattern_ends_at_dollar", "pattern_flags", "pattern_texts",
           "relate", "same",
           "schema_probes", "side_of",
           "standard_assumptions", "term_contains"]
