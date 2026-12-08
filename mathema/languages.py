# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Language domains: the values `for s in L[ascii]` admits.

A numeric domain is a set of numbers a claim quantifies over. A
language domain is the same thing for strings and structured values:
a named set with a membership test, a generator, the hazard values a
probe must visit, and an explanation of why a value is not a member.
The name is what a claim writes (`L[ascii]`, `L[latin-1]`), and the
`Language` protocol below is what stands behind it.

Core ships no language of its own. A name resolves through, in
order, an in-process registration (`register_language`), a package's
`mathema.languages` entry point (the name is the language name), a
dotted path to a `Language` object, and the `mathema.language_adaptors`
adaptors (a callable turning an imported object, a schema class say,
into a `Language`, or `None` for "not mine"), which is how a dotted
reference such as `L[myapp.models.Order]` resolves. The alphabets and
predicate languages (`ascii`, `latin-1`, `unicode`, `json`, ...) are
the `mathema-language` package's, installed as `mathema[language]`. An
unknown name refuses loudly with the vocabulary, never a silently
wider domain.

`StringLanguage` is the assembly kit for a language of `str` values:
a per-character test (an alphabet, every string over it a member, the
empty string included, the way a Kleene star reads) or a whole-string
test (a predicate, exactly what it accepts). `STRING_HAZARDS` is the
corpus every string language draws its hazards from.

Stdlib only, so the domain model, the sampler and the spec store can
all read a language without importing the symbolic engine.
"""
from __future__ import annotations

import functools
import importlib
import random
import string
import unicodedata
import warnings
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Callable, Iterable, Protocol, runtime_checkable

from ._sampling import _STRING_SPECIALS
from .domain import InvalidDomain, LanguageRef

LANGUAGE_GROUP = "mathema.languages"
ADAPTOR_GROUP = "mathema.language_adaptors"

#: what a member of a language IS, in the parameter-kind vocabulary
#: `analysis.param_kinds` uses, so a claim quantifying an `int`
#: parameter over a string language can be flagged. A `row` is one
#: record of a schema, a `table` a frame of named, equal-length
#: columns whose rows are such records.
KINDS = ("string", "mapping", "sequence", "object", "row", "table")

#: how much a language can be decided: a `finite` language is swept
#: point by point and can be proven; an `alphabet`, `regular` or
#: `predicate` language is sampled and holds at best; a `schema`
#: language lifts its fields for the derive route.
LEVELS = ("finite", "alphabet", "regular", "predicate", "schema")

#: the hazard kinds a string language reports: `empty` (the empty
#: string), `whitespace` (nothing but blanks), `control` (control,
#: format, combining and surrogate code points), `length` (a long
#: string), `encoding` (code points past an alphabet boundary) and
#: `text` (ordinary-looking text a parser tends to mishandle: a
#: number, a format string, a path, an injection). A structured
#: language adds `null` (a missing value where one is allowed),
#: `extremity` (a numeric field at its bounds), `duplicate` (repeated
#: keys or rows), `layout` (a physical layout, chunked or sliced),
#: `time` (a timestamp at a boundary) and `shape` (an empty, single-row
#: or wide table).
HAZARD_KINDS = ("empty", "whitespace", "control", "length", "encoding", "text",
                "null", "extremity", "duplicate", "layout", "time", "shape")


@dataclass(frozen=True)
class Problem:
    """Why a value is not a member: where in the value (`path`, empty
    for the value itself, `[3]` for a character, `field` for a schema
    field), the predicate it failed, and the offending piece."""
    path: str
    predicate: str
    value: object


@dataclass(frozen=True)
class HazardValue:
    """One value a probe over the language must visit: its hazard
    `kind` (one of `HAZARD_KINDS`), the value, and a short note."""
    kind: str
    value: object
    note: str = ""


def _codes_text(codes: tuple) -> str:
    """`2`, `0 or 1`, `0, 1 or 2`: exit codes as a sentence lists them."""
    shown = [str(c) for c in codes]
    if len(shown) == 1:
        return shown[0]
    return ", ".join(shown[:-1]) + " or " + shown[-1]


def _exits_with(codes: tuple) -> "Callable[[BaseException], bool]":
    """A test on a raised `SystemExit`: whether its exit status is one
    of `codes`."""
    from ._exits import exit_code
    wanted = frozenset(codes)
    return lambda exc: isinstance(exc, SystemExit) and exit_code(exc) in wanted


def _raise_matches(raises, when, exc: BaseException) -> bool:
    """Whether `exc` is an instance of `raises` (a class or a tuple of
    classes) that `when` accepts, every instance when `when` is None."""
    if not raises or not isinstance(exc, raises):
        return False
    if when is None:
        return True
    try:
        return bool(when(exc))
    except Exception:
        return False


@dataclass(frozen=True)
class Refusal:
    """How a function refuses a value outside a language, when the
    language declares it: a raise of `raises` (an exception class or a
    tuple of them) that `when` accepts (any such raise when `when` is
    None), or a return `returns` accepts (no return is a refusal when
    `returns` is None). `text` names the refusal in a witness.
    `Refusal.exit(2)` is a command-line parser's refusal, `SystemExit`
    with exit code 2."""
    text: str
    raises: "type | tuple" = ()
    when: "Callable[[BaseException], bool] | None" = None
    returns: "Callable[[object], bool] | None" = None

    def matches_raise(self, exc: BaseException) -> bool:
        """Whether raising `exc` is this refusal."""
        return _raise_matches(self.raises, self.when, exc)

    def matches_return(self, value) -> bool:
        """Whether returning `value` is this refusal."""
        if self.returns is None:
            return False
        try:
            return bool(self.returns(value))
        except Exception:
            return False

    @classmethod
    def exit(cls, *codes: int) -> "Refusal":
        """The refusal `SystemExit` with one of the exit `codes`."""
        return cls(f"SystemExit (exit code {_codes_text(codes)})",
                   raises=SystemExit, when=_exits_with(codes))


@dataclass(frozen=True)
class DefinedAnswer:
    """What counts as a function answering a member of a language, when
    the language declares it: a return `returns` accepts (any return
    when `returns` is None), or a raise of `raises` (an exception class
    or a tuple of them) that `when` accepts (no raise is an answer when
    `raises` is empty). `text` names the answer in a witness.
    `DefinedAnswer.exit(0, 1)` is a command-line program's answer: a
    return, or `SystemExit` with exit code 0 or 1."""
    text: str
    raises: "type | tuple" = ()
    when: "Callable[[BaseException], bool] | None" = None
    returns: "Callable[[object], bool] | None" = None

    def matches_raise(self, exc: BaseException) -> bool:
        """Whether raising `exc` is this answer."""
        return _raise_matches(self.raises, self.when, exc)

    def matches_return(self, value) -> bool:
        """Whether returning `value` is this answer."""
        if self.returns is None:
            return True
        try:
            return bool(self.returns(value))
        except Exception:
            return False

    @classmethod
    def exit(cls, *codes: int) -> "DefinedAnswer":
        """The answer a return, or `SystemExit` with one of the exit
        `codes`."""
        return cls(f"a return, or SystemExit (exit code {_codes_text(codes)})",
                   raises=SystemExit, when=_exits_with(codes))


@runtime_checkable
class Language(Protocol):
    """One language: a named set of values a claim can quantify over.

    `name` is what a claim writes inside `L[...]`; `kind` says what a
    member is (one of `KINDS`); `level` says how far the engine can
    decide it (one of `LEVELS`). `contains` is membership, `explain`
    the reason for a refusal, `sample` one random member, `members`
    every member when there are at most `limit` of them (else `None`,
    never a prefix), `hazards` the members a probe must visit,
    `outside` a non-member near the boundary or `None`, `shrink`
    smaller members reached from a failing one, `fields` the one-deep
    field domains of a schema language (else `None`), `render` the
    domain text, and `to_json` the persisted form (JSON Schema where
    the language can be written as one).

    Two members are optional. `refusal`, a `Refusal`, is how a function
    over the language refuses a value outside it, which
    `excluded_outside_domain` checks for in place of any raise.
    `defined_answer`, a `DefinedAnswer`, is what counts as answering a
    member, which `is_language_defined` checks for in place of no
    unguarded crash. Either may be absent or None."""

    name: str
    kind: str
    level: str

    def contains(self, value) -> bool: ...

    def explain(self, value) -> "list[Problem] | None": ...

    def sample(self, rng: random.Random): ...

    def members(self, limit: int) -> "tuple | None": ...

    def hazards(self) -> tuple: ...

    def outside(self, rng: random.Random): ...

    def shrink(self, value) -> Iterable: ...

    def fields(self) -> "dict | None": ...

    def render(self, ascii_mode: bool) -> str: ...

    def to_json(self) -> dict: ...


_REQUIRED_CALLABLES = ("contains", "explain", "sample", "members", "hazards",
                       "outside", "shrink", "fields", "render", "to_json")


def language_problems(obj: object) -> list[str]:
    """Intent:
        Every way `obj` fails the `Language` protocol, as readable
        strings; an empty list means it conforms. The registry checks
        a registered or adapted language through this before serving
        it, so a broken third-party language is refused with a reason
        rather than crashing a probe.
    """
    problems: list[str] = []
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not name:
        problems.append("language: missing a non-empty str 'name'")
    if getattr(obj, "kind", None) not in KINDS:
        problems.append(f"language: 'kind' must be one of {KINDS}")
    if getattr(obj, "level", None) not in LEVELS:
        problems.append(f"language: 'level' must be one of {LEVELS}")
    for member in _REQUIRED_CALLABLES:
        target = getattr(obj, member, None)
        if target is None:
            problems.append(f"language: missing {member!r}")
        elif not callable(target):
            problems.append(f"language: {member!r} is not callable")
    for member, kit in (("refusal", Refusal), ("defined_answer", DefinedAnswer)):
        declared = getattr(obj, member, None)
        if declared is not None and not isinstance(declared, kit):
            problems.append(f"language: {member!r} must be a {kit.__name__} or None")
    return problems


# --- the string hazard corpus -----------------------------------------

def _hazard_kind(s: str) -> str:
    """The hazard kind of one corpus string, from its content."""
    if s == "":
        return "empty"
    if s.isspace():
        return "whitespace"
    if len(s) >= 1024:
        return "length"
    if any(unicodedata.category(c) in ("Cc", "Cf", "Mn", "Cs") for c in s):
        return "control"
    if any(ord(c) >= 0x80 for c in s):
        return "encoding"
    return "text"


_HAZARD_NOTES = {
    "": "the empty string",
    "A" * 4096: "a long string",
    "\x00": "NUL",
    "\x7f": "DEL",
    "​": "a zero-width space",
    "á": "a combining mark",
    "﻿": "a byte-order mark",
    "‮": "a right-to-left override",
    "\ud800": "a lone surrogate, which no codec can encode",
    "\x80": "the first code point past 0x7f",
    "\xff": "code point 0xff",
    "Ā": "the first code point past 0xff",
}

#: the shared corpus (`_sampling._STRING_SPECIALS`, the fuzz family's
#: own inputs) plus the alphabet boundaries and the format code points
#: a language sampler must reach, each tagged with its hazard kind.
STRING_HAZARDS: tuple = tuple(
    HazardValue(_hazard_kind(s), s, _HAZARD_NOTES.get(s, ""))
    for s in list(_STRING_SPECIALS) + [
        "﻿", "‮", "\ud800", "\x80", "\xff", "Ā"])


# --- string languages -------------------------------------------------

#: the default character pool a `StringLanguage` draws random members
#: from: printable ascii plus the two control code points at its ends
_ASCII_POOL = string.printable + "\x00\x7f"


def _draw_length(rng: random.Random) -> int:
    """A member length: short most of the time, occasionally long
    enough to reach buffer-sized behaviour."""
    if rng.random() < 0.1:
        return rng.randint(64, 300)
    return rng.randint(0, 12)


@dataclass(frozen=True)
class StringLanguage:
    """A language of `str` values, defined by a per-character test
    (`char_ok`, an alphabet: every string over it is a member, the
    empty string included) or a whole-string test (`accepts`, a
    predicate: exactly the strings it accepts). `pool` is the
    character pool random members are drawn from, `generate` an
    optional generator for a predicate language whose members are
    not reachable by drawing characters (a JSON document), and
    `outside_pool` characters known to lie outside the language, for
    a near non-member. `schema` is merged into the persisted form.
    `refusal` and `defined_answer` are the optional declarations the
    `Language` protocol describes."""
    name: str
    level: str = "alphabet"
    char_ok: "Callable[[str], bool] | None" = None
    accepts: "Callable[[str], bool] | None" = None
    pool: str = _ASCII_POOL
    generate: "Callable[[random.Random], str] | None" = None
    outside_pool: str = ""
    schema: dict = field(default_factory=dict)

    kind: str = "string"
    refusal: "Refusal | None" = None
    defined_answer: "DefinedAnswer | None" = None

    def contains(self, value) -> bool:
        if not isinstance(value, str):
            return False
        if self.accepts is not None:
            try:
                return bool(self.accepts(value))
            except Exception:
                return False
        assert self.char_ok is not None
        return all(self.char_ok(c) for c in value)

    def explain(self, value) -> "list[Problem] | None":
        if self.contains(value):
            return None
        if not isinstance(value, str):
            return [Problem("", "str", value)]
        if self.char_ok is not None:
            for i, c in enumerate(value):
                if not self.char_ok(c):
                    return [Problem(f"[{i}]", f"{self.name} alphabet", c)]
        return [Problem("", self.name, value)]

    def sample(self, rng: random.Random) -> str:
        if self.generate is not None:
            for _ in range(20):
                s = self.generate(rng)
                if self.contains(s):
                    return s
        for _ in range(20):
            s = "".join(rng.choice(self.pool) for _ in range(_draw_length(rng)))
            if self.contains(s):
                return s
        members = [h.value for h in self.hazards()]
        return rng.choice(members) if members else ""

    def members(self, limit: int) -> "tuple | None":
        return None

    def hazards(self) -> tuple:
        members = [h for h in STRING_HAZARDS if self.contains(h.value)]
        if not any(h.kind == "length" for h in members) and self.pool:
            # the corpus's long string is outside a narrow alphabet, so a
            # long member is built from the alphabet's own first character
            long = self.pool[0] * 4096
            if self.contains(long):
                members.append(HazardValue("length", long, "a long member"))
        return tuple(members)

    def outside(self, rng: random.Random):
        candidates = [h.value for h in STRING_HAZARDS if not self.contains(h.value)]
        if self.outside_pool:
            inside = self.sample(rng)
            at = rng.randint(0, len(inside))
            mutated = inside[:at] + rng.choice(self.outside_pool) + inside[at:]
            if not self.contains(mutated):
                candidates.append(mutated)
        return rng.choice(candidates) if candidates else None

    def shrink(self, value) -> Iterable:
        """Smaller members, one at a time and the largest deletions
        first (the whole value, then halves, quarters and so on down to
        single characters), then each character replaced by a simpler
        one; a caller that stops at the first useful candidate checks
        only the candidates before it."""
        if not isinstance(value, str):
            return
        seen = {value}
        n = len(value)
        size = max(1, n)
        while size >= 1:
            for i in range(0, n, size):
                s = value[:i] + value[i + size:]
                if s not in seen and self.contains(s):
                    seen.add(s)
                    yield s
            size //= 2
        for i in range(n):
            for simpler in ("a", " ", "0"):
                if value[i] != simpler:
                    s = value[:i] + simpler + value[i + 1:]
                    if s not in seen and self.contains(s):
                        seen.add(s)
                        yield s

    def fields(self) -> "dict | None":
        return None

    def render(self, ascii_mode: bool = True) -> str:
        return f"L[{self.name}]"

    def to_json(self) -> dict:
        return {"type": "string", "language": self.name, "level": self.level,
                **self.schema}


# --- the registry -----------------------------------------------------

_REGISTRY: dict = {}


class UnknownLanguage(InvalidDomain):
    """Raised when `L[<name>]` names no language: not registered in
    this process, not served by a `mathema.languages` entry point, and
    (for a dotted name) not importable or not accepted by any
    `mathema.language_adaptors` adaptor. The message lists the
    vocabulary, the groups and the package that ships the common
    languages, so the remedy is in the error."""

    def __init__(self, name: str, vocabulary: tuple, detail: str = ""):
        self.name = name
        self.vocabulary = vocabulary
        known = (", ".join(vocabulary) if vocabulary
                 else "none in this process")
        hint = (f"; a dotted name is imported and offered to the "
                f"{ADAPTOR_GROUP!r} adaptors" if "." in name else
                f"; a package adds one under the {LANGUAGE_GROUP!r} "
                f"entry-point group, and 'pip install \"mathema[language]\"' "
                f"brings the built-in alphabets and languages")
        super().__init__(
            f"unknown language L[{name}]: known languages are {known}"
            + hint + (f" ({detail})" if detail else ""))


class LibraryNotInstalled(UnknownLanguage):  # :draft
    """Raised when `L[<name>]` cannot resolve because a library its
    language or adaptor needs is not installed. `reason` names the
    library and, when the failing import says which, the extra that
    installs it."""

    def __init__(self, name: str, library: str, extra: "str | None" = None):
        self.name = name
        self.vocabulary = ()
        self.library = library
        self.extra = extra
        self.reason = (f"L[{name}] needs {library}, which is not installed"  # :draft
                       + (f"; install mathema-language[{extra}]" if extra else ""))  # :draft
        InvalidDomain.__init__(self, self.reason)


def _missing_library(exc: BaseException) -> "tuple[str, str | None] | None":  # :draft
    """`(library, extra)` when a load failure says a library is not
    installed through a `missing_library` attribute (and optionally an
    `extra` one), else `None`."""
    library = getattr(exc, "missing_library", None)
    if not isinstance(library, str) or not library:
        return None
    extra = getattr(exc, "extra", None)
    return library, extra if isinstance(extra, str) and extra else None


#: languages and adaptors whose load failed for a library not installed,
#: by entry-point name: `(library, extra)`
_UNLOADED_LANGUAGES: dict = {}
_UNLOADED_ADAPTORS: dict = {}


REFINEMENT_GROUP = "mathema.language_refinements"

#: refinements registered in this process, by key
_REFINEMENTS: dict = {}


@functools.lru_cache(maxsize=1)
def _discovered_refinements() -> dict:
    return {ep.name: ep for ep in entry_points(group=REFINEMENT_GROUP)}


_GENERATION = [0]

#: the language an adaptor made for each dotted name, with what it was
#: made from: `{name: (object, adaptors, generation, language, source)}`
_ADAPTED: dict = {}


def _changed() -> None:
    """Note that a registration changed, so anything resolved before
    it is resolved again."""
    _GENERATION[0] += 1


def generation() -> int:
    """A number that changes whenever a language or a refinement is
    registered or removed in this process."""
    return _GENERATION[0]


def register_refinement(key: str,
                        refine: Callable[[Language, object], Language]) -> None:
    """Intent:
        Serve the refinement `key` inside `L[...]` in this process:
        `refine(language, interval)` returns the language refined to
        the members whose measure lies in the interval. An in-process
        registration wins over an entry point of the same key.
    """
    _REFINEMENTS[key] = refine
    _changed()


def unregister_refinement(key: str) -> None:
    """Remove an in-process refinement registration."""
    _REFINEMENTS.pop(key, None)
    _changed()


def _refinement(key: str):
    if key in _REFINEMENTS:
        return _REFINEMENTS[key]
    ep = _discovered_refinements().get(key)
    if ep is None:
        return None
    try:
        return ep.load()
    except Exception as e:
        warnings.warn(f"mathema: language refinement {ep.value!r} registered "
                      f"under {key!r} failed to load ({e!r}), skipping it",
                      stacklevel=2)
        return None


def refinement_keys() -> tuple:
    """Every refinement key `L[...]` accepts in this process: the
    in-process registrations and the entry points, sorted. mathema
    itself registers none."""
    return tuple(sorted(set(_REFINEMENTS) | set(_discovered_refinements())))


class UnknownRefinement(UnknownLanguage):
    """Raised when a piece states a refinement no registered language
    refinement serves (`L[json, depth <= 6]` with nothing registered
    under `depth`); the message names the keys that are known and the
    group a package registers one under."""

    def __init__(self, ref, key: str):
        self.key = key
        known = ", ".join(refinement_keys()) or "none in this process"
        InvalidDomain.__init__(
            self,
            f"L[{ref.text}]: no language refinement is registered under "
            f"{key!r}; known keys are {known}; a package adds one under the "
            f"{REFINEMENT_GROUP!r} entry-point group, and "
            f"'pip install \"mathema[language]\"' brings len, depth, nodes "
            f"and width")
        self.name = ref.text
        self.vocabulary = refinement_keys()


@dataclass(frozen=True)
class PredicateWord:
    """One predicate word `L[...]` accepts, `starts with` say, and
    everything core needs to read, render and refuse it without knowing
    what it means.

    `word` is the canonical spelling, lower-case words; it is matched
    regardless of case, spacing and underscores. `refine(language,
    arguments, negated)` returns the language of the members of
    `language` the predicate holds of (or, negated, does not), the
    arguments as their canonical texts; it may read the arguments by
    the kind of language it is given. `sugar` lists the operators that
    read as this word (`^=`), `keyword` allows the spelling `word
    "text"`, and `arguments(arguments, sugar)` returns the canonical
    argument texts or raises `ValueError` saying why they are refused
    (`sugar` is the operator the predicate was written with, or None).

    `applies(language)` says whether the word has a meaning over a base
    language (every language when None). Where it has none the claim is
    refused with `kinds`, the phrases naming what the word applies to
    (`a path`, `a date`), one of `examples` (a phrase mapped to the
    text of a language using the word there) and `suggest(base,
    arguments)`, the text of the language the author probably meant, or
    None. `base` is None when an object was named as a language by
    itself (`L[app.SLUG]`) and the word reading the `in` operator is
    asked what was meant.

    `reads_call(callable_object)` says whether the truth of a call in
    code is this predicate of the text passed to it: given the object a
    function calls (the bound method `PAT.fullmatch` of a compiled
    pattern, say), it returns the canonical argument texts under which
    `word (arguments)` holds of a text exactly when the call succeeds
    on it, or None when the word does not read that call."""
    word: str
    refine: Callable
    sugar: tuple = ()
    keyword: bool = False
    arguments: "Callable | None" = None
    applies: "Callable | None" = None
    kinds: tuple = ()
    examples: dict = field(default_factory=dict)
    suggest: "Callable | None" = None
    reads_call: "Callable | None" = None


@dataclass(frozen=True)
class AlphabetConstructor:
    """What builds the language an alphabet expression heads (`L[lower
    + digit + "_"]`, every string over the combined alphabet).
    `build(pieces)` returns the language for `("name", name)` and
    `("char", character)` pieces, or raises `ValueError` saying which
    piece it refuses; `order(pieces)` returns the same pieces in the
    order the expression is written in (written order when None)."""
    build: Callable
    order: "Callable | None" = None


_ALPHABETS: list = []


def register_alphabet_constructor(constructor: AlphabetConstructor) -> None:
    """Serve alphabet expressions in this process with `constructor`.
    An in-process registration wins over an entry point; a package
    registers an `AlphabetConstructor` under the
    `mathema.language_refinements` entry-point group."""
    _ALPHABETS[:] = [constructor]
    _changed()


def unregister_alphabet_constructor() -> None:
    """Remove the in-process alphabet constructor."""
    _ALPHABETS.clear()
    _changed()


@functools.lru_cache(maxsize=1)
def _discovered_alphabet_constructor() -> "AlphabetConstructor | None":
    for name, ep in sorted(_discovered_refinements().items()):
        try:
            loaded = ep.load()
        except Exception:
            continue
        if isinstance(loaded, AlphabetConstructor):
            return loaded
    return None


def alphabet_constructor() -> "AlphabetConstructor | None":
    """The alphabet constructor serving this process, or None."""
    return _ALPHABETS[0] if _ALPHABETS else _discovered_alphabet_constructor()


#: predicate words registered in this process, by matching key
_PREDICATES: dict = {}


def register_predicate(word: PredicateWord) -> None:
    """Intent:
        Serve the predicate `word` inside `L[...]` in this process. An
        in-process registration wins over an entry point of the same
        word. A package registers a `PredicateWord` under the
        `mathema.language_refinements` entry-point group, beside the
        measure refinements.
    """
    from .domain import predicate_key
    _PREDICATES[predicate_key(word.word)] = word
    _changed()


def unregister_predicate(word: str) -> None:
    """Remove an in-process predicate registration."""
    from .domain import predicate_key
    _PREDICATES.pop(predicate_key(word), None)
    _changed()


@functools.lru_cache(maxsize=1)
def _discovered_predicates() -> dict:
    """The predicate words the entry points register, by matching key;
    an entry that fails to load is skipped with a warning."""
    from .domain import predicate_key
    found: dict = {}
    for name, ep in _discovered_refinements().items():
        try:
            loaded = ep.load()
        except Exception as e:
            warnings.warn(f"mathema: language refinement {ep.value!r} registered "
                          f"under {name!r} failed to load ({e!r}), skipping it",
                          stacklevel=2)
            continue
        if isinstance(loaded, PredicateWord):
            found[predicate_key(loaded.word)] = loaded
    return found


def predicate_words() -> tuple:
    """Every predicate word `L[...]` accepts in this process, sorted by
    word. mathema itself registers none."""
    words = {**_discovered_predicates(), **_PREDICATES}
    return tuple(sorted(words.values(), key=lambda w: w.word))


def predicate_word(word: str) -> "PredicateWord | None":
    """The registered predicate `word` names, however it is cased,
    spaced or underscored, or None."""
    from .domain import predicate_key
    key = predicate_key(word)
    return _PREDICATES.get(key) or _discovered_predicates().get(key)


def word_reading_call(callee) -> "tuple | None":
    """Intent:
        `(word, arguments)` for the registered predicate word that
        reads a call of the object `callee`, the arguments as the word
        gives them, or None when no word reads it. A word whose hook
        raises is skipped.
    """
    for word in predicate_words():
        if word.reads_call is None:
            continue
        try:
            arguments = word.reads_call(callee)
        except Exception:
            continue
        if arguments is not None:
            return word, tuple(str(a) for a in arguments)
    return None


def word_for_sugar(operator: str) -> "PredicateWord | None":
    """The registered predicate the operator reads as, or None."""
    return next((w for w in predicate_words() if operator in w.sugar), None)


def _as_a_predicate(name: str) -> "str | None":
    """The language an object named as a language was probably meant
    as: the text the word reading the `in` operator suggests for the
    object as its argument, or None when no such word offers one."""
    word = word_for_sugar("in")
    if word is None or word.suggest is None:
        return None
    try:
        meant = word.suggest(None, (name,))
    except Exception:
        return None
    return meant if isinstance(meant, str) and meant else None


def _edit_distance(a: str, b: str) -> int:
    """The number of single-character insertions, deletions and
    substitutions that turn `a` into `b`."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


#: how many edits apart an unknown word may be from a registered one
#: and still be offered as it
_NEAR_WORD = 2


def _listed(phrases) -> str:
    """`a`, `a or b`, `a, b or c`: alternatives as a sentence lists them."""
    shown = list(phrases)
    if len(shown) <= 1:
        return "".join(shown)
    return ", ".join(shown[:-1]) + " or " + shown[-1]


def _with_predicate(ref, old, new: PredicateWord) -> str:
    """The text of `ref` with the predicate `old` stated under the
    registered word `new`, its arguments as that word writes them."""
    from .domain import Predicate
    arguments = old.arguments
    if new.arguments is not None:
        try:
            arguments = tuple(new.arguments(arguments, None))
        except ValueError:
            pass
    kept = {p for p in ref.predicates if p != old} | {
        Predicate(new.word, arguments, old.negated)}
    return f"L[{LanguageRef(ref.name, ref.refinements, tuple(sorted(kept))).text}]"


class UnknownPredicate(UnknownRefinement):
    """Raised when a piece applies a predicate no registered word
    serves; a registered word a couple of edits away is offered as the
    whole language rewritten with it."""

    def __init__(self, ref, predicate):
        from .domain import predicate_key
        self.key = predicate.word
        self.suggestion = None
        key = predicate_key(predicate.word)
        near = sorted((_edit_distance(key, predicate_key(w.word)), w.word, w)
                      for w in predicate_words())
        said = f"L[{ref.text}]: '{predicate.word}' is not a registered predicate"
        if near and near[0][0] <= _NEAR_WORD:
            self.suggestion = _with_predicate(ref, predicate, near[0][2])
            said += f". Did you mean {self.suggestion}?"
        else:
            known = ", ".join(w.word for w in predicate_words()) or "none in this process"
            said += (f"; known predicates are {known}; a package adds one under "
                     f"the {REFINEMENT_GROUP!r} entry-point group")
        InvalidDomain.__init__(self, said)
        self.name = ref.text
        self.vocabulary = tuple(w.word for w in predicate_words())


class MeaninglessPredicate(InvalidDomain):
    """Raised when a piece applies a registered predicate to a base
    language the word has no meaning over. The message names the word
    and the base, the kinds the word applies to with an example, and,
    when the word offers one, the language the author probably meant
    (`suggestion`; `example` is the example shown)."""

    def __init__(self, ref, predicate, word: PredicateWord):
        self.key = word.word
        self.example = next(iter(word.examples.values()), None)
        try:
            self.suggestion = (word.suggest(ref.name, predicate.arguments)
                               if word.suggest is not None else None)
        except Exception:
            self.suggestion = None
        said = f"L[{ref.text}]: '{word.word}' has no meaning for L[{ref.name}]"
        if word.kinds:
            said += f": it applies to {_listed(word.kinds)}"
        if self.example:
            said += f", for example {self.example}"
        said += "."
        if self.suggestion:
            said += f" Did you mean {self.suggestion}?"
        super().__init__(said)


#: how many measures inside (or past) a bound are tried when no member
#: has the bound's own measure
_NEAREST = 3


class RefinedLanguage:
    """The members of `base` whose `measure` lies in `interval`, the
    kit a refinement key is built from (`L[ascii, len <= 80]` is
    `RefinedLanguage(ascii, "len", [0, 80], measure=len)`). Random
    members come from the base by rejection, then from `build(rng, n)`,
    a base member of measure exactly `n`, when given. The members at
    each bound are hazards, from `plain(n)` (a simplest member of
    measure `n`, which may or may not be a base member) where given, else
    built, each of kind `hazard_kind`, and a base member one past a
    bound is the outside draw; where no member has a bound's measure
    exactly, the nearest within a few steps inside (or past) it stands
    in. `schema` is merged into the persisted
    form (`{"maxLength": 80}`). A value the measure cannot be taken of
    is not a member. The base's `refusal` and `defined_answer` carry
    over."""

    def __init__(self, base, key: str, interval, *, measure, plain=None, build=None,
                 schema: "dict | None" = None, hazard_kind: str = "shape") -> None:
        from .domain import refinement_range, render_refinement
        self.base = base
        self.key = key
        self.interval = interval
        self.measure = measure
        self._plain_of = plain
        self._build_of = build
        self._schema = dict(schema or {})
        self.hazard_kind = hazard_kind
        self.lo, self.hi = refinement_range(interval)
        self.bound_text = render_refinement(key, interval)
        self.name = f"{base.name}, {self.bound_text}"
        self.kind = base.kind
        self.level = base.level
        self.refusal = getattr(base, "refusal", None)
        self.defined_answer = getattr(base, "defined_answer", None)

    def _measured(self, value):
        try:
            return self.measure(value)
        except Exception:
            return None

    def _fits(self, value) -> bool:
        n = self._measured(value)
        return n is not None and n >= self.lo and (self.hi is None or n <= self.hi)

    def contains(self, value) -> bool:
        return self._fits(value) and bool(self.base.contains(value))

    def explain(self, value):
        if self.base.contains(value) and not self._fits(value):
            return [Problem("", self.bound_text, value)]
        return self.base.explain(value)

    def _member_of(self, rng: random.Random, n: int):
        """A base member of measure exactly `n`, or None."""
        if n < 0:
            return None
        if self._plain_of is not None:
            try:
                candidate = self._plain_of(n)
            except Exception:
                candidate = None
            if candidate is not None and self.base.contains(candidate) \
                    and self._measured(candidate) == n:
                return candidate
        if self._build_of is not None:
            try:
                candidate = self._build_of(rng, n)
            except Exception:
                candidate = None
            if candidate is not None and self.base.contains(candidate) \
                    and self._measured(candidate) == n:
                return candidate
        return None

    def sample(self, rng: random.Random):
        for _ in range(50):
            value = self.base.sample(rng)
            if self._fits(value):
                return value
        top = self.hi if self.hi is not None else self.lo + 40
        for _ in range(20):
            value = self._member_of(rng, rng.randint(self.lo, max(self.lo, min(top, self.lo + 300))))
            if value is not None and self.contains(value):
                return value
        raise ValueError(f"L[{self.name}]: no member of this {self.key} was found")

    def members(self, limit: int):
        members = self.base.members(limit)
        if members is None:
            return None
        return tuple(m for m in members if self._fits(m))

    def hazards(self) -> tuple:
        """The members at each bound first, then the base's hazards
        that fit."""
        rng = random.Random(0)
        out: list = []
        seen: list = []
        top = self.hi if self.hi is not None else self.lo + 256
        for steps in (range(self.lo, min(self.lo + _NEAREST, top) + 1),
                      range(top, max(top - _NEAREST, self.lo) - 1, -1)):
            for n in steps:
                value = self._member_of(rng, n)
                if value is not None and self.contains(value):
                    if value not in seen:
                        seen.append(value)
                        at = "at the bound" if n in (self.lo, top) else "nearest the bound"
                        out.append(HazardValue(self.hazard_kind, value,
                                               f"a member of {self.key} {n}, {at}"))
                    break
        for h in self.base.hazards():
            try:
                repeated = h.value in seen
            except Exception:
                repeated = False
            if self.contains(h.value) and not repeated:
                out.append(h)
        return tuple(out)

    def outside(self, rng: random.Random):
        past = ([self.hi + i for i in range(1, _NEAREST + 1)] if self.hi is not None else []) \
            + [n for n in range(self.lo - 1, self.lo - 1 - _NEAREST, -1) if n >= 0]
        for n in past:
            value = self._member_of(rng, n)
            if value is not None and not self.contains(value):
                return value
        value = self.base.outside(rng)
        return None if value is None or self.contains(value) else value

    def shrink(self, value) -> Iterable:
        return (s for s in self.base.shrink(value) if self.contains(s))

    def fields(self):
        return self.base.fields()

    def render(self, ascii_mode: bool = True) -> str:
        return f"L[{self.name}]"

    def to_json(self) -> dict:
        out = dict(self.base.to_json())
        out.update(self._schema)
        return out


def register_language(name: str, language: Language) -> None:
    """Intent:
        Make `language` resolvable as `L[<name>]` in this process,
        the in-process half of the seam (the entry-point groups are
        the packaged half). A registration takes precedence over an
        entry point of the same name, and a language failing the
        protocol is refused with the reasons.

    Raises:
        ValueError: `language` does not satisfy `language_problems`.
    """
    problems = language_problems(language)
    if problems:
        raise ValueError(f"L[{name}] cannot be registered: "
                         + "; ".join(problems))
    _REGISTRY[name] = language
    _changed()


def unregister_language(name: str) -> None:
    """Remove an in-process registration; a name never registered is
    left alone."""
    _REGISTRY.pop(name, None)
    _changed()


@functools.lru_cache(maxsize=1)
def _discovered_languages() -> dict:
    return {ep.name: ep for ep in entry_points(group=LANGUAGE_GROUP)}


@functools.lru_cache(maxsize=1)
def _discovered_adaptors() -> tuple:
    return tuple(sorted(entry_points(group=ADAPTOR_GROUP), key=lambda ep: ep.name))


@functools.lru_cache(maxsize=None)
def _load_language(name: str):
    ep = _discovered_languages().get(name)
    if ep is None:
        return None
    try:
        language = ep.load()
    except Exception as e:
        missing = _missing_library(e)
        if missing is not None:
            _UNLOADED_LANGUAGES[name] = missing
        warnings.warn(f"mathema: language {ep.value!r} registered under "
                      f"{name!r} failed to load ({e!r}), skipping it",
                      stacklevel=2)
        return None
    problems = language_problems(language)
    if problems:
        warnings.warn(f"mathema: language {ep.value!r} registered under "
                      f"{name!r} does not satisfy the Language protocol "
                      f"({'; '.join(problems)}), skipping it", stacklevel=2)
        return None
    return language


@functools.lru_cache(maxsize=1)
def _loaded_adaptors() -> tuple:
    out = []
    _UNLOADED_ADAPTORS.clear()
    for ep in _discovered_adaptors():
        try:
            out.append((ep.name, ep.load()))
        except Exception as e:
            missing = _missing_library(e)
            if missing is not None:
                _UNLOADED_ADAPTORS[ep.name] = missing
            warnings.warn(f"mathema: language adaptor {ep.value!r} registered "
                          f"under {ep.name!r} failed to load ({e!r}), "
                          f"skipping it", stacklevel=2)
    return tuple(sorted(out, key=lambda item: (-_adaptor_priority(item[1]), item[0])))


def _adaptor_priority(adapt) -> int:
    """Intent:
        An adaptor's `__mathema_adaptor_priority__`, or 0 when it has
        none or it is not an int.
    """
    value = getattr(adapt, "__mathema_adaptor_priority__", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def language_adaptors() -> tuple:
    """The registered `mathema.language_adaptors` adaptors as
    `(name, adapt)` pairs, in the order they are asked: a higher
    `__mathema_adaptor_priority__` first (an int on the adaptor, 0 when
    absent), then by entry-point name. A library-specific adaptor (one
    that recognises a model class of its own library) sets a higher
    priority than a structural one (any dataclass), so a class both
    would accept goes to the specific one. An adaptor that fails to
    load is skipped with a warning."""
    return _loaded_adaptors()


def _import_dotted(name: str):
    """The object a dotted path names, importing the longest module
    prefix that imports and walking the rest, or `None`."""
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


#: the key of a language's persisted form that holds its regular-language
#: term
TERM_KEY = "term"


def _term_of(language) -> "dict | None":
    """Intent:
        The regular-language term a language's persisted form states
        under `TERM_KEY`, or under the earlier key `definition` when the
        form carries no `term`; None when it states neither or the form
        cannot be read.
    """
    try:
        form = language.to_json()
    except Exception:
        return None
    if not isinstance(form, dict):
        return None
    if TERM_KEY in form:
        return form[TERM_KEY]
    # a form with no `term` is read by the earlier key
    return form.get("definition")  # :draft


def language_vocabulary() -> tuple:
    """Every name `L[...]` resolves by name alone: the in-process
    registrations and the entry-point languages, sorted."""
    return tuple(sorted(set(_REGISTRY) | set(_discovered_languages())))


def resolve(ref) -> tuple:
    """Intent:
        `(language, source)` for a `LanguageRef` or a bare name, the
        source being `"registered"`, `"entry point <value>"`,
        `"object"` or `"adaptor <name>"`, in that precedence.

    Raises:
        UnknownLanguage: nothing serves the name.
    """
    if isinstance(ref, LanguageRef) and ref.refinements and not ref.predicates:
        language, source = resolve(LanguageRef(ref.name))
        for key, interval in ref.refinements:
            refine = _refinement(key)
            if refine is None:
                raise UnknownRefinement(ref, key)
            language = refine(language, interval)
        return language, source
    if isinstance(ref, LanguageRef) and ref.predicates:
        language, source = resolve(LanguageRef(ref.name, ref.refinements))
        for predicate in ref.predicates:
            word = predicate_word(predicate.word)
            if word is None:
                raise UnknownPredicate(ref, predicate)
            if word.applies is not None and not word.applies(language):
                raise MeaninglessPredicate(ref, predicate, word)
            try:
                language = word.refine(language, predicate.arguments, predicate.negated)
            except ValueError as e:
                # the word's own refusal, after the language it refuses
                raise InvalidDomain(f"L[{ref.text}]: {e}") from e
        return language, source
    name = ref.name if isinstance(ref, LanguageRef) else str(ref)
    if name in _REGISTRY:
        return _REGISTRY[name], "registered"
    from .domain import alphabet_pieces
    pieces = alphabet_pieces(name)
    if pieces is not None:
        constructor = alphabet_constructor()
        if constructor is None:
            raise UnknownLanguage(name, language_vocabulary(),
                                  "no alphabet constructor is registered")
        try:
            built = constructor.build(pieces)
        except ValueError as e:
            raise UnknownLanguage(name, language_vocabulary(), str(e)) from e
        problems = language_problems(built)
        if problems:
            raise UnknownLanguage(name, language_vocabulary(), "; ".join(problems))
        return built, "alphabet constructor"
    loaded = _load_language(name)
    if loaded is not None:
        return loaded, f"entry point {_discovered_languages()[name].value}"
    if name in _discovered_languages() and name in _UNLOADED_LANGUAGES:
        raise LibraryNotInstalled(name, *_UNLOADED_LANGUAGES[name])
    detail = ""
    if "." in name:
        from ._claim_reach import walk_refusal
        refused = walk_refusal(name)
        obj = _import_dotted(name) if refused is None else None
        if refused is not None:
            detail = refused
        elif obj is None:
            detail = "the dotted name does not import"
        else:
            if not language_problems(obj):
                return obj, "object"
            adaptors = _loaded_adaptors()
            made = _ADAPTED.get(name)
            if made is not None and made[0] is obj and made[1] is adaptors \
                    and made[2] == _GENERATION[0]:
                return made[3], made[4]
            for adaptor_name, adapt in adaptors:
                try:
                    adapted = adapt(obj)
                except Exception as e:
                    missing = _missing_library(e)
                    if missing is not None:
                        _UNLOADED_ADAPTORS.setdefault(adaptor_name, missing)
                    warnings.warn(f"mathema: language adaptor {adaptor_name!r} "
                                  f"failed on L[{name}] ({e!r}), skipping it",
                                  stacklevel=2)
                    continue
                if adapted is not None and not language_problems(adapted):
                    source = f"adaptor {adaptor_name}"
                    _ADAPTED[name] = (obj, adaptors, _GENERATION[0], adapted, source)
                    return adapted, source
            if _UNLOADED_ADAPTORS:
                raise LibraryNotInstalled(
                    name, *_UNLOADED_ADAPTORS[sorted(_UNLOADED_ADAPTORS)[0]])
            detail = ("the object imports but no adaptor accepts it"
                      if _loaded_adaptors() else
                      "the object imports but no language adaptor is installed")
            meant = _as_a_predicate(name)
            if meant is not None:
                detail += f". Did you mean {meant}?"
    raise UnknownLanguage(name, language_vocabulary(), detail)


def adapt_annotation(hint) -> "tuple | None":
    """Intent:
        `(language, adaptor_name)` for the first `mathema.language_adaptors`
        adaptor that turns an annotation object (`str`, a schema class,
        an `Annotated[...]`) into a language, or `None` when none does.
        This is how a parameter's own annotation infers a language
        domain: with no adaptor installed, nothing is inferred.
    """
    for adaptor_name, adapt in _loaded_adaptors():
        try:
            adapted = adapt(hint)
        except Exception as e:
            warnings.warn(f"mathema: language adaptor {adaptor_name!r} failed "
                          f"on annotation {hint!r} ({e!r}), skipping it",
                          stacklevel=2)
            continue
        if adapted is not None and not language_problems(adapted):
            return adapted, adaptor_name
    return None


def resolves(name: str) -> bool:
    """Whether `L[<name>]` resolves in this process, by name or by
    dotted path, without raising."""
    try:
        resolve(name)
    except InvalidDomain:
        return False
    return True


def resolve_language(ref: LanguageRef | str) -> Language:
    """The `Language` behind a `LanguageRef` or a bare name; see
    `resolve` for the precedence and the refusal."""
    return resolve(ref)[0]


def describe_language(ref: LanguageRef | str) -> dict:
    """The record's statement of a resolved language: its name, where
    it came from, its level and kind, and its persisted form, then the
    text of its `refusal` and of its `defined answer` when it declares
    them."""
    language, source = resolve(ref)
    out = {"name": ref.text if isinstance(ref, LanguageRef) else str(ref),
           "source": source, "level": language.level,
           "kind": language.kind, "schema": language.to_json()}
    refusal = getattr(language, "refusal", None)
    if refusal is not None:
        out["refusal"] = refusal.text
    answer = getattr(language, "defined_answer", None)
    if answer is not None:
        out["defined answer"] = answer.text
    return out


def derive_strategy(language) -> "tuple | None":
    """Intent:
        `(derive, refinements)` when the language, beneath any
        refinements wrapped around it, supplies a `derive` method: the
        method, and each refinement key mapped to the closed whole-number
        range `(lo, hi)` it keeps (`hi` None when unbounded, a key
        refined twice keeping the intersection). None when no layer
        supplies one.

    Notes:
        A strategy is called as `derive(param=, lhs=, relation=, rhs=,
        functions=, refinements=)` and returns a `ProofResult` or None.
    """
    refinements: dict = {}
    layer = language
    while isinstance(layer, RefinedLanguage):
        lo, hi = layer.lo, layer.hi
        if layer.key in refinements:
            seen_lo, seen_hi = refinements[layer.key]
            lo = max(lo, seen_lo)
            hi = seen_hi if hi is None else hi if seen_hi is None else min(hi, seen_hi)
        refinements[layer.key] = (lo, hi)
        layer = layer.base
    hook = getattr(layer, "derive", None)
    return (hook, refinements) if callable(hook) else None


__all__ = [
    "ADAPTOR_GROUP", "DefinedAnswer", "HAZARD_KINDS", "HazardValue", "Refusal",
    "KINDS", "LANGUAGE_GROUP", "LEVELS", "Language", "Problem",
    "STRING_HAZARDS", "StringLanguage", "UnknownLanguage",
    "REFINEMENT_GROUP", "RefinedLanguage", "UnknownRefinement",
    "AlphabetConstructor", "alphabet_constructor", "register_alphabet_constructor",
    "unregister_alphabet_constructor",
    "MeaninglessPredicate", "PredicateWord", "UnknownPredicate", "predicate_word",
    "predicate_words", "register_predicate", "unregister_predicate", "word_reading_call",
    "adapt_annotation", "describe_language", "language_adaptors", "language_problems",
    "derive_strategy", "refinement_keys", "register_refinement", "unregister_refinement",
    "language_vocabulary", "register_language", "resolve",
    "resolve_language", "resolves", "unregister_language",
]
