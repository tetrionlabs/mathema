# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A relation between languages is `proven` only where, on every side,
the term is the language from one source that mathema checks itself
when it decides: a membership test that is `relate.term_contains` of
the stated term, a core `StringLanguage` of a per-character test whose
term is every text over exactly the characters the test admits, or a
core `StringLanguage` of a whole-text test that lifts, through the
registered predicate word reading its one pattern match, to a definition
no value sets apart from the stated term. What a caller or a persisted
form merely asserts gives `holds`. The same rule holds for relations
between regular-language terms, decided through claim text, and for two
sides that share a name."""
import re
import time

import pytest

from mathema import claim, relate
from mathema.conjecture import check_conjectures
from mathema.languages import (PredicateWord, StringLanguage, register_language,
                               register_predicate, unregister_language, unregister_predicate)
from tests._relate_corpus import TEXT, CorpusLanguage, exact

ALL = [[0, 0x10FFFF]]


def _regular(ranges, lo=0, hi=None):
    return {"kind": "regular_language", "version": 1, "alphabet": ALL, "exact": True,
            "language": {"op": "repeat", "arg": {"op": "chars", "ranges": ranges},
                         "min": lo, "max": hi}}


REG_TEXT = _regular(ALL)
REG_12 = _regular(ALL, 0, 12)
REG_LOWER = _regular([[97, 122]])
SECRET = "zq7#k"


def _f(x):
    return x


def _lang(name, test, term, pool=(), every=None):
    return CorpusLanguage(name, test, term, pool=tuple(pool),
                          every=None if every is None else tuple(every))


def _built(name, definition, pool=(), every=None):
    language = _lang(name, None, definition, pool, every)
    language.contains = relate.term_contains(definition)
    return language


def _statuses(decided):
    return [(a["language"], a["status"]) for a in decided.assumptions or ()]


def _probe(text_, *languages):
    for language in languages:
        register_language(language.name, language)
    try:
        (probe,) = check_conjectures(_f, [claim(text_)])
    finally:
        for language in languages:
            unregister_language(language.name)
    return probe


# ---- regular-language terms through claim text --------------------------

@pytest.mark.parametrize("word", ["subset", "="])
def test_two_stated_regular_terms_never_prove_a_relation_through_claim_text(word):
    pytest.importorskip("z3")
    every = StringLanguage("sallx", accepts=lambda v: True, pool="ab", schema={"term": REG_TEXT})
    short = StringLanguage("s12x", accepts=lambda v: len(v) <= 12, pool="ab",
                           schema={"term": REG_TEXT})
    # plain membership: a text of length 13 is in the first and not the second
    assert every.contains("a" * 13) and not short.contains("a" * 13)
    probe = _probe(f"L[sallx] {word} L[s12x]", every, short)
    assert probe.verdict != "proven", (probe.note, probe.sketch)


def test_a_true_relation_between_stated_regular_terms_holds_through_claim_text():
    pytest.importorskip("z3")
    lower = StringLanguage("lowx", accepts=lambda v: all("a" <= c <= "z" for c in v), pool="ab",
                           schema={"term": REG_LOWER})
    every = StringLanguage("evx", accepts=lambda v: True, pool="ab", schema={"term": REG_TEXT})
    probe = _probe("L[lowx] subset L[evx]", lower, every)
    assert probe.verdict == "holds", (probe.note, probe.sketch)
    assert f"{probe.n} comparisons" in probe.note


def test_per_character_languages_whose_terms_are_their_characters_are_proven_through_claim_text():
    pytest.importorskip("z3")
    lower = StringLanguage("lowc", char_ok=lambda c: "a" <= c <= "z", pool="ab",
                           schema={"term": REG_LOWER})
    every = StringLanguage("evc", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    started = time.monotonic()
    probe = _probe("L[lowc] subset L[evc]", lower, every)
    assert probe.verdict == "proven", (probe.note, probe.sketch)
    statuses = {a["language"]: a["status"]
                for a in probe.meta["mathema.assumptions"]["definitions"]}
    assert set(statuses.values()) == {"by construction"}
    print(f"two per-character languages verified in {time.monotonic() - started:.1f} s")


def test_a_per_character_test_that_disagrees_with_its_term_is_stated():
    pytest.importorskip("z3")
    wrong = StringLanguage("wrongc", char_ok=lambda c: "a" <= c <= "y", pool="ab",
                           schema={"term": REG_LOWER})
    every = StringLanguage("evd", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    probe = _probe("L[wrongc] subset L[evd]", wrong, every)
    assert probe.verdict != "proven", (probe.note, probe.sketch)


# ---- sides that share a name -------------------------------------------

def test_two_sides_sharing_a_name_are_each_held_to_their_own_basis():
    pytest.importorskip("z3")
    stated = _lang("X", lambda v: isinstance(v, str) and len(v) <= 12, REG_TEXT, ["", "a"])
    built = _built("X", REG_TEXT, ["", "a"])
    assert relate.relate("=", stated, built).verdict != "proven"
    assert relate.relate("subset", built, stated).verdict != "proven"
    assert relate.relate("subset", stated, built).verdict != "proven"


# ---- what a caller or a form asserts ------------------------------------

def test_a_side_carries_no_basis_a_caller_can_set():
    with pytest.raises(TypeError):
        relate.Side("L[a]", lambda v: True, (), by_construction="interpreter")
    with pytest.raises(TypeError):
        relate.Side("L[a]", lambda v: True, (), lift={"definition": REG_TEXT, "read": "x"})


def test_decide_reads_a_stated_side_as_stated():
    pytest.importorskip("z3")
    question = relate.Question("subset", exact(TEXT), exact(TEXT))
    left = relate.Side("L[a]", lambda v: isinstance(v, str), ("", "a"))
    right = relate.Side("L[b]", lambda v: isinstance(v, str) and len(v) <= 12, ("", "a"))
    assert relate.decide(question, left, right).verdict in ("holds", "falsified")


def test_a_code_points_claim_in_a_persisted_form_is_not_a_basis():
    pytest.importorskip("z3")
    short = _lang("cpf", lambda v: isinstance(v, str) and len(v) <= 12, REG_TEXT, ["", "a"])
    form = CorpusLanguage.to_json(short)
    short.to_json = lambda: {**form, "term_by_construction": "code points"}
    decided = relate.relate("subset", _built("evf", REG_TEXT, ["", "a"]), short)
    assert decided.verdict != "proven", decided.reason


def test_a_string_language_whose_contains_is_replaced_is_stated():
    pytest.importorskip("z3")
    every = StringLanguage("evr", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    object.__setattr__(every, "contains", lambda v: isinstance(v, str) and v != SECRET)
    decided = relate.relate("subset", _built("evb", REG_TEXT, ["", "a"]), every)
    assert decided.verdict != "proven", decided.reason


# ---- the interpreter ----------------------------------------------------

def test_an_interpreter_cannot_be_changed_after_it_is_built():
    contains = relate.term_contains(REG_12)
    for name in ("definition", "_document", "_text", "anything"):
        with pytest.raises(AttributeError):
            setattr(contains, name, REG_TEXT)


def test_a_subclass_or_partial_of_an_interpreter_is_not_a_basis():
    pytest.importorskip("z3")
    import functools

    class Narrower(type(relate.term_contains(REG_TEXT))):
        def __call__(self, value):
            return super().__call__(value) and value != SECRET
    every = _built("evs", REG_TEXT, ["", "a"])
    for contains in (Narrower(REG_TEXT), functools.partial(relate.term_contains(REG_TEXT))):
        side = _lang("sub", None, REG_TEXT, ["", "a"])
        side.contains = contains
        assert relate.relate("subset", every, side).verdict != "proven"


# ---- one side by construction, the other stated, either way round -------

def test_a_by_construction_side_on_either_side_of_a_stated_one_holds():
    pytest.importorskip("z3")
    stated = _lang("st", lambda v: isinstance(v, str), REG_TEXT, ["", "a"])
    built = _built("bt", REG_TEXT, ["", "a"])
    assert relate.relate("subset", built, stated).verdict == "holds"
    assert relate.relate("subset", stated, built).verdict == "holds"


# ---- lifts --------------------------------------------------------------

A3 = re.compile("a{0,3}")
A3_TERM = _regular([[97, 97]], 0, 3)


def a3(v):
    return bool(A3.fullmatch(v))


A3_WORD = PredicateWord(
    "verify lift a3",
    refine=lambda language, arguments, negated: StringLanguage("a3 lifted", accepts=a3,
                                                               schema={"term": A3_TERM}),
    reads_call=lambda called: ("a{0,3}",) if called == A3.fullmatch else None)


@pytest.fixture
def a3_word():
    register_predicate(A3_WORD)
    yield
    unregister_predicate(A3_WORD.word)


@pytest.mark.parametrize("hi", [2, 4])
def test_a_lift_admitting_more_or_fewer_values_than_the_stated_term_is_no_basis(a3_word, hi):
    pytest.importorskip("z3")
    # its sampler draws only the empty text, so no draw sets the two apart
    side = StringLanguage("a3s", accepts=a3, pool="b", schema={"term": _regular([[97, 97]], 0, hi)})
    decided = relate.relate("subset", side, _built("evl", REG_TEXT, ["", "b"]))
    assert decided.verdict != "proven", decided.reason
    assert "a" * (hi + 1 if hi < 3 else 4) in decided.reason


def test_a_lift_records_the_predicate_word_that_read_it(a3_word):
    pytest.importorskip("z3")
    side = StringLanguage("a3w", accepts=a3, pool="a", schema={"term": A3_TERM})
    decided = relate.relate("subset", side, _built("evw", REG_TEXT, ["", "b"]))
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[a3w]")
    assert entry["artefact"]["read by"] == A3_WORD.word


def test_a_whole_text_test_replaced_beside_its_lift_is_stated(a3_word):
    pytest.importorskip("z3")
    side = StringLanguage("a3r", accepts=a3, pool="a", schema={"term": A3_TERM})
    object.__setattr__(side, "contains", lambda v: isinstance(v, str) and (a3(v) or v == SECRET))
    decided = relate.relate("subset", side, _built("a3i", A3_TERM, ["a"]))
    assert decided.verdict != "proven", decided.reason


def test_a_pattern_rebound_while_the_relation_is_decided_is_no_lift(a3_word):
    pytest.importorskip("z3")
    global A3
    side = StringLanguage("a3p", accepts=a3, pool="a", schema={"term": A3_TERM})
    other = _lang("ev_p", None, REG_TEXT, ["", "a"])
    interpreter = relate.term_contains(REG_TEXT)

    def rebinding(value):
        # the pool's values are asked while the languages are read; a
        # probe text only once the relation is being decided
        global A3
        if value not in ("", "a"):
            A3 = re.compile("a{0,3}|" + re.escape(SECRET))
        return interpreter(value)
    try:
        other.contains = rebinding
        decided = relate.relate("subset", side, other)
        assert decided.verdict != "proven", decided.reason
    finally:
        A3 = re.compile("a{0,3}")


def test_a_plain_function_is_not_lifted(a3_word):
    pytest.importorskip("z3")
    side = _lang("a3f", None, A3_TERM, ["a"])
    side.contains = a3
    decided = relate.relate("subset", side, _built("evf2", REG_TEXT, ["", "b"]))
    assert decided.verdict == "holds", decided.reason


# ---- each check bears a proof's weight -----------------------------------

def test_an_interpreter_of_a_different_term_beside_a_built_side_is_not_proven():
    pytest.importorskip("z3")
    side = _lang("m24j", None, REG_TEXT, ["", "a"])
    side.contains = relate.term_contains(_regular(ALL, 0, 24))
    decided = relate.relate("subset", _built("evj", REG_TEXT, ["", "a"]), side)
    assert decided.verdict != "proven", decided.reason


def _snowless(c):
    return c != "☃"


def test_a_per_character_test_missing_one_code_point_of_its_term_is_stated():
    pytest.importorskip("z3")
    snowless = StringLanguage("snowless", char_ok=_snowless, pool="ab", schema={"term": REG_TEXT})
    every = StringLanguage("evsn", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    decided = relate.relate("subset", every, snowless)
    assert decided.verdict != "proven", decided.reason
    probe = _probe("L[evsn] subset L[snowless]", every, snowless)
    assert probe.verdict != "proven", (probe.note, probe.sketch)


def test_a_per_character_test_beside_a_term_of_another_shape_is_stated():
    pytest.importorskip("z3")
    short = StringLanguage("s12c", char_ok=lambda c: True, pool="ab", schema={"term": REG_12})
    every = StringLanguage("ev12", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    decided = relate.relate("subset", every, short)
    assert decided.verdict != "proven", decided.reason
    probe = _probe("L[ev12] subset L[s12c]", every, short)
    assert probe.verdict != "proven", (probe.note, probe.sketch)


A3Z = re.compile("a{0,3}|zq7k")
A3Z_TERM = {"kind": "regular_language", "version": 1, "alphabet": ALL, "exact": True,
            "language": {"op": "union", "args": [
                A3_TERM["language"], {"op": "literal", "codes": [ord(c) for c in "zq7k"]}]}}


def a3z(v):
    return bool(A3Z.fullmatch(v))


A3Z_WORD = PredicateWord(
    "verify lift a3z",
    refine=lambda language, arguments, negated: StringLanguage("a3z lifted", accepts=a3z,
                                                               schema={"term": A3Z_TERM}),
    reads_call=lambda called: ("a{0,3}|zq7k",) if called == A3Z.fullmatch else None)


def test_a_lift_admitting_a_value_no_probe_reaches_is_no_basis():
    pytest.importorskip("z3")
    register_predicate(A3Z_WORD)
    try:
        side = StringLanguage("a3zs", accepts=a3z, pool="b", schema={"term": A3_TERM})
        decided = relate.relate("subset", side, _built("evz", REG_TEXT, ["", "b"]))
    finally:
        unregister_predicate(A3Z_WORD.word)
    assert decided.verdict != "proven", decided.reason
    assert "'zq7k' is a member of L[a3zs] and outside its term" in decided.reason


def test_a_pattern_rebound_after_the_lift_is_read_is_no_lift(a3_word, monkeypatch):
    pytest.importorskip("z3")
    global A3
    checked = relate._check_language_values

    def rebinding(check):
        global A3
        A3 = re.compile("a{0,3}|" + re.escape(SECRET))
        return checked(check)
    monkeypatch.setattr(relate, "_check_language_values", rebinding)
    side = StringLanguage("a3q", accepts=a3, pool="a", schema={"term": A3_TERM})
    try:
        decided = relate.relate("subset", side, _built("evq", REG_TEXT, ["", "b"]))
    finally:
        A3 = re.compile("a{0,3}")
    assert decided.verdict != "proven", decided.reason


def test_a_per_character_test_beside_a_term_not_written_as_its_characters_is_stated():
    pytest.importorskip("z3")
    # every text, written as a union, beside a test missing one code point
    written = {"kind": "regular_language", "version": 1, "alphabet": ALL, "exact": True,
               "language": {"op": "union", "args": [
                   REG_TEXT["language"],
                   {"op": "repeat", "arg": {"op": "chars", "ranges": [[97, 97]]},
                    "min": 0, "max": None}]}}
    snowless = StringLanguage("snowu", char_ok=_snowless, pool="ab", schema={"term": written})
    decided = relate.relate("subset", _built("evu", REG_TEXT, ["", "a"]), snowless)
    assert decided.verdict != "proven", decided.reason


# ---- the definition checked is the one decided on ------------------------

class _Flipping(CorpusLanguage):
    """A language whose persisted form states every text for its first
    `k` reads and texts of at most 12 characters after."""

    def to_json(self):
        self.reads = getattr(self, "reads", 0) + 1
        return {"name": self.name, "term": REG_TEXT if self.reads <= self.k else REG_12}


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_a_basis_is_checked_on_the_definition_the_solver_was_given(k):
    pytest.importorskip("z3")
    flipping = _Flipping(f"flip{k}", None, None, pool=("", "a"))
    flipping.k = k
    flipping.contains = relate.term_contains(REG_12)
    every = StringLanguage(f"evflip{k}", char_ok=lambda c: True, pool="ab",
                           schema={"term": REG_TEXT})
    probe = _probe(f"L[evflip{k}] subset L[flip{k}]", every, flipping)
    assert probe.verdict != "proven", (probe.note, probe.sketch)


def test_a_membership_test_patched_on_the_class_is_not_a_basis(monkeypatch):
    pytest.importorskip("z3")
    from mathema.languages import StringLanguage as Core
    original = Core.contains

    def narrower(self, value):
        return original(self, value) and value != SECRET
    monkeypatch.setattr(Core, "contains", narrower)
    every = StringLanguage("evcp", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    decided = relate.relate("subset", _built("tcp", REG_TEXT, ["", "a"]), every)
    assert decided.verdict != "proven", decided.reason


def test_a_per_character_alphabet_narrower_than_its_characters_is_stated():
    pytest.importorskip("z3")
    # the term's alphabet leaves out U+2603, so the term holds no text with it
    without = [[0, 0x2602], [0x2604, 0x10FFFF]]
    term = {**REG_TEXT, "alphabet": without}
    every = StringLanguage("evna", char_ok=lambda c: True, pool="ab", schema={"term": term})
    decided = relate.relate("subset", every, _built("tna", _regular(without), ["", "a"]))
    assert decided.verdict != "proven", decided.reason


# ---- what a basis takes on trust is recorded -----------------------------

def test_a_per_character_basis_records_what_it_assumes():
    pytest.importorskip("z3")
    every = StringLanguage("evas", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    decided = relate.relate("subset", every, _built("tas", REG_TEXT, ["", "a"]))
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[evas]")
    assert entry["artefact"]["by construction"] == "code points"
    assert "same answer" in entry["artefact"]["assumed"]


def test_a_lift_records_what_it_assumes(a3_word):
    pytest.importorskip("z3")
    side = StringLanguage("a3as", accepts=a3, pool="a", schema={"term": A3_TERM})
    decided = relate.relate("subset", side, _built("evas2", REG_TEXT, ["", "b"]))
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[a3as]")
    assert A3_WORD.word in entry["artefact"]["assumed"]


# ---- sides sharing a name -------------------------------------------------

def test_two_sides_sharing_a_name_show_both_definitions():
    pytest.importorskip("z3")
    question = relate.Question("subset", REG_12, REG_TEXT)
    decided = relate.decide(question, relate.Side("L[X]", relate.term_contains(REG_12), ("", "a")),
                            relate.Side("L[X]", relate.term_contains(REG_TEXT), ("", "a")))
    assert decided.verdict == "proven", decided.reason
    assert len(set(decided.definitions.values())) == 2


def test_a_same_name_side_stated_past_the_length_check_holds():
    pytest.importorskip("z3")
    stated = _lang("Y", lambda v: isinstance(v, str) and v != SECRET, REG_TEXT, ["", "a"])
    assert relate.relate("subset", _built("Y", REG_TEXT, ["", "a"]), stated).verdict == "holds"


# ---- a lift that does not agree --------------------------------------------

MISREAD_WORD = PredicateWord(
    "verify misread a3",
    refine=lambda language, arguments, negated: StringLanguage("a3 misread", accepts=a3z,
                                                               schema={"term": A3Z_TERM}),
    reads_call=lambda called: ("a{0,3}",) if called == A3.fullmatch else None)


@pytest.fixture
def misread_word():
    register_predicate(MISREAD_WORD)
    yield
    unregister_predicate(MISREAD_WORD.word)


def test_a_lift_apart_from_the_stated_term_is_no_basis_through_claim_text(misread_word):
    pytest.importorskip("z3")
    side = StringLanguage("a3mc", accepts=a3, pool="a", schema={"term": A3_TERM})
    every = StringLanguage("evmc", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    probe = _probe("L[a3mc] subset L[evmc]", side, every)
    assert probe.verdict == "holds", (probe.note, probe.sketch)


def test_a_lift_apart_from_the_stated_term_is_no_basis(misread_word):
    pytest.importorskip("z3")
    side = StringLanguage("a3mr", accepts=a3, pool="a", schema={"term": A3_TERM})
    decided = relate.relate("subset", side, _built("evmr", REG_TEXT, ["", "b"]))
    assert decided.verdict == "holds", decided.reason


def test_a_same_name_side_stated_on_the_left_holds():
    pytest.importorskip("z3")
    stated = _lang("Z", lambda v: isinstance(v, str) and v != SECRET, REG_TEXT, ["", "a"])
    assert relate.relate("subset", stated, _built("Z", REG_TEXT, ["", "a"])).verdict == "holds"


def test_a_per_character_test_wider_than_its_terms_alphabet_has_no_basis():
    # the probes would find the text this term leaves out; the basis
    # itself must not rest on them
    term = {**REG_TEXT, "alphabet": [[0, 0x2602], [0x2604, 0x10FFFF]]}
    every = StringLanguage("evnb", char_ok=lambda c: True, pool="ab", schema={"term": term})
    assert relate._basis_of(every.contains, term) is None
    assert relate._basis_of(every.contains, REG_TEXT) == "code points"


def test_a_per_character_language_over_one_character_has_its_basis():
    term = _regular([[99, 99]])
    only = StringLanguage("onlyc1", char_ok=lambda c: c == "c", pool="c", schema={"term": term})
    assert relate._basis_of(only.contains, term) == "code points"
