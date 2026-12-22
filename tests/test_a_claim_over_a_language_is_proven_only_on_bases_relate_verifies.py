# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim about a pattern validator over every text of a language is
`proven` only where the domain language and the language of the
membership statement the predicate word returns each have a basis
mathema checks when it decides (`relate.term_contains` of the very
definition read, a core per-character language, or a lift), as a
relation between languages is. Otherwise it `holds`, naming how many
comparisons were made. A `holds` row resting on stated definitions
prints `(N comparisons)` and the line of each definition whose
comparison skipped a value."""
import json
import re

import pytest

import mathema
import test_a_definition_check_never_reports_checked_for_what_it_skipped as S
import test_a_pattern_validator_is_decided_for_every_text as P
from mathema import relate
from mathema.conjecture import check_conjectures, claim
from mathema.languages import (PredicateWord, register_language, register_predicate,
                               unregister_language, unregister_predicate)
from tests._relate_corpus import CorpusLanguage

pytest.importorskip("z3")

SECRET = "zq7#k"
#: states the slugs and also admits SECRET
WIDE = P.Defined("slugwide", lambda s: bool(P._SLUG_FIXED.match(s)) or s == SECRET,
                 P._exact(P.SLUG))
#: states the slugs and admits them, its membership written beside it
STATED_SLUGS = P.Defined("slugs", lambda s: P._SLUG_FIXED.match(s) is not None, P._exact(P.SLUG))
#: states the slugs and admits only those of at most 12 characters
NARROW = P.Defined("slug12", lambda s: bool(P._SLUG_FIXED.match(s)) and len(s) <= 12,
                   P._exact(P.SLUG))


def _built(name, definition, pool):
    language = CorpusLanguage(name, None, definition, pool=tuple(pool))
    language.kind = "string"
    language.contains = relate.term_contains(definition)
    return language


#: the slugs, as the interpreter of their own definition
BUILT_SLUGS = _built("slugsb", P._exact(P.SLUG), ("a", "b1", "c-d"))


def _built_begins(language, arguments, negated):
    """The members of `language` a pattern's `match` accepts, as the
    interpreter of their definition."""
    pattern = P._COMPILED[json.loads(arguments[0])]
    node = P._DEFINITIONS[(pattern.pattern, "match")]
    if negated:
        node = {"op": "complement", "arg": node}
    base = language.to_json()["term"]
    return _built(f"{language.name}, begins as built ({arguments[0]})",
                  P._exact({"op": "inter", "args": [base["language"], node]}),
                  ("a", "b1", "c-d"))


BUILT_BEGINS = PredicateWord("begins as built", _built_begins, reads_call=P._reads_match)


def _row(fn, text, word, *languages):
    register_predicate(word)
    for language in languages:
        register_language(language.name, language)
    try:
        (row,) = check_conjectures(fn, [claim(text, route="derive")])
    finally:
        for language in languages:
            unregister_language(language.name)
        unregister_predicate(word.word)
    return row


@pytest.mark.parametrize("fn, text", [
    (P.is_slug, "for text in L[slugwide], f(text) == True"),
    (P.check_slug_fixed, "for text in L[slugwide], f(text) == text"),
])
def test_a_validator_claim_over_a_domain_stated_beside_its_code_is_not_proven(fn, text):
    # plain execution: the domain admits SECRET, which is no slug
    assert WIDE.contains(SECRET) and not P.is_slug(SECRET)
    row = _row(fn, text, P.BEGINS_AS, WIDE)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


def test_a_true_validator_claim_on_stated_definitions_holds_naming_its_comparisons():
    row = _row(P.is_slug, "for text in L[slugs], f(text) == True", P.BEGINS_AS, STATED_SLUGS)
    assert row.verdict == "holds", (row.verdict, row.sketch, row.note)
    assert f"{row.n} comparisons" in row.note


def test_a_true_validator_claim_on_built_languages_is_proven():
    row = _row(P.is_slug, "for text in L[slugsb], f(text) == True", BUILT_BEGINS, BUILT_SLUGS)
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)
    # each language read, and last the reading of the function
    *languages, reading = row.meta["mathema.assumptions"]["definitions"]
    assert {a["status"] for a in languages} == {"by construction"}, languages
    assert len(languages) == 2 and reading["status"] == "assumed"


# ---- how a row that holds on stated definitions prints -------------------

def _same(s: str) -> str:
    return s


def test_a_held_relation_prints_its_comparisons_and_each_definition_that_skipped():
    for language in (S.OVER_AB, S.PARTIAL):
        register_language(language.name, language)
    try:
        record = mathema.check(_same, claims=["L[overab] subset L[partial]"])
    finally:
        for language in (S.OVER_AB, S.PARTIAL):
            unregister_language(language.name)
    (row,) = record.probes
    assert row.verdict == "holds", (row.verdict, row.note)
    lines = str(record).split("\n")[1:]
    assert lines[0] == (f"  holds     L_overab_subset_L_partial: L[overab] subset L[partial] "
                        f"({row.n} comparisons)")
    assert re.fullmatch(r"           assuming L\[partial\] == its stated definition "
                        r"\(assumed, \d+ of \d+ values skipped\)", lines[1]), lines
    assert len(lines) == 2, lines


def test_a_held_validator_claim_prints_its_comparisons():
    register_predicate(P.BEGINS_AS)
    register_language(STATED_SLUGS.name, STATED_SLUGS)
    try:
        record = mathema.check(P.is_slug, claims=["for text in L[slugs], f(text) == True"])
    finally:
        unregister_language(STATED_SLUGS.name)
        unregister_predicate(P.BEGINS_AS.word)
    (row,) = record.probes
    assert row.verdict == "holds", (row.verdict, row.note)
    assert f"({row.n} comparisons)" in str(record).split("\n")[1]


# ---- the statement's definition is read once ------------------------------

def _flipping_begins():
    """A word whose statement language states its definition at its
    first read and the empty language at every read after."""
    reads = [0]

    def refine(language, arguments, negated):
        built = _built_begins(language, arguments, negated)
        definition = built.to_json()["term"]

        def to_json():
            reads[0] += 1
            empty = P._exact({"op": "empty"})
            return {"name": built.name, "term": definition if reads[0] == 1 else empty}
        built.to_json = to_json
        return built
    return PredicateWord("begins as flipping", refine, reads_call=P._reads_match)


def test_a_validator_claim_is_decided_on_the_statement_definition_its_basis_was_checked_on():
    # plain execution: 'a' is a slug of the domain, so f('a') is True
    assert P.is_slug("a") and BUILT_SLUGS.contains("a")
    row = _row(P.is_slug, "for text in L[slugsb], f(text) == False", _flipping_begins(),
               BUILT_SLUGS)
    assert row.verdict != "proven", (row.verdict, row.sketch, row.note)


# ---- how a proof on checked bases prints ----------------------------------

def _per_character(name, letters):
    from mathema.languages import StringLanguage
    term = {"kind": "regular_language", "version": 1, "alphabet": [[0, 0x10FFFF]], "exact": True,
            "language": {"op": "repeat", "arg": {"op": "chars",
                                                 "ranges": [[ord(c), ord(c)] for c in letters]},
                         "min": 0, "max": None}}
    return StringLanguage(name, char_ok=lambda c: c in letters, pool=letters,
                          schema={"term": term})


def test_a_relation_proven_on_checked_bases_prints_no_assumed_definition():
    cab, cabc = _per_character("cab", "ab"), _per_character("cabc", "abc")
    for language in (cab, cabc):
        register_language(language.name, language)
    try:
        record = mathema.check(_same, claims=["L[cab] subset L[cabc]"])
    finally:
        for language in (cab, cabc):
            unregister_language(language.name)
    assert str(record).split("\n")[1:] == ["  proven    L_cab_subset_L_cabc: L[cab] subset L[cabc]"]


def test_a_held_validator_claim_prints_its_quantifier():
    register_predicate(P.BEGINS_AS)
    register_language(STATED_SLUGS.name, STATED_SLUGS)
    try:
        record = mathema.check(P.is_slug, claims=["for text in L[slugs], f(text) == True"])
    finally:
        unregister_language(STATED_SLUGS.name)
        unregister_predicate(P.BEGINS_AS.word)
    lines = str(record).split("\n")[1:]
    assert lines[0].startswith("  holds     f_text_eq_true: for text in L[slugs], f(text) = True (")
    assert lines[1] == "           for text in L[slugs]", lines


# ---- a statement language lifted through the word --------------------------

_SLUG_FIXED = P._SLUG_FIXED


def slug_match(text):
    return _SLUG_FIXED.match(text) is not None


def _lifted_begins(language, arguments, negated):
    """The members of `language` a pattern's `match` accepts, as a core
    language of that one match, which lifts through this same word."""
    from mathema.languages import StringLanguage
    pattern = P._COMPILED[json.loads(arguments[0])]
    node = P._DEFINITIONS[(pattern.pattern, "match")]
    base = language.to_json()["term"]
    return StringLanguage(f"{language.name}, begins as lifted ({arguments[0]})",
                          accepts=slug_match, pool="ab1",
                          schema={"term": P._exact({"op": "inter",
                                                     "args": [base["language"], node]})})


LIFTED_BEGINS = PredicateWord("begins as lifted", _lifted_begins, reads_call=P._reads_match)


def test_a_validator_proof_records_the_words_reading_of_its_statement_language():
    every = _built("slugsl", P._exact(P.SLUG), ("a", "b1", "c-d"))
    row = _row(P.is_slug, "for text in L[slugsl], f(text) == True", LIFTED_BEGINS, every)
    assert row.verdict == "proven", (row.verdict, row.sketch, row.note)
    lifted = [a for a in row.meta["mathema.assumptions"]["definitions"]
              if a.get("status") == "lifted"]
    assert len(lifted) == 1, row.meta["mathema.assumptions"]["definitions"]
    assert lifted[0]["artefact"]["read by"] == LIFTED_BEGINS.word
    assert LIFTED_BEGINS.word in lifted[0]["artefact"]["assumed"]
