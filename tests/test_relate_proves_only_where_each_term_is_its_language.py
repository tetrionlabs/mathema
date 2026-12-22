# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A relation `mathema.relate` decides is `proven` only where, on every
side, the term is the language: by construction (a finite set written
in claim text, a language whose `contains` is the interpreter of its
own term, a language listing every member whose term is the choice of
them, or an alphabet built by testing every code point), or because its
membership code lifts to a definition that one solver query each way
finds no value apart from the stated term. A side whose term is stated
beside its code, and agrees with the code at every value sampled, makes
the relation `holds`, saying how many values were compared and how far
the length check reached. A value that breaks the relation by both
languages' own membership falsifies it, as before; a lift that finds a
value the stated term and the code place apart is a disagreement, as a
probe's is."""
import importlib.util
import re
import warnings

import pytest

from mathema import claim, relate
from mathema.conjecture import check_conjectures
from mathema.languages import (PredicateWord, StringLanguage, register_language,
                               register_predicate, unregister_language, unregister_predicate)
from tests import _relate_corpus as corpus
from tests._relate_corpus import (ANY_CHAR, NOTHING, TEXT, CorpusLanguage, bounded, chars,
                                  choice, exact, lit, rep, text)

#: the persisted-form key naming how a term is its language by construction
FLAG = "term_by_construction"


def _f(x):
    return x


def _lang(name, test, term, pool=(), every=None):
    return CorpusLanguage(name, test, term, pool=tuple(pool),
                          every=None if every is None else tuple(every))


def _built(name, definition, pool=(), every=None):
    """A language whose `contains` is the interpreter of its own term."""
    language = _lang(name, None, definition, pool, every)
    language.contains = relate.term_contains(definition)
    return language


def _flagged(language, basis):
    """`language` with its persisted form naming `basis` as how its term
    is its language."""
    form = CorpusLanguage.to_json(language)
    language.to_json = lambda: {**form, FLAG: basis}
    return language


def _every_text():
    return _lang("s", lambda v: isinstance(v, str), exact(TEXT), ["", "a"])


def _at_most(k):
    return _lang(f"m{k}", lambda v, k=k: isinstance(v, str) and len(v) <= k, exact(TEXT), [])


def _bases(decided):
    return {a["language"]: a["status"] for a in decided.assumptions}


def _probe(text_, *languages):
    for language in languages:
        register_language(language.name, language)
    try:
        (probe,) = check_conjectures(_f, [claim(text_)])
    finally:
        for language in languages:
            unregister_language(language.name)
    return probe


# ---- by construction ---------------------------------------------------

def test_two_languages_interpreting_their_own_terms_are_proven_with_no_length_check():
    pytest.importorskip("z3")
    ab = _built("ab_i", exact(choice("a", "b")), ["a", "b"])
    abc = _built("abc_i", exact(choice("a", "b", "c")), ["a", "b", "c"])
    decided = relate.relate("subset", ab, abc)
    assert decided.verdict == "proven", decided.reason
    assert _bases(decided) == {"L[ab_i]": "by construction", "L[abc_i]": "by construction"}
    assert all(a["artefact"]["by construction"] == "interpreter" for a in decided.assumptions)
    assert "length check" not in decided.budget


def test_a_proof_by_construction_still_needs_the_solver_for_the_term_question():
    pytest.importorskip("z3")
    ab = _built("ab_j", exact(choice("a", "b")), ["a", "b"])
    abc = _built("abc_j", exact(choice("a", "b", "c")), ["a", "b", "c"])
    decided = relate.relate("subset", ab, abc, budget=0)
    assert decided.verdict == "unknown"
    assert "spent its budget of 0 resource units" in decided.reason


def test_a_finite_set_in_a_language_interpreting_its_own_term_is_proven_through_claim_text():
    pytest.importorskip("z3")
    abc = _built("abc_k", exact(choice("a", "b", "c")), ["a", "b", "c"])
    probe = _probe('{"a", "b"} subset L[abc_k]', abc)
    assert probe.verdict == "proven", (probe.note, probe.sketch)
    statuses = {a["language"]: a["status"]
                for a in probe.meta["mathema.assumptions"]["definitions"]}
    assert set(statuses.values()) == {"by construction"}


def test_a_language_listing_its_members_as_its_term_is_by_construction_when_it_says_so():
    pytest.importorskip("z3")
    is_ab = lambda v: v in ("a", "b") and isinstance(v, str)  # noqa: E731
    ab = _flagged(_lang("ab_m", is_ab, exact(choice("a", "b")), ["a", "b"], ["a", "b"]),
                  "members")
    abc = _built("abc_m", exact(choice("a", "b", "c")), ["a", "b", "c"])
    decided = relate.relate("subset", ab, abc)
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[ab_m]")
    assert entry["status"] == "by construction"
    assert entry["artefact"]["by construction"] == "members"


# ---- stated terms: holds -----------------------------------------------

def test_one_side_stated_beside_its_code_makes_a_true_relation_hold():
    pytest.importorskip("z3")
    ab = _lang("ab_s", lambda v: v in ("a", "b") and isinstance(v, str),
               exact(choice("a", "b")), ["a", "b"], ["a", "b"])
    abc = _built("abc_s", exact(choice("a", "b", "c")), ["a", "b", "c"])
    decided = relate.relate("subset", ab, abc)
    assert decided.verdict == "holds", decided.reason
    assert _bases(decided) == {"L[ab_s]": "assumed", "L[abc_s]": "by construction"}
    assert "values compared" in decided.reason


@pytest.mark.parametrize("row_id", ["kinds_one_is_one_point_zero", "f6b_draw_outside"])
def test_a_true_relation_between_stated_terms_holds_naming_what_was_sampled(row_id):
    pytest.importorskip("z3")
    row = corpus.BY_ID[row_id]
    decided = relate.relate(row.word, row.left, row.right)
    assert decided.verdict == "holds", decided.reason
    lengths = decided.budget["length check"]
    compared = sum(a["corroboration"]["values compared"] for a in decided.assumptions)
    assert f"{compared} values compared" in decided.reason
    assert lengths["unfinished"] in decided.reason
    assert set(_bases(decided).values()) == {"assumed"}


def test_a_held_relation_reads_holds_through_claim_text_on_the_probe_route():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    probe = _probe(row.claim, row.left, row.right)
    assert probe.verdict == "holds", (probe.note, probe.sketch)
    assert probe.route == "probe"
    assert probe.n and probe.n > 0
    assert "values compared" in probe.note


def test_the_negation_of_a_held_relation_is_not_decided():
    pytest.importorskip("z3")
    row = corpus.BY_ID["f6b_draw_outside"]
    decided = relate.relate("not subset", row.left, row.right)
    assert decided.verdict == "unknown", decided.reason
    assert "values compared" in decided.reason


# ---- the false case -----------------------------------------------------

def test_every_text_inside_texts_of_at_most_twelve_is_falsified_where_the_length_check_reaches():
    pytest.importorskip("z3")
    left, right = _every_text(), _at_most(12)
    decided = relate.relate("subset", left, right)
    assert decided.verdict == "falsified", decided.reason
    member = decided.witness["member"]
    assert left.contains(member) and not right.contains(member)


def test_every_text_inside_texts_of_at_most_twelve_holds_and_is_never_proven_when_cut_short(
        monkeypatch):
    pytest.importorskip("z3")
    check = relate._Solving.check

    def spent_in_the_length_check(self, *constraints):
        if self.d.ceiling is not None:
            raise relate._Spent(self.d.spent_reason())
        return check(self, *constraints)
    monkeypatch.setattr(relate._Solving, "check", spent_in_the_length_check)
    decided = relate.relate("subset", _every_text(), _at_most(12))
    assert decided.verdict == "holds", decided.reason
    assert decided.budget["length check"]["unfinished"] in decided.reason


# ---- honest bounds -----------------------------------------------------

def test_a_term_stating_bounds_is_decided_as_before():
    pytest.importorskip("z3")
    within = _lang("m12w", lambda v: isinstance(v, str) and len(v) <= 12,
                   bounded(TEXT, text(rep(ANY_CHAR, 0, 12))), [])
    decided = relate.relate("subset", _every_text(), within)
    assert decided.verdict == "falsified", decided.reason
    assert len(decided.witness["member"]) == 13
    open_ = _lang("m12o", lambda v: isinstance(v, str) and len(v) <= 12, bounded(TEXT, NOTHING),
                  [])
    decided = relate.relate("subset", _every_text(), open_)
    assert decided.verdict == "unknown"
    assert "the bounds of a term that is not exact leave the relation open" in decided.reason


# ---- a lift of the membership code -------------------------------------

A3 = re.compile("a{0,3}")
A3_TERM = {"kind": "regular_language", "version": 1, "alphabet": [[0, 0x10FFFF]], "exact": True,
           "language": {"op": "repeat", "arg": {"op": "literal", "codes": [97]},
                        "min": 0, "max": 3}}


def a3(v):
    return bool(A3.fullmatch(v))


def _a3_refined(language, arguments, negated):
    return StringLanguage("a3 lifted", accepts=a3, schema={"term": A3_TERM})


A3_WORD = PredicateWord("lift test a3", refine=_a3_refined,
                        reads_call=lambda called: ("a{0,3}",) if called == A3.fullmatch else None)


@pytest.fixture
def a3_word():
    register_predicate(A3_WORD)
    yield
    unregister_predicate(A3_WORD.word)


def _a3(name, term):
    return StringLanguage(name, accepts=a3, pool="a", schema={"term": term})


def test_a_lift_that_agrees_with_the_stated_term_proves_the_relation(a3_word):
    pytest.importorskip("z3")
    stated = exact(text(rep(lit("a"), 0, 3)))
    decided = relate.relate("subset", _a3("a3", stated), _built("t_l", exact(TEXT), ["", "b"]))
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[a3]")
    assert entry["status"] == "lifted"
    assert entry["artefact"]["lifted from"] == "re.compile('a{0,3}').fullmatch"


def test_a_lift_the_stated_term_disagrees_with_is_a_disagreement(a3_word):
    pytest.importorskip("z3")
    decided = relate.relate("subset", _a3("a3x", exact(TEXT)),
                            _built("t_x", exact(TEXT), ["", "b"]))
    assert decided.verdict == "unknown", decided.reason
    assert "is in the term of L[a3x] and is not a member" in decided.reason


def test_a_value_a_lift_finds_that_breaks_the_relation_falsifies_it(a3_word):
    pytest.importorskip("z3")
    every, a3x = _built("t_y", exact(TEXT), ["", "b"]), _a3("a3y", exact(TEXT))
    decided = relate.relate("subset", every, a3x)
    assert decided.verdict == "falsified", decided.reason
    member = decided.witness["member"]
    assert every.contains(member) and not a3x.contains(member)


def test_no_lift_is_read_without_a_predicate_word_for_the_call():
    pytest.importorskip("z3")
    stated = exact(text(rep(lit("a"), 0, 3)))
    decided = relate.relate("subset", _a3("a3n", stated), _built("t_n", exact(TEXT), ["", "b"]))
    assert decided.verdict == "holds", decided.reason


LOWER = re.compile("[a-z]{1,3}")


def lower(v):
    return bool(LOWER.fullmatch(v))


@pytest.mark.skipif(importlib.util.find_spec("mathema_language") is None,
                    reason="the lift of a pattern needs mathema-language's predicate words")
def test_a_pattern_validator_lifts_through_the_language_package():
    pytest.importorskip("z3")
    stated = exact(text(rep(chars((97, 122)), 1, 3)))
    language = StringLanguage("lower3", accepts=lower, pool="abc", schema={"term": stated})
    decided = relate.relate("subset", language, _built("t_p", exact(TEXT), ["", "b"]))
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == "L[lower3]")
    assert entry["status"] == "lifted"


# ---- a by-construction claim the term does not bear out -----------------

def test_a_members_claim_whose_term_is_not_the_members_is_read_as_stated():
    pytest.importorskip("z3")
    forged = _flagged(_lang("m24f", lambda v: isinstance(v, str) and len(v) <= 24, exact(TEXT),
                            ["", "a"], ["", "a"]), "members")
    decided = relate.relate("subset", _every_text(), forged)
    assert decided.verdict == "holds", decided.reason
    assert _bases(decided)["L[m24f]"] == "assumed"


def test_an_interpreter_of_another_term_is_not_by_construction():
    pytest.importorskip("z3")
    language = _lang("m24i", None, exact(TEXT), ["", "a"])
    language.contains = relate.term_contains(exact(text(rep(ANY_CHAR, 0, 24))))
    decided = relate.relate("subset", _every_text(), language)
    assert decided.verdict != "proven", decided.reason


def test_an_unknown_basis_is_read_as_stated():
    pytest.importorskip("z3")
    row = corpus.BY_ID["f6b_draw_outside"]
    _flagged(row.right, "trust me")
    try:
        decided = relate.relate(row.word, row.left, row.right)
    finally:
        del row.right.to_json
    assert decided.verdict == "holds", decided.reason


def test_the_backstop_on_a_relation_by_construction_reads_unknown():
    pytest.importorskip("z3")
    ab = _built("ab_b", exact(choice("a", "b")), ["a", "b"])
    abc = _built("abc_b", exact(choice("a", "b", "c")), ["a", "b", "c"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        decided = relate.relate("subset", ab, abc, backstop_seconds=0.0)
    assert decided.verdict == "unknown"
    assert "backstop" in decided.reason
