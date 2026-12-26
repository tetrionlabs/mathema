# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`mathema.relate` decides relations between languages of JSON values
from their terms, and holds each term to its language's own membership:
the solver alone finds the breaking value of a relation the terms
state, a term that misreads its language is never proven over, a proof
names the assumptions and the budget it rests on, and every term it
cannot read leaves the relation unknown with the reason."""
import pytest

from mathema import claim, relate
from mathema.conjecture import check_conjectures
from mathema.languages import register_language, unregister_language
from tests import _relate_corpus as corpus

CLOSED = [r for r in corpus.ROWS if r.scope == "closed" and "refused" not in r.tags]


def _bare(row):
    """The row's two sides with their membership and nothing drawn."""
    return (relate.Side(f"L[{row.left.name}]", row.left.contains),
            relate.Side(f"L[{row.right.name}]", row.right.contains))


def _f(x):
    return x


@pytest.mark.parametrize("row", [r for r in CLOSED if not r.misdescribed
                                 and r.witness is not corpus.NO_WITNESS], ids=lambda r: r.id)
def test_the_solver_alone_finds_a_value_breaking_a_relation_the_terms_state(row):
    pytest.importorskip("z3")
    left, right = _bare(row)
    decided = relate.decide(relate.Question(row.word, row.left.term, row.right.term), left, right)
    assert decided.verdict == "falsified", decided.reason
    assert corpus.breaks(row, decided.witness["member"])
    assert decided.budget["spent"] > 0


@pytest.mark.parametrize("row", [r for r in corpus.ROWS if r.misdescribed], ids=lambda r: r.id)
def test_a_term_that_misreads_its_language_is_never_proven_with_nothing_drawn(row):
    left, right = _bare(row)
    decided = relate.decide(relate.Question(row.word, row.left.term, row.right.term), left, right)
    assert decided.verdict != "proven", decided.reason


def test_a_proof_with_no_member_drawn_from_its_language_is_unknown():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    left, right = _bare(row)
    decided = relate.decide(relate.Question(row.word, row.left.term, row.right.term), left, right)
    assert decided.verdict == "unknown"
    assert decided.reason.startswith("no member of L[ko_a] was drawn")


def test_a_proof_names_each_term_it_assumes_and_the_budget_it_spent():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    first = relate.relate(row.word, row.left, row.right)
    again = relate.relate(row.word, row.left, row.right)
    assert first.verdict == "proven"
    assert [a["statement"] for a in first.assumptions] == [
        "L[ko_a] == its stated term beyond the probes",
        "L[ko_b] == its stated term beyond the probes"]
    assert [a["kind"] for a in first.assumptions] == ["definition", "definition"]
    assert all(a["corroboration"]["values compared"] > 0 for a in first.assumptions)
    assert all(a["artefact"]["every member checked"] for a in first.assumptions)
    assert first.budget["spent"] == again.budget["spent"] > 0
    assert first.budget["budget"] == relate.DEFAULT_BUDGET


def test_a_relation_through_claim_text_states_the_record_route_and_its_assumptions():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    for language in (row.left, row.right):
        register_language(language.name, language)
    try:
        (probe,) = check_conjectures(_f, [claim(row.claim)])
    finally:
        for language in (row.left, row.right):
            unregister_language(language.name)
    assert probe.verdict == "proven"
    assert probe.meta["mathema.derive_route"] == "relate"
    assert probe.sketch.startswith("smt: membership, record language: ")
    assert "text reading" in probe.meta["mathema.assumptions"]["standard"]
    assert probe.meta["mathema.domain_relation"]["budget"]["unit"] == "z3 resource units"


def test_a_regular_language_definition_is_read_as_the_texts_it_holds():
    pytest.importorskip("z3")
    slug = {"op": "repeat", "arg": {"op": "chars", "ranges": [[97, 122]]}, "min": 1, "max": None}
    regular_definition = {"kind": "regular_language", "version": 1,
                          "alphabet": [[0, 0x10FFFF]], "exact": True, "language": slug}
    lower = relate.Side("L[lower]", lambda v: isinstance(v, str) and v.isascii()
                        and v.isalpha() and v.islower(), ("a", "zz"))
    texts = relate.Side("L[texts]", lambda v: isinstance(v, str), ("", "A"))
    decided = relate.decide(relate.Question("subset", regular_definition, corpus.exact(corpus.TEXT)),
                            lower, texts)
    assert decided.verdict == "proven", decided.reason
    back = relate.decide(relate.Question("subset", corpus.exact(corpus.TEXT), regular_definition),
                         texts, lower)
    assert back.verdict == "falsified"


def test_a_relation_only_surrogate_pairs_break_is_unknown_under_the_python_reading():
    pytest.importorskip("z3")
    pair = corpus.exact(corpus.text(corpus.lit(corpus.PAIR)))
    nothing = relate.Side("L[nothing]", lambda v: False, (1,))
    decided = relate.decide(relate.Question("subset", pair, corpus.exact(corpus.NOTHING)),
                            relate.Side("L[pair]", lambda v: False, (1,)), nothing)
    assert decided.verdict == "unknown"
    assert decided.reason == relate.ONLY_PAIRS


def test_a_text_reading_that_is_not_built_is_unknown_naming_the_readings():
    row = corpus.BY_ID["f7_other_reading"]
    left, right = _bare(row)
    decided = relate.decide(relate.Question(row.word, row.left.term, row.right.term, "utf-16"),
                            left, right)
    assert decided.verdict == "unknown"
    assert "'utf-16' is not built" in decided.reason and "python" in decided.reason


@pytest.mark.parametrize("node", [
    {"op": "text", "language": {"op": "chars", "ranges": [[5, 1]]}},
    {"op": "record", "fields": [["x", {"op": "any"}, True]], "rest": {"op": "any"}},
    {"op": "choice", "values": [0.5]},
    {"op": "nothing such"},
])
def test_a_term_its_format_refuses_is_unknown_and_never_raises(node):
    side = relate.Side("L[a]", lambda v: True, (1,))
    decided = relate.decide(relate.Question("subset", corpus.exact(node), corpus.exact(corpus.ANY)),
                            side, side)
    assert decided.verdict == "unknown"
    assert decided.reason.startswith("the term of L[a] is refused")


def test_a_language_stating_no_term_is_unknown_naming_it():
    row = corpus.BY_ID["f7_other_reading"]
    bare = corpus.CorpusLanguage("bare", row.left.test, None, pool=row.left.pool)
    decided = relate.relate("subset", bare, row.right)
    assert decided.verdict == "unknown"
    assert decided.reason == "L[bare] states no term"


def test_a_finite_set_is_related_to_a_record_language_through_claim_text():
    pytest.importorskip("z3")
    row = corpus.BY_ID["f7_other_reading"]
    register_language(row.right.name, row.right)
    try:
        (inside,) = check_conjectures(_f, [claim('{"ab"} subset L[f7_b]')])
        (outside,) = check_conjectures(_f, [claim('{"ab", "AB"} subset L[f7_b]')])
    finally:
        unregister_language(row.right.name)
    assert inside.verdict == "proven", inside.note
    assert outside.verdict == "falsified"
    assert outside.meta["mathema.domain_relation"]["witness"]["member"] == "AB"


@pytest.mark.parametrize("value,held", [
    (None, True), (True, True), (1, True), (1.5, True), (float("nan"), False),
    (float("inf"), False), ("\ud800", True), (corpus.PAIR, False), ({"a": [1, "b"]}, True),
    ({"a": corpus.PAIR}, False), ({corpus.PAIR: 1}, False), ((1,), False), (b"a", False),
])
def test_a_json_value_under_the_python_reading_holds_no_surrogate_pair(value, held):
    assert relate.is_value(value) is held
