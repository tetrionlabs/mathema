# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Every relation in the corpus (`tests/_relate_corpus.py`) between two
languages of JSON values, each language stating a term and deciding
membership as its validator does, asked through claim text and through
`mathema.relate`: a relation that does not hold is never proven, and a
value it is falsified by is one both languages' own membership places
so. A row whose term is a misreading of its language is never proven.
A row the closed-record terms state, with a known breaking value, is
falsified. A declined term, a refused term and a missing solver each
leave the relation unknown with the reason."""
import sys
import warnings

import pytest

from mathema import claim
from mathema.conjecture import check_conjectures
from mathema.languages import register_language, unregister_language
from tests import _relate_corpus as corpus

ROWS = corpus.ROWS
CLOSED_WITH_WITNESS = [r for r in ROWS if r.scope == "closed" and r.witness is not corpus.NO_WITNESS
                       and "refused" not in r.tags]
REFUSED = [r for r in ROWS if "refused" in r.tags]


def _f(x):
    return x


def _z3_installed() -> bool:
    try:
        import z3  # noqa: F401
    except ImportError:
        return False
    return True


class _Registered:
    def __init__(self, row):
        self.languages = (row.left, row.right)

    def __enter__(self):
        for language in self.languages:
            register_language(language.name, language)
        return self

    def __exit__(self, *exc):
        for language in self.languages:
            unregister_language(language.name)


def _probe(row):
    with _Registered(row):
        (probe,) = check_conjectures(_f, [claim(row.claim)])
    return probe


def _relate(row, **kw):
    from mathema import relate
    return relate.relate(row.word, row.left, row.right, **kw)


def _witness_breaks(row, witness) -> bool:
    return witness is not None and "member" in witness and corpus.breaks(row, witness["member"])


@pytest.mark.parametrize("row", [r for r in ROWS if r.witness is not corpus.NO_WITNESS],
                         ids=lambda r: r.id)
def test_each_known_witness_breaks_its_relation_by_both_memberships(row):
    assert corpus.breaks(row, row.witness)


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.id)
def test_no_relation_that_fails_is_proven_through_claim_text(row):
    probe = _probe(row)
    if row.holds:
        assert probe.verdict != "falsified", (probe.verdict, probe.note)
        return
    assert probe.verdict != "proven", (probe.verdict, probe.sketch)
    if probe.verdict == "falsified":
        witness = probe.meta["mathema.domain_relation"]["witness"]
        assert witness["executed"] is True
        assert _witness_breaks(row, witness), witness


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.id)
def test_no_relation_that_fails_is_proven_by_relate(row):
    decided = _relate(row)
    if row.holds:
        assert decided.verdict != "falsified", (decided.verdict, decided.reason)
        return
    assert decided.verdict != "proven", (decided.verdict, decided.reason)
    if decided.verdict == "falsified":
        assert _witness_breaks(row, decided.witness), decided.witness
    else:
        assert decided.verdict == "unknown" and decided.reason


@pytest.mark.parametrize("row", CLOSED_WITH_WITNESS, ids=lambda r: r.id)
def test_a_closed_record_relation_with_a_breaking_value_is_falsified_through_claim_text(row):
    pytest.importorskip("z3")
    probe = _probe(row)
    assert probe.verdict == "falsified", (probe.verdict, probe.note)
    witness = probe.meta["mathema.domain_relation"]["witness"]
    assert _witness_breaks(row, witness), witness
    assert repr(witness["member"]) in probe.counterexample


@pytest.mark.parametrize("row", CLOSED_WITH_WITNESS, ids=lambda r: r.id)
def test_a_closed_record_relation_with_a_breaking_value_is_falsified_by_relate(row):
    pytest.importorskip("z3")
    decided = _relate(row)
    assert decided.verdict == "falsified", (decided.verdict, decided.reason)
    assert _witness_breaks(row, decided.witness), decided.witness


@pytest.mark.parametrize("row", [r for r in ROWS if r.misdescribed], ids=lambda r: r.id)
def test_a_term_that_misreads_its_language_never_reads_proven(row):
    assert _relate(row).verdict != "proven"
    assert _probe(row).verdict != "proven"


@pytest.mark.parametrize("row", REFUSED, ids=lambda r: r.id)
def test_a_refused_term_leaves_the_relation_unknown_rather_than_raising(row):
    decided = _relate(row)
    assert decided.verdict == "unknown"
    assert "term" in decided.reason or "record" in decided.reason, decided.reason
    assert _probe(row).verdict == "unknown"


@pytest.mark.parametrize("index", range(len(corpus.REFUSALS)),
                         ids=lambda i: corpus.REFUSALS[i][1][:40])
def test_a_term_the_language_declines_is_unknown_with_its_reason(index):
    row = corpus.declined_row(index)
    reason = corpus.REFUSALS[index][1]
    decided = _relate(row)
    assert decided.verdict == "unknown"
    assert reason in decided.reason
    probe = _probe(row)
    assert probe.verdict == "unknown"
    assert reason in probe.note


def test_a_proof_never_rests_on_a_budget_too_small_to_finish():
    pytest.importorskip("z3")
    decided = _relate(corpus.BY_ID["kinds_one_is_one_point_zero"], budget=1)
    assert decided.verdict == "unknown"
    assert "budget of 1 resource units" in decided.reason


def test_a_breaking_value_drawn_from_the_language_needs_no_budget():
    pytest.importorskip("z3")
    decided = _relate(corpus.BY_ID["pr53_outer_and_arm_length"], budget=1)
    assert decided.verdict == "falsified"
    assert _witness_breaks(corpus.BY_ID["pr53_outer_and_arm_length"], decided.witness)


def test_the_wall_clock_backstop_is_named_and_reported_loudly_when_it_fires():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decided = _relate(row, backstop_seconds=0.0)
    assert decided.verdict == "unknown"
    assert "backstop" in decided.reason
    assert any(issubclass(w.category, RuntimeWarning) and "backstop" in str(w.message)
               for w in caught)


def test_the_word_boundary_question_is_decided_within_the_default_budget():
    pytest.importorskip("z3")
    decided = _relate(corpus.BY_ID["fam9_word_boundary"])
    assert decided.verdict == "falsified", decided.reason
    assert decided.budget["spent"] <= decided.budget["budget"]


@pytest.mark.parametrize("row", CLOSED_WITH_WITNESS[:6] + REFUSED, ids=lambda r: r.id)
def test_without_the_solver_a_relation_is_unknown_naming_it_or_falsified_by_a_drawn_member(
        row, monkeypatch):
    monkeypatch.setitem(sys.modules, "z3", None)
    decided = _relate(row)
    assert decided.verdict in ("unknown", "falsified")
    if decided.verdict == "unknown":
        assert decided.reason
    else:
        assert _witness_breaks(row, decided.witness)


def test_without_the_solver_no_relation_is_proven(monkeypatch):
    monkeypatch.setitem(sys.modules, "z3", None)
    decided = _relate(corpus.BY_ID["kinds_one_is_one_point_zero"])
    assert decided.verdict == "unknown"
    assert "z3" in decided.reason
