# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A measurement is one JSON document, schema `measurement/1`: what was
measured, the four scores each with a state, and a row per function. It
reads back from its JSON text as the same value, and a document that
breaks the schema's rules is refused on reading."""
from __future__ import annotations

import json

import pytest

from mathema.scores import intent
from mathema.scores.measurement import (
    SCHEMA,
    FunctionRow,
    Measurement,
    MeasurementError,
    Score,
    Settings,
)
from tests._scores_measurements import (
    calls,
    claim,
    measurement,
    reads,
    regressed,
    retired,
    row,
)


def _full() -> Measurement:
    return measurement(
        {
            "calc.f": row("py:aaaaaaaaaaaa",
                          depends=[calls("calc.g", "py:bbbbbbbbbbbb"),
                                   reads("FACTOR", 3), reads("SIZES", [1, 2, {"k": None}])],
                          claims=[claim("doubles", "falsified", refutation="corroborated",
                                        transitions=[regressed("proven", "falsified")],
                                        n=200),
                                  claim("halves", "unknown", refutation="not reproduced")],
                          retirements=[retired("historical", "triples"),
                                       retired("superseded", "doubles", accepted=False)]),
            "calc.g": row("py:bbbbbbbbbbbb", state="not current", why=["code", "callee"],
                          clarity=None, clarity_state="not measured"),
            "calc.h": row("py:cccccccccccc", state="could not import",
                          reason="ModuleNotFoundError: No module named 'nope'"),
        },
        commit="0123abcd", settings={"intent": Settings({"function budget": 40,
                                                         "ignore tags": ("a", "b")})},
        scores={"overall": None})


def test_a_measurement_reads_back_from_its_json_text_as_the_same_value():
    m = _full()
    text = json.dumps(m.to_dict(), sort_keys=True)
    again = Measurement.from_dict(json.loads(text))
    assert again == m
    assert json.dumps(again.to_dict(), sort_keys=True) == text


def test_the_document_names_its_schema_and_states_settings_in_plain_words():
    doc = _full().to_dict()
    assert doc["schema"] == SCHEMA == "measurement/1"
    assert doc["identity"]["settings"] == {
        "intent": {"changed": {"function budget": 40, "ignore tags": ["a", "b"]}}}
    assert measurement({}).to_dict()["identity"]["settings"] == {"intent": "defaults"}
    assert doc["scores"]["overall"] == {"value": None, "state": "not measured",
                                        "reason": "no run evidence"}
    assert doc["functions"]["calc.f"]["depends"] == [
        {"key": "calc.g", "form": "py:bbbbbbbbbbbb"},
        {"constant": "FACTOR", "value": 3},
        {"constant": "SIZES", "value": [1, 2, {"k": None}]}]
    assert doc["functions"]["calc.g"]["why"] == ["code", "callee"]


def test_a_refutation_nothing_reproduced_stays_distinct_from_a_corroborated_one():
    doc = _full().to_dict()
    claims = {c["name"]: c for c in doc["functions"]["calc.f"]["claims"]}
    assert claims["doubles"]["refutation"] == "corroborated"
    assert claims["halves"]["refutation"] == "not reproduced"
    again = Measurement.from_dict(doc)
    got = {c.name: c.refutation for c in again.functions["calc.f"].claims}
    assert got == {"doubles": "corroborated", "halves": "not reproduced"}


def test_settings_carry_the_intent_score_s_own_changes():
    assert Settings.of(intent.Settings().changes()) == Settings()
    assert Settings().to_dict() == "defaults"
    changed = intent.Settings(r=0.5)
    assert Settings.of(changed.changes()).to_dict() == {"changed": {"scope weight": 0.5}}


@pytest.mark.parametrize("score", [
    {"value": None, "state": "measured"},
    {"value": 0.4, "state": "not measured", "reason": "x"},
    {"value": None, "state": "not measured"},
    {"value": None, "state": "fresh"},
])
def test_a_score_whose_number_and_state_disagree_is_refused(score):
    with pytest.raises(MeasurementError):
        Score.from_dict(score)


def test_a_document_of_another_schema_or_an_unknown_function_state_is_refused():
    doc = _full().to_dict()
    with pytest.raises(MeasurementError, match="measurement/1"):
        Measurement.from_dict({**doc, "schema": "measurement/2"})
    doc["functions"]["calc.f"]["state"] = "stale"
    with pytest.raises(MeasurementError, match="stale"):
        Measurement.from_dict(doc)


def test_a_claim_with_an_unknown_refutation_mark_is_refused():
    doc = _full().to_dict()
    doc["functions"]["calc.f"]["claims"][0]["refutation"] = "probably"
    with pytest.raises(MeasurementError, match="probably"):
        Measurement.from_dict(doc)


def test_a_row_states_its_retirement_rows_and_a_row_without_them_reads_as_none():
    doc = _full().to_dict()
    assert doc["functions"]["calc.f"]["retired"] == [
        {"section": "historical", "name": "triples", "accepted": True},
        {"section": "superseded", "name": "doubles", "accepted": False}]
    assert doc["functions"]["calc.g"]["retired"] == []
    del doc["functions"]["calc.f"]["retired"]
    assert Measurement.from_dict(doc).functions["calc.f"].retired == ()


def test_measure_reads_every_retirement_row_of_a_record_and_whether_an_acceptance_wrote_it():
    from mathema.scores.measure import retirements_of
    entry = {"claims": [{"name": "live"}],
             "historical": [{"name": "old", "accepted": {"as": "historical"}}],
             "superseded": [{"name": "was", "accepted": {"as": "superseded"}},
                            {"name": "hand"}],
             "discoveries": [{"name": "found", "accepted": {"as": "discovery"}}, "junk"]}
    assert [(r.section, r.name, r.accepted) for r in retirements_of(entry)] == [
        ("discoveries", "found", True), ("historical", "old", True),
        ("superseded", "was", True), ("superseded", "hand", False)]
    assert retirements_of({}) == ()


def test_a_row_states_the_error_verify_hit_on_it_and_a_row_without_one_reads_as_none():
    failed = row("py:aaaaaaaaaaaa", state="not current", verify_failed="m.f: internal error")
    doc = json.loads(json.dumps(failed.to_dict()))
    assert doc["verify_failed"] == "m.f: internal error"
    assert FunctionRow.from_dict(doc) == failed
    plain = row("py:aaaaaaaaaaaa").to_dict()
    assert plain["verify_failed"] is None
    del plain["verify_failed"]
    assert FunctionRow.from_dict(plain).verify_failed is None
