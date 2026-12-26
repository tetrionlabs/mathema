# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Agreement on the values tried is not a proof of an assumption. A
definition, a reading of a validator, or `holds only texts`, compared
with a language's own membership on drawn and enumerated values, has
the status `assumed`, and carries a `corroboration` record: how many
values were drawn, compared and skipped, how many disagreed, the seed
and caps of the run, and its outcome, beside its `axiom`: the statement and a stable id.
The proof outline of a row says `assuming <statement> (assumed)` for
each definition. The printed record says it under a proven row only for
a definition whose corroboration record shows a skipped value or no
value compared. A stored assumption with the earlier status `checked`, which
said every value compared agreed and none was skipped, has no
corroboration record and reads as `assumed` and fully compared."""
import pytest

import _text_validators as T
import mathema
import test_a_definition_check_never_reports_checked_for_what_it_skipped as S
from mathema import domain_relations
from mathema.domain import parse_binding
from mathema.languages import register_language, unregister_language

pytest.importorskip("z3")

COUNTS = {"values drawn", "values compared", "values skipped", "disagreed", "seed",
          "draws", "outcome"}


@pytest.fixture(autouse=True)
def served():
    for language in (S.OVER_AB, S.PARTIAL):
        register_language(language.name, language)
    T.serve()
    try:
        yield
    finally:
        T.unserve()
        for language in (S.OVER_AB, S.PARTIAL):
            unregister_language(language.name)


def _same(s: str) -> str:
    return s


def _checked(name):
    defined = domain_relations.defined_bound(parse_binding(f"s in L[{name}]")[1])
    (text, language, most, least), = defined.read
    return domain_relations.check_definition(text, language, most, least, defined.alphabet)


def test_a_definition_that_agreed_on_every_value_tried_is_assumed():
    result = _checked("overab")
    assert result["status"] == "assumed", result
    record = result["corroboration"]
    assert COUNTS <= set(record), record
    assert record["values compared"] == result["artefact"]["strings compared"] > 0
    assert record["values skipped"] == 0 and record["disagreed"] == 0
    assert record["values drawn"] == record["values compared"] + record["values skipped"]
    assert record["seed"] == result["artefact"]["seed"]
    assert record["draws"] == domain_relations.GUARD_DRAWS
    assert record["outcome"] == "none disagreed"
    assert _checked("overab") == result


def test_the_corroboration_counts_what_was_skipped():
    result = _checked("partial")
    assert result["status"] == "assumed"
    record = result["corroboration"]
    assert record["values skipped"] == result["artefact"]["strings skipped"] > 0
    assert record["values compared"] > 0 and record["disagreed"] == 0


def test_holds_only_texts_is_assumed_with_its_corroboration():
    defined = domain_relations.defined_bound(parse_binding("s in L[overab]")[1])
    (entry,), refuted = domain_relations.check_holds_only_texts(defined)
    assert refuted is None
    assert entry["status"] == "assumed", entry
    record = entry["corroboration"]
    assert record["values compared"] == entry["artefact"]["values run"] > 0
    assert record["disagreed"] == 0 and record["outcome"] == "none disagreed"


def test_the_reading_of_a_validator_is_assumed_with_its_corroboration():
    row = T.row(T.is_person, 'let h be L[twodigits], f("p:" + h) == True')
    assert row.verdict == "proven", (row.verdict, row.note, row.sketch)
    (reading,) = [a for a in row.meta["mathema.assumptions"]["definitions"]
                  if a["statement"].startswith("is_person accepts a text")]
    assert reading["status"] == "assumed", reading
    record = reading["corroboration"]
    assert COUNTS <= set(record), record
    assert record["values compared"] == reading["artefact"]["texts run"] >= 100
    assert record["seed"] == reading["artefact"]["seed"]
    assert record["disagreed"] == 0


def test_no_assumption_of_a_held_row_is_checked():
    (row,) = mathema.check(_same, claims=["L[overab] subset L[overab]"]).probes
    assert row.verdict == "holds", (row.verdict, row.note)
    assumptions = row.meta["mathema.assumptions"]
    for entry in [*assumptions["definitions"], *assumptions["texts"]]:
        assert entry["status"] == "assumed", entry
        assert entry["corroboration"]["values compared"] > 0
    assert row.sketch.endswith("holds, assuming L[overab] == its stated definition (assumed)")


def test_each_assumption_carries_its_axiom():
    (row,) = mathema.check(_same, claims=["L[overab] subset L[partial]"]).probes
    assumptions = row.meta["mathema.assumptions"]
    entries = [*assumptions["definitions"], *assumptions["texts"]]
    assert len(entries) == 4
    for entry in entries:
        assert entry["axiom"]["statement"] == entry["statement"]
        assert entry["axiom"]["id"] == domain_relations.axiom_id(
            entry["statement"], S.AB_STAR["language"], S.AB_STAR["language"])
        assert entry["axiom"]["id"].startswith("ax-") and len(entry["axiom"]["id"]) == 19
    assert len({entry["axiom"]["id"] for entry in entries}) == 4


def test_the_axiom_id_follows_the_statement_and_the_term():
    star = S.AB_STAR["language"]
    other = S.LOWER_UP_TO_SIX["language"]
    one = domain_relations.axiom_id("L[x] == its stated definition", star, star)
    assert one == domain_relations.axiom_id("L[x] == its stated definition", star, star)
    assert one != domain_relations.axiom_id("L[y] == its stated definition", star, star)
    assert one != domain_relations.axiom_id("L[x] == its stated definition", other, other)


def test_a_definition_that_agreed_on_every_value_prints_no_line():
    record = mathema.check(_same, claims=["L[overab] subset L[overab]"])
    (row,) = record.probes
    (entry,) = row.meta["mathema.assumptions"]["definitions"]
    assert entry["corroboration"]["values skipped"] == 0
    assert domain_relations.agreed_on_every_value(entry)
    assert str(record).split("\n")[1:] == [
        "  holds     L_overab_subset_L_overab: L[overab] subset L[overab] (9667 comparisons)"]


def test_a_definition_with_a_skipped_value_prints_its_line():
    record = mathema.check(_same, claims=["L[overab] subset L[partial]"])
    (row,) = record.probes
    stated = {a["language"]: a for a in row.meta["mathema.assumptions"]["definitions"]}
    assert stated["L[partial]"]["corroboration"]["values skipped"] > 0
    assert not domain_relations.agreed_on_every_value(stated["L[partial]"])
    assert str(record).split("\n")[1:] == [
        "  holds     L_overab_subset_L_partial: L[overab] subset L[partial] (19100 comparisons)",
        "           assuming L[partial] == its stated definition (assumed, 194 of 9627 values "
        "skipped)"]


@pytest.mark.parametrize("record,agreed", [
    ({"values compared": 5, "values skipped": 0, "disagreed": 0}, True),
    ({"values compared": 5, "values skipped": 1, "disagreed": 0}, False),
    ({"values compared": 0, "values skipped": 0, "disagreed": 0}, False),
    ({"values compared": 5, "values skipped": 0, "disagreed": 1}, False),
    (None, False)])
def test_the_line_is_decided_by_the_corroboration_record(record, agreed):
    entry = {"statement": "L[x] == its stated definition", "status": "assumed"}
    if record is not None:
        entry["corroboration"] = record
    assert domain_relations.agreed_on_every_value(entry) is agreed
    # the earlier status `checked` said every value compared agreed and
    # none was skipped; a record, where there is one, is what is read
    assert domain_relations.agreed_on_every_value({**entry, "status": "checked"}) is (
        agreed or record is None)


#: the assumptions of a proven row as a record written before the
#: corroboration record existed stores them
STORED = {
    "standard": {
        "z3": {"statement": "z3 answers 'no string exists' only when none does",
               "version": "5.3.2", "status": "assumed"},
        "canonical form": {"statement": "the canonical form of a term holds the strings "
                                        "the term holds",
                           "version": "regular_language 1", "status": "assumed"}},
    "definitions": [{"language": "L[overab]", "statement": "L[overab] == its stated definition",
                     "status": "checked",
                     "artefact": {"seed": 2237466130, "members drawn": 31, "length bound": 6,
                                  "atoms": 2, "strings compared": 9692, "strings skipped": 0,
                                  "skipped": []}}],
    "texts": [{"language": "L[overab]", "statement": "L[overab] holds only texts",
               "status": "checked", "artefact": {"values run": 7}}]}


def test_a_stored_assumption_with_the_status_checked_reads_as_fully_compared():
    record = mathema.check(_same, claims=["L[overab] subset L[overab]"])
    (row,) = record.probes
    (stored,) = STORED["definitions"]
    row.meta = {**row.meta, "mathema.assumptions": STORED}
    assert str(record).split("\n")[1:] == [
        "  holds     L_overab_subset_L_overab: L[overab] subset L[overab] (9667 comparisons)"]
    assert domain_relations.agreed_on_every_value(stored)
    assert domain_relations.assumption_status(stored) == "assumed"
    assert domain_relations.assumption_entry_text(stored) == \
        "L[overab] == its stated definition (assumed)"
    assert domain_relations.assuming_text([stored]) == \
        "proven, assuming L[overab] == its stated definition (assumed)"
    assert stored["status"] == "checked" and "corroboration" not in stored


def test_a_stored_assumed_entry_with_no_record_still_prints_its_line():
    record = mathema.check(_same, claims=["L[overab] subset L[overab]"])
    (row,) = record.probes
    stored = {**STORED["definitions"][0], "status": "assumed"}
    row.meta = {**row.meta, "mathema.assumptions": {**STORED, "definitions": [stored]}}
    assert "assuming L[overab] == its stated definition (assumed, no corroboration record)" \
        in str(record)
    assert not domain_relations.agreed_on_every_value(stored)
