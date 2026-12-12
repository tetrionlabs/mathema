# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Missing values over strings and languages: every row of the language
battery. A string parameter can be absent (`None`), a member's field can
be absent, and a string has no hole of its own. Rows quantified over a
language (`L[...]`) need the mathema-language package, and the rows over
a pydantic model need pydantic too; each is skipped without them. A row
a later stage of the build owns carries a strict `xfail`."""
import importlib.util
from typing import Optional

import pytest

import mathema
from mathema.conjecture import check_conjectures
from mathema.languages import resolve_language

from tests.test_missing_values_core import (FALSIFIED, PROVEN,
                                            PROVEN_OR_HOLDS, assert_row,
                                            run, witness)

needs_language = pytest.mark.skipif(
    importlib.util.find_spec("mathema_language") is None,
    reason="needs the mathema-language package")
#: hiding a field's `\ {None}` where the field admits no None needs the
#: field's optionality, which the language's `fields()` does not state
paths_handoff = pytest.mark.xfail(
    strict=True, reason="needs the field's optionality from the language's fields()")
needs_pydantic = pytest.mark.skipif(
    importlib.util.find_spec("pydantic") is None, reason="needs pydantic")


def label(s: Optional[str]) -> str:
    if s is None:
        return "-"
    return s.strip().upper()


def label_any_missing(s: Optional[str]) -> str:
    if s is None or (isinstance(s, float) and s != s):
        return "-"
    return s.strip().upper()


def shout(s: str) -> str:
    return s.upper()


def first_line(doc: str) -> str:
    return doc.split("\n", 1)[0]


try:
    from pydantic import BaseModel

    class Order(BaseModel):
        sku: str
        qty: int
        note: Optional[str] = None

    def note_len(o: Order) -> int:
        return len(o.note)

    def note_len_guarded(o: Order) -> int:
        return 0 if o.note is None else len(o.note)

    ORDER = f"L[{__name__}.Order]"
except ImportError:  # pragma: no cover
    ORDER = "L[Order]"


def test_g1_a_listed_absence_is_handled():
    assert_row(label, 'for s in {"a", None}, f(s) != ""', PROVEN)


def test_g2_a_listed_absence_is_called_with_none():
    assert_row(label_any_missing, 'for s in {"a", None}, f(s) != ""', PROVEN)


@needs_language
def test_g3_a_str_annotation_infers_the_bare_language():
    probe, _ = run(shout, "f(f(s)) == f(s)")
    assert probe.verdict == "holds"
    assert "L[unicode]|" not in (probe.note or "")


def _absent_row(fn, text, param):
    """The value claim and the absence row a claim admitting None
    produces: a raise at the admitted None is classified (FM26), and the
    policy row carries it."""
    rec = mathema.check(fn, claims=[mathema.claim(text, name="c")])
    value = next(p for p in rec.probes if p.name == "c")
    row = next(p for p in rec.probes if p.name == f"absent[{param}]")
    return value, row


#: the record's spelling of an absence row's counterexample where the
#: raise at None is shown beside one ordinary call, a string being shown
#: as itself in double quotes: `f(None) raises AttributeError; f("x")
#: returns "y"`
_RAISE_AT_NONE = 'f(None) raises AttributeError; f("'
_RETURNS = '") returns "'


def _ordinary_call(counterexample):
    """`(input, output)` of the one ordinary call a counterexample shows
    beside the raise at None, where that call takes a string and returns
    a string."""
    assert counterexample.startswith(_RAISE_AT_NONE), counterexample
    shown = counterexample[len(_RAISE_AT_NONE):]
    assert shown.count(_RETURNS) == 1 and shown.endswith('"'), counterexample
    given, _, returned = shown.partition(_RETURNS)
    return given, returned[:-1]


@needs_language
def test_g5_an_admitted_absence_is_drawn():
    value, row = _absent_row(shout, "for s in L[unicode] | {None}, f(f(s)) == f(s)", "s")
    assert value.verdict in PROVEN_OR_HOLDS, (value.verdict, value.note)
    assert "at s = None f raised AttributeError" in (value.note or "")
    assert row.verdict == "falsified"
    given, returned = _ordinary_call(row.counterexample)
    assert resolve_language("unicode").contains(given), row.counterexample
    assert returned == shout(given), row.counterexample


@needs_language
def test_g6b_an_admitted_absence_is_drawn_for_a_document():
    value, row = _absent_row(first_line,
                             "for doc in L[unicode] | {None}, len(f(doc)) <= len(doc)",
                             "doc")
    assert value.verdict in PROVEN_OR_HOLDS, (value.verdict, value.note)
    assert row.verdict == "falsified"
    given, returned = _ordinary_call(row.counterexample)
    assert resolve_language("unicode").contains(given), row.counterexample
    assert returned == first_line(given), row.counterexample


@needs_language
def test_g7_the_empty_string_is_a_value():
    probe, _ = assert_row(label, "for s in L[unicode] | {None}, len(f(s)) >= 1",
                          FALSIFIED)
    assert "''" in witness(probe)


def test_g8_a_string_has_no_hole():
    probe, _ = run(label, 'for s in {missing}, f(s) == "-"')
    assert probe.verdict == "skipped:misspecified", (probe.verdict, probe.note)
    assert ("s is a string, and a string has no hole; to admit its absence write "
            "`|absent`") in (probe.note or "")
    assert probe.statement == 'for s in {missing}, f(s) = "-"'   # the whole claim


def test_g9_an_optional_string_that_handles_none_is_missing_safe():
    assert_row(label, "is_missing_safe(f)", PROVEN)


def test_g10_a_function_handling_every_missing_value_is_missing_safe():
    assert_row(label_any_missing, "is_missing_safe(f)", PROVEN)


def _block(rec, name: str) -> tuple:
    """`(headline, lines under it)` of claim `name` in the printed record."""
    lines = str(rec).splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.startswith(f"  {name}  ") or line.startswith(f"  holds     {name}:"))
    end = next((i for i in range(start + 1, len(lines))
                if not lines[i].startswith("   ")), len(lines))
    return lines[start], "\n".join(lines[start + 1:end])


@needs_language
@needs_pydantic
def test_o1_a_raise_at_an_absent_optional_field_is_its_row_not_the_claims():
    """The field's absence is a missing input (FM26 on a path): the raise
    at `o.note = null` falsifies the field's own absence row, never the
    claim's mathematics, and the claim's block in the record shows that
    policy line, whichever route settled the mathematics."""
    rec = mathema.check(note_len, claims=[mathema.claim(f"for o in {ORDER}, f(o) >= 0",
                                                        name="c")])
    rows = {p.name: p for p in rec.probes}
    row = rows["absent[o.note]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample == "f(o) with o.note = null raises TypeError"
    assert rows["c"].verdict in PROVEN_OR_HOLDS, (rows["c"].verdict, rows["c"].note)
    head, block = _block(rec, "c")
    assert "falsified at f(o) with o.note = null" in head, str(rec)
    assert "falsified  policy       f(o) at o.note = null (absent)" in block, str(rec)
    assert "exclude null at o.note" in block, str(rec)
    assert "\n  falsified absent[o.note]" not in str(rec), str(rec)


@needs_language
@needs_pydantic
def test_a_path_bound_admitting_absence_carries_the_absence_row():
    """A claim that binds the path itself and admits its absence
    (`o.note in L[unicode] | {absent}`) is the claim the row belongs to."""
    rec = mathema.check(note_len, claims=[mathema.claim(
        f"for o in {ORDER}, o.note in L[unicode] | {{absent}}, f(o) >= 0", name="c")])
    head, block = _block(rec, "c")
    assert "falsified at f(o) with o.note = null" in head, str(rec)
    assert "falsified  policy       f(o) at o.note = null (absent)" in block, str(rec)


@needs_language
@needs_pydantic
def test_a_path_bound_excluding_absence_does_not_carry_the_absence_row():
    """A path bound admits no absence unless it says so: the claim that
    binds `o.note in L[unicode]` draws no absent note, so the absence row
    found under the other claim never attaches to it and its headline
    stays."""
    rec = mathema.check(note_len, claims=[
        mathema.claim(f"for o in {ORDER}, o.note in L[unicode], f(o) >= 0", name="bound"),
        mathema.claim(f"for o in {ORDER}, f(o) >= 0", name="open")])
    head, block = _block(rec, "bound")
    assert "falsified" not in head and "policy" not in block, str(rec)
    head, block = _block(rec, "open")
    assert "falsified at f(o) with o.note = null" in head, str(rec)


@needs_language
@needs_pydantic
def test_o2_a_field_bound_present_holds():
    assert_row(note_len, f"for o in {ORDER}, o.note in L[unicode] \\ {{None}}, f(o) >= 0",
               PROVEN_OR_HOLDS)


@needs_language
@needs_pydantic
def test_o3_a_guarded_field_holds():
    assert_row(note_len_guarded, f"for o in {ORDER}, f(o) >= 0", PROVEN_OR_HOLDS)


@needs_language
@needs_pydantic
def test_o4_an_absent_field_raises_typeerror():
    assert_row(note_len, f"for o in {ORDER}, o.note in {{None}}, raises(f(o), TypeError)",
               PROVEN_OR_HOLDS)


@needs_language
@needs_pydantic
def test_o5_an_absent_optional_field_is_not_absent_safe():
    """A field's absence is the absence gate's business (R7): the gate
    reaches into o's fields."""
    probe, _ = assert_row(note_len, "is_absent_safe(f)", FALSIFIED)
    assert witness(probe) == "f(o) with o.note = null raises TypeError"


@needs_language
@needs_pydantic
def test_o5_the_gate_holds_once_the_field_row_is_stated():
    rows = check_conjectures(note_len, [
        mathema.claim("absent(f, o.note) raises(TypeError)"),
        mathema.claim("is_absent_safe(f)")])
    gate = next(r for r in rows if r.statement == "is_absent_safe(f)")
    assert gate.verdict in PROVEN, (gate.verdict, gate.note)


@needs_language
@needs_pydantic
def test_o6_an_admitted_absent_field_raising_is_its_row_not_the_claims():
    value, row = _absent_row(
        note_len, f"for o in {ORDER}, o.note in L[unicode] | {{None}}, f(o) >= 0", "o.note")
    assert value.verdict in PROVEN_OR_HOLDS, (value.verdict, value.note)
    assert "at o.note = null (absent) f raised TypeError" in (value.note or "")
    assert row.verdict == "falsified"
    assert row.counterexample == "f(o) with o.note = null raises TypeError"


@needs_language
@needs_pydantic
@paths_handoff
def test_a_path_bound_states_absence_where_it_narrows_an_optional_field():
    probe, _ = run(note_len, f"for o in {ORDER}, o.note in L[unicode] \\ {{None}}, f(o) >= 0")
    assert "o.note in L[unicode] \\ {None}" in probe.statement
    probe, _ = run(note_len, f"for o in {ORDER}, o.sku in L[unicode] \\ {{None}}, f(o) >= 0")
    assert "o.sku in L[unicode]," in probe.statement
