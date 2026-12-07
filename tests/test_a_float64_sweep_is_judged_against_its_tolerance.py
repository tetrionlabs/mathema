# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A sweep that tries every point of a finite domain decides each point
with no exact reading by its float64 computation. For `==`, the
orderings and `!=` with no tolerance, the claim is proven on
`derive:brute_force:within_float64` only where the float64 result lands
on the relation exactly at every such point; any miss leaves it
unknown, the result naming the largest miss and its point and offering
`~=` with an ε that covers it. For `~=`, and for a tolerance a claim
declares on any other relation (read on the computation line only), a
gap within ε proves it, naming ε; a gap past ε by no more than
float64's precision there is unknown, asking for a larger ε; a gap past
both falsifies it only where a run of the call in a fresh child process
reproduces that gap, and is unknown otherwise. Where a point has an
exact reading, that reading decides it before a float failure the
rounding of the float run explains can falsify it. A claim resting on a
premise proven within float64 is capped there, and one resting on a
premise that holds holds. Sampling proves nothing: a claim the probe
decides is never proven.

Each body runs a `while` loop so derive cannot read it, and all but
the exact ones read their factor from a module constant, which has no
exact reading."""
import re

import pytest

from mathema.conjecture import check_conjectures, claim

#: 0.1 read from outside the body: 3 * TENTH misses 3/10 by one ulp
TENTH = 0.1
#: a factor off by a relative 1e-11: thousands of ulps, inside the
#: default allowance's relative 1e-7
OFF_TENTH = 0.1 * (1 + 1e-11)
#: one, read from outside the body
ONE = 1.0
#: an offset of 5e-9 read from outside the body: past the default ε
#: and float64's precision, inside the default computation allowance
NUDGE = 5e-9


def _spin():
    i = 0
    while i < 3:
        i += 1


def tenth(x: float) -> float:
    _spin()
    return x * TENTH


def off_tenth(x: float) -> float:
    _spin()
    return x * OFF_TENTH


def big_tenth(x: float) -> float:
    # values near 1e9, where float64's precision is far coarser than
    # the default ε of 1e-9
    _spin()
    return x * TENTH * ONE


def tenth_literal(x: float) -> float:
    # read exactly, x * 0.1 is x / 10; in float64, 3 * 0.1 misses 3/10
    # by 5.55e-17
    _spin()
    return x * 0.1


def cancelled(x: float) -> float:
    # read exactly, (x + 1e16) - 1e16 is x; in float64 it is 0.0 at x = 1
    _spin()
    return (x + 1e16) - 1e16


def nudged(x: float) -> float:
    _spin()
    return x + NUDGE


def _row(fn, text, **kw):
    (row,) = check_conjectures(fn, [claim(text, **kw)])
    return row


def _tolerance(row) -> dict:
    return (row.meta or {}).get("mathema.sweep_precision", {}).get("tolerance") or {}


def test_a_float64_result_landing_exactly_is_proven_naming_no_tolerance():
    # 1 * 0.1 and 2 * 0.1 land on the floats nearest 1/10 and 2/10
    row = _row(tenth, "for x in {1, 2}, f(x) == x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "none", row.meta
    assert used.get("value") == 0.0, used
    assert "the tolerance used is none" in row.note, row.note


def test_a_one_ulp_miss_is_unknown_and_says_the_default_epsilon_covers_it():
    # 3 * 0.1 is 0.30000000000000004, one ulp from the float nearest 3/10
    row = _row(tenth, "for x in {1, 3}, f(x) == x / 10")
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    assert row.meta["mathema.sweep_precision"]["at"] == "x = 3", row.meta
    assert "~= with ε = 1e-9, the default" in row.note, row.note


@pytest.mark.parametrize("text", [
    "for x in {1, 3, 7}, f(x) == x / 10",
    "for x in {1, 3, 7}, f(x) <= x / 10",
], ids=["equality", "ordering"])
def test_a_miss_beyond_float64s_precision_is_unknown_and_offers_approx(text):
    row = _row(off_tenth, text)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    found = row.meta["mathema.sweep_precision"]
    assert found["at"] == "x = 7", found
    assert 6e-12 < found["largest_delta"] < 8e-12, found
    offered = re.search(r"~= with ε = ([0-9.e+-]+)", row.note)
    assert offered, row.note
    assert float(offered.group(1)) >= found["largest_delta"], row.note
    assert "x = 7" in row.note, row.note


def test_approx_names_its_default_epsilon():
    row = _row(off_tenth, "for x in {1, 3, 7}, f(x) ~= x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "epsilon", row.meta
    assert used.get("value") == 1e-9, used


def test_approx_names_float64s_precision_beside_its_epsilon():
    # near 1e9 float64's precision is about 1e-7, above the default ε
    row = _row(big_tenth, "for x in {1e10, 3e10}, f(x) ~= x / 10")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "epsilon", row.meta
    assert used.get("value") == 1e-9, used
    assert used.get("precision") > 1e-9, used


def test_a_declared_epsilon_is_the_tolerance_of_approx():
    row = _row(off_tenth, "for x in {1, 3, 7}, f(x) ~= x / 10", tolerance=1e-10)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    used = _tolerance(row)
    assert used.get("source") == "epsilon", row.meta
    assert used.get("value") == 1e-10, used


@pytest.mark.parametrize("text", [
    "for x in {1, 3, 7}, f(x) == x / 10",
    "for x in {1, 3, 7}, f(x) <= x / 10",
], ids=["equality", "ordering"])
def test_a_declared_tolerance_on_the_computation_line_is_proven_naming_it(text):
    row = _row(off_tenth, text, tolerance=1e-10)
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = _tolerance(row)
    assert used.get("source") == "declared", row.meta
    assert used.get("value") == 1e-10, used
    assert "1e-10" in row.note, row.note


@pytest.mark.parametrize("text, tolerance", [
    ("for x in {1, 3, 7}, f(x) ~= x / 10", 5e-17),
    ("for x in {1, 3, 7}, f(x) == x / 10", 1e-20),
], ids=["approx", "equality"])
def test_an_exact_reading_decides_before_a_float_rounding_falsifies(text, tolerance):
    row = _row(tenth_literal, text, tolerance=tolerance)
    assert row.verdict == "proven", (row.verdict, row.route, row.note,
                                     row.counterexample)
    assert row.route == "derive:brute_force", row.route


def test_a_float_failure_past_rounding_where_the_exact_reading_holds_shows_both_lines():
    # read exactly (x + 1e16) - 1e16 is x; float64 gives 0.0 at x = 1
    rows = {p.name: p for p in check_conjectures(cancelled, [claim(
        "for x in {1, 3}, f(x) == x", name="c")])}
    assert rows["c"].verdict == "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c"].route == "derive:brute_force", rows["c"].route
    computation = rows["c[float]"]
    assert computation.verdict == "falsified", (computation.verdict,
                                                computation.note)
    assert computation.route.startswith("probe"), computation.route
    assert "x = 1" in (computation.counterexample or ""), computation.counterexample
    assert computation.meta.get("mathema.reproduced_in") == "a child process", \
        computation.meta


def test_the_record_of_both_lines_is_falsified_and_shows_each():
    import mathema
    text = repr(mathema.check(cancelled, claims=[mathema.claim(
        "for x in {1, 3}, f(x) == x", name="c")]))
    assert "falsified at x = 1" in text, text
    assert re.search(r"proven +mathematics", text), text
    assert re.search(r"falsified +computation", text), text


def test_a_float_failure_past_rounding_with_no_exact_reading_falsifies_once_reproduced():
    row = _row(one_more, "for x in {1, 3}, f(x) == x")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.counterexample and "x = 1" in row.counterexample, row.counterexample
    assert row.meta.get("mathema.reproduced_in") == "a child process", row.meta


def test_approx_past_epsilon_within_rounding_is_unknown_asking_for_a_larger_one():
    # at x = 3 the gap is 5.55e-17, past ε = 5e-17 by less than float64's
    # precision there
    row = _row(tenth, "for x in {1, 3, 7}, f(x) ~= x / 10", tolerance=5e-17)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    assert "raise ε to cover it" in row.note, row.note


def test_approx_past_epsilon_and_rounding_falsifies_once_reproduced():
    # a gap of 5e-9, past the default ε and float64's precision, inside
    # the default computation allowance
    row = _row(nudged, "for x in {1, 2}, f(x) ~= x")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.meta.get("mathema.reproduced_in") == "a child process", row.meta


@pytest.mark.parametrize("text", [
    "for x in {1, 2}, f(x) ~= x",
    "for x in {1, 3}, f(x) == x",
], ids=["approx", "equality"])
def test_a_float_gap_no_child_process_can_import_is_falsified_uncorroborated(text):
    offset = NUDGE if "~=" in text else None

    def unimportable(x: float) -> float:
        _spin()
        return x + offset if offset is not None else (x + 1e16) - 1e16
    rows = {p.name: p for p in check_conjectures(unimportable, [claim(
        text, name="c")])}
    # where the exact reading holds the miss is the computation line's
    row = rows.get("c[float]", rows["c"])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.meta.get("mathema.not_reproduced") == (
        "not re-run in a fresh process: it is defined inside another "
        "function"), row.meta
    assert "uncorroborated" in row.note, row.note


def _rest_on(verdict, route):
    known = {"other.tenth": {"verdict": verdict, "key": "other",
                             "provenance": "other/tenth", "route": route}}
    (row,) = check_conjectures(tenth_literal, [claim(
        f"assuming other.tenth {'is proven' if verdict == 'proven' else 'holds'}, "
        "for x in {0}, f(x) == 0")], known_premises=known)
    return row


def test_a_claim_resting_on_a_premise_proven_within_float64_is_capped_there():
    row = _rest_on("proven", "derive:brute_force:within_float64")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)
    assert row.route.endswith(":within_float64"), row.route
    assert row.meta["mathema.capped_by"] == "other/tenth", row.meta


def test_a_claim_resting_on_a_premise_that_holds_holds():
    row = _rest_on("holds", "probe")
    assert row.verdict == "holds", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("fn, text", [
    (tenth, "for x in [0, 1], f(x) == x / 10"),
    (off_tenth, "for x in [0, 1], f(x) ~= x / 10"),
    (tenth, "for x in [0, 1], f(x) <= x"),
], ids=["equality", "approx", "ordering"])
def test_a_claim_the_probe_decides_is_never_proven(fn, text):
    row = _row(fn, text)
    assert (row.route or "").startswith("probe"), (row.route, row.note)
    assert row.verdict != "proven", (row.verdict, row.route, row.note)


def one_times(x: float) -> float:
    # x times a 1.0 read from outside the body: no exact reading
    _spin()
    return x * ONE


def one_times_literal(x: float) -> float:
    # read exactly, x * 1.0 is x
    _spin()
    return x * 1.0


def one_more(x: float) -> float:
    _spin()
    return x * ONE + 1.0


@pytest.mark.parametrize("text", [
    # x + 1e-17 rounds to x in float64, so the strict relation fails there
    # with a miss of 0, though x < x + 1e-17
    "for x in {1, 3}, f(x) < x + 1e-17",
    "for x in {1, 3}, f(x) > x - 1e-17",
    "for x in {1, 3}, f(x) != x + 1e-17",
], ids=["less", "greater", "not equal"])
def test_a_strict_failure_rounding_explains_with_no_exact_reading_is_unknown(text):
    row = _row(one_times, text)
    assert row.verdict == "unknown", (row.verdict, row.route, row.note)
    assert "child process" not in (row.note or ""), row.note


@pytest.mark.parametrize("text", [
    "for x in {1, 3}, f(x) < x + 1e-17",
    "for x in {1, 3}, f(x) != x + 1e-17",
], ids=["less", "not equal"])
def test_a_strict_failure_rounding_explains_is_decided_by_the_exact_reading(text):
    row = _row(one_times_literal, text)
    assert row.verdict == "proven", (row.verdict, row.route, row.note,
                                     row.counterexample)
    assert row.route == "derive:brute_force", row.route


def test_a_float_equality_false_read_exactly_falsifies_not_equal():
    row = _row(one_times_literal, "for x in {1, 3}, f(x) != x")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("text", [
    "for x in {1, 3}, f(x) < x",
    "for x in {1, 3}, x > f(x)",
], ids=["less", "greater"])
def test_a_strict_failure_past_rounding_falsifies_once_reproduced(text):
    row = _row(one_more, text)
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.meta.get("mathema.reproduced_in") == "a child process", row.meta


def test_a_strict_failure_no_child_process_can_import_is_falsified_uncorroborated():
    def unimportable(x: float) -> float:
        _spin()
        return x * ONE + 1.0
    row = _row(unimportable, "for x in {1, 3}, f(x) < x")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.meta.get("mathema.not_reproduced") == (
        "not re-run in a fresh process: it is defined inside another "
        "function"), row.meta
    assert "uncorroborated" in row.note, row.note


def test_a_ground_call_read_exactly_against_its_reproduced_failure_shows_both_lines():
    rows = {p.name: p for p in check_conjectures(cancelled, [claim(
        "f(1) == 1", name="c")])}
    assert rows["c"].verdict == "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c[float]"].verdict == "falsified", rows["c[float]"].note
    assert rows["c[float]"].meta.get("mathema.reproduced_in") == "a child process"
