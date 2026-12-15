# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim decided on the route `derive:brute_force:within_float64`
(every point of a finite set run in float64, some point with no exact
value) is `proven` there, true of the float64 computation, only where
the float64 result lands on a relation with no tolerance exactly at
every such point. Any miss leaves it `unknown` on `derive:brute_force`:
the result names the largest miss and its point and offers `~=` with an
ε that covers it, saying when the default does. A sweep whose every
point has an exact value stays `proven` on `derive:brute_force`. What
rests on a row proven within float64 is capped there, what rests on one
that holds holds, and a `[float]` computation row keeps its own verdict.
"""
from __future__ import annotations

import math
import re

import mathema
from mathema.conjecture import check_conjectures, claim

WITHIN = "derive:brute_force:within_float64"
EPS = 1e-16
#: a float read from outside a body: no exact reading
RATE = 0.5


def _spin():
    i = 0
    while i < 3:
        i += 1


def tiny(n):
    return math.exp(EPS * n)


def tiny_unread(n):
    _spin()
    return math.exp(EPS * n)


def halve(x: float) -> float:
    _spin()
    return x * RATE


def half(x: float) -> float:
    _spin()
    return x * 0.5


def square(x: float) -> float:
    return x * x


def _check(fn, law, **kw):
    (p,) = check_conjectures(fn, [claim(law, name="c")], float_companions=False, **kw)
    return p


def test_the_claim_is_false_in_exact_arithmetic_and_true_in_float64_at_one_point():
    assert tiny(1) == 1 and tiny(2) != 1
    assert tiny(2) - 1 == 2.220446049250313e-16


def test_a_sweep_with_a_nonzero_miss_is_unknown_naming_the_miss_and_its_point():
    p = _check(tiny, "for n in {1, 2, 3}, f(n) == 1")
    assert (p.verdict, p.route) == ("unknown", "derive:brute_force"), \
        (p.verdict, p.route, p.note)
    note = p.note or ""
    assert "all 3 points were run in float64" in note, note
    assert "at n = 2 the float64 computation misses the relation by 2.2e-16" \
        in note, note
    precision = p.meta["mathema.sweep_precision"]
    assert precision["points"] == 3 and precision["representation"] == "float64"
    assert precision["at"] == "n = 2", precision
    assert p.meta["mathema.sweep_inexact"]["points"] == 3, p.meta


def test_the_note_offers_the_tolerant_relation_and_says_the_default_covers_it():
    for fn, law in ((tiny, "for n in {1, 2, 3}, f(n) == 1"),
                    (tiny_unread, "for n in {1, 2, 3}, f(n) <= 1")):
        p = _check(fn, law)
        assert p.verdict == "unknown", (law, p.verdict, p.route)
        assert ("write the claim as ~= with ε = 1e-9, the default, so ~= as "
                "written covers it") in (p.note or ""), p.note


def test_the_tolerant_relation_is_proven_as_written():
    p = _check(tiny, "for n in {1, 2, 3}, f(n) ~= 1")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)
    assert not (p.route or "").endswith(":within_float64"), p.route


def test_a_sweep_with_an_exact_value_at_every_point_stays_proven():
    p = _check(half, "for x in {1, 2, 3}, f(x) == x / 2")
    assert (p.verdict, p.route) == ("proven", "derive:brute_force"), \
        (p.verdict, p.route)
    assert "mathema.sweep_precision" not in p.meta, p.meta


def test_a_ground_claim_within_float64_with_zero_miss_is_proven():
    p = _check(tiny_unread, "f(1) == 1")
    assert (p.verdict, p.route) == ("proven", WITHIN), (p.verdict, p.route, p.note)
    assert "capped at within_float64" in (p.note or ""), p.note
    assert "~= in place of ==" not in (p.note or ""), p.note


def test_a_membership_sweep_within_float64_with_zero_miss_is_proven():
    p = _check(halve, "for x in {1, 2}, f(x) in {0.5, 1}")
    assert (p.verdict, p.route) == ("proven", WITHIN), (p.verdict, p.route, p.note)
    assert p.meta["mathema.sweep_precision"]["largest_delta"] == 0.0


def test_the_record_line_says_unknown():
    text = repr(mathema.check(tiny, claims=[mathema.claim(
        "for n in {1, 2, 3}, f(n) == 1", name="ones")]))
    assert re.search(r"unknown +ones: ", text), text
    assert not re.search(r"(proven|holds) +ones", text), text


def test_what_rests_on_an_unknown_row_is_not_proven():
    out = {p.name: p for p in check_conjectures(tiny, [
        claim("for n in {1, 2, 3}, f(n) == 1", name="ones"),
        claim("assuming ones is proven, for n in {0}, f(n) >= 1", name="rests")])}
    assert out["ones"].verdict == "unknown", out["ones"].verdict
    rests = out["rests"]
    assert rests.verdict == "unknown", (rests.verdict, rests.route, rests.note)


def _rest_on(stored_verdict, route):
    known = {"other.sq": {"verdict": stored_verdict, "key": "other",
                          "provenance": "other/sq", "route": route}}
    return {p.name: p for p in mathema.check(square, claims=[mathema.claim(
        "assuming other.sq is proven, for x in [0, 1], f(x) >= 0",
        name="rests")], known_premises=known).probes}


def test_a_stored_premise_on_the_route_caps_at_its_stored_word():
    # a premise proven within float64 caps what rests on it at float64;
    # one that holds caps it at holds
    for stored in ("proven", "holds"):
        rests = _rest_on(stored, WITHIN)["rests"]
        assert rests.verdict == stored, (stored, rests.verdict, rests.note)
        assert rests.route == "derive:within_float64", rests.route
        assert rests.meta["mathema.capped_by"] == "other/sq", rests.meta
        assert "capped at within_float64" in (rests.note or ""), rests.note


def test_the_float_row_of_a_capped_claim_keeps_its_own_verdict():
    capped = _rest_on("proven", WITHIN)
    exact = _rest_on("proven", "derive:brute_force")
    assert exact["rests"].verdict == "proven", exact["rests"].verdict
    assert capped["rests[float]"].verdict == exact["rests[float]"].verdict == "holds"
    assert capped["rests[float]"].route == exact["rests[float]"].route == "probe"


def test_a_sweep_within_float64_has_no_float_row_of_its_own():
    names = [p.name for p in mathema.check(tiny, claims=[mathema.claim(
        "for n in {1, 2, 3}, f(n) == 1", name="ones")]).probes]
    assert "ones" in names and "ones[float]" not in names, names


def test_a_row_is_proven_within_float64_only_where_it_lands_exactly():
    landed = [_check(tiny_unread, "for n in {1, 2, 3}, f(n) >= 1"),
              _check(halve, "for x in {1, 2}, f(x) in {0.5, 1}"),
              _rest_on("proven", WITHIN)["rests"]]
    assert all((p.route or "").endswith(":within_float64") for p in landed), \
        [p.route for p in landed]
    assert [p.verdict for p in landed] == ["proven", "proven", "proven"]
    missed = [_check(tiny, "for n in {1, 2, 3}, f(n) == 1"),
              _check(tiny_unread, "f(2) == 1")]
    assert [p.verdict for p in missed] == ["unknown", "unknown"], \
        [(p.verdict, p.route) for p in missed]
