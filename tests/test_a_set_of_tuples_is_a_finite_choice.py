# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A discrete set may list tuple literals (`parts in {(), ("network",),
("network", "files")}`), each member the tuple it writes, so a
parameter that takes a tuple is quantified over a finite choice of
them and swept like any other finite set. `None` sits beside them as
the absence, as it does in any set.

A parenthesised value with no comma (`("network")`) is the value
itself, as in Python, so it is a string member, not a tuple."""
from mathema.conjecture import check_conjectures, claim
from mathema.domain import (domain_bound_from_json, domain_bound_to_json,
                            parse_binding, render_domain_bound)


def names_part(parts: tuple, part: str) -> bool:
    i = 0
    while i < 1:
        i += 1
    return part in parts


def names_any_part(parts: tuple, part: str) -> bool:
    i = 0
    while i < 1:
        i += 1
    return len(parts) > 0


def template_or_none(template) -> bool:
    i = 0
    while i < 1:
        i += 1
    return template is None or template in (("t1",), ("t1", "t2"))


def _check(fn, law):
    (p,) = check_conjectures(fn, [claim(law)], float_companions=False)
    return p


def test_the_binding_reads_each_tuple_member():
    name, bound = parse_binding('parts in {("network",), (), ("network", "files")}')
    assert name == "parts"
    assert bound == frozenset({("network",), (), ("network", "files")})


def test_members_inside_a_tuple_read_as_set_members_do():
    _n, bound = parse_binding("p in {(1, True, 2.5, 'a'), ((1, 2), ())}")
    assert bound == frozenset({(1, True, 2.5, "a"), ((1, 2), ())})
    (first,) = [m for m in bound if len(m) == 4]
    assert type(first[0]) is int and first[1] is True


def test_a_parenthesised_value_without_a_comma_is_the_value():
    _n, bound = parse_binding('p in {("network")}')
    assert bound == frozenset({"network"})


def test_a_tuple_member_survives_the_stored_form_and_the_rendering():
    _n, bound = parse_binding('parts in {("network",), (), ("network", "files")}')
    assert domain_bound_from_json(domain_bound_to_json(bound)) == bound
    text = render_domain_bound(bound)
    assert parse_binding(f"parts in {text}")[1] == bound, text


def test_a_claim_over_a_set_of_tuples_is_proven_by_the_sweep():
    p = _check(names_part,
               'for parts in {(), ("network",)}, f(parts, "files") == False')
    assert p.verdict == "proven", (p.verdict, p.route, p.note)
    assert p.route.startswith("derive:brute_force"), (p.route, p.note)


def test_the_sweep_finds_the_tuple_a_wrong_body_fails_at():
    p = _check(names_any_part,
               'for parts in {(), ("network",)}, f(parts, "files") == False')
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert "network" in str(p.counterexample), p.counterexample


def test_none_beside_tuples_is_a_finite_choice_the_sweep_visits():
    p = _check(template_or_none,
               'for template in {("t1",), ("t1", "t2"), None}, f(template) == True')
    assert p.verdict == "proven", (p.verdict, p.route, p.note)
    assert p.route.startswith("derive:brute_force"), (p.route, p.note)
