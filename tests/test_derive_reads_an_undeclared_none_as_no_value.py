# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Derive reads a None f returns, where its return type does not declare
it, as no value. A value claim fails at a point where one of its sides
has no value, so on route derive the claim is falsified with a witness
where f returns None, however the None is reached: a `return None`, a
branch, a bare `return`, a way to the end of the body with no return, a
conditional expression, a local name, or a helper whose None f returns.
A reflexive law (`f(x) == f(x)`, `f(x) - f(x) == 0`, `f(x) <= f(x)`)
has no proof there, and the falsified row names its cause,
`implementation:absent`.

A None reached in a way derive does not follow (an item of a tuple or a
list, a global, a parameter's default) gives no proof either: derive
leaves the claim to the calls, and a reflexive law over a function that
returns None everywhere that way is falsified.

A None the return type declares (`-> Optional[float]`) is a value, and
a None only outside the claim's domain is not reached, so neither
falsifies the claim.
"""
from __future__ import annotations

import re
from typing import Optional, Union

import pytest

import mathema
from mathema.claims import check_conjectures, claim


def none_everywhere(x: float) -> float:
    return None


def none_on_a_branch(x: float) -> float:
    if x > 0.5:
        return None
    return x


def bare_return_on_a_branch(x: float) -> float:
    if x > 0.5:
        return
    return x


def falls_off_the_end(x: float) -> float:
    if x <= 0.5:
        return x


def none_in_a_conditional_expression(x: float) -> float:
    return None if x > 0.5 else x


def none_through_a_local(x: float) -> float:
    y = None
    return y


def _helper_unannotated(x: float):
    return None


def none_from_an_unannotated_helper(x: float) -> float:
    return _helper_unannotated(x)


def _helper_float(x: float) -> float:
    return None


def none_from_a_float_helper(x: float) -> float:
    return _helper_float(x)


def _helper_optional(x: float) -> Optional[float]:
    return None


def none_from_an_optional_helper(x: float) -> float:
    return _helper_optional(x)


def none_outside_the_domain(x: float) -> float:
    if x > 2:
        return None
    return x


def none_declared_on_a_branch(x: float) -> Optional[float]:
    if x > 0.5:
        return None
    return x


def none_declared_everywhere(x: float) -> Optional[float]:
    return None


def a_value_everywhere(x: float) -> float:
    return x


def none_declared_as_a_union(x: float) -> Union[float, None]:
    if x > 0.5:
        return None
    return x


def none_declared_as_a_union_written_as_text(x: float) -> "Union[None, float]":
    if x > 0.5:
        return None
    return x


def none_declared_with_a_bar(x: float) -> "float | None":
    if x > 0.5:
        return None
    return x


def none_as_an_item_of_a_tuple(x: float) -> float:
    return (None, x)[0]


def none_as_an_item_of_a_local_tuple(x: float) -> float:
    t = (None, x)
    return t[0]


def none_as_an_item_of_a_nested_tuple(x: float) -> float:
    return ((None, x), x)[0][0]


def none_as_an_item_of_a_list(x: float) -> float:
    return [None, x][0]


def none_as_a_value_of_a_dict(x: float) -> float:
    return {0: None}[0]


def none_as_an_item_after_a_walrus(x: float) -> float:
    if (t := (None, x)):
        return t[0]
    return x


def _pair(x):
    return (None, x)


def none_as_an_item_of_a_helper_result(x: float) -> float:
    return _pair(x)[0]


def _item(x):
    return (None, x)[0]


def none_from_a_helper_returning_an_item(x: float) -> float:
    return _item(x)


_NOTHING = None


def none_from_a_global(x: float) -> float:
    return _NOTHING


def none_from_a_default(x: float, d=None) -> float:
    return d


def none_as_an_item_on_a_branch(x: float) -> float:
    if x > 0.5:
        return (None, x)[0]
    return x


_UNDECLARED = [
    none_everywhere, none_on_a_branch, bare_return_on_a_branch,
    falls_off_the_end, none_in_a_conditional_expression,
    none_through_a_local, none_from_an_unannotated_helper,
    none_from_a_float_helper, none_from_an_optional_helper,
]

_UNFOLLOWED = [
    none_as_an_item_of_a_tuple, none_as_an_item_of_a_local_tuple,
    none_as_an_item_of_a_nested_tuple, none_as_an_item_of_a_list,
    none_as_a_value_of_a_dict, none_as_an_item_after_a_walrus,
    none_as_an_item_of_a_helper_result, none_from_a_helper_returning_an_item,
    none_from_a_global, none_from_a_default, none_as_an_item_on_a_branch,
]

_REFLEXIVE = [
    "for x in [0, 1] \\ {missing}, f(x) == f(x)",
    "for x in [0, 1] \\ {missing}, f(x) - f(x) == 0",
    "for x in [0, 1] \\ {missing}, f(x) <= f(x)",
]


def _witness_x(counterexample: str):
    found = re.match(r"x = ([^:,]+)", counterexample or "")
    assert found, counterexample
    from fractions import Fraction
    return float(Fraction(found.group(1).strip()))


@pytest.mark.parametrize("fn", _UNDECLARED, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("law", _REFLEXIVE)
def test_a_reflexive_law_is_falsified_where_f_returns_an_undeclared_none(fn, law):
    (p,) = check_conjectures(fn, [claim(law, route="derive")])
    assert p.verdict == "falsified", (fn.__name__, law, p.verdict, p.route,
                                      p.sketch, p.note)
    # the witness is a point where f returns None
    assert fn(_witness_x(p.counterexample)) is None, p.counterexample
    assert "None" in p.counterexample, p.counterexample
    assert "nan" not in p.counterexample.lower(), p.counterexample


def test_the_mathematics_row_of_a_check_is_falsified_where_f_returns_none():
    rec = mathema.check(none_everywhere, claims=[claim(_REFLEXIVE[0], name="c")])
    rows = {p.name: p for p in rec.probes}
    # as for the nan twin, the claim's own row carries the failure
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].sketch)
    assert none_everywhere(_witness_x(rows["c"].counterexample)) is None
    assert "None" in rows["c"].counterexample, rows["c"].counterexample
    assert "nan" not in rows["c"].counterexample.lower(), rows["c"].counterexample
    assert not any(p.verdict == "proven" for p in rows.values()), \
        [(p.name, p.verdict) for p in rows.values()]
    # the record names why: the implementation returned an absence where
    # its return type promises a value
    assert rows["c"].stratum == {
        "blame": "implementation", "cause": "implementation:absent",
        "witness": "x = 0"}, rows["c"].stratum
    from mathema.records import claim_row
    assert claim_row(rows["c"])["reason"] == "implementation:absent"
    assert "[implementation:absent]" in repr(rec), repr(rec)


@pytest.mark.parametrize("fn", _UNDECLARED, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("law", _REFLEXIVE)
def test_the_falsified_claim_blames_the_undeclared_none(fn, law):
    (p,) = check_conjectures(fn, [claim(law, route="derive")])
    assert p.verdict == "falsified", (fn.__name__, law, p.verdict)
    assert (p.stratum or {}).get("cause") == "implementation:absent", p.stratum
    assert (p.stratum or {}).get("blame") == "implementation", p.stratum
    assert "mathematics" not in (p.stratum or {}), p.stratum
    assert p.counterexample.startswith(p.stratum["witness"] + ":"), \
        (p.stratum, p.counterexample)


@pytest.mark.parametrize("law", _REFLEXIVE[:2])
def test_a_none_only_outside_the_domain_leaves_the_proof_standing(law):
    (p,) = check_conjectures(none_outside_the_domain, [claim(law, route="derive")])
    assert p.verdict == "proven", (law, p.verdict, p.sketch, p.note)


@pytest.mark.parametrize("fn", [none_on_a_branch, bare_return_on_a_branch,
                                falls_off_the_end],
                         ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("relation", ["f(x) == f(x)", "f(x) - f(x) == 0"])
def test_a_domain_that_selects_the_none_branch_falsifies_the_claim(fn, relation):
    law = f"for x in [0.6, 1] \\ {{missing}}, {relation}"
    (p,) = check_conjectures(fn, [claim(law, route="derive")])
    assert p.verdict == "falsified", (fn.__name__, relation, p.verdict, p.sketch)
    assert fn(_witness_x(p.counterexample)) is None, p.counterexample


@pytest.mark.parametrize("fn", [none_on_a_branch, bare_return_on_a_branch,
                                falls_off_the_end],
                         ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("relation", ["f(x) == f(x)", "f(x) - f(x) == 0"])
def test_a_domain_that_avoids_the_none_branch_keeps_the_proof(fn, relation):
    law = f"for x in [0, 0.4] \\ {{missing}}, {relation}"
    (p,) = check_conjectures(fn, [claim(law, route="derive")])
    assert p.verdict == "proven", (fn.__name__, relation, p.verdict, p.sketch, p.note)


@pytest.mark.parametrize("fn", [none_declared_on_a_branch, none_declared_everywhere],
                         ids=lambda fn: fn.__name__)
def test_a_declared_none_is_a_value_and_does_not_falsify_the_claim(fn):
    (p,) = check_conjectures(fn, [claim(_REFLEXIVE[0], route="derive")])
    assert p.verdict != "falsified", (fn.__name__, p.verdict, p.counterexample)


@pytest.mark.parametrize("law", _REFLEXIVE)
def test_a_function_with_a_value_everywhere_is_still_proven(law):
    (p,) = check_conjectures(a_value_everywhere, [claim(law, route="derive")])
    assert p.verdict == "proven", (law, p.verdict, p.sketch, p.note)


@pytest.mark.parametrize("fn", _UNFOLLOWED, ids=lambda fn: fn.__name__)
@pytest.mark.parametrize("law", _REFLEXIVE)
def test_a_none_derive_does_not_follow_gives_no_proof(fn, law):
    (p,) = check_conjectures(fn, [claim(law, route="derive")])
    assert p.verdict == "falsified", (fn.__name__, law, p.verdict, p.route,
                                      p.sketch, p.note)
    assert fn(_witness_x(p.counterexample)) is None, p.counterexample
    assert (p.stratum or {}).get("cause") == "implementation:absent", p.stratum


@pytest.mark.parametrize("name", [
    "none_as_an_item_of_a_tuple", "none_as_an_item_of_a_nested_tuple",
    "none_from_a_helper_returning_an_item", "none_on_a_branch"])
def test_a_bound_function_that_returns_an_undeclared_none_gives_no_proof(name):
    law = (f"let g = tests.test_derive_reads_an_undeclared_none_as_no_value.{name}, "
           f"for x in [0, 1] \\ {{missing}}, g(x) == g(x)")
    (p,) = check_conjectures(a_value_everywhere, [claim(law, route="derive")])
    assert p.verdict != "proven", (name, p.verdict, p.sketch)


@pytest.mark.parametrize("fn", [none_declared_as_a_union,
                                none_declared_as_a_union_written_as_text,
                                none_declared_with_a_bar],
                         ids=lambda fn: fn.__name__)
def test_a_union_with_none_declares_the_absence_however_it_is_written(fn):
    from mathema._missing_words import declared_optional_return
    assert declared_optional_return(fn) is not None, fn.__annotations__
    (p,) = check_conjectures(fn, [claim(_REFLEXIVE[0], route="derive")])
    assert p.verdict != "falsified", (fn.__name__, p.verdict, p.counterexample)
