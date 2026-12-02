# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A binding names a function (`let g = pkg.mod.g`). A binding to a
dotted path that names a module's value instead (a tuple, a mapping, a
number) is still `skipped:misspecified`, and its note says what the
path names: the value's type, and that it is not a function. It never
says the module has no such attribute, since it has, and it never says
the statement does not use a name the statement passes as an argument.
"""
import pytest

from mathema.conjecture import check_conjectures, claim

RULES = ("a", "b")
LIMITS = {"a": 1}
SCALE = 2.5


def first(rules):
    return rules[0]


MOD = first.__module__


def _row(law, **kw):
    (p,) = check_conjectures(first, [claim(law, **kw)])
    return p


@pytest.mark.parametrize("attr, kind", [("RULES", "tuple"),
                                        ("LIMITS", "dict"),
                                        ("SCALE", "float")])
def test_a_binding_to_a_module_value_names_its_type(attr, kind):
    p = _row('f(rules) == "a"', funcs={"rules": f"{MOD}.{attr}"})
    assert p.verdict == "skipped:misspecified", p.verdict
    assert "has no attribute" not in p.note, p.note
    assert "does not use rules" not in p.note, p.note
    assert (f"rules is bound to {MOD}.{attr}, a {kind} value, not a "
            f"function") in p.note, p.note


def test_a_binding_to_a_module_value_the_statement_never_names():
    p = _row('f(("a",)) == "a"', funcs={"rules": f"{MOD}.RULES"})
    assert p.verdict == "skipped:misspecified", p.verdict
    assert "has no attribute" not in p.note, p.note
    assert "the statement does not use rules" in p.note, p.note


def test_a_missing_attribute_is_still_said_to_be_missing():
    p = _row('f(rules) == "a"', funcs={"rules": f"{MOD}.NOT_THERE"})
    assert p.verdict == "skipped:misspecified", p.verdict
    assert f"{MOD} has no attribute NOT_THERE" in p.note, p.note
