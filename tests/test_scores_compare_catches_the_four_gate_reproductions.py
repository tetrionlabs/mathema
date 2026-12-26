# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The four cases a gate must not pass, each as a base and a head
measurement and the verdict compare gives:

- an edited function whose module no longer imports on the head, a
  finding;
- a module constant changed beside an unedited function, breaking a
  claim on it;
- a head whose records verify never brought up to date, which compare
  refuses;
- a base measurement taken of other code than the base asked for, which
  compare refuses.

Each is stated as the two documents, so nothing here runs git, reads a
file or calls the engine."""
from __future__ import annotations

from mathema.scores.compare import Policy, compare
from tests._scores_measurements import claim, measurement, reads, regressed, row

A, B = "py:aaaaaaaaaaaa", "py:bbbbbbbbbbbb"


def test_an_edited_function_whose_module_no_longer_imports_fails_and_says_why():
    base = measurement({"calc.f": row(A, claims=[claim("doubles", "proven")])})
    head = measurement(
        {"calc.f": row(B, state="could not import",
                       reason="ModuleNotFoundError: No module named 'no_such_module_anywhere'",
                       claims=[claim("doubles", "proven")])},
        tree="tree-head")
    v = compare(base, head, Policy(), base_tree="tree-base")
    assert (v.result, v.exit) == ("fails", 1)
    (r,) = v.functions
    assert (r.key, r.kind, r.head_state, r.fails) == ("calc.f", "edited",
                                                      "could not import", True)
    assert r.error == "ModuleNotFoundError: No module named 'no_such_module_anywhere'"
    (said,) = v.reasons
    assert said.startswith("calc.f could not import") and "no_such_module_anywhere" in said


def test_a_changed_constant_makes_a_claim_on_an_unedited_function_block_and_fail():
    base = measurement({"calc.f": row(A, depends=[reads("FACTOR", 2)],
                                      claims=[claim("doubles", "proven")])})
    head = measurement(
        {"calc.f": row(A, depends=[reads("FACTOR", 3)],
                       claims=[claim("doubles", "falsified", refutation="corroborated",
                                     transitions=[regressed("proven", "falsified")])])},
        tree="tree-head")
    v = compare(base, head, Policy(), base_tree="tree-base")
    assert (v.result, v.exit) == ("fails", 1)
    (r,) = v.functions
    assert (r.key, r.kind) == ("calc.f", "affected")
    assert r.reasons == ("constant FACTOR changed from 2 to 3",)
    (c,) = r.claims
    assert (c.name, c.base, c.head, c.fails) == ("doubles", "proven", "falsified", True)
    assert c.grade == "newly regressed (was proven, now falsified)"
    assert r.clarity is None
    assert v.debt.untouched_falsified == 0 and v.debt.untouched_transitions == 0


def test_a_head_verify_never_brought_up_to_date_is_refused_naming_the_function():
    base = measurement({"calc.f": row(A, claims=[claim("doubles", "proven")])})
    head = measurement(
        {"calc.f": row(B, state="not current", why=["code"],
                       claims=[claim("doubles", "proven")])},
        tree="tree-head")
    v = compare(base, head, Policy(), base_tree="tree-base")
    assert (v.result, v.exit) == ("could not run", 2)
    (said,) = v.reasons
    assert "calc.f" in said and "not current" in said and "code" in said
    assert "mathema verify" in said


def test_a_base_measurement_of_other_code_than_the_base_asked_for_is_refused():
    base = measurement({"calc.f": row(A)}, tree="tree-of-the-head")
    head = measurement({"calc.f": row(B, clarity=0.2)}, tree="tree-of-the-head")
    v = compare(base, head, Policy(), base_tree="tree-of-the-base")
    assert (v.result, v.exit) == ("could not run", 2)
    (said,) = v.reasons
    assert "tree-of-the-head" in said and "tree-of-the-base" in said
    assert v.functions == ()

    honest = measurement({"calc.f": row(A)}, tree="tree-of-the-base")
    v = compare(honest, head, Policy(), base_tree="tree-of-the-base")
    assert (v.result, v.exit) == ("passes", 0)
    (r,) = v.functions
    assert (r.clarity.base, r.clarity.head, r.clarity.grade) == (0.5, 0.2, "lower")
