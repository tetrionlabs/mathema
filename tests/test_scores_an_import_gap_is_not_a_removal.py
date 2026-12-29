# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A submodule that fails to import on the head leaves its functions out
of the head's population. Those functions are not removed: the head could
not enumerate them. The measurement lists the module under `could not
import`, on root discovery and on targeted discovery alike, and compare
refuses (`could not run`, exit 2), naming the module, rather than read
the missing rows as removals.

A module one side imported and the other could not refuses the same
way, in both directions, whether or not either side had functions in
it: the head's failure leaves its new functions ungraded, the base's
reads the head's functions as new. A module neither side could import
passes, and the verdict names it with the head's error (and the base's
when it differs). Only modules inside the scope both sides were
measured over count.

Each case runs the real measure, round trips the measurement through
JSON, and compares. Only the import's availability varies between the
sides, through `sys.modules`, unless a case edits the sources."""
from __future__ import annotations

import json
import os
import sys

import pytest

from mathema.scores import measure
from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Measurement

DATA = os.path.join(os.path.dirname(__file__), "data")

GEOMETRY = {"relpkg.geometry.doubled", "relpkg.geometry.half_sum",
            "relpkg.geometry.Norms.taxicab", "relpkg.geometry.Norms.weighted"}

PACKAGE = "gapkg"

HELPERS = ("def scale(x: float, k: float) -> float:\n"
           "    return x * k\n")

SHAPES = ("from .helpers import scale\n\n\n"
          "def doubled(x: float) -> float:\n"
          "    return scale(x, 2.0)\n\n\n"
          "def half_sum(a: float, b: float) -> float:\n"
          "    return scale(a + b, 0.5)\n")


def _measured(root: str, targets=None) -> Measurement:
    m = measure.measure(root, targets=targets, cache=False, budget=0)
    return Measurement.from_dict(json.loads(json.dumps(m.to_dict())))


def _kinds(verdict) -> dict[str, str]:
    return {r.key: r.kind for r in verdict.functions}


@pytest.fixture
def project(tmp_path):
    pkg = tmp_path / PACKAGE
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "helpers.py").write_text(HELPERS)
    (pkg / "shapes.py").write_text(SHAPES)
    yield tmp_path
    for name in [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]:
        del sys.modules[name]


def _drop(name: str) -> None:
    sys.modules.pop(name, None)


# --- the reviewer's reproduction: tests/data, targets relpkg -------------


def test_a_submodule_failing_to_import_under_a_target_is_listed_and_not_removed(monkeypatch):
    base = _measured(DATA, ["relpkg"])
    assert GEOMETRY <= set(base.functions)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "relpkg.geometry", None)
        head = _measured(DATA, ["relpkg"])
    assert not GEOMETRY & set(head.functions)
    assert "relpkg.geometry" in head.population.excluded["could not import"]
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit) == ("could not run", 2)
    assert "removed" not in _kinds(v).values()
    assert any("relpkg.geometry" in r for r in v.reasons)


def test_with_the_import_restored_the_reproduction_compares_clean():
    base = _measured(DATA, ["relpkg"])
    head = _measured(DATA, ["relpkg"])
    assert set(head.functions) == set(base.functions)
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())


# --- a scratch project, root and targeted discovery ----------------------


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_a_submodule_failing_to_import_is_not_removed(project, monkeypatch, targets):
    base = _measured(str(project), targets)
    assert {f"{PACKAGE}.shapes.doubled", f"{PACKAGE}.shapes.half_sum"} <= set(base.functions)
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        head = _measured(str(project), targets)
    assert f"{PACKAGE}.shapes.doubled" not in head.functions
    failed = head.population.excluded["could not import"]
    assert f"{PACKAGE}.shapes" in failed and "ModuleNotFoundError" in failed[f"{PACKAGE}.shapes"]
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit) == ("could not run", 2)
    assert "removed" not in _kinds(v).values()
    assert any(f"{PACKAGE}.shapes" in r for r in v.reasons)


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_a_function_deleted_from_its_source_still_reads_removed(project, targets):
    base = _measured(str(project), targets)
    (project / PACKAGE / "shapes.py").write_text(SHAPES.split("\n\n\ndef half_sum")[0] + "\n")
    _drop(f"{PACKAGE}.shapes")
    head = _measured(str(project), targets)
    assert head.population.excluded == {}
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit) == ("passes", 0)
    assert _kinds(v) == {f"{PACKAGE}.shapes.half_sum": "removed"}


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_the_same_sources_compare_clean(project, targets):
    base = _measured(str(project), targets)
    head = _measured(str(project), targets)
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())


def test_a_narrower_target_set_reads_the_functions_outside_it_as_outside_the_scope(project):
    base = _measured(str(project), [PACKAGE])
    head = _measured(str(project), [f"{PACKAGE}.helpers"])
    assert head.population.excluded == {}
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert {(o.key, o.side) for o in v.outside_scope} == {
        (f"{PACKAGE}.shapes.doubled", "base"), (f"{PACKAGE}.shapes.half_sum", "base")}


def test_the_same_targets_in_another_order_compare_clean(project):
    base = _measured(str(project), [f"{PACKAGE}.shapes", f"{PACKAGE}.helpers"])
    head = _measured(str(project), [f"{PACKAGE}.helpers", f"{PACKAGE}.shapes"])
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())


# --- one side imported a module the other could not ----------------------


FRESH = ("import gapkg_no_such_dependency\n\n\n"
         "def grown(x: float) -> float:\n"
         "    return x + 1.0\n")


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_a_new_module_the_head_could_not_import_refuses(project, targets):
    base = _measured(str(project), targets)
    (project / PACKAGE / "fresh.py").write_text(FRESH)
    head = _measured(str(project), targets)
    failed = head.population.excluded["could not import"]
    assert "ModuleNotFoundError" in failed[f"{PACKAGE}.fresh"]
    assert not any(k.startswith(f"{PACKAGE}.fresh") for k in base.functions)
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit) == ("could not run", 2)
    [reason] = [r for r in v.reasons if f"{PACKAGE}.fresh" in r]
    assert "the head could not import" in reason and "ModuleNotFoundError" in reason


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_a_module_the_base_could_not_import_refuses(project, monkeypatch, targets):
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        base = _measured(str(project), targets)
    assert f"{PACKAGE}.shapes" in base.population.excluded["could not import"]
    head = _measured(str(project), targets)
    assert f"{PACKAGE}.shapes.doubled" in head.functions
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit) == ("could not run", 2)
    assert "new" not in _kinds(v).values()
    [reason] = [r for r in v.reasons if f"{PACKAGE}.shapes" in r]
    assert "the base could not import" in reason and "ModuleNotFoundError" in reason


def test_a_module_one_side_could_not_import_outside_the_shared_scope_does_not_refuse(
        project, monkeypatch):
    base = _measured(str(project), [f"{PACKAGE}.helpers"])
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        head = _measured(str(project), [PACKAGE])
    assert f"{PACKAGE}.shapes" in head.population.excluded["could not import"]
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())


# --- a module neither side could import ----------------------------------


BROKEN = SHAPES + "\nraise RuntimeError('shapes broke')\n"


@pytest.mark.parametrize("targets", [None, [PACKAGE]], ids=["root", "targeted"])
def test_a_module_neither_side_could_import_passes_and_is_named(project, monkeypatch,
                                                                targets):
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        base = _measured(str(project), targets)
        head = _measured(str(project), targets)
    error = head.population.excluded["could not import"][f"{PACKAGE}.shapes"]
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert [(o.module, o.head_error, o.base_error) for o in v.left_out] == [
        (f"{PACKAGE}.shapes", error, None)]
    doc = json.loads(json.dumps(v.to_dict()))
    assert doc["left_out"] == [{"module": f"{PACKAGE}.shapes", "head_error": error,
                                "base_error": None}]


def test_a_module_neither_side_could_import_names_the_base_error_when_it_differs(
        project, monkeypatch):
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        base = _measured(str(project), [PACKAGE])
    (project / PACKAGE / "shapes.py").write_text(BROKEN)
    _drop(f"{PACKAGE}.shapes")
    head = _measured(str(project), [PACKAGE])
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    [left] = v.left_out
    assert left.module == f"{PACKAGE}.shapes"
    assert "RuntimeError: shapes broke" in left.head_error
    assert "ModuleNotFoundError" in (left.base_error or "")


def test_a_change_elsewhere_is_still_graded_beside_a_module_left_out(project, monkeypatch):
    _drop(f"{PACKAGE}.shapes")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, f"{PACKAGE}.shapes", None)
        base = _measured(str(project), [PACKAGE])
        (project / PACKAGE / "helpers.py").write_text(HELPERS.replace("x * k", "k * x"))
        _drop(f"{PACKAGE}.helpers")
        head = _measured(str(project), [PACKAGE])
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert v.exit != 2
    assert _kinds(v) == {f"{PACKAGE}.helpers.scale": "edited"}
    assert [o.module for o in v.left_out] == [f"{PACKAGE}.shapes"]
