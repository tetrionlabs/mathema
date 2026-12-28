# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Verify orders functions by the calls they make, through functions
that are not swept themselves: `top -> helper -> g`, with only `top`
and `g` swept, puts `g` first. A function with a record is ordered by
the dependencies its record stores, so ordering resolves nothing for
it; only a function with no record is read.

A move names what caused it: mathema's claim rules changing, a callee
this release reads for the first time, a callee with no record yet.

An annotation that cannot be read at run time leaves its parameter to
the body's use, and never stops the reading of the others.
"""
from __future__ import annotations

from mathema.analysis import _resolved_hint, effective_facts
from mathema.transitions import cause_of
from mathema.verify import _call_edges, call_order


def test_edges_pass_through_a_function_that_is_not_swept(tmp_path):
    (tmp_path / "chainmod_r5.py").write_text(
        "def g(x):\n    return x\n\n\ndef helper(x):\n    return g(x)\n\n\n"
        "def top(x):\n    return helper(x)\n")
    import sys
    sys.path.insert(0, str(tmp_path))
    try:
        keys = ["chainmod_r5.top", "chainmod_r5.g"]
        edges = _call_edges(keys, str(tmp_path))
        assert edges["chainmod_r5.top"] == {"chainmod_r5.g"}, edges
        assert call_order(keys, edges) == ["chainmod_r5.g", "chainmod_r5.top"]
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("chainmod_r5", None)


def test_a_recorded_function_is_ordered_by_its_stored_dependencies(monkeypatch):
    import mathema.conjecture as conjecture
    resolved = []
    real = conjecture._resolve_func_ref

    def watch(ref, **kw):
        resolved.append(ref)
        return real(ref, **kw)
    monkeypatch.setattr(conjecture, "_resolve_func_ref", watch)
    verified = {
        "p.top": {"entry": {"dependencies": [
            {"key": "p.helper", "kind": "function", "form": "py:1",
             "reaches": [{"key": "p.g", "kind": "function", "form": "py:2"}]}]}},
        "p.g": {"entry": {"dependencies": []}},
    }
    edges = _call_edges(["p.top", "p.g"], ".", verified=verified)
    assert edges["p.top"] == {"p.g"}, edges
    assert resolved == [], resolved


def test_each_cause_names_what_happened():
    assert cause_of(["reasoning-version"]) == "mathema's claim rules changed"
    assert cause_of(["newly-read"]) == (
        "a callee this release reads for the first time")
    assert cause_of(["dependency-unrecorded"]) == "a callee has no record yet"
    assert cause_of(["dependency"]) == "a callee changed"
    assert cause_of(["form", "reasoning-version"]) == "this function changed"


def test_an_annotations_read_that_raises_resolves_nothing():
    class Raising:
        __name__ = "raising"
        __globals__: dict = {}

        @property
        def __annotations__(self):
            raise NameError("Undefined")

        def __call__(self, x):
            return x
    assert _resolved_hint(Raising(), "x") is None


def int_or_none(x: int = None):
    return 0 if x is None else x + 1


def test_a_none_default_keeps_the_int_kind():
    assert effective_facts(int_or_none).param_kinds["x"] == "int"
