# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""What a check run in a child process sends back is plain data.

The child answers in JSON, bounded in size and depth; the checking
process validates its shape and builds the result from it, and never
unpickles anything the child sends. A value of a type the plain form
does not hold arrives as its type name and the text its `repr` gave in
the child, so no method the project defines runs in the checking
process. An answer too large, or not of the documented shape, reads as
a refusal naming the child's malformed result."""
import os
import pickle
from decimal import Decimal
from fractions import Fraction

import pytest
from mathema import _child_run
from mathema.records import Probe

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"),
                                reason="the child process is a fork")

PARENT = os.getpid()
_TOUCHED: list = []


def _touched(what):
    if os.getpid() == PARENT:
        _TOUCHED.append(what)


class Hostile:
    """Records any method run on it in the checking process."""

    def __reduce__(self):
        _touched("__reduce__")
        return (Hostile, ())

    def __setstate__(self, state):
        _touched("__setstate__")

    def __eq__(self, other):
        _touched("__eq__")
        return False

    __hash__ = object.__hash__

    def __repr__(self):
        _touched("__repr__")
        return "Hostile()"

    def __str__(self):
        _touched("__str__")
        return "Hostile()"


class HostileError(Exception):
    def __init__(self, *args):
        _touched("__init__")
        super().__init__(*args)

    def __reduce__(self):
        _touched("__reduce__")
        return (HostileError, ())


@pytest.fixture
def no_unpickling(monkeypatch):
    """Fails on any unpickling in the checking process."""
    def refused(*args, **kwargs):
        raise AssertionError("the checking process unpickled")
    monkeypatch.setattr(pickle, "loads", refused)
    monkeypatch.setattr(pickle, "load", refused)
    monkeypatch.setattr(pickle, "Unpickler", refused)
    _TOUCHED.clear()
    yield
    assert _TOUCHED == []


def test_plain_values_come_back_as_they_were(no_unpickling):
    sent = {"a": [1, 2.5, "x", None, True], "b": (1, 2), "c": {3, 4},
            "d": float("nan"), "e": float("-inf"), "f": Decimal("0.1"),
            "g": Fraction(1, 3), "h": 2 + 1j, 3: "int key"}

    kind, value = _child_run.run(lambda: sent, "f")

    assert kind == "ok"
    assert value["a"] == [1, 2.5, "x", None, True]
    assert value["b"] == (1, 2) and isinstance(value["b"], tuple)
    assert value["c"] == {3, 4}
    assert value["d"] != value["d"] and value["e"] == float("-inf")
    assert (value["f"], value["g"], value["h"]) == (Decimal("0.1"),
                                                    Fraction(1, 3), 2 + 1j)
    assert value[3] == "int key"


def test_rows_come_back_as_rows(no_unpickling):
    row = Probe("c", "f(x) = x", "holds", n=3, note="ran",
                meta={"mathema.sampling": {"points": [0.5]}})

    kind, value = _child_run.run(lambda: [row], "f")

    assert kind == "ok" and value == [row]


def test_a_project_object_arrives_as_text_and_runs_nothing_here(
        no_unpickling):
    kind, value = _child_run.run(lambda: {"v": [Hostile()]}, "f")

    assert kind == "ok"
    (shown,) = value["v"]
    assert not isinstance(shown, Hostile)
    assert "Hostile()" in str(shown) and "Hostile" in repr(shown)


def test_a_project_exception_arrives_named_and_runs_nothing_here(
        no_unpickling):
    def raises():
        raise HostileError("bad")

    kind, value = _child_run.run(raises, "f")

    assert kind == "raised"
    assert not isinstance(value, HostileError)
    assert "HostileError" in str(value) and "bad" in str(value)


def test_a_builtin_exception_arrives_as_itself(no_unpickling):
    def raises():
        raise ValueError("could not convert")

    kind, value = _child_run.run(raises, "f")

    assert kind == "raised"
    assert type(value) is ValueError and str(value) == "could not convert"


def test_an_oversized_result_is_refused(no_unpickling, monkeypatch):
    monkeypatch.setattr(_child_run, "MAX_ANSWER_BYTES", 10_000)

    kind, value = _child_run.run(lambda: "x" * 20_000, "f")

    assert kind == "refused"
    assert value["effect"] == "unknown"
    assert "malformed" in value["site"] and "size" in value["site"]


def test_a_result_nested_too_deep_is_refused(no_unpickling):
    deep: list = []
    for _ in range(_child_run.MAX_ANSWER_DEPTH + 5):
        deep = [deep]

    kind, value = _child_run.run(lambda: deep, "f")

    assert kind == "refused"
    assert "malformed" in value["site"]


@pytest.mark.parametrize("text", [
    "not json", "[]", '{"answer": "ok"}',
    '{"answer": "ok", "value": {"$": "no such tag"}, "warnings": [], '
    '"out": "", "err": ""}',
    '{"answer": "refused", "value": {"effect": 3}, "warnings": [], '
    '"out": "", "err": ""}',
    '{"answer": "ok", "value": 1, "warnings": [["w", "builtins.int", '
    '"f", 1]], "out": "", "err": ""}',
])
def test_a_malformed_answer_is_refused(text, no_unpickling, monkeypatch):
    monkeypatch.setattr(_child_run, "_answer_text",
                        lambda *args, **kwargs: text)

    kind, value = _child_run.run(lambda: 1, "f")

    assert kind == "refused"
    assert value["effect"] == "unknown"
    assert "malformed" in value["site"], value


def test_a_project_warning_class_without_its_own_construction_is_kept(
        no_unpickling):
    import warnings

    def warns():
        warnings.warn("noticed", ProjectWarning)
        return 1

    with pytest.warns(ProjectWarning, match="noticed"):
        assert _child_run.run(warns, "f") == ("ok", 1)


class ProjectWarning(UserWarning):
    pass


class BuiltWarning(UserWarning):
    def __init__(self, *args):
        _touched("__init__")
        super().__init__(*args)


def test_a_warning_class_that_runs_code_to_build_arrives_as_text(
        no_unpickling):
    import warnings

    def warns():
        warnings.warn(BuiltWarning("noticed"))
        return 1

    with pytest.warns(UserWarning, match="BuiltWarning.*noticed"):
        assert _child_run.run(warns, "f") == ("ok", 1)


def test_the_child_reads_a_project_repr_under_its_guard(tmp_path,
                                                        no_unpickling):
    target = tmp_path / "written.txt"

    class Writes:
        def __repr__(self):
            open(target, "w").write("x")
            return "Writes()"

    kind, value = _child_run.run(lambda: [Writes()], "f")

    assert not target.exists()
    assert kind == "refused" and value["effect"] == "files.write", value


_KEPT: list = []


def keeps_a_square(x: float) -> float:
    """x squared, each kept in a module-level list."""
    _KEPT.append(x)
    return x * x


def test_a_record_from_the_child_reads_as_one_made_here(no_unpickling):
    import mathema
    from mathema import analyze
    from mathema import lift_symbolic

    record = mathema.check(keeps_a_square,
                           claims=["for x in [0, 1], f(x) >= 0"])

    import ast
    import dataclasses
    here = analyze(keeps_a_square)
    assert dataclasses.replace(record.facts, tree=None) == \
        dataclasses.replace(here, tree=None)
    assert ast.dump(record.facts.tree) == ast.dump(here.tree)
    assert repr(record.lifted) == repr(
        lift_symbolic(keeps_a_square, record.facts))
    assert any(p.verdict in ("holds", "proven") for p in record.probes)
    assert "keeps_a_square" in record.render()
    assert _KEPT == []
