# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The gate reads every callable a check would call, and every kind of
state a call can leave behind.

A function a claim binds beside `f` is gated like `f`: a claim over a
pure function that calls a writing helper is not adjudicated, and the
helper is never called. A mutable default every call shares and an
attribute set on the function object are state the process keeps. A
function another frontend read is refused when its facts say it is not
pure, and its own Python body is still read. A callable instance and a
`functools.partial` are read through the function they call, and a body
import of a standard library module, or a numpy submodule the body
reaches, reads as a top-level import does."""
import functools
import operator
import os

import pytest

import mathema
from mathema._examine import call_refusal
from mathema.analysis import Facts
from mathema.conjecture import check_conjectures, claim

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def doubles(x: float) -> float:
    return 2 * x


def helper_writes(x: float) -> float:
    with open("helper_wrote.txt", "a") as fh:
        fh.write(f"{x}\n")
    return 2 * x


def test_a_helper_a_claim_calls_is_gated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    record = mathema.check(doubles, claims=[
        "for x in [0, 1], f(x) == helper_writes(x)"])

    row = next(p for p in record.probes if "helper_writes" in p.statement)
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert row.note.startswith("not called: "), row.note
    assert "helper_writes" in row.note, row.note
    assert os.listdir(tmp_path) == []


def test_a_bound_function_a_claim_compares_is_gated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    rows = check_conjectures(doubles, [claim(
        "for x in [0, 1], f(x) == g(x)", funcs={"g": helper_writes})])

    assert [p.verdict for p in rows if not p.name.endswith("]")] == ["unknown"]
    assert os.listdir(tmp_path) == []


def keeps_in_default(x: float, seen=[]) -> float:
    seen.append(x)
    return x


def counts_itself(x: float) -> float:
    counts_itself.calls = getattr(counts_itself, "calls", 0) + 1
    return x


@pytest.mark.parametrize("fn", [keeps_in_default, counts_itself])
def test_state_kept_on_a_default_or_the_function_is_refused(fn):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert refusal["effect"] == "state.write", refusal


def _foreign(fn, **facts):
    stated = Facts(name=fn.__name__, signature="(x)", params=["x"],
                   param_kinds={"x": "scalar"}, returns_kind="scalar",
                   docstring=None, source="", effects=[], is_pure=True,
                   loops=[], comprehensions=[], recursion=False,
                   branch_count=0,
                   call_groups={"math": [], "builtin": [], "external": []},
                   max_loop_depth=0, lines=0, form="cpp:0", sigh="0" * 12,
                   provenance={"frontend": {"name": "cpp"}})
    for key, value in facts.items():
        setattr(stated, key, value)
    fn.__mathema_facts__ = stated
    return fn


def test_a_foreign_function_stated_impure_is_refused():
    def stated_impure(x):
        return x
    refusal = call_refusal(_foreign(stated_impure, is_pure=False,
                                    effects=["files.write"]))

    assert refusal is not None
    assert refusal["effect"] == "files.write", refusal


def test_a_foreign_functions_python_body_is_read():
    def runs_a_program(x):
        os.system("true")
        return x
    refusal = call_refusal(_foreign(runs_a_program))

    assert refusal is not None
    assert refusal["effect"] == "proc.start", refusal


def test_a_foreign_function_stated_pure_with_a_pure_body_is_admitted():
    def pure_body(x):
        return 2 * x
    assert call_refusal(_foreign(pure_body)) is None


class Scale:
    def __init__(self, k):
        self.k = k

    def __call__(self, x):
        return x * self.k


def appends_to(xs, x):
    xs.append(x)
    return x


def packs(x: float) -> bytes:
    import struct
    return struct.pack("d", x)


def hashes(x: str) -> str:
    import hashlib
    return hashlib.sha256(x.encode()).hexdigest()


try:
    import numpy as np
except ImportError:
    np = None


def draws_seeded(x: float) -> float:
    return x + np.random.default_rng(0).random()


_ADMITTED = {"instance": Scale(2.0),
             "partial of a library callable": functools.partial(operator.mul,
                                                                2.0),
             "partial of a project function": functools.partial(doubles),
             "struct": packs, "hashlib": hashes}
if np is not None:
    _ADMITTED["numpy.random"] = draws_seeded


@pytest.mark.parametrize("fn", list(_ADMITTED.values()), ids=list(_ADMITTED))
def test_pure_code_reached_through_a_wrapper_or_import_is_admitted(fn):
    assert call_refusal(fn) is None


@pytest.mark.parametrize("fn", [functools.partial(helper_writes),
                                functools.partial(appends_to, [])],
                         ids=["partial of a writer", "partial over a list"])
def test_a_partial_whose_call_reaches_outside_is_refused(fn):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert refusal["effect"] in ("files.write", "state.write"), refusal
