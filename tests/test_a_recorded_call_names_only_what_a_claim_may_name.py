# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The path of a recorded call passes the gate a claim's text passes, before
anything is imported, and the few classes that only build a value (a set,
bytes, a path) are named as such. Whatever a recorded call does when it runs,
it cannot end verify: a call or an import that raises anything, an exit
included, leaves an unreadable witness and the claim's verdict stands."""
from __future__ import annotations

import subprocess
import sys

import pytest

from mathema._claim_reach import walk_refusal
from mathema._witness import UnreadableWitness, _resolved
from tests.test_acceptance import _env
from tests.test_a_witness_stays_on_file_and_replays_on_every_run import (
    _fixed, _inject, _project, _rerun, _row)

ENCODED = "mathema.encoded"


def _call(path, *args):
    return [{ENCODED: "tagged", "value": {"construct": path,
                                          "args": list(args)}}]


@pytest.mark.parametrize("path", [
    "os.environ.update", "os.environ.clear", "logging.os.environ.update",
    "builtins.map", "builtins.filter", "builtins.type", "builtins.memoryview",
    "functools.partial.__call__", "builtins.object.__subclasses__",
    "builtins.type.__call__", "collections._sys.modules.clear",
    "json.__builtins__", "mathema.spec.os.system",
])
def test_a_path_a_claim_may_not_name_is_refused(path):
    assert walk_refusal(path) is not None
    with pytest.raises(UnreadableWitness, match="refused"):
        _resolved(path)


@pytest.mark.parametrize("path, built", [
    ("builtins.set", set), ("builtins.frozenset", frozenset),
    ("builtins.bytes", bytes), ("builtins.bytearray", bytearray),
])
def test_a_class_that_only_builds_a_value_resolves(path, built):
    assert _resolved(path) is built


def test_a_refused_module_is_not_imported():
    script = ("import sys\nfrom mathema._witness import _resolved, "
              "UnreadableWitness\ntry:\n    _resolved('this.x')\n"
              "except UnreadableWitness as e:\n    print('refused')\n"
              "print('this' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=_env())
    assert out.stdout.split() == ["refused", "False"], out.stdout + out.stderr


@pytest.mark.parametrize("path", [".x", "..", ".", "numpy.", "a..b",
                                  "numpy..array", "1.2", "a b.c"])
def test_text_that_is_no_dotted_path_is_unreadable(path):
    with pytest.raises(UnreadableWitness, match="no dotted path"):
        _resolved(path)


def test_a_module_that_raises_on_import_is_unreadable(tmp_path, monkeypatch):
    (tmp_path / "raises_on_import.py").write_text("raise RuntimeError('no')\n")
    (tmp_path / "exits_on_import.py").write_text("raise SystemExit(0)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(UnreadableWitness, match="raises_on_import"):
        _resolved("raises_on_import.x")
    with pytest.raises(UnreadableWitness, match="exits_on_import"):
        _resolved("exits_on_import.x")


@pytest.mark.parametrize("entry, named", [
    (_call("calendar.main", ["x", "-h"]), "calendar.main"),
    (_call("funcs.leaves"), "funcs.leaves"),
    (_call("funcs.interrupted"), "funcs.interrupted"),
], ids=["an exit with status 0", "the project's own exit", "a BaseException"])
def test_a_recorded_call_cannot_end_verify(tmp_path, entry, named):
    source = ("class Interrupted(BaseException):\n    pass\n"
              "def leaves():\n    raise SystemExit(0)\n"
              "def interrupted():\n    raise Interrupted()\n"
              "def keep(x: float) -> float:\n    return -1.0%s\n")
    _project(tmp_path, source % "")
    assert _row(tmp_path)["verdict"] == "falsified"
    _inject(tmp_path, entry)
    run = _rerun(tmp_path, source % " + 0.0")
    assert run.returncode != 0, (run.stdout, run.stderr)
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert named in row["note"], row


def test_an_exit_in_a_recorded_call_leaves_a_holding_claim_holding(tmp_path):
    _project(tmp_path, _fixed())
    _inject(tmp_path, _call("calendar.main", ["x", "-h"]), verdict="holds")
    run = _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", (row, run.stdout, run.stderr)
    assert "calendar.main" in row["note"]


def test_a_refused_call_runs_nothing_under_verify(tmp_path):
    canary = tmp_path / "ran"
    _project(tmp_path, _fixed())
    _inject(tmp_path, _call("builtins.map", "os.system", [f"touch {canary}"]),
            verdict="holds")
    _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", row
    assert "builtins.map" in row["note"]
    assert not canary.exists()
