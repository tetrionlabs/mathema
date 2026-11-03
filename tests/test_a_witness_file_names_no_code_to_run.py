# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A witness file names no code to run. An entry that needed building
carries the key of the adaptor that built it, and a key resolves only
through mathema's own registries: a runtime type adapter's registered
name, `language:<name>` for a language's member, `receiver` for an
instance the claim's own class builds. A key that is a dotted path, a
callable's name or anything else outside those registries is not
replayable, is named in the note, and nothing it names is imported or
run; the claim's verdict stands on its other evidence."""
from __future__ import annotations

import subprocess
import sys

import pytest

from mathema._witness import UnreadableWitness, replayed_argument
from tests.test_acceptance import _env
from tests.test_a_witness_stays_on_file_and_replays_on_every_run import (
    _fixed, _inject, _project, _rerun, _row)

ENCODED = "mathema.encoded"


def _adaptor(key, value=None):
    return [{ENCODED: "adaptor", "adaptor": key,
             "value": [1.0] if value is None else value}]


@pytest.mark.parametrize("key", [
    "os.system", "calendar.main", "yaml.unsafe_load", "builtins.map",
    "builtins.set", "functools.partial.__call__", "logging.os.environ.update",
    "subprocess.run", "mathema.spec.write_yaml", "this.x", "pathlib.Path",
    "decimal.Decimal", "re.compile", "numpy.load", "", "language:",
    "receiver.x",
])
def test_a_key_outside_the_registries_is_not_replayable(key):
    with pytest.raises(UnreadableWitness, match="adaptor|language|receiver"):
        replayed_argument({ENCODED: "adaptor", "adaptor": key,
                           "value": [1.0]})


def test_a_key_that_is_a_module_name_is_not_imported():
    script = ("import sys\nfrom mathema._witness import replayed_argument, "
              "UnreadableWitness\ntry:\n    replayed_argument("
              "{'mathema.encoded': 'adaptor', 'adaptor': 'this', "
              "'value': [1.0]})\nexcept UnreadableWitness:\n"
              "    print('refused')\nprint('this' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=_env())
    assert out.stdout.split() == ["refused", "False"], out.stdout + out.stderr


@pytest.mark.parametrize("key", ["calendar.main", "funcs.leaves",
                                  "funcs.interrupted", "os.system"])
def test_a_key_naming_code_cannot_end_or_change_verify(tmp_path, key):
    source = ("class Interrupted(BaseException):\n    pass\n"
              "def leaves():\n    raise SystemExit(0)\n"
              "def interrupted():\n    raise Interrupted()\n"
              "def keep(x: float) -> float:\n    return -1.0%s\n")
    _project(tmp_path, source % "")
    assert _row(tmp_path)["verdict"] == "falsified"
    _inject(tmp_path, _adaptor(key, ["x", "-h"]))
    run = _rerun(tmp_path, source % " + 0.0")
    assert run.returncode != 0, (run.stdout, run.stderr)
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert key in row["note"] and "not replayable" in row["note"], row


def test_a_key_naming_code_leaves_a_holding_claim_holding(tmp_path):
    _project(tmp_path, _fixed())
    _inject(tmp_path, _adaptor("calendar.main", ["x", "-h"]), verdict="holds")
    run = _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", (row, run.stdout, run.stderr)
    assert "calendar.main" in row["note"]


def test_a_key_naming_code_runs_nothing_under_verify(tmp_path):
    canary = tmp_path / "ran"
    _project(tmp_path, _fixed())
    _inject(tmp_path, _adaptor("os.system", [f"touch {canary}"]),
            verdict="holds")
    _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", row
    assert "os.system" in row["note"]
    assert not canary.exists()


def test_no_module_of_the_file_s_text_is_imported_by_verify(tmp_path):
    _project(tmp_path, _fixed())
    _inject(tmp_path, _adaptor("antigravity", [1.0]), verdict="holds")
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\nfrom mathema.cli import main\n"
        f"main(['verify', '--root', {str(tmp_path)!r}, '--lenient'])\n"
        "print('antigravity' in sys.modules)\n")
    out = subprocess.run([sys.executable, str(probe)], capture_output=True,
                         text=True, env=_env(), cwd=str(tmp_path))
    assert out.stdout.strip().endswith("False"), out.stdout + out.stderr
