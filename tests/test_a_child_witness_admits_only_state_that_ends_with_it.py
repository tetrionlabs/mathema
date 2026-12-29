# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A child witness process calls a function whose only effects outside
the call are state the child keeps.

`is_state_safe` decides a module-level write or an environment write
by calling the function in a child process (`_contained.witness`),
whose module state and environment end with it. A function whose
source shows only such effects (`state.write`, `state.set_env`) is
called there, and nowhere else; one whose source also shows a file
change, a connection, a program started, a change of folder or an
effect mathema cannot read is not called in the child either."""
import os

import pytest

from mathema import _contained, _exits
from mathema._examine import call_refusal
from mathema.conjecture import check_conjectures, claim

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

ENV_NAME = "MATHEMA_CHILD_STATE_MARKER"
_log: list = []


def appends(x: float) -> float:
    """Keeps x in a module-level list."""
    _log.append(x)
    return x


def sets_env(x: float) -> float:
    """Keeps x in the environment."""
    os.environ[ENV_NAME] = str(x)
    return x


def appends_and_writes(x: float) -> float:
    """Keeps x in a module-level list and in a file."""
    _log.append(x)
    with open("child_wrote.txt", "a") as fh:
        fh.write(f"{x}\n")
    return x


@pytest.fixture
def parent_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ENV_NAME, raising=False)
    _log.clear()
    yield tmp_path
    assert _log == []
    assert ENV_NAME not in os.environ
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("fn", [appends, sets_env], ids=["state", "env"])
def test_a_state_writers_witness_runs_in_the_child(fn, parent_unchanged):
    rows = check_conjectures(fn, [
        claim("for x in [0, 1], not is_state_safe(f)"),
        claim("for x in [0, 1], is_state_safe(f)")])

    verdicts = sorted(p.verdict for p in rows)
    assert verdicts == ["falsified", "proven"]
    assert not any((p.meta or {}).get("mathema.not_called") for p in rows)


def test_a_refusal_lists_every_effect_the_source_shows():
    refusal = call_refusal(appends_and_writes)

    assert set(refusal["effects"]) == {"state.write", "files.write"}
    assert refusal["effect"] == "files.write"


def _witness_appends():
    return _contained.witness(appends, "is_state_safe", [[0.5]],
                              [(__name__, "_log")])


@pytest.mark.parametrize("effects", [
    ["state.write"], ["state.set_env"], ["state.write", "state.set_env"]])
def test_the_child_admits_state_that_ends_with_it(effects):
    refusal = {"effect": effects[0], "site": "f keeps state",
               "effects": effects}
    with _exits.refusing(refusal):
        answer = _witness_appends()

    assert answer.get("seen") == "write"
    assert _log == []


@pytest.mark.parametrize("effect", [
    "files.write", "files.delete", "files.move", "net.connect",
    "proc.start", "state.chdir", "unknown"])
def test_the_child_refuses_every_other_effect(effect):
    refusal = {"effect": effect, "site": f"f does {effect}",
               "effects": ["state.write", effect]}
    with _exits.refusing(refusal), pytest.raises(_exits.CallRefused):
        _witness_appends()
    with _exits.refusing(refusal), pytest.raises(_exits.CallRefused):
        _contained.raised_at(appends, [[0.5]])


def test_a_state_and_file_writer_is_not_called_in_the_child(parent_unchanged):
    with _exits.refusing(call_refusal(appends_and_writes)), \
            pytest.raises(_exits.CallRefused):
        _contained.witness(appends_and_writes, "is_state_safe", [[0.5]],
                           [(__name__, "_log")])
