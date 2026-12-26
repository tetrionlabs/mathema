# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Every effect id the effect table can give a site is either one a
check refuses to call a function for, or one it admits, so an id added
to the table is classified before a check meets it. Creating a file or
folder, changing a file's settings, signalling another program and
looking up another computer's name are refused like a write, a
connection or a program started."""
import os
import pathlib
import shutil
import signal
import socket
import tempfile

import pytest

from mathema import _effect_table, _examine
from mathema._examine import (ADMITTED_EFFECTS, NOT_CALLED_EFFECTS,
                              UNREAD_EFFECTS, call_refusal)


def _table_ids() -> set:
    ids = {k for kinds in _effect_table.KINDS.values() for k in kinds}
    for definition in _effect_table.TABLE.values():
        ids.update(definition.effect_kinds())
    ids.update(effect for _kind, effect, _words in _examine._SAID.values())
    return ids


def test_every_effect_id_is_classified():
    refused = NOT_CALLED_EFFECTS | UNREAD_EFFECTS
    assert not refused & ADMITTED_EFFECTS
    assert _table_ids() - refused - ADMITTED_EFFECTS == set()


def makes_folder(x: float) -> float:
    os.mkdir("made")
    return x


def makes_folders(x: float) -> float:
    os.makedirs("made/deeper", exist_ok=True)
    return x


def touches(x: float) -> float:
    pathlib.Path("touched.txt").touch()
    return x


def copies_tree(x: float) -> float:
    shutil.copytree("src", "/tmp/elsewhere")
    return x


def makes_temp(x: float) -> float:
    tempfile.mkstemp()
    return x


def changes_mode(x: float) -> float:
    os.chmod("kept.txt", 0o600)
    return x


def signals(x: float) -> float:
    os.kill(12345, signal.SIGKILL)
    return x


def looks_up(x: float) -> float:
    socket.gethostbyname("localhost")
    return x


@pytest.mark.parametrize("fn, effect", [
    (makes_folder, "files.create"), (makes_folders, "files.create"),
    (touches, "files.create"), (copies_tree, "files.create"),
    (makes_temp, "files.create"), (changes_mode, "files.settings"),
    (signals, "proc.start"), (looks_up, "net.lookup")])
def test_a_function_that_creates_settles_signals_or_looks_up_is_refused(fn, effect):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert effect in refusal["effects"], refusal
