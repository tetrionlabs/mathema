# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Checking a function never performs the writes its source states.

`mathema.check` reads a function's effects from its source
(`meta["mathema.effects"]`). A function whose effects line says it opens
a file for writing is not called by the check, so checking it, and
measuring a project that holds it, leaves the file system as it was."""
import os

import mathema
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def tally(n: int) -> int:
    """Adds n to the tally file and gives n back."""
    with open("tally.txt", "a") as fh:
        fh.write(f"{n}\n")
    return n


def test_a_function_that_writes_a_file_is_not_called(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    record = mathema.check(tally)

    assert "opens a file for writing" in (
        (record.meta or {}).get("mathema.effects") or {}).get("writes", [])
    assert not os.path.exists(tmp_path / "tally.txt")
