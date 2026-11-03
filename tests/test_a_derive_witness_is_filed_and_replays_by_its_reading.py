# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A derive disproof stands on its corroborating point, so that point is
filed as the claim's witness like a probe witness, with the reading that
established it: `executed` where the code failed there, `exact` where only
the body read exactly failed. Replay runs an entry by its reading, so a
claim false only in exact arithmetic is falsified again on every run and
on every route, and the plain float call never decides it. An `exact`
entry the body can no longer be read for is not replayable, and the usual
rule holds the row."""
from __future__ import annotations

import mathema
from mathema.spec import save_verified_entry
from tests.test_acceptance import _claim_named, _record
from tests.test_a_witness_stays_on_file_and_replays_on_every_run import (
    KEY, _file, _project, _rerun, _row, _verify)

TINY = "def keep(x: float) -> float:\n    return x + 1e-20%s\n"
LAW = "for x in [1, 2], f(x) == x"
EXACT_POINT = 1.061633250837613


def _inject(root, args, reading, verdict="falsified"):
    entry = _record(root, KEY)
    row = _claim_named(entry, "c")
    row["verdict"] = verdict
    meta = row.setdefault("meta", {})
    meta["mathema.counterexample_args"] = args
    meta["mathema.counterexample_reading"] = reading
    save_verified_entry(KEY, entry, root=str(root))


def test_a_derive_disproof_files_its_exact_witness_and_replays_it(tmp_path):
    _project(tmp_path, TINY % "", LAW, route="derive")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    (wid,) = row["meta"]["mathema.witnesses"]
    entry = _file(tmp_path)[wid]
    assert entry["reading"] == "exact"
    assert entry["types"] == "py/1"
    (x,) = entry["args"]
    assert isinstance(x, float) and 1 <= x <= 2
    assert entry["found"] == {"mathema": mathema.__version__}
    for run in (1, 2):
        _verify(tmp_path) if run == 1 else _rerun(tmp_path, TINY % " + 0.0")
        row = _row(tmp_path)
        assert row["verdict"] == "falsified", (run, row)
        assert row["meta"]["mathema.witnesses"] == [wid], (run, row)
        assert "exact arithmetic" in row["counterexample"], (run, row)
    assert list(_file(tmp_path)) == [wid]


def test_an_exact_witness_falsifies_on_the_probe_route(tmp_path):
    _project(tmp_path, TINY % "", LAW, route="probe")
    assert _row(tmp_path)["verdict"] == "holds"
    _inject(tmp_path, [EXACT_POINT], "exact")
    for run, tail in enumerate([" + 0.0", " + 0.0", " * 1.0"]):
        _rerun(tmp_path, TINY % tail) if run != 1 else _verify(tmp_path)
        row = _row(tmp_path)
        assert row["verdict"] == "falsified", (run, row)
        assert "exact arithmetic" in row["counterexample"], (run, row)
        (wid,) = row["meta"]["mathema.witnesses"]
        assert _file(tmp_path)[wid]["reading"] == "exact"
        assert _file(tmp_path)[wid]["args"] == [EXACT_POINT]


def test_an_executed_derive_witness_is_filed_and_replays_by_the_call(
        tmp_path):
    source = "def keep(x: float) -> float:\n    return -1e-10%s\n"
    _project(tmp_path, source % "", "for x in [0, 1], f(x) >= 0",
             route="derive")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    (wid,) = row["meta"]["mathema.witnesses"]
    entry = _file(tmp_path)[wid]
    assert entry["reading"] == "executed"
    assert entry["found"] == {"mathema": mathema.__version__}
    _rerun(tmp_path, source % " + 0.0")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert row["meta"]["mathema.witnesses"] == [wid]
    # the point replays through the call on the probe route too
    _rerun(tmp_path, source % " * 1.0")
    (tmp_path / "claims" / "keep.yaml").write_text(
        (tmp_path / "claims" / "keep.yaml").read_text().replace(
            "route: derive", "route: probe"))
    _rerun(tmp_path, source % " * 1.00")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert wid in row["meta"]["mathema.witnesses"]


def test_an_exact_witness_the_body_cannot_be_read_for_is_not_replayable(
        tmp_path):
    _project(tmp_path, TINY % "", LAW, route="probe")
    _inject(tmp_path, [EXACT_POINT], "exact")
    unreadable = ("def keep(x: float) -> float:\n"
                  "    return float(str(x))\n")
    _rerun(tmp_path, unreadable)
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    (wid,) = row["meta"]["mathema.witnesses"]
    assert wid in row["note"] and "--witness" in row["note"], row["note"]
