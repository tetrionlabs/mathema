# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A recorded witness that cannot be replayed (one this version cannot read,
one the witness file does not hold, one no call rebuilds) is named on the
verdict, and the claim is adjudicated past it. A claim falsified before
stays falsified while fresh draws pass, until a person retires the witness;
it is falsified again, with the new witness, where a draw fails; proven
after a code change stands; proven with the code unchanged where a witness
was expected is unknown with a flag. A witness file that does not read as
one, a merge left half done for instance, is never rewritten or removed: a
new witness waits in its row until the file reads again, and a retirement
or a rename is refused."""
from __future__ import annotations

import subprocess

import pytest

from tests.test_acceptance import _record
from tests.test_a_witness_stays_on_file_and_replays_on_every_run import (
    KEY, RARE_POINT, _accept, _falsified_with_a_witness, _file, _fixed,
    _inject, _project, _rare_bug, _rerun, _row)

NO_SUCH = [{"mathema.encoded": "tagged",
            "value": {"construct": "no.such.thing"}}]


def _witness_path(root):
    return root / ".mathema" / "witnesses" / f"{KEY}.yaml"


def test_a_falsified_claim_stays_falsified_until_a_person_retires_it(
        tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    shown = _row(tmp_path)["counterexample"]
    _inject(tmp_path, NO_SUCH)
    _rerun(tmp_path, _fixed())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert row["counterexample"] == shown
    assert "no.such.thing" in row["note"] and "not found" in row["note"]
    assert "mathema.witness_unreadable" not in row["meta"]
    (wid,) = [w for w in row["meta"]["mathema.witnesses"]
              if _file(tmp_path)[w]["args"] == NO_SUCH]
    assert (f"mathema accept {KEY} c --as historical --witness {wid}"
            in row["note"]), row["note"]


def test_a_readable_witness_beside_an_unreadable_one_still_falsifies(
        tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    _inject(tmp_path, NO_SUCH)
    _rerun(tmp_path, _rare_bug(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert str(RARE_POINT) in row["counterexample"]
    assert "no.such.thing" in row["note"]
    assert wid in row["meta"]["mathema.witnesses"]


def test_a_claim_that_held_and_fails_again_is_falsified(tmp_path):
    _project(tmp_path, _fixed())
    _inject(tmp_path, NO_SUCH, verdict="holds")
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert "mathema.regressed_to" not in row["meta"]
    assert row["meta"]["mathema.previous_verdict"] == "holds"
    assert "not found" in row["note"]


def test_proven_after_a_code_change_stands(tmp_path):
    _project(tmp_path, _fixed(), route="derive")
    assert _row(tmp_path)["verdict"] == "proven"
    _inject(tmp_path, NO_SUCH, verdict="proven")
    _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "proven", row
    assert "no.such.thing" in row["note"], row


MERGE_LEFT = """# recorded witnesses; each id is the hash of its entry
funcs.keep:
  witnesses:
<<<<<<< HEAD
    wd15a121ee049bb88:
      types: "py/1"
      args:
        - 2.5
=======
    w5ffad0fa34616408:
      types: "py/1"
      args:
        - 1.25
>>>>>>> a
"""


def _damage(root):
    path = _witness_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MERGE_LEFT)
    return path.read_bytes()


def test_verify_keeps_a_damaged_file_and_the_verdicts(tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    (wid,) = _row(tmp_path)["meta"]["mathema.witnesses"]
    before = _damage(tmp_path)
    _rerun(tmp_path, _fixed())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert "witnesses" in row["note"] and wid in row["note"], row
    assert _witness_path(tmp_path).read_bytes() == before


def test_a_new_witness_waits_in_its_row_while_the_file_is_damaged(tmp_path):
    _project(tmp_path, _fixed())
    before = _damage(tmp_path)
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    assert _witness_path(tmp_path).read_bytes() == before
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    waiting = row["meta"]["mathema.counterexample_args"]
    _witness_path(tmp_path).unlink()
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return -1.0 + 0.0\n")
    row = _row(tmp_path)
    assert "mathema.counterexample_args" not in row["meta"]
    assert [e["args"] for e in _file(tmp_path).values()] == [waiting]


def test_a_retirement_is_refused_while_the_file_is_damaged(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    before = _damage(tmp_path)
    record = _record(tmp_path, KEY)
    run = _accept(tmp_path, KEY, "c", "--as", "historical", "--witness", wid)
    assert run.returncode != 0, run.stdout + run.stderr
    assert "witnesses" in run.stdout + run.stderr
    assert _witness_path(tmp_path).read_bytes() == before
    assert _record(tmp_path, KEY) == record


def test_a_rename_is_refused_while_the_file_is_damaged(tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    before = _damage(tmp_path)
    source = (tmp_path / "funcs.py").read_text()
    (tmp_path / "funcs.py").write_text(source.replace("def keep", "def kept"))
    run = _accept(tmp_path, "funcs.kept", "--as", "reconciled", "--from", KEY)
    assert run.returncode != 0, run.stdout + run.stderr
    assert "witnesses" in run.stdout + run.stderr
    assert _witness_path(tmp_path).read_bytes() == before
    assert _record(tmp_path, KEY)


def _git(root, *args):
    run = subprocess.run(["git", "-C", str(root), *args],
                         capture_output=True, text=True)
    return run


def test_a_merge_of_two_branches_witnesses_loses_neither(tmp_path):
    if _git(tmp_path, "init", "-q").returncode != 0:
        pytest.fail("git is needed to merge two branches")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    _project(tmp_path, _fixed())
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    base = _git(tmp_path, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    ids = {}
    for branch, point, tail in (("a", 1.25, " + 0.0"), ("b", 2.5, " * 1.0")):
        _git(tmp_path, "checkout", "-q", base)
        _git(tmp_path, "checkout", "-qb", branch)
        _inject(tmp_path, [point])
        _rerun(tmp_path, _fixed(tail))
        ids[branch] = _row(tmp_path)["meta"]["mathema.witnesses"]
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", branch)
    merged = _git(tmp_path, "merge", "a", "-m", "merge")
    if merged.returncode != 0:
        # the person resolves the record and the code, and leaves the
        # witness file as git left it
        for path in (".mathema/verified/funcs.keep.yaml", "funcs.py"):
            _git(tmp_path, "checkout", "--theirs", path)
    left = _witness_path(tmp_path).read_bytes()
    run = _rerun(tmp_path, _fixed(" - 0.0"))
    text = _witness_path(tmp_path).read_text()
    if "<<<<<<<" in left.decode():
        assert _witness_path(tmp_path).read_bytes() == left
        row = _row(tmp_path)
        assert row["verdict"] == "holds", (row, run.stdout, run.stderr)
        assert "witnesses" in row.get("note", ""), run.stdout
    for wid in ids["a"] + ids["b"]:
        assert wid in text, (wid, text)



def test_a_witness_no_call_rebuilds_keeps_a_falsified_claim_falsified(
        tmp_path):
    source = ("class Unbuildable:\n    def __repr__(self):\n"
              "        return 'Unbuildable()'\n"
              "def keep(x: float) -> float:\n    return -1.0\n")
    _project(tmp_path, source)
    _inject(tmp_path, [{"mathema.encoded": "opaque",
                        "type": "funcs.Unbuildable", "repr": "Unbuildable()"}])
    _rerun(tmp_path, source.replace("-1.0", "1.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert "Unbuildable()" in row["note"]
    (wid,) = [w for w in row["meta"]["mathema.witnesses"]
              if _file(tmp_path)[w]["args"][0] != 0.0]
    assert (f"mathema accept {KEY} c --as historical --witness {wid}"
            in row["note"]), row["note"]
    for wid in row["meta"]["mathema.witnesses"]:
        assert _accept(tmp_path, KEY, "c", "--as", "historical",
                       "--witness", wid).returncode == 0
    _rerun(tmp_path, source.replace("-1.0", "1.0 + 0.0"))
    assert _row(tmp_path)["verdict"] == "holds"


def _always_one(x: float) -> float:
    return 1.0


def _pin(form, verdict="holds"):
    return {"unreadable": "the row names the witness wfeed, which the "
                          "witness file does not hold",
            "id": "wfeed",
            "row": {"verdict": verdict, "form": form, "key": "m.k"}}


def test_proven_with_the_code_unchanged_where_a_witness_was_expected():
    from mathema.analysis import analyze_source
    from mathema.conjecture import check_conjectures, claim
    form = analyze_source(_always_one).form
    cj = claim("for x in [0, 5], f(x) >= 0", route="derive")
    cj.pins = [_pin(form)]
    (row,) = check_conjectures(_always_one, [cj])
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert "wfeed" in row.note and "unchanged" in row.note
    cj = claim("for x in [0, 5], f(x) >= 0", route="derive")
    cj.pins = [_pin("another form")]
    (row,) = check_conjectures(_always_one, [cj])
    assert row.verdict == "proven", (row.verdict, row.note)
    assert "wfeed" in row.note


def test_a_retired_witness_is_no_longer_expected_and_a_proof_reads_proven(
        tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n",
             route="best")
    _inject(tmp_path, [0.0])
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return -1.0 + 0.0\n")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    (wid,) = row["meta"]["mathema.witnesses"]
    run = _accept(tmp_path, KEY, "c", "--as", "historical", "--witness", wid)
    assert run.returncode == 0, run.stdout + run.stderr
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return 1.0\n")
    row = _row(tmp_path)
    assert row["verdict"] == "proven", row
    assert "not found" not in (row.get("note") or "")
    assert wid not in (row.get("note") or "")
    assert wid not in _file(tmp_path)
