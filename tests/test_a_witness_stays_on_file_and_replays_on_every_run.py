# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsifying point goes into `.mathema/witnesses/<key>.yaml` under an id
taken from its content, and the row keeps the id. It replays on every
later run, after the claim holds too, until a person retires it, so a bug
that comes back is caught at the point that broke the claim. A witness
this version cannot read cannot change the verdict either way: the claim
keeps its previous verdict with a note naming what could not be read, and
the witness is kept as it was. A row from before the file still
replays."""
from __future__ import annotations

import hashlib
import subprocess
import sys

import pytest
import yaml

from mathema._witness import witness_id
from mathema.spec import integrity_checksum, save_verified_entry
from tests.test_acceptance import _claim_named, _env, _record, _seed, _verify

KEY = "funcs.keep"
RARE_POINT = 3.141592651
RARE = hashlib.md5(repr(RARE_POINT).encode()).hexdigest()


def _rare_bug(tail: str = "") -> str:
    # a point sampling does not find: only a replay reaches it
    return ("import hashlib\ndef keep(x: float) -> float:\n"
            f"    if hashlib.md5(repr(x).encode()).hexdigest() == {RARE!r}:\n"
            f"        return -1.0\n    return 1.0{tail}\n")


def _fixed(tail: str = "") -> str:
    return f"def keep(x: float) -> float:\n    return 1.0{tail}\n"


def _project(root, source: str, statement="for x in [0, 5], f(x) >= 0",
             route="probe") -> None:
    (root / "funcs.py").write_text(source)
    (root / "claims").mkdir(exist_ok=True)
    (root / "claims" / "keep.yaml").write_text(
        f'{KEY}:\n  claims:\n    - name: c\n      statement: "{statement}"\n'
        f"      route: {route}\n")
    _seed(root, root / "funcs.py", ["keep"])
    _verify(root)


def _file(root):
    path = root / ".mathema" / "witnesses" / f"{KEY}.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text())[KEY]["witnesses"]


def _row(root):
    return _claim_named(_record(root, KEY), "c")


def _inject(root, args, verdict="falsified", types=None) -> None:
    """A row as a record from before the witness file holds it."""
    entry = _record(root, KEY)
    row = _claim_named(entry, "c")
    row["verdict"] = verdict
    meta = row.setdefault("meta", {})
    meta["mathema.counterexample_args"] = args
    if types is not None:
        meta["mathema.counterexample_types"] = types
    save_verified_entry(KEY, entry, root=str(root))


def _rerun(root, source: str):
    (root / "funcs.py").write_text(source)
    return _verify(root)


def test_a_witness_goes_to_its_file_and_the_row_keeps_its_id(tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified"
    assert "mathema.counterexample_args" not in row["meta"]
    assert "mathema.counterexample_types" not in row["meta"]
    assert row["counterexample"]
    (wid,) = row["meta"]["mathema.witnesses"]
    entry = _file(tmp_path)[wid]
    assert entry["types"] == "py/1" and len(entry["args"]) == 1
    assert wid == witness_id(entry["args"], entry["types"])


def test_the_id_comes_from_the_content_alone():
    script = ("from mathema._witness import recorded_args, witness_id\n"
              "print(witness_id(recorded_args([{'b', 'a', 'c'}]), 'py/1'))")
    ids = set()
    for seed in ("1", "2", "3"):
        out = subprocess.run([sys.executable, "-c", script],
                             capture_output=True, text=True,
                             env={**_env(), "PYTHONHASHSEED": seed})
        assert out.returncode == 0, out.stderr
        ids.add(out.stdout.strip())
    assert len(ids) == 1
    assert witness_id([1], "py/1") != witness_id([1.0], "py/1")
    assert witness_id([[1, 2]], "py/1") != witness_id([[2, 1]], "py/1")


def test_a_fixed_bug_that_comes_back_is_caught_at_its_witness(tmp_path):
    _project(tmp_path, _fixed())
    assert _row(tmp_path)["verdict"] == "holds"
    _inject(tmp_path, [RARE_POINT])
    _rerun(tmp_path, _rare_bug())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    ids = row["meta"]["mathema.witnesses"]
    _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", row
    assert row["meta"]["mathema.witnesses"] == ids
    _rerun(tmp_path, _rare_bug(" + 0.0"))
    row = _row(tmp_path)
    # a claim that held and fails again at its witness is falsified,
    # and the record says it held before
    assert row["verdict"] == "falsified", row
    assert row["meta"]["mathema.previous_verdict"] == "holds"
    assert "mathema.regressed_to" not in row["meta"]
    assert RARE_POINT == _file(tmp_path)[ids[0]]["args"][0]
    assert str(RARE_POINT) in row["counterexample"]


def test_a_row_from_before_the_file_replays_and_moves_to_it(tmp_path):
    _project(tmp_path, _fixed())
    _inject(tmp_path, [RARE_POINT])
    _rerun(tmp_path, _rare_bug())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified"
    assert "mathema.counterexample_args" not in row["meta"]
    (wid,) = row["meta"]["mathema.witnesses"]
    assert _file(tmp_path)[wid] == {"types": "py/1", "args": [RARE_POINT]}


def test_a_series_witness_replays_as_the_drawn_type_with_its_index(tmp_path):
    source = ("import pandas as pd\ndef keep(x: pd.Series) -> float:\n"
              "    if x.size == 1 and abs(float(x.iloc[0]) - 3.141592651) < 1e-6 \\\n"
              "            and isinstance(x.index, pd.DatetimeIndex):\n"
              "        return -1.0\n    return 1.0%s\n")
    pytest.importorskip("pandas")
    _project(tmp_path, source % "", "f(x) >= 0")
    _inject(tmp_path, [[RARE_POINT]])
    _rerun(tmp_path, source % " + 0.0")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert "bdate_range" in row["counterexample"]


def _unreadable_cases():
    return [
        ([{"mathema.encoded": "zipped"}], None, "zipped"),
        ([1.5], "py/2", "py/2"),
        ([{"mathema.encoded": "tagged", "value": {"dict": [1]}}], None,
         "dict entry"),
    ]


@pytest.mark.parametrize("prior", ["holds", "falsified", "invalidated"])
@pytest.mark.parametrize("route", ["probe", "best"])
@pytest.mark.parametrize("args, types, named", _unreadable_cases(),
                         ids=["a kind", "a vocabulary", "a malformed entry"])
def test_an_unreadable_witness_keeps_the_verdict_and_is_kept(
        tmp_path, args, types, named, prior, route):
    _project(tmp_path, ("import math\n" if route == "best" else "")
             + "def keep(x: float) -> float:\n"
             + "    return float(hash(repr(x)) % 2 or 1)\n"
             if route == "best" else _fixed(), route=route)
    _inject(tmp_path, args, verdict=prior, types=types)
    _rerun(tmp_path, _fixed(" + 0.0"))
    row = _row(tmp_path)
    if route == "best" and row["verdict"] == "proven":
        return
    assert row["verdict"] == prior, row
    assert named in row["note"]
    assert "mathema.regressed_to" not in row["meta"]
    (wid,) = row["meta"]["mathema.witnesses"]
    kept = _file(tmp_path)[wid]
    assert kept["args"] == args
    assert kept["types"] == (types or "py/1")
    # and it is still there, unchanged, after another run
    _rerun(tmp_path, _fixed(" * 1.0"))
    row = _row(tmp_path)
    assert row["verdict"] == prior, row
    assert _file(tmp_path)[wid] == kept


def test_a_row_naming_a_witness_the_file_does_not_hold_keeps_its_verdict(
        tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    (wid,) = _row(tmp_path)["meta"]["mathema.witnesses"]
    path = tmp_path / ".mathema" / "witnesses" / f"{KEY}.yaml"
    path.unlink()
    _rerun(tmp_path, _fixed())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert wid in row["note"] and "not found" in row["note"]
    assert row["meta"]["mathema.witnesses"] == [wid]


def test_an_entry_edited_by_hand_no_longer_matches_its_id(tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    (wid,) = _row(tmp_path)["meta"]["mathema.witnesses"]
    path = tmp_path / ".mathema" / "witnesses" / f"{KEY}.yaml"
    doc = yaml.safe_load(path.read_text())
    doc[KEY]["witnesses"][wid]["args"] = [4.0]
    path.write_text(yaml.safe_dump(doc))
    _rerun(tmp_path, _fixed())
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    assert wid in row["note"]


def test_the_row_s_ids_are_under_the_integrity_checksum(tmp_path):
    _project(tmp_path, "def keep(x: float) -> float:\n    return -1.0\n")
    entry = _record(tmp_path, KEY)
    before = integrity_checksum(entry)
    assert before == entry["identity"]["integrity"]
    _claim_named(entry, "c")["meta"]["mathema.witnesses"] = []
    assert integrity_checksum(entry) != before


def test_the_row_of_a_claim_with_no_witness_is_as_it_was(tmp_path):
    _project(tmp_path, _fixed())
    assert "mathema.witnesses" not in (_row(tmp_path).get("meta") or {})
    assert _file(tmp_path) == {}


def test_a_witness_nothing_can_rebuild_says_so_on_the_verdict(tmp_path):
    source = ("class Unbuildable:\n    def __reduce_ex__(self, protocol):\n"
              "        raise TypeError\n    def __repr__(self):\n"
              "        return 'Unbuildable()'\n"
              "def keep(x: float) -> float:\n    return 1.0\n")
    _project(tmp_path, source)
    _inject(tmp_path, [{"mathema.encoded": "opaque", "type": "funcs.Unbuildable",
                        "repr": "Unbuildable()"}], verdict="holds")
    _rerun(tmp_path, source.replace("1.0", "2.0"))
    row = _row(tmp_path)
    assert row["verdict"] == "holds", row
    assert "not replayable" in row["note"] and "Unbuildable()" in row["note"]
    (wid,) = row["meta"]["mathema.witnesses"]
    assert _file(tmp_path)[wid]["args"][0]["type"] == "funcs.Unbuildable"


def _accept(root, *args):
    script = ("import sys; from mathema.cli import main; "
              f"sys.exit(main({['accept', *args, '--root', str(root), '--yes']!r}))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True, env=_env())


def _falsified_with_a_witness(root):
    _project(root, _fixed())
    _inject(root, [RARE_POINT])
    _rerun(root, _rare_bug())
    (wid,) = _row(root)["meta"]["mathema.witnesses"]
    return wid


def test_retiring_a_witness_deletes_it_and_it_replays_no_more(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    run = _accept(tmp_path, KEY, "c", "--as", "historical", "--witness", wid)
    assert run.returncode == 0, run.stdout + run.stderr
    assert wid not in _file(tmp_path)
    row = _row(tmp_path)
    assert "mathema.witnesses" not in row["meta"]
    assert row["verdict"] == "falsified"
    assert "historical" not in _record(tmp_path, KEY)
    _rerun(tmp_path, _rare_bug(" + 0.0"))
    assert _row(tmp_path)["verdict"] == "holds"


def test_retiring_one_witness_leaves_the_others(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    entry = _record(tmp_path, KEY)
    _inject(tmp_path, [4.25])
    _rerun(tmp_path, _rare_bug(" + 0.0"))
    ids = _row(tmp_path)["meta"]["mathema.witnesses"]
    assert wid in ids and len(ids) == 2, (ids, entry)
    assert _accept(tmp_path, KEY, "c", "--as", "historical",
                   "--witness", wid).returncode == 0
    remaining = _row(tmp_path)["meta"]["mathema.witnesses"]
    assert remaining == [i for i in ids if i != wid]
    assert list(_file(tmp_path)) == remaining


def test_a_witness_another_row_names_stays_on_file(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    entry = _record(tmp_path, KEY)
    entry["claims"].append({"name": "other", "statement": "f(x) >= 0",
                            "verdict": "holds",
                            "meta": {"mathema.witnesses": [wid]}})
    save_verified_entry(KEY, entry, root=str(tmp_path))
    assert _accept(tmp_path, KEY, "c", "--as", "historical",
                   "--witness", wid).returncode == 0
    assert wid in _file(tmp_path)


@pytest.mark.parametrize("args, says", [
    (["c", "--as", "historical", "--witness", "wnope"], "wnope"),
    (["nosuch", "--as", "historical", "--witness", "wnope"], "nosuch"),
    (["c", "--as", "risk", "--witness", "wnope"], "--as historical"),
    (["c", "d", "--as", "historical", "--witness", "wnope"], "one claim"),
], ids=["no such witness", "no such claim", "another kind", "two claims"])
def test_a_retirement_that_names_nothing_is_refused(tmp_path, args, says):
    _falsified_with_a_witness(tmp_path)
    before = _file(tmp_path)
    run = _accept(tmp_path, KEY, *args)
    assert run.returncode != 0
    assert says in run.stdout + run.stderr
    assert _file(tmp_path) == before


def test_the_row_stays_true_to_its_checksum_after_a_retirement(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    assert _accept(tmp_path, KEY, "c", "--as", "historical",
                   "--witness", wid).returncode == 0
    entry = _record(tmp_path, KEY)
    assert integrity_checksum(entry) == entry["identity"]["integrity"]


def test_a_renamed_record_takes_its_witnesses_along(tmp_path):
    wid = _falsified_with_a_witness(tmp_path)
    source = (tmp_path / "funcs.py").read_text().replace("def keep",
                                                         "def moved_here")
    (tmp_path / "funcs.py").write_text(source)
    run = _accept(tmp_path, "funcs.moved_here", "--as", "reconciled", "--from", KEY,
                  "--accept-form-change")
    assert run.returncode == 0, run.stdout + run.stderr
    assert _file(tmp_path) == {}
    moved = yaml.safe_load((tmp_path / ".mathema" / "witnesses"
                            / "funcs.moved_here.yaml").read_text())
    assert wid in moved["funcs.moved_here"]["witnesses"]


def test_a_witness_records_how_it_was_found(tmp_path):
    import mathema
    _project(tmp_path, "def keep(x: float) -> float:\n    return x - 2.5\n")
    row = _row(tmp_path)
    assert row["verdict"] == "falsified", row
    (wid,) = row["meta"]["mathema.witnesses"]
    found = _file(tmp_path)[wid]["found"]
    assert set(found) == {"seed", "draw", "mathema"}
    assert isinstance(found["seed"], int) and isinstance(found["draw"], int)
    assert found["draw"] >= 0 and found["mathema"] == mathema.__version__
    assert f"seed={found['seed']}" in row["meta"]["mathema.sampling"]
    assert wid == witness_id(_file(tmp_path)[wid]["args"], "py/1")
    # the same draw is found again by a fresh project
    again = tmp_path / "again"
    again.mkdir()
    _project(again, "def keep(x: float) -> float:\n    return x - 2.5\n")
    assert _file(again)[wid]["found"] == found
    # a replay of the witness leaves how it was found as it was
    _rerun(tmp_path, "def keep(x: float) -> float:\n    return x - 2.5 + 0.0\n")
    assert _file(tmp_path)[wid]["found"] == found
