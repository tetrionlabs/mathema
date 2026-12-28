# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record written before mathema read a method's calls through its
receiver lists none of them. Verify keeps such a record fresh when
nothing it stored has moved, and writes the dependencies it reads now
into the record, without running the claims again: a dependency first
listed is not a change. From then on a change down that chain makes
the record stale, as a change down any chain does.

A callee with no claims of its own is tracked by its fingerprint
through the caller's record: the caller's `dependencies_current` line
is proven, marked unclaimed (`mathema.chain_state`), and verify does
not fail on it. A callee that has claims but no record yet is pending,
and fails verify until it is verified; verify verifies callees before
their callers, so a callee left pending is one this run did not
verify. A callee that changed breaks the chain as before. The same
holds for a module function's callees.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml

from mathema.spec import integrity_checksum, write_yaml

KEY = "rc_up.A.f"

_SRC = '''\
class A:
    def _h(self, x):
        return x + {K}

    def _g(self, x):
        return self._h(x) * 2

    def f(self, x):
        return self._g(x) - 2 * x
'''


def _verify(root):
    script = ("import sys; from mathema.cli import main; "
              "sys.exit(main(['verify', '--root', '.', '--lenient']))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _write_source(root, k):
    (root / "rc_up.py").write_text(_SRC.format(K=k))
    shutil.rmtree(root / "__pycache__", ignore_errors=True)


def _record_path(root):
    return root / ".mathema" / "verified" / f"{KEY}.yaml"


def _entry(root):
    return yaml.safe_load(_record_path(root).read_text())[KEY]


def _as_written_before(root):
    """The record as an earlier release wrote it: no dependencies."""
    entry = _entry(root)
    entry["dependencies"] = []
    (entry.get("meta") or {}).pop("mathema.reads_receiver_calls", None)
    entry.setdefault("identity", {})["integrity"] = integrity_checksum(entry)
    form = entry["identity"].get("form")
    write_yaml(str(_record_path(root)), {KEY: entry},
               header=f"machine record; binds to form {form}")


def _project(tmp_path):
    _write_source(tmp_path, 1)
    claims = tmp_path / "claims"
    claims.mkdir()
    (claims / f"{KEY}.claims.yaml").write_text(
        f"{KEY}:\n  claims:\n"
        "    - name: two\n"
        '      statement: "let A = rc_up.A, for x in [0, 1], f(A(), x) == 2"\n'
        "      route: probe\n")
    _verify(tmp_path)
    _as_written_before(tmp_path)
    return tmp_path


def _two(root):
    return next(c for c in _entry(root)["claims"] if c["name"] == "two")


def test_a_fresh_record_takes_the_dependencies_it_reads_now(tmp_path):
    root = _project(tmp_path)
    r = _verify(root)
    assert "1 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    keys = [d.get("key") for d in _entry(root).get("dependencies") or []]
    assert "rc_up.A._g" in keys, keys
    assert _two(root)["verdict"] in ("holds", "proven")


def test_a_change_down_the_new_chain_makes_the_record_stale(tmp_path):
    root = _project(tmp_path)
    _verify(root)
    _write_source(root, 2)
    r = _verify(root)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert _two(root)["verdict"] == "falsified", _two(root)


def _dc(root, key=KEY):
    entry = yaml.safe_load(
        (root / ".mathema" / "verified" / f"{key}.yaml").read_text())[key]
    return next(c for c in entry["claims"]
                if c["name"] == "dependencies_current")


def test_an_unrecorded_callee_is_a_state_not_a_failure(tmp_path):
    root = _project(tmp_path)
    r = _verify(root)
    failed = [line for line in r.stdout.splitlines()
              if line.startswith(f"FAIL {KEY}")]
    assert not any("dependencies_current" in line for line in failed), failed
    assert "a callee changed" not in r.stdout, r.stdout
    dc = _dc(root)
    assert dc["verdict"] == "proven", dc
    assert dc["meta"]["mathema.chain_state"] == "unclaimed", dc["meta"]


_MODULE = '''\
def helper(x: float) -> float:
    return x + {K}


def top(x: float) -> float:
    return helper(x) * 2.0
'''


def _module_project(root, k):
    (root / "mf_up.py").write_text(_MODULE.format(K=k))
    shutil.rmtree(root / "__pycache__", ignore_errors=True)


def _claim_file(root, key, statement):
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    (claims / f"{key}.claims.yaml").write_text(
        f"{key}:\n  claims:\n    - name: grows\n"
        f'      statement: "{statement}"\n      route: probe\n')


def test_a_module_function_with_an_unclaimed_callee_passes(tmp_path):
    _module_project(tmp_path, "1.0")
    _claim_file(tmp_path, "mf_up.top", "for x in [0, 100], f(x) >= x")
    for _ in range(2):
        r = _verify(tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
    dc = _dc(tmp_path, "mf_up.top")
    assert dc["verdict"] == "proven", dc
    assert dc["meta"]["mathema.chain_state"] == "unclaimed", dc["meta"]


def _verify_only(root, key):
    script = ("import sys; from mathema.cli import main; "
              f"sys.exit(main(['verify', '--root', '.', '--lenient', {key!r}]))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def test_a_claimed_callee_this_run_did_not_verify_is_pending(tmp_path):
    _module_project(tmp_path, "1.0")
    _claim_file(tmp_path, "mf_up.top", "for x in [0, 100], f(x) >= x")
    _claim_file(tmp_path, "mf_up.helper", "for x in [0, 100], f(x) >= x")
    r = _verify_only(tmp_path, "mf_up.top")
    assert r.returncode != 0, r.stdout + r.stderr
    failed = [line for line in r.stdout.splitlines()
              if line.startswith("FAIL mf_up.top")]
    assert any("dependencies_current" in line for line in failed), r.stdout
    dc = _dc(tmp_path, "mf_up.top")
    assert dc["verdict"] == "unknown", dc
    assert dc["meta"]["mathema.chain_state"] == "pending", dc["meta"]
    assert "mf_up.helper" in dc["note"], dc["note"]


def test_a_claimed_callee_verified_in_the_same_run_is_current(tmp_path):
    _module_project(tmp_path, "1.0")
    _claim_file(tmp_path, "mf_up.top", "for x in [0, 100], f(x) >= x")
    _claim_file(tmp_path, "mf_up.helper", "for x in [0, 100], f(x) >= x")
    r = _verify(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    dc = _dc(tmp_path, "mf_up.top")
    assert dc["verdict"] == "proven", dc
    assert dc["meta"]["mathema.chain_state"] == "current", dc["meta"]


def test_the_line_is_proven_once_the_callee_has_a_record(tmp_path):
    _module_project(tmp_path, "1.0")
    _claim_file(tmp_path, "mf_up.top", "for x in [0, 100], f(x) >= x")
    _verify(tmp_path)
    _claim_file(tmp_path, "mf_up.helper", "for x in [0, 100], f(x) >= x")
    for _ in range(2):
        r = _verify(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    dc = _dc(tmp_path, "mf_up.top")
    assert dc["verdict"] == "proven", dc
    assert dc["meta"].get("mathema.chain_state") == "current", dc["meta"]


def test_a_callee_that_changed_moves_the_chain_of_its_caller(tmp_path):
    _module_project(tmp_path, "1.0")
    _claim_file(tmp_path, "mf_up.top", "for x in [0, 100], f(x) >= x")
    _claim_file(tmp_path, "mf_up.helper", "for x in [0, 100], f(x) >= x")
    for _ in range(2):
        _verify(tmp_path)
    _module_project(tmp_path, "2.0")
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    dc = _dc(tmp_path, "mf_up.top")
    assert dc["meta"].get("mathema.chain_state") != "unrecorded", dc["meta"]
