# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A callee whose own record is stale through its own chain makes its
caller's chain changed: in `top -> mid -> leaf`, with claims on `top`
and `mid` and none on `leaf`, a change to `leaf` that this run does not
re-verify `mid` for leaves `mid`'s record standing on old code, so
`top`'s `dependencies_current` line is falsified, never read as current
or unclaimed. A chain line also replaces its chain fields on each run,
so a callee that has a record now is no longer listed as having none.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml

_SRC = '''\
def top(x):
    return mid(x) + 1


def mid(x):
    return leaf(x) * 2


def leaf(x):
    return x + {K}
'''


def _verify(root, *keys):
    script = ("import sys; from mathema.cli import main; "
              f"sys.exit(main(['verify', '--root', '.', '--lenient', *{list(keys)!r}]))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _dc(root, key):
    entry = yaml.safe_load((root / ".mathema" / "verified" /
                            f"{key}.yaml").read_text())[key]
    return next(c for c in entry["claims"]
                if c["name"] == "dependencies_current")


def _write(root, k):
    (root / "m.py").write_text(_SRC.format(K=k))
    shutil.rmtree(root / "__pycache__", ignore_errors=True)


def _claims(root, *keys):
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    for key in keys:
        (claims / f"{key}.claims.yaml").write_text(
            f"{key}:\n  claims:\n    - name: t\n"
            '      statement: "for x in [0, 10], f(x) >= 0"\n'
            "      route: probe\n")


def test_a_callee_stale_through_its_own_chain_changes_the_caller(tmp_path):
    _write(tmp_path, "0.5")
    _claims(tmp_path, "m.top", "m.mid")
    for _ in range(2):
        _verify(tmp_path)
    _write(tmp_path, "-0.5")
    _verify(tmp_path, "m.top")
    dc = _dc(tmp_path, "m.top")
    assert dc["verdict"] == "falsified", dc
    assert dc["meta"]["mathema.chain_state"] == "changed", dc["meta"]
    assert "m.mid" in dc["meta"]["mathema.chain_invalidated"], dc["meta"]


def test_the_chain_fields_are_replaced_on_each_run(tmp_path):
    _write(tmp_path, "0.5")
    _claims(tmp_path, "m.top")
    for _ in range(2):
        _verify(tmp_path)
    assert _dc(tmp_path, "m.top")["meta"]["mathema.chain_unrecorded"]
    _claims(tmp_path, "m.mid", "m.leaf")
    for _ in range(2):
        _verify(tmp_path)
    meta = _dc(tmp_path, "m.top")["meta"]
    assert meta["mathema.chain_state"] == "current", meta
    assert "mathema.chain_unrecorded" not in meta, meta
    assert "mathema.chain_invalidated" not in meta, meta
