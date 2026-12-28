# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A plain function whose chain reaches a method that calls through its
receiver rests on whatever that receiver call resolves to, here an
attribute patched onto a base class. When the patch turns it into a
function, the function's chain gains a call this release reads: its
record says it was written with calls through a receiver read
(`mathema.reads_receiver_calls`), so the new callee is a change and the
claims are run again. A record from an earlier release that this
release passes over fresh is marked the same way, so a callee it gains
later is a change too.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml

from mathema.spec import integrity_checksum, write_yaml

KEY = "m.run"

_BASE = "class Base:\n    pass\n"
_CALLABLE = ("import base\n\n\nclass _Plus:\n    def __call__(self, x):\n"
             "        return x + 1\n\n\nbase.Base._g = _Plus()\n")
_FUNCTION = ("import base\n\n\ndef _minus(self, x):\n    return x - 100\n\n\n"
             "base.Base._g = _minus\n")
_MOD = ("import patch  # noqa\nfrom base import Base\n\n\nclass A(Base):\n"
        "    def f(self, x: float) -> float:\n        return self._g(x)\n\n\n"
        "F = A.f\n\n\ndef run(x: float) -> float:\n    return F(A(), x)\n")


def _verify(root):
    script = ("import sys; from mathema.cli import main; "
              "sys.exit(main(['verify', '--root', '.', '--lenient']))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for cache in root.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def _path(root):
    return root / ".mathema" / "verified" / f"{KEY}.yaml"


def _entry(root):
    return yaml.safe_load(_path(root).read_text())[KEY]


def _t(root):
    return next(c for c in _entry(root)["claims"] if c["name"] == "t")


def _project(root):
    _write(root, {"base.py": _BASE, "patch.py": _CALLABLE, "m.py": _MOD,
                  f"claims/{KEY}.claims.yaml":
                  f"{KEY}:\n  claims:\n    - name: t\n"
                  '      statement: "for x in [0, 10], f(x) >= 1"\n'
                  "      route: probe\n"})
    for _ in range(2):
        _verify(root)
    assert _t(root)["verdict"] in ("holds", "proven")


def test_a_patched_receiver_callee_reruns_a_plain_function(tmp_path):
    _project(tmp_path)
    _write(tmp_path, {"patch.py": _FUNCTION})
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert _t(tmp_path)["verdict"] == "falsified", _t(tmp_path)


def _as_written_before(root):
    """The record as an earlier release wrote it: no receiver-reading
    field, its dependencies as they are."""
    entry = _entry(root)
    (entry.get("meta") or {}).pop("mathema.reads_receiver_calls", None)
    entry.setdefault("identity", {})["integrity"] = integrity_checksum(entry)
    write_yaml(str(_path(root)), {KEY: entry},
               header=f"machine record; binds to form "
                      f"{entry['identity'].get('form')}")


def test_a_fresh_pass_marks_an_earlier_record(tmp_path):
    _project(tmp_path)
    _as_written_before(tmp_path)
    r = _verify(tmp_path)
    assert "1 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert (_entry(tmp_path).get("meta") or {}).get(
        "mathema.reads_receiver_calls") is True, _entry(tmp_path).get("meta")


def test_a_callee_gained_after_the_fresh_pass_reruns(tmp_path):
    _project(tmp_path)
    _as_written_before(tmp_path)
    _verify(tmp_path)
    _write(tmp_path, {"patch.py": _FUNCTION})
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert _t(tmp_path)["verdict"] == "falsified", _t(tmp_path)
