# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record that this release wrote already lists the calls a method
makes through its receiver. When such a method gains one (the name it
calls through `self` becomes a method of the class), its record is
stale and its claims are run again; only a record written before
receiver calls were read takes them in place.

A run that changes nothing keeps no trigger of the run before it on the
record: the claim rules changing is the cause of one move, not a state.
A key and an alias of it that now name different functions are kept
apart.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml


def _verify(root, prelude=""):
    script = (f"import sys; {prelude}from mathema.cli import main; "
              "sys.exit(main(['verify', '--root', '.', '--lenient']))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for cache in root.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def _claim(key, statement):
    return {f"claims/{key}.claims.yaml":
            f"{key}:\n  claims:\n    - name: t\n"
            f'      statement: "{statement}"\n      route: probe\n'}


def _entry(root, key):
    return yaml.safe_load((root / ".mathema" / "verified" /
                           f"{key}.yaml").read_text())[key]


_BEFORE = ("def _one(x):\n    return x + 1\n\n\nclass A:\n"
           "    def __init__(self):\n        self._g = _one\n\n"
           "    def f(self, x: float) -> float:\n        return self._g(x)\n")
_AFTER = ("def _one(x):\n    return x + 1\n\n\nclass A:\n"
          "    def __init__(self):\n        pass\n\n"
          "    def _g(self, x):\n        return x - 100\n\n"
          "    def f(self, x: float) -> float:\n        return self._g(x)\n")


def test_a_method_gaining_a_receiver_callee_reruns_its_claims(tmp_path):
    _write(tmp_path, {"m.py": _BEFORE, **_claim(
        "m.A.f", "let A = m.A, for x in [0, 10], f(A(), x) >= 1")})
    for _ in range(2):
        _verify(tmp_path)
    _write(tmp_path, {"m.py": _AFTER})
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    t = next(c for c in _entry(tmp_path, "m.A.f")["claims"] if c["name"] == "t")
    assert t["verdict"] == "falsified", t


def test_a_rule_change_trigger_is_not_kept_by_the_next_run(tmp_path):
    _write(tmp_path, {"m.py": "def f(x):\n    return x + 1\n",
                      **_claim("m.f", "for x in [0, 10], f(x) >= 1")})
    _verify(tmp_path, "import mathema._rules as r; r.REASONING_VERSION = 1; ")
    _verify(tmp_path)
    _verify(tmp_path)
    meta = _entry(tmp_path, "m.f").get("meta") or {}
    assert "reasoning-version" not in (meta.get("mathema.invalidated_by") or []), meta


def test_an_alias_of_a_redefined_function_is_kept_apart(tmp_path):
    _write(tmp_path, {
        "m.py": ("def g(x: float) -> float:\n    return x + 1\n\n\ng_v1 = g\n\n\n"
                 "def g(x: float) -> float:\n    return x + 2\n\n\n"
                 "def f(x: float) -> float:\n    return g(x)\n"),
        **_claim("m.g_v1", "for x in [0, 10], f(x) >= 1"),
        **_claim("m.f", "for x in [0, 10], f(x) >= 2")})
    for _ in range(2):
        r = _verify(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    dc = next(c for c in _entry(tmp_path, "m.f")["claims"]
              if c["name"] == "dependencies_current")
    assert dc["meta"]["mathema.chain_state"] == "unclaimed", dc["meta"]
