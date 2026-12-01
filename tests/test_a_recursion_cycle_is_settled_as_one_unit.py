# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions that call each other (a cycle in the call graph) are
settled as one unit. A function's chain line never reads its own stored
line, or the stored line of a function in its cycle, so a pending or
changed state cannot feed itself from one run to the next. A cycle is
changed only when a member's code moved since its record, or a callee
outside the cycle is changed or pending; once its claims are run again
and hold, the next run passes.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml


def _verify(root):
    script = ("import sys; from mathema.cli import main; "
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


def _state(root, key):
    entry = yaml.safe_load((root / ".mathema" / "verified" /
                            f"{key}.yaml").read_text())[key]
    dc = next(c for c in entry["claims"] if c["name"] == "dependencies_current")
    return dc["verdict"], (dc.get("meta") or {}).get("mathema.chain_state")


_PAIR = ("def f(n: int) -> int:\n    if n <= 0:\n        return 1\n"
         "    return g(n - 1) + 1\n\n\ndef g(n: int) -> int:\n"
         "    if n <= 0:\n        return 1\n    return f(n - 1) + {c}\n")


def _passes_twice(root):
    for _ in range(2):
        r = _verify(root)
        assert r.returncode == 0, r.stdout + r.stderr


def test_mutual_recursion_across_modules(tmp_path):
    _write(tmp_path, {
        "ma.py": "import mb\n\n\ndef f(n: int) -> int:\n    if n <= 0:\n"
                 "        return 1\n    return mb.g(n - 1) + 1\n",
        "mb.py": "import ma\n\n\ndef g(n: int) -> int:\n    if n <= 0:\n"
                 "        return 1\n    return ma.f(n - 1) + 2\n",
        **_claim("ma.f", "for n in [0, 5], f(n) >= 1"),
        **_claim("mb.g", "for n in [0, 5], f(n) >= 1")})
    _passes_twice(tmp_path)
    assert _state(tmp_path, "ma.f") == ("proven", "current")
    assert _state(tmp_path, "mb.g") == ("proven", "current")


def test_mutual_recursion_within_one_module(tmp_path):
    _write(tmp_path, {"m.py": _PAIR.format(c=2),
                      **_claim("m.f", "for n in [0, 5], f(n) >= 1"),
                      **_claim("m.g", "for n in [0, 5], f(n) >= 1")})
    _passes_twice(tmp_path)
    assert _state(tmp_path, "m.f") == ("proven", "current")
    assert _state(tmp_path, "m.g") == ("proven", "current")


def test_a_cycle_through_an_unclaimed_helper(tmp_path):
    _write(tmp_path, {"m.py": _PAIR.format(c=2),
                      **_claim("m.f", "for n in [0, 5], f(n) >= 1")})
    _passes_twice(tmp_path)
    assert _state(tmp_path, "m.f") == ("proven", "unclaimed")


def test_a_cycle_through_self(tmp_path):
    _write(tmp_path, {
        "m.py": ("class P:\n    def expr(self, n: int) -> int:\n"
                 "        if n <= 0:\n            return 1\n"
                 "        return self.term(n - 1) + 1\n\n"
                 "    def term(self, n: int) -> int:\n"
                 "        if n <= 0:\n            return 1\n"
                 "        return self.expr(n - 1) + 1\n"),
        **_claim("m.P.expr", "let P = m.P, for n in [0, 5], f(P(), n) >= 1")})
    for _ in range(2):
        r = _verify(tmp_path)
        failed = [line for line in r.stdout.splitlines()
                  if line.startswith("FAIL")]
        assert not any("dependencies_current" in line for line in failed), failed
    assert _state(tmp_path, "m.P.expr") == ("proven", "unclaimed")


def test_an_edit_inside_a_cycle_passes_once_the_claims_hold(tmp_path):
    _write(tmp_path, {"m.py": _PAIR.format(c=2),
                      **_claim("m.f", "for n in [0, 5], f(n) >= 1"),
                      **_claim("m.g", "for n in [0, 5], f(n) >= 1")})
    _passes_twice(tmp_path)
    _write(tmp_path, {"m.py": _PAIR.format(c=3)})
    _verify(tmp_path)
    r = _verify(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _state(tmp_path, "m.f") == ("proven", "current")
    assert _state(tmp_path, "m.g") == ("proven", "current")
