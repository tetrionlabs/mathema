# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function's `dependencies_current` line names the callees that
moved, never the function itself: its own change is its own record's to
say. A chain broken inside a cycle, where every changed function reaches
another, names the cycle's changed functions as where it broke.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml


def _verify(root, *keys):
    script = ("import sys; from mathema.cli import main; "
              f"sys.exit(main(['verify', '--root', '.', '--lenient', *{list(keys)!r}]))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for cache in root.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def _claim(key, statement):
    return {f"claims/{key}.claims.yaml":
            f"{key}:\n  claims:\n    - name: t\n"
            f'      statement: "{statement}"\n      route: probe\n'}


def _dc(root, key):
    entry = yaml.safe_load((root / ".mathema" / "verified" /
                            f"{key}.yaml").read_text())[key]
    return next(c for c in entry["claims"] if c["name"] == "dependencies_current")


_PAIR = ("def f(n: int) -> int:\n    if n <= 0:\n        return {c}\n"
         "    return g(n - 1) + 1\n\n\ndef g(n: int) -> int:\n"
         "    if n <= 0:\n        return 1\n    return f(n - 1)\n")


def test_a_cycle_member_does_not_list_itself(tmp_path):
    _write(tmp_path, {"m.py": _PAIR.format(c=1),
                      **_claim("m.f", "for n in [0, 5], f(n) >= -1000"),
                      **_claim("m.g", "for n in [0, 5], f(n) >= 1")})
    for _ in range(2):
        _verify(tmp_path)
    _write(tmp_path, {"m.py": _PAIR.format(c=0)})
    _verify(tmp_path, "m.f")
    meta = _dc(tmp_path, "m.f")["meta"]
    assert "m.f" not in (meta.get("mathema.chain_invalidated") or []), meta
    assert "m.f" not in (meta.get("mathema.chain_roots") or []), meta
    assert "m.g" in meta["mathema.chain_invalidated"], meta


_TOP = ("def a(n: int) -> int:\n    if n <= 0:\n        return 1\n"
        "    return b(n - 1) + {k}\n\n\ndef b(n: int) -> int:\n"
        "    if n <= 0:\n        return 1\n    return a(n - 1) + {k}\n\n\n"
        "def top(n: int) -> int:\n    return a(n)\n")


def test_a_chain_broken_inside_a_cycle_names_where(tmp_path):
    _write(tmp_path, {"m.py": _TOP.format(k=1),
                      **_claim("m.top", "for n in [0, 5], f(n) >= 1"),
                      **_claim("m.a", "for n in [0, 5], f(n) >= 1"),
                      **_claim("m.b", "for n in [0, 5], f(n) >= 1")})
    for _ in range(2):
        _verify(tmp_path)
    _write(tmp_path, {"m.py": _TOP.format(k=2)})
    _verify(tmp_path, "m.top")
    dc = _dc(tmp_path, "m.top")
    assert dc["verdict"] == "falsified", dc
    assert dc["meta"]["mathema.chain_roots"] == ["m.a", "m.b"], dc["meta"]
    assert "chain broken at m.a, m.b" in dc["counterexample"], dc
