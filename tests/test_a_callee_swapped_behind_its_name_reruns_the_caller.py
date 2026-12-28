# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function whose callee is swapped behind the same name (its module
now imports `g` from another module, or an ImportError fallback picks
the other one) has the same source and form, but rests on other code.
A direct dependency that disappeared or was replaced is a change: the
function's claims are run again, and its record lists the callee it
rests on now. A record is given new dependencies without running its
claims again only when they are ones this release reads for the first
time (calls through a receiver) and nothing it stored was dropped.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import yaml

KEY = "mod.f"


def _verify(root):
    script = ("import sys; from mathema.cli import main; "
              "sys.exit(main(['verify', '--root', '.', '--lenient']))")
    return subprocess.run([sys.executable, "-c", script], cwd=str(root),
                          capture_output=True, text=True)


def _entry(root):
    return yaml.safe_load((root / ".mathema" / "verified" /
                           f"{KEY}.yaml").read_text())[KEY]


def _claim(root):
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    (claims / f"{KEY}.claims.yaml").write_text(
        f"{KEY}:\n  claims:\n    - name: pos\n"
        '      statement: "for x in [0, 10], f(x) >= 1"\n'
        "      route: probe\n")


def _write(root, name, text):
    (root / name).write_text(text)
    shutil.rmtree(root / "__pycache__", ignore_errors=True)


def _pos(root):
    return next(c for c in _entry(root)["claims"] if c["name"] == "pos")


def _dep_keys(root):
    return [d.get("key") for d in _entry(root).get("dependencies") or []
            if d.get("kind") == "function"]


def test_a_callee_imported_from_another_module_reruns_the_claims(tmp_path):
    _write(tmp_path, "impl_a.py", "def g(x):\n    return x + 1\n")
    _write(tmp_path, "impl_b.py", "def g(x):\n    return x - 100\n")
    _write(tmp_path, "mod.py", "from impl_a import g\n\n\ndef f(x):\n"
                               "    return g(x)\n")
    _claim(tmp_path)
    for _ in range(2):
        _verify(tmp_path)
    assert _pos(tmp_path)["verdict"] in ("holds", "proven")
    _write(tmp_path, "mod.py", "from impl_b import g\n\n\ndef f(x):\n"
                               "    return g(x)\n")
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert _pos(tmp_path)["verdict"] == "falsified", _pos(tmp_path)
    assert _dep_keys(tmp_path) == ["impl_b.g"], _dep_keys(tmp_path)


def test_an_import_error_fallback_that_switches_reruns_the_claims(tmp_path):
    _write(tmp_path, "impl_fast.py", "def g(x):\n    return x + 1\n")
    _write(tmp_path, "impl_slow.py", "def g(x):\n    return x - 100\n")
    _write(tmp_path, "mod.py",
           "try:\n    from impl_fast import g\nexcept ImportError:\n"
           "    from impl_slow import g\n\n\ndef f(x):\n    return g(x)\n")
    _claim(tmp_path)
    for _ in range(2):
        _verify(tmp_path)
    assert _dep_keys(tmp_path) == ["impl_fast.g"], _dep_keys(tmp_path)
    (tmp_path / "impl_fast.py").unlink()
    shutil.rmtree(tmp_path / "__pycache__", ignore_errors=True)
    r = _verify(tmp_path)
    assert "0 unchanged since the last run" in r.stdout, r.stdout + r.stderr
    assert _pos(tmp_path)["verdict"] == "falsified", _pos(tmp_path)
    assert _dep_keys(tmp_path) == ["impl_slow.g"], _dep_keys(tmp_path)


def test_an_unchanged_callee_leaves_the_record_fresh(tmp_path):
    _write(tmp_path, "impl_a.py", "def g(x):\n    return x + 1\n")
    _write(tmp_path, "mod.py", "from impl_a import g\n\n\ndef f(x):\n"
                               "    return g(x)\n")
    _claim(tmp_path)
    for _ in range(2):
        _verify(tmp_path)
    r = _verify(tmp_path)
    assert "1 unchanged since the last run" in r.stdout, r.stdout + r.stderr
