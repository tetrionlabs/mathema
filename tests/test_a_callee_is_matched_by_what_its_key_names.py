# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A callee's claims and record are found by the function its key
names, whatever name the claims were written under: claims keyed by a
package's re-export (`pkg.g`) are the claims of the function the caller
depends on (`pkg.core.g`). The caller's chain is current while that
record matches, and changed when the callee's code moves.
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


def _dc(root, key):
    entry = yaml.safe_load((root / ".mathema" / "verified" /
                            f"{key}.yaml").read_text())[key]
    return next(c for c in entry["claims"]
                if c["name"] == "dependencies_current")


def _project(root, step):
    pkg = root / "pkg"
    pkg.mkdir(exist_ok=True)
    (pkg / "__init__.py").write_text("from .core import g\n")
    (pkg / "core.py").write_text(f"def g(x):\n    return x + {step}\n")
    (pkg / "use.py").write_text("from pkg import g\n\n\ndef f(x):\n"
                                "    return g(x) * 2\n")
    shutil.rmtree(pkg / "__pycache__", ignore_errors=True)
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    for key in ("pkg.g", "pkg.use.f"):
        (claims / f"{key}.claims.yaml").write_text(
            f"{key}:\n  claims:\n    - name: t\n"
            '      statement: "for x in [0, 10], f(x) >= 0"\n'
            "      route: probe\n")


def test_a_reexported_callee_with_a_record_is_current(tmp_path):
    _project(tmp_path, "0.5")
    for _ in range(2):
        r = _verify(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    dc = _dc(tmp_path, "pkg.use.f")
    assert dc["meta"]["mathema.chain_state"] == "current", dc


def test_a_change_to_a_reexported_callee_is_a_change(tmp_path):
    _project(tmp_path, "0.5")
    for _ in range(2):
        _verify(tmp_path)
    _project(tmp_path, "0.75")
    _verify(tmp_path, "pkg.use.f")
    dc = _dc(tmp_path, "pkg.use.f")
    assert dc["verdict"] == "falsified", dc
    assert dc["meta"]["mathema.chain_state"] == "changed", dc["meta"]


def test_a_reexported_callee_without_a_record_is_pending(tmp_path):
    _project(tmp_path, "0.5")
    _verify(tmp_path, "pkg.use.f")
    dc = _dc(tmp_path, "pkg.use.f")
    assert dc["meta"]["mathema.chain_state"] == "pending", dc["meta"]
