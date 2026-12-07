# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record this release wrote is never read as a record an earlier
build wrote. Its stored text for plain `[0, 1]` is the text an earlier
build wrote for `[0, 1] | {None}`, so an author who edits the plain
claim to name None has changed the claim: it is re-authored, as removing
a named value is, and the record is kept until the author accepts the
change."""
import importlib
import subprocess
import sys
import textwrap

import pytest
import yaml

KEY = "rnpkg.mod.h"
_MOD = '''
from typing import Optional


def h(x: Optional[float]) -> float:
    """x squared, 0.0 at None."""
    return 0.0 if x is None else x * x
'''
_PLAIN = "for x in [0, 1], f(x) >= 0"
_NAMED = "for x in [0, 1] | {None}, f(x) >= 0"
_PLAIN_TEXT = "for x in [0.0, 1.0] : float|absent|missing, f(x) >= 0"
_NAMED_TEXT = "for x in [0.0, 1.0] | {absent}, f(x) >= 0"
_NOTE = "a missing value (such as None or nan) that the earlier stored text"


def _forget():
    for name in [m for m in sys.modules if m == "rnpkg" or m.startswith("rnpkg.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _write(root, statement):
    (root / "claims" / "r.claims.yaml").write_text(yaml.safe_dump(
        {KEY: {"claims": [{"name": "non_negative", "statement": statement}]}}))


def _statement(root):
    entry = yaml.safe_load((root / ".mathema" / "verified" / f"{KEY}.yaml").read_text())[KEY]
    return {r["name"]: r for r in entry["claims"]}["non_negative"]["statement"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    _forget()
    pkg = tmp_path / "rnpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(_MOD))
    (tmp_path / "claims").mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _forget()


@pytest.mark.parametrize("before, after", [(_PLAIN, _NAMED),
                                           (_NAMED, _PLAIN)])
def test_an_edit_to_a_record_written_now_is_re_authored(project, before, after):
    from mathema.verify import verify_project
    _write(project, before)
    first = verify_project(root=str(project))
    assert not first.problems, first.problems
    stored = _statement(project)
    _write(project, after)
    out = verify_project(root=str(project))
    why = {r["key"]: r["why"] for r in out.keys}
    assert why.get(KEY) != "mathema's claim rules changed", (why, out.lines)
    assert not any(_NOTE in ln for ln in out.lines), out.lines
    assert not any("earlier release" in ln for ln in out.lines), out.lines
    assert any(KEY in p and "re-authored" in p for p in out.problems), out.problems
    assert _statement(project) == stored


def test_the_plain_record_still_stores_the_text_it_did(project):
    from mathema.verify import verify_project
    _write(project, _PLAIN)
    assert not verify_project(root=str(project)).problems
    assert _statement(project) == _PLAIN_TEXT
    _write(project, _NAMED)
    verify_project(root=str(project))
    assert _statement(project) == _PLAIN_TEXT
