# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The readings this release changes that could move a verdict each have
an entry in the reasoning-version table: a sequence parameter filled
from the claim's own variables is not drawn, and a tuple is refused for
a parameter that takes one value. A record proven under the earlier
reasoning version is checked again under this one, and found fresh
after."""
import importlib
import subprocess
import sys
import textwrap

import pytest
import yaml

from mathema import _rules

_MOD = '''
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    action: str


def rule_length(action: str) -> int:
    return len(Rule(action).action)
'''

_CLAIMS = {"ruletable.mod.rule_length": {"claims": [
    {"name": "at_least_four",
     "statement": 'for action in {"read", "write"}, f(action) >= 4'}]}}


def _forget():
    for name in [m for m in sys.modules if m == "ruletable" or m.startswith("ruletable.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


@pytest.fixture
def project(tmp_path, monkeypatch):
    _forget()
    pkg = tmp_path / "ruletable"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(_MOD))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "r.claims.yaml").write_text(yaml.safe_dump(_CLAIMS))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _forget()


@pytest.mark.parametrize("reading", [
    "a sequence parameter",
    "a tuple",
])
def test_each_reading_has_an_entry(reading):
    assert reading in (_rules.__doc__ or ""), reading


def test_a_record_from_the_earlier_reasoning_is_checked_again(project, monkeypatch):
    from mathema.verify import verify_project
    with monkeypatch.context() as m:
        m.setattr(_rules, "REASONING_VERSION", _rules.REASONING_VERSION - 1)
        assert not verify_project(root=str(project)).problems
    out = verify_project(root=str(project))
    assert {r["key"]: r["why"] for r in out.keys} == {
        "ruletable.mod.rule_length": "mathema's claim rules changed"}, out.keys
    again = verify_project(root=str(project))
    assert {r["key"]: r["why"] for r in again.keys} == {
        "ruletable.mod.rule_length": "fresh"}, again.keys
