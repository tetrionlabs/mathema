# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim and the policy rows that judge the missing values it names
are one claim. The record's row for it carries the verdict its headline
reads: falsified when a row of its group is falsified, unknown when one
is unknown and none is falsified. The short report counts it the same
way."""
import importlib
import subprocess
import sys
import textwrap

import pytest
import yaml

from mathema.conjecture import grouped_verdict
from mathema.verify import _group_unknown


def _group(*verdicts):
    return {"mathema.claim_group": [{"row": f"r{i}", "verdict": v, "value": "x = None"}
                                    for i, v in enumerate(verdicts)]}


@pytest.mark.parametrize("verdict, group, expected", [
    ("proven", ("falsified",), "falsified"),
    ("holds", ("proven", "falsified"), "falsified"),
    ("proven", ("unknown",), "unknown"),
    ("holds", ("unknown", "falsified"), "falsified"),
    ("proven", ("proven", "holds"), "proven"),
    ("falsified", ("proven",), "falsified"),
    ("unknown", ("falsified",), "unknown"),
])
def test_the_row_takes_the_verdict_of_its_group(verdict, group, expected):
    assert grouped_verdict(verdict, _group(*group)) == expected


def test_an_unknown_row_in_the_group_is_counted_unknown():
    assert _group_unknown(_group("proven", "unknown"))
    assert not _group_unknown(_group("proven", "holds"))


KEY = "grpkg.mod.te"
_MOD = '''
from typing import Optional


def te(x: Optional[float]) -> float:
    """x, refusing nothing."""
    return x * 1.0
'''


def _forget():
    for name in [m for m in sys.modules if m == "grpkg" or m.startswith("grpkg.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


@pytest.fixture
def project(tmp_path, monkeypatch):
    _forget()
    pkg = tmp_path / "grpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(_MOD))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "g.claims.yaml").write_text(yaml.safe_dump(
        {KEY: {"claims": [{"name": "non_negative",
                           "statement": "for x in {0.5, 1, None}, f(x) >= 0"}]}}))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _forget()


def test_the_record_row_of_a_claim_whose_group_is_falsified_is_falsified(project):
    from mathema.verify import verify_project
    out = verify_project(root=str(project))
    assert any(KEY in p for p in out.problems), out.lines
    entry = yaml.safe_load((project / ".mathema" / "verified" / f"{KEY}.yaml")
                           .read_text())[KEY]
    rows = {r["name"]: r for r in entry["claims"]}
    assert rows["absent[x]"]["verdict"] == "falsified", rows["absent[x]"]
    assert rows["non_negative"]["verdict"] == "falsified", rows["non_negative"]
