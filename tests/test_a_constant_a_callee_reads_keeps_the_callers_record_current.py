# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record is fresh only while every module-level constant its
function's computation reads holds the value it held when the record
was adjudicated: the function's own constants and those of every
function it reaches, claimed or not. Changing a constant an unclaimed
helper reads makes `mathema verify` adjudicate the caller again."""
import sys
import textwrap

import pytest

_SOURCE = '''
SCALE = 2.0


def helper(x: float) -> float:
    return SCALE * x


def caller(x: float) -> float:
    return helper(x) + 1
'''

_CLAIMS = '''
scaled_pkg.m.caller:
  claims:
    - name: atleast
      statement: 'for x in [0, 5], f(x) >= 1'
'''


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


def _forget():
    for name in ("scaled_pkg", "scaled_pkg.m"):
        sys.modules.pop(name, None)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from mathema.verify import verify_project
    _write(tmp_path / "scaled_pkg" / "__init__.py", "")
    _write(tmp_path / "scaled_pkg" / "m.py", _SOURCE)
    _write(tmp_path / "claims" / "m.claims.yaml", _CLAIMS)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget()
    first = verify_project(str(tmp_path))
    assert first.adjudicated == 1, first.lines
    yield tmp_path
    _forget()


def _verdicts(root) -> dict:
    import yaml
    record = root / ".mathema" / "verified" / "scaled_pkg.m.caller.yaml"
    entry = yaml.safe_load(record.read_text())["scaled_pkg.m.caller"]
    return {c.get("name"): c.get("verdict") for c in entry.get("claims") or []}


def test_an_unchanged_constant_keeps_the_record_fresh(project):
    from mathema.verify import verify_project
    _forget()
    again = verify_project(str(project))
    assert again.fresh == 1 and again.adjudicated == 0, again.lines


def test_a_constant_an_unclaimed_callee_reads_makes_the_caller_stale(project):
    from mathema.verify import verify_project
    assert _verdicts(project)["atleast"] == "proven"
    source = (project / "scaled_pkg" / "m.py").read_text()
    (project / "scaled_pkg" / "m.py").write_text(source.replace("SCALE = 2.0",
                                                                "SCALE = -2.0"))
    _forget()
    again = verify_project(str(project))
    assert again.fresh == 0 and again.adjudicated == 1, again.lines
    assert _verdicts(project)["atleast"] == "falsified"
