# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`measure` on a scratch project, end to end, with `compare` reading
what it gives.

The project has three claimed functions (one reading a module constant)
and one with no claim. Each measurement runs in its own process, so an
edit to the source is read as a fresh import would read it.

- Measured twice with nothing changed, the two measurements have the
  same tree and the same rows, and compare passes.
- After an edit, a measurement that ignores what is not current reads
  the edited function as not current and writes nothing, and compare
  refuses it (exit 2); measured normally, verify runs first, the
  function is current again, and compare grades it edited.
- A changed constant leaves the function that reads it affected.
- Without a coverage report the codebase coverage is a lower bound from
  claims alone and the function no claim reaches is not measured, both
  naming the command that makes the report; with a report, or with run
  evidence, coverage is measured.
- The measurement reads back from its JSON document as the same value.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

from mathema.scores.compare import Policy, compare
from mathema.scores.measurement import Measurement

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SOURCE = '''
"""Prices and their parts, for a small shop."""

FACTOR = 3


def double(x: float) -> float:
    """Twice x."""
    return 2.0 * x


def scaled(x: float) -> float:
    """x times the shop's factor."""
    return FACTOR * x


def clip(x: float) -> float:
    """x, or 10 when x is above 10."""
    if x > 10.0:
        return 10.0
    return x


def bare(xs: list) -> int:
    """How many items xs holds."""
    n = 0
    for _ in xs:
        n += 1
    return n
'''

_CLAIMS = """
smpkg.mod.double:
  claims:
    - name: doubles
      statement: 'for x in [0,5], f(x) == 2*x'
smpkg.mod.scaled:
  claims:
    - name: nonneg
      statement: 'for x in [0,5], f(x) >= 0'
smpkg.mod.clip:
  claims:
    - name: at_most_ten
      statement: 'for x in [0,20], f(x) <= 10'
"""

KEYS = ("smpkg.mod.bare", "smpkg.mod.clip", "smpkg.mod.double", "smpkg.mod.scaled")
COMMAND = "python -m coverage run -m pytest; python -m coverage json"


def _project(tmp_path):
    (tmp_path / "smpkg").mkdir(parents=True)
    (tmp_path / "smpkg" / "__init__.py").write_text('"""A small shop."""\n')
    (tmp_path / "smpkg" / "mod.py").write_text(textwrap.dedent(_SOURCE))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "s.claims.yaml").write_text(textwrap.dedent(_CLAIMS))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mod.py").write_text(
        "from smpkg.mod import double\n\n\ndef test_double():\n"
        "    assert double(1.0) == 2.0\n")
    return tmp_path


def _edit(root, old: str, new: str) -> None:
    path = root / "smpkg" / "mod.py"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def measured(root, *, evidence: dict | None = None, **kwargs) -> Measurement:
    """`measure` of the project at `root`, run in its own process, with
    a commit reader that names `c0ffee`."""
    out = root.parent / f"{root.name}-measurement.json"
    ev = root.parent / f"{root.name}-evidence.json"
    if evidence is not None:
        ev.write_text(json.dumps(evidence))
    script = textwrap.dedent(f"""
        import json
        from mathema.scores.measure import measure
        from mathema.scores.run_evidence import RunEvidence
        evidence = None
        if {evidence is not None!r}:
            with open({str(ev)!r}) as fh:
                evidence = RunEvidence.from_dict(json.load(fh))
        m = measure({str(root)!r}, evidence, targets=["smpkg"],
                    clean_commit=lambda root: "c0ffee", **{kwargs!r})
        with open({str(out)!r}, "w") as fh:
            json.dump(m.to_dict(), fh)
        """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(root)]),
               PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    with open(out) as fh:
        return Measurement.from_dict(json.load(fh))


def store_bytes(root) -> dict:
    store = root / ".mathema"
    return {str(p.relative_to(store)): p.read_bytes()
            for p in sorted(store.rglob("*")) if p.is_file()}


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path / "shop")


def test_an_unchanged_project_measures_the_same_and_compares_with_itself(project):
    first = measured(project)
    assert sorted(first.functions) == list(KEYS)
    assert {k: r.state for k, r in first.functions.items()} == {
        "smpkg.mod.bare": "unrecorded", "smpkg.mod.clip": "current",
        "smpkg.mod.double": "current", "smpkg.mod.scaled": "current"}
    ident = first.identity
    assert (ident.root, ident.commit, ident.evidence) == ("shop", "c0ffee", None)
    assert set(ident.definitions) == {"coverage", "intent", "clarity", "overall"}
    assert ident.settings_of("intent").said() == "defaults"
    assert first.population.count == 4
    again = measured(project)
    assert again.identity.tree == first.identity.tree
    assert {k: (r.form, r.depends) for k, r in again.functions.items()} == {
        k: (r.form, r.depends) for k, r in first.functions.items()}
    v = compare(first, again, Policy(), base_tree=first.identity.tree)
    assert (v.result, v.exit, v.functions) == ("passes", 0, ())
    assert Measurement.from_dict(json.loads(json.dumps(first.to_dict()))) == first


def test_a_row_carries_its_form_dependencies_claims_and_scores(project):
    m = measured(project)
    scaled = m.functions["smpkg.mod.scaled"]
    assert scaled.form.startswith("py:") and scaled.sig
    assert [d.to_dict() for d in scaled.depends] == [{"constant": "FACTOR", "value": 3}]
    named = {c.name: c for c in scaled.claims}
    assert named["nonneg"].statement.startswith("for x in [0.0, 5.0]")
    assert named["nonneg"].statement.endswith("f(x) >= 0")
    assert named["nonneg"].meaning in ("proven", "holds")
    assert named["nonneg"].transitions == ()
    assert set(scaled.scores) == {"coverage", "intent", "clarity"}
    assert scaled.scores["intent"].measured
    assert scaled.clarity is not None and scaled.clarity.posed > 0
    assert scaled.scores["clarity"].value == pytest.approx(
        scaled.clarity.settled / scaled.clarity.posed)
    assert set(m.scores) == {"coverage", "intent", "clarity", "overall"}
    assert m.scores["intent"].measured and m.scores["clarity"].measured


def test_an_edit_is_not_current_when_ignored_and_graded_edited_once_verified(project):
    base = measured(project)
    _edit(project, "return 2.0 * x", "return x + x")
    before = store_bytes(project)
    head = measured(project, ignore_current=True)
    assert store_bytes(project) == before
    assert head.identity.tree != base.identity.tree
    row = head.functions["smpkg.mod.double"]
    assert row.state == "not current" and "form" in row.why
    assert row.form != base.functions["smpkg.mod.double"].form
    assert row.scores["coverage"].state == "not current"
    assert head.scores["coverage"].state == "not current"
    refused = compare(base, head, Policy(), base_tree=base.identity.tree)
    assert (refused.result, refused.exit) == ("could not run", 2)
    assert any("smpkg.mod.double is not current" in r for r in refused.reasons)

    verified = measured(project)
    assert store_bytes(project) != before
    assert verified.functions["smpkg.mod.double"].state == "current"
    v = compare(base, verified, Policy(), base_tree=base.identity.tree)
    kinds = {f.key: f.kind for f in v.functions}
    assert kinds == {"smpkg.mod.double": "edited"}
    assert (v.result, v.exit) == ("passes", 0)


def test_a_changed_constant_leaves_its_reader_affected(project):
    base = measured(project)
    _edit(project, "FACTOR = 3", "FACTOR = 4")
    head = measured(project)
    v = compare(base, head, Policy(), base_tree=base.identity.tree)
    graded = {f.key: f for f in v.functions}
    assert set(graded) == {"smpkg.mod.scaled"}
    assert graded["smpkg.mod.scaled"].kind == "affected"
    assert graded["smpkg.mod.scaled"].reasons == ("constant FACTOR changed from 3 to 4",)


def test_coverage_without_a_report_is_a_lower_bound_or_not_measured(project):
    m = measured(project)
    total = m.scores["coverage"]
    assert total.state == "at least" and COMMAND in total.reason
    bare = m.functions["smpkg.mod.bare"].scores["coverage"]
    assert (bare.state, bare.value) == ("not measured", None)
    assert COMMAND in bare.reason
    assert m.scores["overall"].state == "at least"


def test_coverage_with_a_report_or_run_evidence_is_measured(project):
    (project / "coverage.json").write_text(json.dumps(
        {"files": {"smpkg/mod.py": {"executed_lines": [9]}}}))
    m = measured(project)
    assert m.scores["coverage"].state == "measured"
    bare = m.functions["smpkg.mod.bare"].scores["coverage"]
    assert (bare.state, bare.value) == ("measured", 0.0)
    assert m.functions["smpkg.mod.double"].scores["coverage"].value == 1.0
    assert m.identity.evidence is None
    os.remove(project / "coverage.json")

    evidence = {"schema": "run-evidence/1",
                "stamp": {"tree": None, "tests": "t", "config": "c",
                          "environment": "e", "command": "pytest", "commit": None},
                "coverage": {"smpkg/mod.py": {"executed": [9, 26, 27, 28, 29]}},
                "tests": []}
    from mathema.scores.run_evidence import RunEvidence
    e = measured(project, evidence=evidence)
    assert e.identity.evidence == RunEvidence.from_dict(evidence).digest()
    assert e.scores["coverage"].state == "measured"
    assert e.functions["smpkg.mod.bare"].scores["coverage"].value == 1.0


def test_run_evidence_of_another_tree_is_not_read_as_coverage(project):
    evidence = {"schema": "run-evidence/1",
                "stamp": {"tree": "sha256:another", "tests": "t", "config": "c",
                          "environment": "e", "command": "pytest", "commit": None},
                "coverage": {"smpkg/mod.py": {"executed": [26, 27, 28, 29]}},
                "tests": []}
    m = measured(project, evidence=evidence)
    bare = m.functions["smpkg.mod.bare"].scores["coverage"]
    assert bare.state == "not measured"
    assert "another tree" in bare.reason
