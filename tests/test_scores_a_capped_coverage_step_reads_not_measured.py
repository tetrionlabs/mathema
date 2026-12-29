# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function whose coverage step stopped at its wall-clock cap reads
its coverage as not measured, with a coverage report or without one,
and the codebase coverage pools only the other functions and counts
the capped one among those it left out.
"""
from __future__ import annotations

import json

import pytest
from mathema.scores import coverage as _coverage
from mathema.scores import measure
from mathema.scores.coverage import Lines
from mathema.scores.measurement import Score

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

CAPPED = Score(None, "not measured", "the coverage step stopped at the wall-clock cap")


def _project(root, report: bool):
    """`cpkg.a.f`, one statement line, and `cpkg.d.k`, two, whose
    second line no test reached."""
    (root / "cpkg").mkdir(parents=True)
    (root / "cpkg" / "__init__.py").write_text("")
    (root / "cpkg" / "a.py").write_text(
        'def f(x: float) -> float:\n    """Add one."""\n    return x + 1\n')
    (root / "cpkg" / "d.py").write_text(
        'def k(x: float) -> float:\n    """Two steps."""\n    y = x + 1\n'
        '    return y * 2\n')
    if report:
        (root / "coverage.json").write_text(json.dumps({"files": {
            "cpkg/a.py": {"executed_lines": [1, 2, 3]},
            "cpkg/d.py": {"executed_lines": [1, 2, 3]}}}))
    return root


@pytest.fixture
def k_capped(monkeypatch):
    real = _coverage.lines_of

    def lines_of(fn, **kwargs):
        lines, capped = real(fn, **kwargs)
        if fn.__name__ == "k":
            return Lines(lines.statements, lines.tests), True
        return lines, capped
    monkeypatch.setattr(_coverage, "lines_of", lines_of)


def _measured(root):
    return measure.measure(str(root), targets=["cpkg"], ignore_current=True,
                           cache=False)


def test_a_capped_step_with_a_report_reads_not_measured(k_capped, tmp_path):
    m = _measured(_project(tmp_path / "p", report=True))
    assert m.functions["cpkg.d.k"].scores["coverage"] == CAPPED
    assert m.functions["cpkg.a.f"].scores["coverage"] == Score(1.0, "measured")
    assert m.scores["coverage"] == Score(
        1.0, "measured", "measured over 1 of 2 functions; 1 capped")


def test_a_capped_step_without_a_report_is_not_pooled(k_capped, tmp_path):
    m = _measured(_project(tmp_path / "p", report=False))
    assert m.functions["cpkg.d.k"].scores["coverage"] == CAPPED
    alone = m.functions["cpkg.a.f"].scores["coverage"]
    codebase = m.scores["coverage"]
    assert (codebase.state, codebase.value) == (alone.state, alone.value)
    assert codebase.reason == (f"{alone.reason}; " if alone.reason else "") \
        + "measured over 1 of 2 functions; 1 capped"

