# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Coverage is the share of a function's statement lines reached by a
test, a probe or a proof, as a union; probe and proof lines count only
where a claim was checked. With a coverage report the share is
measured. With none, the lines claims reached alone give a lower bound,
`at least N%`, and where they reach nothing, or round to nothing, the
score is not measured and says the command that makes the report. A
share of 100 from claims alone stands as measured. The codebase figure
is the ratio of covered lines to statement lines over every function,
the arithmetic the implementation badge uses."""
from __future__ import annotations

import pytest

from mathema.scores import coverage
from mathema.scores.coverage import Lines, codebase_coverage, function_coverage

COMMAND = "python -m coverage run -m pytest; python -m coverage json"


def lines(statements, tests=(), claims=()) -> Lines:
    return Lines(frozenset(statements), frozenset(tests), frozenset(claims))


def test_a_line_reached_by_a_test_or_by_a_claim_counts_once():
    got = lines(range(1, 11), tests={1, 2, 3}, claims={3, 4, 99})
    assert got.covered == frozenset({1, 2, 3, 4})
    s = function_coverage(got, report=True, command=COMMAND)
    assert (s.state, s.value, s.covered, s.statements) == ("measured", 0.4, 4, 10)
    assert s.reason is None


def test_with_a_report_a_function_nothing_reached_is_measured_at_zero():
    s = function_coverage(lines({1, 2}), report=True, command=COMMAND)
    assert (s.state, s.value) == ("measured", 0.0)


def test_with_no_report_claims_alone_give_a_lower_bound_naming_the_command():
    s = function_coverage(lines(range(1, 5), claims={1}), report=False, command=COMMAND)
    assert (s.state, s.value) == ("at least", 0.25)
    assert "at least 25%" in s.reason and COMMAND in s.reason
    assert s.score().to_dict() == {"value": 0.25, "state": "at least", "reason": s.reason}


def test_with_no_report_nothing_reached_is_not_measured_with_the_command():
    s = function_coverage(lines({1, 2, 3}), report=False, command=COMMAND)
    assert (s.state, s.value) == ("not measured", None)
    assert COMMAND in s.reason
    assert s.score().to_dict() == {"value": None, "state": "not measured",
                                   "reason": s.reason}


def test_a_share_that_rounds_to_nothing_is_not_measured_without_a_report():
    s = function_coverage(lines(range(1, 301), claims={1}), report=False, command=COMMAND)
    assert s.state == "not measured"


def test_claims_reaching_every_line_stand_as_measured_without_a_report():
    s = function_coverage(lines({1, 2}, claims={1, 2}), report=False, command=COMMAND)
    assert (s.state, s.value, s.reason) == ("measured", 1.0, None)


def test_no_command_known_still_says_which_report_is_missing():
    s = function_coverage(lines({1}), report=False, command=None)
    assert s.state == "not measured"
    assert "coverage.json" in s.reason


def test_a_function_with_no_statement_line_is_not_measured():
    s = function_coverage(lines(()), report=True, command=COMMAND)
    assert (s.state, s.value) == ("not measured", None)
    assert s.reason


def test_the_codebase_figure_is_covered_lines_over_statement_lines():
    rows = [lines(range(1, 4), tests={1, 2, 3}),
            lines(range(10, 13), tests={10, 12}),
            lines(range(20, 23))]
    s = codebase_coverage(rows, report=True, command=COMMAND)
    assert (s.covered, s.statements) == (5, 9)
    assert s.value == pytest.approx(5 / 9)
    assert s.percent == round(100 * 5 / 9) == 56


def test_the_codebase_figure_follows_the_same_states_without_a_report():
    rows = [lines(range(1, 5), claims={1, 2}), lines(range(10, 14))]
    s = codebase_coverage(rows, report=False, command=COMMAND)
    assert (s.state, s.covered, s.statements) == ("at least", 2, 8)
    nothing = codebase_coverage([lines({1, 2})], report=False, command=COMMAND)
    assert nothing.state == "not measured" and COMMAND in nothing.reason
    empty = codebase_coverage([], report=True, command=COMMAND)
    assert empty.state == "not measured"


def test_the_codebase_figure_matches_the_implementation_badge_arithmetic(tmp_path,
                                                                        monkeypatch):
    import json
    import sys
    import textwrap

    from mathema.badges import repo_badges
    (tmp_path / "covsame.py").write_text(textwrap.dedent('''
        def first(x: float) -> float:
            y = x + 1.0
            return y


        def second(x: float) -> float:
            if x > 0:
                return x
            return -x
        '''))
    (tmp_path / "coverage.json").write_text(json.dumps(
        {"files": {"covsame.py": {"executed_lines": [3, 4, 8, 9]}}}))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "covsame", raising=False)
    badge = repo_badges(["covsame"], root=str(tmp_path), cache=False)
    from covsame import first, second
    from mathema.inventory import coverage_freshness, read_test_coverage
    data, fresh = read_test_coverage(str(tmp_path)), coverage_freshness(str(tmp_path))
    rows = [coverage.lines_of(fn, root=str(tmp_path), coverage_data=data,
                              freshness=fresh, declared={}, verified={})[0]
            for fn in (first, second)]
    s = codebase_coverage(rows, report=True, command=COMMAND)
    assert s.percent == badge.implementation
    for fn, row in zip((first, second), rows):
        mine = function_coverage(row, report=True, command=COMMAND)
        assert mine.percent == badge.per_function[f"covsame.{fn.__name__}"]["implementation"]


def test_the_codebase_ratio_is_the_sum_of_the_rows():
    rows = [lines(range(1, 8), tests={1, 2}, claims={2, 3, 4}),
            lines(range(30, 41), tests={30}),
            lines(range(50, 53), claims={50, 51, 52})]
    covered = sum(len(r.covered) for r in rows)
    statements = sum(len(r.statements) for r in rows)
    s = codebase_coverage(rows, report=True, command=COMMAND)
    assert s.percent == round(100 * covered / statements)


def test_the_score_carries_a_definition_version():
    assert coverage.DEFINITION == "implementation@0.6.6.1"
