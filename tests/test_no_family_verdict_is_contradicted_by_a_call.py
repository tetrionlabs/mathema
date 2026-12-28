# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Every case of every verdict family, checked on this tree and judged
against what calling the function does: no `proven` verdict is
contradicted by a call, no `falsified` verdict's witness passes when
called, and no row shows a value the function wrote.

A case whose rule this tree lacks is skipped, with the rule named. When
an expectations document is named (`MATHEMA_FAMILY_EXPECTED`), a verdict
that says less than the one expected is reported as a warning, not a
failure; with none, nothing is compared. The comparison itself is
checked below on a small document built in the test."""
import json
import os
import warnings

import pytest

from mathema._devtools import verdict_families as V

CASES = V.cases_of(V.FAMILIES)
EXPECTED = V.read_expected(V.expected_path(None, os.environ))


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_no_family_verdict_is_contradicted_by_a_call(case, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(V.REPO_ROOT))
    outcome = V.check_case(case)
    if outcome.verdict == V.NOT_RUN:
        pytest.skip(f"{case.name}: {outcome.skipped_for}")
    found = V.judge(case, outcome, V.ground_truth(case, V._witness_points(case, [outcome])))
    for line in V.expectation_lines([found], EXPECTED):
        warnings.warn(line)
    assert found.status not in (V.CONTRADICTED, V.MARKER_SHOWN, V.CRASH), f"{case.name}: {found.reason}"


def test_every_case_says_what_it_shows():
    assert [c.name for c in CASES if not c.shows] == []


def _judgement(case, verdict, status):
    return V.Judgement(case, "toy", verdict, None, status, "", None, "")


# One expectation of each status: a verdict that agreed with calls, one
# that was undecided, and one a call contradicted.
EXPECTATIONS = {
    "toy.agreed": {"verdict": "proven", "status": V.AGREES, "issue": None},
    "toy.undecided": {"verdict": "holds", "status": V.UNDECIDED, "issue": None},
    "toy.contradicted": {"verdict": "proven", "status": V.CONTRADICTED, "issue": None},
}


def test_an_agreeing_expectation_is_fallen_short_of_by_a_weaker_verdict():
    assert V.short_of_expected(_judgement("toy.agreed", "holds", V.UNDECIDED), EXPECTATIONS)
    assert V.short_of_expected(_judgement("toy.agreed", "falsified", V.CONTRADICTED), EXPECTATIONS)
    assert not V.short_of_expected(_judgement("toy.agreed", "proven", V.AGREES), EXPECTATIONS)


def test_an_undecided_or_contradicted_expectation_is_never_fallen_short_of():
    for name in ("toy.undecided", "toy.contradicted"):
        for verdict, status in (("unknown", V.UNDECIDED), ("proven", V.CONTRADICTED),
                                ("falsified", V.AGREES)):
            assert not V.short_of_expected(_judgement(name, verdict, status), EXPECTATIONS)


def test_a_case_without_an_expectation_is_not_compared():
    assert not V.short_of_expected(_judgement("toy.unrecorded", "unknown", V.UNDECIDED), EXPECTATIONS)
    assert V.expectation_lines([_judgement("toy.agreed", "holds", V.UNDECIDED)], {}) == []


def test_only_the_judgements_short_of_expectation_are_listed():
    found = [_judgement("toy.agreed", "unknown", V.UNDECIDED),
             _judgement("toy.undecided", "unknown", V.UNDECIDED),
             _judgement("toy.contradicted", "proven", V.CONTRADICTED)]
    lines = V.expectation_lines(found, EXPECTATIONS)
    assert len(lines) == 1 and "toy.agreed" in lines[0]


def test_the_expectations_document_is_the_path_given_else_the_environment(tmp_path):
    given, named = tmp_path / "given.json", tmp_path / "named.json"
    environ = {V.EXPECTED_ENV: str(named)}
    assert V.expected_path(str(given), environ) == given
    assert V.expected_path(None, environ) == named
    assert V.expected_path(None, {}) is None


def test_an_expectations_document_reads_back_as_written(tmp_path):
    path = tmp_path / "expected.json"
    path.write_text(json.dumps(EXPECTATIONS))
    assert V.read_expected(path) == EXPECTATIONS
    assert V.read_expected(None) == {}
