# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The coverage score: the share of a function's statement lines
    reached by a test, a probe or a proof, as a union. Test lines come
    from a coverage report (or run evidence) that still describes the
    function's file; probe and proof lines count only where a claim
    included for the function was checked (`impl_coverage`).

Notes:
    A score is in one of three states:

    - `measured`: there is a coverage report, or claims alone reach
      every statement line; the value is covered over statement lines.
    - `at least`: there is no report and claims reach some lines; the
      value is a lower bound and the reason names the command that
      makes the report.
    - `not measured`: there is no report and claims reach nothing, or
      a share that rounds to 0%; or the function has no statement line
      to read; the reason says which and names the command.

    The codebase figure is covered lines over statement lines summed
    over every function, read by the same three states.

    `function_coverage` and `codebase_coverage` are pure. `lines_of` is
    the one function here that reads a function's source and runs its
    included claims.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .measurement import Score

#: the definition the score is computed under, tagged with the release
#: that last changed it
DEFINITION = "coverage@0.6.6.5"

MEASURED = "measured"
AT_LEAST = "at least"
NOT_MEASURED = "not measured"

NO_REPORT = "no coverage report (coverage.json or .coverage)"  # :draft


@dataclass(frozen=True)
class Lines:
    """Intent:
        A function's `statements` (absolute file lines), the lines a
        test run executed (`tests`, from a report that still describes
        the file), and the lines a checked claim reached (`claims`, by
        a probe or a proof).
    """
    statements: frozenset[int]
    tests: frozenset[int] = frozenset()
    claims: frozenset[int] = frozenset()

    @property
    def covered(self) -> frozenset[int]:
        """The statement lines a test or a claim reached."""
        return (self.tests | self.claims) & self.statements


@dataclass(frozen=True)
class Coverage:
    """Intent:
        A coverage reading: its `state`, its `value` (covered over
        statement lines; None when not measured), the line counts it
        rests on, and the `reason` for a state other than measured.
    """
    state: str
    value: float | None
    covered: int
    statements: int
    reason: str | None = None

    @property
    def percent(self) -> int | None:
        """The value as a whole percentage, as the implementation badge
        rounds it; None when not measured."""
        return None if self.value is None else round(100 * self.value)

    def score(self) -> Score:
        """The reading as a measurement's score."""
        return Score(self.value, self.state, self.reason)


def _no_report(command: str | None, missing: str | None) -> str:
    """Intent:
        The words for a missing report (`missing` when given), with the
        command that makes one when it is known.
    """
    return (missing or NO_REPORT) + (f": run `{command}`" if command else "")


def _read(covered: int, statements: int, report: bool, command: str | None,
          missing: str | None, nothing: str) -> Coverage:
    """Intent:
        `covered` of `statements` lines read by the states of the
        module notes; `missing` names what is missing when there is no
        report, `nothing` is the reason when there is no line.
    """
    if not statements:
        return Coverage(NOT_MEASURED, None, 0, 0, nothing)
    share = covered / statements
    if report:
        return Coverage(MEASURED, share, covered, statements)
    pct = round(100 * share)
    if pct == 0:
        return Coverage(NOT_MEASURED, None, covered, statements,
                        f"{_no_report(command, missing)}; claims reach no statement")
    if pct < 100:
        return Coverage(AT_LEAST, share, covered, statements,
                        f"at least {pct}% from claims alone; {_no_report(command, missing)}")
    return Coverage(MEASURED, share, covered, statements)


def function_coverage(lines: Lines, *, report: bool, command: str | None,
                      missing: str | None = None) -> Coverage:
    """Intent:
        One function's coverage from its `lines`; `report` says whether
        a coverage report (or run evidence) was read, `command` is the
        command that makes one (None when none is known), and `missing`
        says what is missing in place of "no coverage report" when given.
    """
    return _read(len(lines.covered), len(lines.statements), report, command,
                 missing, "the function has no statement line to read")


def codebase_coverage(rows: Iterable[Lines], *, report: bool, command: str | None,
                      missing: str | None = None) -> Coverage:
    """Intent:
        The codebase's coverage: covered lines over statement lines,
        summed over `rows`, read as `function_coverage` reads one.
    """
    covered = statements = 0
    for row in rows:
        covered += len(row.covered)
        statements += len(row.statements)
    return _read(covered, statements, report, command, missing,
                 "no function has a statement line to read")


def lines_of(fn, *, root: str, coverage_data: dict | None, freshness,
             declared: dict, verified: dict) -> tuple[Lines, bool]:
    """Intent:
        `(lines, capped)` for the function `fn`: its statement lines,
        the lines `coverage_data` (absolute path to executed lines)
        executed when `freshness` (`inventory.ReportFreshness`) says the
        report still describes its file, and the lines its included
        claims reached when checked (`impl_coverage.function_coverage`,
        run under the badges step cap). A function the fresh test lines
        already cover in full is not checked. `capped` is True when the
        cap stopped the check; its claim lines are then empty.
        `declared` and `verified` are the stores already loaded.
    """
    from .. import _timeout
    from ..impl_coverage import _external_lines, _line_range, _statement_lines
    from ..impl_coverage import function_coverage as traced
    statements = frozenset(_statement_lines(fn))
    rng = _line_range(fn)
    fresh = rng is not None and not freshness.is_stale(rng[0])
    tests = frozenset(_external_lines(fn, coverage_data) & statements) if fresh \
        else frozenset()
    if statements and fresh and statements <= tests:
        return Lines(statements, tests), False
    try:
        fc = _timeout._with_timeout(
            lambda: traced(fn, root=root, coverage_data=coverage_data,
                           freshness=freshness, declared_store=declared,
                           verified_store=verified),
            _timeout.BADGES_STEP_TIMEOUT_SECONDS)
    except TimeoutError:
        return Lines(statements, tests), True
    claims = frozenset().union(*(set(v) for k, v in fc.by_source.items()
                                 if k in ("probe", "derive")))
    return Lines(frozenset(fc.statements), tests, claims & frozenset(fc.statements)), False
