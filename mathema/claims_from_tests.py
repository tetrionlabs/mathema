# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Claims read from a project's own tests, and the staged claims they become.

A test's assertion about a pure function, on inputs a claim can state, is
read as a claim about that function (`assert f(100.0, 0.25) == 75.0`
reads as `f(100.0, 0.25) == 75.0`). mathema then decides the claim by its
own routes: the test was the claim's origin, not its evidence. A claim that
holds is written to `claims/staged.claims.yaml` as a staged claim, which
counts towards clarity at once and must be adopted by a person with
`mathema accept --staged` before its window of commits runs out. A claim
that is falsified is never written; it is reported as a finding with its
witness.

Reading never runs a test. An assertion that cannot be read as a claim is
reported as a refusal naming the test, the line and the reason.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class InferredClaim:
    """One claim read from one or more test assertions.

    `key` is the function's dotted path, `name` the claim's name
    (`test_<testfunc>_<k>`, with `_r<j>` for a parametrize row), `law` the
    claim sentence, and `inferred_from` the assertions it was read from as
    `path::test:line`, in file order. Two assertions that read as the same
    sentence about the same function give one claim listing both.
    """

    key: str
    name: str
    law: str
    inferred_from: tuple[str, ...]


@dataclass(frozen=True)
class Refusal:
    """An assertion that was not read as a claim: `nodeid`, `line`, `reason`."""

    nodeid: str
    line: int
    reason: str


@dataclass(frozen=True)
class Reading:
    """Everything read from a set of test files: the claims and the refusals."""

    claims: tuple[InferredClaim, ...]
    refusals: tuple[Refusal, ...]


@dataclass(frozen=True)
class Finding:
    """An inferred claim mathema falsified: the claim, the witness that
    falsifies it, and the command that accepts it if the test is right."""

    claim: InferredClaim
    witness: str
    accept_command: str


@dataclass(frozen=True)
class Staging:
    """The result of staging a reading: the claims written to the staged
    file, the findings, and the file's path."""

    staged: tuple[InferredClaim, ...]
    findings: tuple[Finding, ...]
    path: str


def read_tests(paths: Iterable[str | os.PathLike[str]], *, root: str = ".") -> Reading:
    """Read the claims the tests under `paths` state about functions under `root`.

    Intent:
        Parse each test file, read every assertion of a supported shape as a
        claim about the function it calls, and report every other assertion
        as a refusal. Runs no test and imports no test module.
    """
    from ._test_reader import read
    return read(paths, root)


def stage(reading: Reading, *, root: str = ".") -> Staging:
    """Decide each claim in `reading` and write the ones that hold as staged claims.

    Intent:
        Check each claim by mathema's routes without writing a record;
        write the claims that hold to `claims/staged.claims.yaml` under
        `root`, each with `inferred_from` and `staged_at` (commit and date);
        return the falsified ones as findings. Claims already staged are
        replaced when their test changed and reported when it is gone.
    """
    raise NotImplementedError
