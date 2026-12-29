# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The run evidence, schema `run-evidence/1`: one document per test run
    of a project, written by whatever ran the tests and read by core as
    evidence. It holds the run's `stamp` (the tree, tests, config,
    environment and command it ran, and the commit when there was one),
    the lines the run executed per source file (`coverage`, paths
    relative to the project root), and the test ledger's rows (`tests`).

Notes:
    Fields the schema has beyond these (`reached`, `calls`) are kept as
    they are read and not interpreted here. Reading a document checks
    the schema's rules and raises `RunEvidenceError` on the first one
    it breaks.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .measurement import frozen, thawed

SCHEMA = "run-evidence/1"  # :draft
STAMP_FIELDS = ("tree", "tests", "config", "environment", "command", "commit")


class RunEvidenceError(ValueError):
    """A run-evidence document that breaks a rule of its schema."""


def _need(doc: Any, kind: type, what: str) -> Any:
    """Intent:
        `doc` when it is a `kind`, else a `RunEvidenceError` naming `what`.
    """
    if not isinstance(doc, kind):
        raise RunEvidenceError(f"{what} must be a {kind.__name__}, not {doc!r}")
    return doc


@dataclass(frozen=True)
class Stamp:
    """Intent:
        What a run ran: digests of the source `tree`, the `tests`, the
        `config` and the `environment`, the `command`, and the `commit`
        (None when the tree was not a clean commit). A field the
        document leaves out is None.
    """
    tree: str | None = None
    tests: str | None = None
    config: str | None = None
    environment: str | None = None
    command: str | None = None
    commit: str | None = None

    def to_dict(self) -> dict:
        """The stamp as the document states it."""
        return {name: getattr(self, name) for name in STAMP_FIELDS}

    @classmethod
    def from_dict(cls, doc: Any) -> Stamp:
        """The stamp stated by `doc`."""
        doc = _need(doc, dict, "stamp")
        for name in STAMP_FIELDS:
            if doc.get(name) is not None:
                _need(doc[name], str, f"stamp {name}")
        return cls(**{name: doc.get(name) for name in STAMP_FIELDS})


@dataclass(frozen=True)
class RunEvidence:
    """Intent:
        One run's evidence: its `stamp`, the lines it executed per
        source file (`coverage`, a relative path to a set of lines), its
        ledger rows (`tests`), and every other field of the document as
        read (`rest`).
    """
    stamp: Stamp
    coverage: Mapping[str, frozenset[int]]
    tests: tuple[Mapping[str, Any], ...] = ()
    rest: Mapping[str, Any] = field(default_factory=dict)

    def executed(self, root: str) -> dict[str, set[int]]:
        """The executed lines keyed by absolute path under `root`, the
        shape `inventory.read_test_coverage` gives."""
        return {os.path.abspath(os.path.join(root, path)): set(lines)
                for path, lines in self.coverage.items()}

    def to_dict(self) -> dict:
        """The evidence as its JSON document, schema `run-evidence/1`."""
        return {"schema": SCHEMA, **thawed(self.rest),
                "stamp": self.stamp.to_dict(),
                "coverage": {p: {"executed": sorted(lines)}
                             for p, lines in sorted(self.coverage.items())},
                "tests": [thawed(t) for t in self.tests]}

    def digest(self) -> str:
        """`sha256:<hex>` over the document's canonical JSON text."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()

    @classmethod
    def from_dict(cls, doc: Any) -> RunEvidence:
        """The evidence stated by the document `doc`."""
        doc = _need(doc, dict, "run evidence")
        if doc.get("schema") != SCHEMA:
            raise RunEvidenceError(
                f"the document's schema is {doc.get('schema')!r}, not {SCHEMA}")
        coverage = {}
        for path, info in _need(doc.get("coverage") or {}, dict, "coverage").items():
            lines = _need(_need(info, dict, f"coverage of {path}").get("executed"),
                          list, f"executed lines of {path}")
            if not all(isinstance(n, int) and not isinstance(n, bool) for n in lines):
                raise RunEvidenceError(f"executed lines of {path} must be whole numbers")
            coverage[str(path)] = frozenset(lines)
        tests = tuple(frozen(_need(t, dict, "test row"))
                      for t in _need(doc.get("tests") or [], list, "tests"))
        rest = {k: frozen(v) for k, v in doc.items()
                if k not in ("schema", "stamp", "coverage", "tests")}
        return cls(Stamp.from_dict(doc.get("stamp") or {}), coverage, tests, rest)
