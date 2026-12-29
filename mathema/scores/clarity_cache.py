# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    A per-function cache of the clarity `measure` reads from the engine:
    a function's clarity score and profile, stored in the badges cache
    directory (`_badges_cache.CACHE_DIR`, gitignored) under a digest of
    what they are computed from.

Notes:
    The digest is the badges cache's (`_badges_cache`): its environment
    digest (mathema's version and source, the interpreter, the installed
    distributions, the library claims and the project-wide files) and
    the function's reach (its source, form and module-level values, and
    those of everything it statically reaches, with each one's verified
    record and claims-file entry), extended with this layout's own
    `SCHEMA`, the clarity definition (`clarity.score.DEFINITION`), the
    reasoning version in force (`_rules.reasoning_version_in_force`) and
    the claim rows clarity reads. So an edit to one function scores that
    function and every function reaching it again, and a changed
    definition or version scores every function again. A function
    reached only at run time is not in the reach, as for the badges.

    An entry that does not read, or that is of another layout, or whose
    score or profile does not read as one, is a miss. A result is stored
    only when it came from the engine without raising and no wall-clock
    cap fired while it was computed, so a stored result does not depend
    on the machine's load.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .measurement import Clarity, MeasurementError, Score

#: the layout of an entry; a different layout is a different digest
SCHEMA = "measure-clarity@1"


def _digest(part: Any) -> str:
    """Intent:
        The SHA-256 of `part` as canonical JSON.
    """
    return hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()


def environment(root: str, library_keys) -> str:
    """Intent:
        The digest every function's entry in one measurement shares: the
        layout, the badges environment digest of `root` and
        `library_keys`, the clarity definition and the reasoning version.
    """
    from .._badges_cache import environment_digest
    from .._rules import reasoning_version_in_force
    from .clarity import score
    return _digest([SCHEMA, environment_digest(root, library_keys), score.DEFINITION,
                    reasoning_version_in_force()])


def function_digest(env: str, reach: str, rows: Sequence[Mapping] | None) -> str:
    """Intent:
        The digest one function's entry is stored under: the environment
        digest `env`, its reach digest (`_badges_cache.Reach.digest`) and
        the claim rows clarity reads.
    """
    return _digest([env, reach, list(rows or ())])


def _plain_number(value: Any) -> bool:
    """Intent:
        Whether `value` is an int or float, not a bool.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _plain_profile(profile: Clarity) -> bool:
    """Intent:
        Whether a profile's figures are all ints or floats, so its JSON
        reads back as the same values.
    """
    if not (_plain_number(profile.posed) and _plain_number(profile.settled)):
        return False
    for name, figure in profile.aspects.items():
        if not isinstance(name, str) or not isinstance(figure, Mapping):
            return False
        if set(figure) != {"posed", "settled"} or not all(
                _plain_number(v) for v in figure.values()):
            return False
    return True


def encode(score: Score, profile: Clarity | None) -> dict | None:
    """Intent:
        The entry for a function's clarity `score` and `profile`; None
        when the profile's figures would not read back as the same
        values.
    """
    if score.value is not None and not _plain_number(score.value):
        return None
    if profile is not None and not _plain_profile(profile):
        return None
    return {"schema": SCHEMA, "score": score.to_dict(),
            "clarity": None if profile is None else {
                "posed": profile.posed, "settled": profile.settled,
                "aspects": {a: dict(f) for a, f in profile.aspects.items()}}}


def decode(entry: Any) -> tuple[Score, Clarity | None] | None:
    """Intent:
        The clarity score and profile an entry holds; None when it is of
        another layout or does not read as one.
    """
    if not isinstance(entry, Mapping) or entry.get("schema") != SCHEMA:
        return None
    try:
        score = Score.from_dict(entry.get("score"))
        if score.value is not None and not _plain_number(score.value):
            return None
        doc = entry.get("clarity")
        if doc is None:
            return score, None
        if not isinstance(doc, Mapping) or not isinstance(doc.get("aspects"), Mapping):
            return None
        profile = Clarity(posed=doc.get("posed"), settled=doc.get("settled"),
                          aspects={a: dict(f) if isinstance(f, Mapping) else f
                                   for a, f in doc["aspects"].items()})
    except (MeasurementError, TypeError, ValueError, AttributeError):
        return None
    if not _plain_profile(profile):
        return None
    return score, profile


def read(root: str, digest: str) -> tuple[Score, Clarity | None] | None:
    """Intent:
        The clarity stored under `digest` in the cache of `root`, or None.
    """
    from .. import _badges_cache
    return decode(_badges_cache.read(root, digest))


def write(root: str, digest: str, score: Score, profile: Clarity | None) -> None:
    """Intent:
        Store a function's clarity under `digest` in the cache of `root`;
        a result whose figures would not read back as the same values is
        not stored.
    """
    from .. import _badges_cache
    entry = encode(score, profile)
    if entry is not None:
        _badges_cache.write(root, digest, entry)

