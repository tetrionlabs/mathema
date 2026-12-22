# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Measurements built by hand for the compare tests: a function row, a
claim, and a whole measurement with every score measured and every
input's definition at version 1 unless a test says otherwise."""
from __future__ import annotations

from mathema.scores.measurement import (
    Claim,
    Clarity,
    ConstantDependency,
    FunctionDependency,
    FunctionRow,
    Identity,
    Measurement,
    Population,
    Score,
    Settings,
    Transition,
)

DEFINITIONS = {"coverage": "1", "intent": "1", "clarity": "1"}

SCORES = {"coverage": 0.6, "intent": 0.5, "clarity": 0.25, "overall": 0.2}


def claim(name: str, meaning: str, *, verdict: str | None = None,
          refutation: str | None = None, transitions=(), statement: str = "",
          route: str = "derive", n: int | None = None) -> Claim:
    """A claim whose gate meaning is `meaning`, its verdict the meaning
    itself unless given."""
    return Claim(name=name, statement=statement or f"{name} statement",
                 verdict=verdict or meaning, route=route, n=n, meaning=meaning,
                 refutation=refutation, transitions=tuple(transitions))


def regressed(frm: str, to: str, action: str = "fail") -> Transition:
    """An open regression from `frm` to `to` with the lenient `action`."""
    return Transition(kind="regressed", frm=frm, to=to, cause="code", action=action)


def calls(key: str, form: str) -> FunctionDependency:
    """A dependency on the function `key` with the form `form`."""
    return FunctionDependency(key=key, form=form)


def reads(name: str, value) -> ConstantDependency:
    """A dependency on the module constant `name` holding `value`."""
    return ConstantDependency(name=name, value=value)


def retired(section: str, name: str, *, accepted: bool = True):
    """A row of the retirement section `section` for the claim `name`,
    moved there by an acceptance unless `accepted` is False."""
    from mathema.scores.measurement import Retirement
    return Retirement(section=section, name=name, accepted=accepted)


def row(form: str, *, depends=(), state: str = "current", why=(), reason=None,
        claims=(), clarity: float | None = 0.5,
        clarity_state: str = "measured", retirements=(),
        verify_failed: str | None = None) -> FunctionRow:
    """A function row whose per-function clarity is `clarity`, with the
    error verify hit on it in the measurement's own run when
    `verify_failed` is given."""
    extra = {"retired": tuple(retirements)} if retirements else {}
    if verify_failed is not None:
        extra["verify_failed"] = verify_failed
    scores = {"clarity": Score(clarity if clarity_state == "measured" else None,
                               clarity_state,
                               None if clarity_state == "measured" else "stopped at the cap")}
    return FunctionRow(form=form, sig="(x)", depends=tuple(depends), state=state,
                       why=tuple(why), reason=reason, claims=tuple(claims),
                       scores=scores,
                       clarity=Clarity(posed=10.0, settled=10.0 * (clarity or 0.0),
                                       aspects={}), **extra)


def measurement(functions: dict, *, tree: str = "tree-base", commit: str | None = None,
                definitions: dict | None = None, settings: dict | None = None,
                scores: dict | None = None) -> Measurement:
    """A measurement of `functions` (key to row) with every score measured
    at the values in `scores` (a value of None reads not measured)."""
    values = {**SCORES, **(scores or {})}
    made = {name: (Score(v, "measured") if v is not None
                   else Score(None, "not measured", "no run evidence"))
            for name, v in values.items()}
    return Measurement(
        identity=Identity(root="calc", commit=commit, tree=tree, mathema="0.6.6.5",
                          definitions={**DEFINITIONS, **(definitions or {})},
                          settings=settings or {"intent": Settings()},
                          evidence=None),
        population=Population(rule="own packages", count=len(functions), excluded={}),
        scores=made,
        functions=dict(functions))
