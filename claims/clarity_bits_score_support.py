# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions the claims about scoring in bits
(`mathema.scores.clarity.score`) are stated over. Each takes numbers a
claim can draw, poses a small function, supplies its evidence, and
returns a figure a claim can compare."""
from __future__ import annotations

from mathema.scores.clarity.measure import (
    declaration_likelihood, draws_indicator,
)
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.score import (
    FunctionScore, pool, score_posed,
)
from mathema.scores.clarity.types import (
    DECLARATION, DRAWS, Evidence, Figure,
)


def _constant() -> float:
    return 0.0


def _add(a, b):
    return a + b


def _count(n: int, least: int) -> int:
    if n != n or n < least or n != int(n):
        raise ValueError(f"n is a whole number no less than {least}")
    return int(n)


def clarity_after_draws(n: int) -> float:
    """Clarity of a function of no parameters after n passing draws on
    whether its result is accurate, and nothing else known."""
    n = _count(n, 0)
    posed = pose(_constant)
    g = posed.group_of("execution.accurate")
    s = score_posed(posed, [Evidence(g.id, DRAWS, draws_indicator(
        g, [("stable",)]), n=n, property_id="stable")])
    return s.clarity if s.clarity is not None else 0.0


def declared_result_settled() -> float:
    """Bits settled by declaring the result of a function of no
    parameters a number."""
    posed = pose(_constant)
    g = posed.group_of("mapping.result_likeness")
    return score_posed(posed, [Evidence(
        g.id, DECLARATION, declaration_likelihood(g, ("number",)))]).settled


def aspect_gap(n: int) -> float:
    """How far the summed aspect figures of `a + b` stand from the
    function's figure, in posed plus open bits, with n passing draws on
    the direction in a under a declared number likeness of a."""
    n = _count(n, 0)
    posed = pose(_add)
    likeness = posed.group_of("domain.likeness[a]")
    g = posed.group_of("character.direction[a]", {likeness.id: "number"})
    at = g.question_ids.index("character.direction[a]")
    ev = [Evidence(likeness.id, DECLARATION,
                   declaration_likelihood(likeness, ("number",))),
          Evidence(g.id, DRAWS, tuple(1.0 if t[at] in ("up", "both")
                                      else 0.0 for t in g.allowed),
                   n=n, property_id="up")]
    s = score_posed(posed, ev)
    posed_sum = sum(f.posed for _, f in s.aspects)
    open_sum = sum(f.open for _, f in s.aspects)
    return abs(posed_sum - s.posed) + abs(open_sum - s.open)


def _of(clarity: float, posed: float) -> FunctionScore:
    if not 0.0 <= clarity <= 1.0:
        raise ValueError("a clarity lies in [0, 1]")
    if not posed > 0.0 or posed == float("inf"):
        raise ValueError("a function poses a finite positive number of bits")
    return FunctionScore("f", "draft-1", Figure(posed, posed * (1 - clarity)),
                         (), (), (), ())


def pooled_clarity(a: float, p: float, b: float, q: float) -> float:
    """Pooled clarity of two functions, one of clarity a posing p bits,
    the other of clarity b posing q bits."""
    c = pool([_of(a, p), _of(b, q)]).clarity
    if c is None:
        raise ValueError("nothing posed")
    return c
