# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions the claims about the bits measure of clarity
(`mathema.scores.clarity.measure`) are stated over. Each takes numbers
or lists of numbers a claim can draw, builds the groups, evidence and
regions the measure reads, and returns a figure a claim can compare.

A list `xs` of likelihoods is one piece of evidence over a group of
`len(xs)` answers; `xs, ys` are two pieces over the same group, so
of the same length."""
from __future__ import annotations

import math

from mathema.scores.clarity import measure as M
from mathema.scores.clarity.types import (
    DECLARATION, DRAWS, PROOF, Evidence, Figure, Group, Region,
)

_TWO = Group("holds", ("holds",), (("holds",), ("fails",)))


def _group(size: int) -> Group:
    if size < 1:
        raise ValueError("a group has at least one answer")
    return Group("g", ("q",), tuple((str(i),) for i in range(size)))


def posed_of(xs: list[float]) -> float:
    """log2 of the number of answers `xs` is a likelihood over."""
    if not xs:
        raise ValueError("xs is empty")
    return math.log2(len(xs))


def settled_from_one(xs: list[float]) -> float:
    """Settled bits of a group of len(xs) answers after one piece of
    evidence with likelihood xs."""
    if not xs:
        raise ValueError("xs is empty")
    g = _group(len(xs))
    return M.settled_bits(g, [Evidence("g", PROOF, tuple(xs))])


def posed_of_two(xs: list[float], ys: list[float]) -> float:
    """log2 of the common length of xs and ys."""
    if not xs:
        raise ValueError("xs is empty")
    if not ys:
        raise ValueError("ys is empty")
    if len(xs) != len(ys):
        raise ValueError("xs and ys differ in length")
    return math.log2(len(xs))


def settled_from_two(xs: list[float], ys: list[float]) -> float:
    """Settled bits after two pieces of evidence, xs and ys, over a
    group of len(xs) answers."""
    if not xs:
        raise ValueError("xs is empty")
    if not ys:
        raise ValueError("ys is empty")
    if len(xs) != len(ys):
        raise ValueError("xs and ys differ in length")
    g = _group(len(xs))
    return M.settled_bits(g, [Evidence("g", PROOF, tuple(xs)),
                              Evidence("g", PROOF, tuple(ys))])


def settled_share_after_draws(n: int) -> float:
    """The share of one bit settled by n passing draws of a property
    that holds under one of two answers."""
    e = Evidence(_TWO.id, DRAWS, (1.0, 0.0), n=n)
    return M.settled_bits(_TWO, [e]) / M.posed_bits(_TWO)


def declared_likeness_share() -> float:
    """The share of log2 6 bits settled by a declaration naming one of
    six likenesses."""
    g = _group(6)
    e = Evidence("g", DECLARATION, M.declaration_likelihood(g, ("0",)))
    return M.settled_bits(g, [e]) / M.posed_bits(g)


def _three() -> Group:
    return _group(3)


def settled_declared() -> float:
    """Settled bits of three answers after a declaration naming the
    first."""
    g = _three()
    return M.settled_bits(g, [Evidence(
        "g", DECLARATION, M.declaration_likelihood(g, ("0",)))])


def settled_declared_then_draw() -> float:
    """Settled bits of three answers after a declaration naming the
    first and one draw passing a property that fails only under it."""
    g = _three()
    return M.settled_bits(g, [
        Evidence("g", DECLARATION, M.declaration_likelihood(g, ("0",))),
        Evidence("g", DRAWS, (0.0, 1.0, 1.0), n=1)])


def _children(cp: list[float], co: list[float], k: int) -> list[Figure]:
    return [Figure(cp[i], cp[i] * co[i]) for i in range(k)]


def _parent(ps: list[float], k: int) -> list[float]:
    _group(k)
    z = math.fsum(ps[:k])
    return [p / z for p in ps[:k]]


def gated_settled(ps: list[float], cp: list[float], co: list[float]) -> float:
    """Settled bits of a parent with posterior proportional to ps and,
    under answer k, a child posing cp[k] bits with a share co[k] open;
    the three lists have one entry per parent answer."""
    if not ps:
        raise ValueError("ps is empty")
    if not cp:
        raise ValueError("cp is empty")
    if not co:
        raise ValueError("co is empty")
    if not len(ps) == len(cp) == len(co):
        raise ValueError("ps, cp and co differ in length")
    k = len(ps)
    return M.gated_rollup(_parent(ps, k), _children(cp, co, k)).settled


def gated_posed(ps: list[float], cp: list[float], co: list[float]) -> float:
    """Posed bits of the same parent and children as `gated_settled`."""
    if not ps:
        raise ValueError("ps is empty")
    if not cp:
        raise ValueError("cp is empty")
    if not co:
        raise ValueError("co is empty")
    if not len(ps) == len(cp) == len(co):
        raise ValueError("ps, cp and co differ in length")
    k = len(ps)
    return M.gated_rollup(_parent(ps, k), _children(cp, co, k)).posed


def _draws_in(region: str, n: int) -> Evidence:
    return Evidence(_TWO.id, DRAWS, (1.0, 0.0), n=n, region=region)


def one_region_settled(w: float, n: int) -> float:
    """Settled bits of the two-answer group over a region of weight w
    holding n passing draws, and the remainder."""
    rs = M.with_remainder([Region("r", w)])
    return M.regional_figure(_TWO, rs, [_draws_in("r", n)]).settled


def split_region_settled(w: float, s: float, n: int) -> float:
    """The same region split into shares s and 1 - s of its weight,
    each holding the same n passing draws."""
    rs = M.with_remainder([Region("a", s * w), Region("b", (1 - s) * w)])
    return M.regional_figure(
        _TWO, rs, [_draws_in("a", n), _draws_in("b", n)]).settled


def with_dead_region_settled(w: float, n: int) -> float:
    """`one_region_settled` with a further region of weight zero holding
    a proof that the property fails."""
    rs = M.with_remainder([Region("r", w), Region("dead", 0.0)])
    proof = Evidence(_TWO.id, PROOF, (0.0, 1.0), region="dead")
    return M.regional_figure(_TWO, rs, [_draws_in("r", n), proof]).settled
