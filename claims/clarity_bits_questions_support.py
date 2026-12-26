# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions the claims about posing the question list
(`mathema.scores.clarity.questions`) are stated over. Each takes a
count a claim can draw, poses the question list for a function of that
many parameters, and returns a count or a figure a claim can compare.

A function of n parameters is built from its signature alone, so its
source is not readable and posing reads only the signature."""
from __future__ import annotations

from mathema.scores.clarity import measure as M
from mathema.scores.clarity.questions import (
    RESULTS7_IMPLICATIONS, Posed, pose, rollup,
)
from mathema.scores.clarity.types import Figure


def _count(n: int, least: int) -> int:
    if n != n or n < least or n != int(n):
        raise ValueError(f"n is a whole number no less than {least}")
    return int(n)


def _of_arity(n: int):
    n = _count(n, 0)
    names = ", ".join(f"p{i}" for i in range(n))
    ns: dict = {}
    exec(f"def g({names}):\n    return None\n", ns)
    return ns["g"]


def _uniform(p: Posed) -> Figure:
    posts = {g.parent: M.posterior(p.group(g.parent), []) for g in p.gates}
    figs = {g.id: M.group_figure(g, []) for g in p.groups}
    return rollup(p, posts, figs)


def character_tuples(n: int) -> int:
    """The number of allowed Character tuples under likeness number for the
    first parameter of a function of n parameters, n >= 1."""
    p = pose(_of_arity(_count(n, 1)))
    g = p.group_of("character.direction[p0]",
                   under={"domain.likeness[p0]": "number"})
    return g.size


def measured_profiles() -> int:
    """The number of allowed profiles of the group holding direction
    when the parameter and the result are numbers, for one parameter
    and the measured table."""
    p = pose(_of_arity(1), RESULTS7_IMPLICATIONS)
    return p.group_of("character.direction[p0]",
                      under={"domain.likeness[p0]": "number",
                             "mapping.result_likeness": "number"}).size


def uniform_settled(n: int) -> float:
    """Settled bits of a function of n parameters with no evidence."""
    return _uniform(pose(_of_arity(n))).settled


def uniform_posed(n: int) -> float:
    """Posed bits of a function of n parameters with no evidence."""
    return _uniform(pose(_of_arity(n))).posed


def parameter_step(n: int) -> float:
    """The bits a further parameter adds to a function of n parameters
    with no evidence."""
    n = _count(n, 0)
    return uniform_posed(n + 1) - uniform_posed(n)


def extra_bits_over_regions(n: int) -> float:
    """Posed bits of a function of n parameters with no evidence and
    the measured table, posed over several regions, less the same posed
    as one region."""
    g = _of_arity(n)
    many = _uniform(pose(g, RESULTS7_IMPLICATIONS, single_region=False))
    one = _uniform(pose(g, RESULTS7_IMPLICATIONS))
    return many.posed - one.posed
