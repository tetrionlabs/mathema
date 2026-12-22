# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Mapping's per-region questions are posed over the returning regions
and the remainder whenever the remainder has weight, also when only one
region returns.

The remainder is the part of the accepted input whose paths the engine
did not enumerate. Its questions are posed and stay open, so a function
with one readable path and an undecided rest does not score as if the
readable path were the whole domain. A function whose one returning
region is the whole accepted domain has no remainder of weight, and
Mapping is posed once for the whole function.
"""
from __future__ import annotations

import pytest

from mathema.scores.clarity import score as S
from mathema.scores.clarity.regions import RegionRules
from mathema.scores.clarity.types import REMAINDER

#: a cap far above what the engine needs on these functions
CAP = 600

#: keeps one returning path, so the second goes to the remainder
ONE_PATH_KEPT = RegionRules(max_paths=1)


def two_paths(x: float) -> float:
    """x when positive, else zero."""
    if x > 0.0:
        return x
    return 0.0


def twice(x: float) -> float:
    """Twice x."""
    return 2.0 * x


def test_one_returning_region_and_a_weighted_remainder_pose_both():
    part, regions, why = S._partition(two_paths, ONE_PATH_KEPT, CAP)
    assert [r.id for r in regions] == ["path1", REMAINDER]
    assert dict((r.id, r.weight) for r in regions)[REMAINDER] == pytest.approx(0.5)
    assert why.startswith("Mapping posed over 1 region and the remainder")


@pytest.mark.filterwarnings("ignore::Warning")
def test_the_remainder_beside_one_region_is_posed_and_left_open():
    scored = S.score_function(two_paths, ONE_PATH_KEPT, check_seconds=CAP)
    assert [r.id for r in scored.regions] == ["path1", REMAINDER]
    regional = [g for g in scored.groups if g.regional]
    assert regional
    for g in regional:
        assert g.figure.settled <= 0.5 * g.figure.posed + 1e-9
        assert not any(e.region == REMAINDER for e in g.evidence)


def test_one_region_that_is_the_whole_accepted_domain_poses_mapping_once():
    part, regions, why = S._partition(twice, RegionRules(), CAP)
    returning = [r for r in part.regions if r.id != REMAINDER]
    assert len(returning) == 1
    assert dict((r.id, r.weight) for r in part.regions)[REMAINDER] == 0.0
    assert regions == ()
    assert why == "Mapping posed for the whole function: one returning region"


@pytest.mark.filterwarnings("ignore::Warning")
def test_a_function_whose_one_region_is_the_whole_domain_scores_as_posed_once():
    scored = S.score_function(twice, check_seconds=CAP)
    assert scored.regions == ()
    assert not any(g.regional for g in scored.groups)
