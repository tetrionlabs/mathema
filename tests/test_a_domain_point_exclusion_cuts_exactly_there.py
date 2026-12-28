# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A point a domain excludes is cut out exactly: the pieces derive
proves on each side of it are open there and nowhere else, an excluded
end of the interval is open, and the excluded point itself is never
checked. Only a domain of one real interval minus points is split this
way; a union of intervals is not."""
import pytest

from mathema.claims import check_conjectures, claim


def recip(x):
    return 1.0 / (x - 2.0)


def pole3_stat1(x):
    return (x - 1.0) ** 2 / (x - 3.0)


def _derive(fn, statement):
    (p,) = check_conjectures(fn, [claim(statement, route="derive")])
    return p


def test_a_union_of_intervals_is_not_split_as_one_interval():
    # 1/(x - 2) = -1/2 at x = 0
    p = _derive(recip, "for x in [3, 6] | [0, 1], x != 4, f(x) > 0")
    assert p.verdict != "proven", (p.verdict, p.sketch)


@pytest.mark.parametrize("excluded, kept", [
    # 1/(x - 2) = -1/2 only at x = 0
    ("for x in [0, 4], x != 0, x != 2, f(x) != -1/2",
     "for x in [0, 4], x != 2, f(x) != -1/2"),
    # 1/(x - 2) = 1/2 only at x = 4
    ("for x in [0, 4], x != 2, x != 4, f(x) != 1/2",
     "for x in [0, 4], x != 2, f(x) != 1/2"),
])
def test_an_excluded_end_is_open(excluded, kept):
    p = _derive(recip, excluded)
    assert p.verdict == "proven", (excluded, p.verdict, p.sketch)
    q = _derive(recip, kept)
    assert q.verdict != "proven", (kept, q.verdict, q.sketch)


def test_an_excluded_point_is_not_checked_at_the_point():
    # (x - 1)^2/(x - 3) is zero only at x = 1, which the domain excludes
    p = _derive(pole3_stat1, "for x in [0, 2], x != 1, f(x) != 0")
    assert p.verdict == "proven", (p.verdict, p.sketch)


def test_the_cut_is_at_the_excluded_value():
    p = _derive(recip, "for x in [0, 4], x != 2, f(x) != 0")
    assert p.sketch.startswith("proven piecewise, split at x = 2 ("), p.sketch
    # 1/(x - 2) = 100 at x = 2.01
    q = _derive(recip, "for x in [0, 4], x != 2, f(x) != 100")
    assert q.verdict != "proven", (q.verdict, q.sketch)
