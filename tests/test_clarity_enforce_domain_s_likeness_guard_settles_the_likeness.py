# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`@enforce_domain` refuses an argument of the wrong likeness before the
body runs (its likeness guard, `__mathema_enforced_likeness__`), so the
parameter's likeness is proven: the likeness question is settled in full,
log2 6 = 2.585 bits, for a set of strings and for an interval alike. A
`for_each` parameter admits a number or a sequence: 1.585 of 2.585.
"""
import math

import pytest
from mathema import enforce_domain
from mathema.scores.clarity.score import score_function

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

CAP = 600


@enforce_domain({"term": {"1m", "3m", "6m", "12m"}})
def term_months_enforced(term: str) -> int:
    """The number of months in a deposit term."""
    return int(term[:-1])


@enforce_domain({"x": (0.0, 1.0)})
def share(x: float) -> float:
    """Half of x."""
    return 0.5 * x


def _likeness(fn, p):
    fs = score_function(fn, check_seconds=CAP)
    return {g.id: g for g in fs.groups}[f"domain.likeness[{p}]"].figure.settled


@pytest.mark.parametrize("fn, p", [(term_months_enforced, "term"), (share, "x")])
def test_the_likeness_guard_settles_the_likeness_in_full(fn, p):
    assert _likeness(fn, p) == pytest.approx(math.log2(6), abs=1e-6)
