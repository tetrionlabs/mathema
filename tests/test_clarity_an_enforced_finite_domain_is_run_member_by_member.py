# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An enforced finite domain is every input the function accepts.

`@enforce_domain` holding the one parameter to four strings, with the
function proven deterministic and free of state, means one call at each
member is the whole function on its accepted inputs. Those four calls
settle the result's likeness (a number), that it always gives a value,
and that it is bounded above and below. Accuracy compares a float result
with exact mathematics; reading an integer out of text has none, so that
question stays open.
"""
import pytest
from mathema import enforce_domain
from mathema.scores.clarity.score import score_function

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

CAP = 600


@enforce_domain({"term": {"1m", "3m", "6m", "12m"}})
def term_months_enforced(term: str) -> int:
    """The number of months in a deposit term."""
    return int(term[:-1])


def test_an_enforced_finite_domain_is_run_member_by_member():
    fs = score_function(term_months_enforced, check_seconds=CAP)
    groups = {g.id: g for g in fs.groups}
    for gid in ("mapping.result_likeness", "mapping.no_value",
                "mapping.bounded_below", "mapping.bounded_above"):
        assert groups[gid].figure.open < 1e-9, gid
    assert groups["execution.accurate"].figure.open == pytest.approx(1.0)
