# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Evidence on a function wrapped by `@enforce_domain` names the file and
line the function is written at, not the wrapper's."""
import inspect

from mathema import enforce_domain
from mathema.scores.clarity.evidence import location_of


@enforce_domain({"term": {"1m", "3m", "6m", "12m"}})
def term_months_enforced(term: str) -> int:
    """The number of months in a deposit term."""
    return int(term[:-1])


def test_an_enforced_function_is_located_where_it_is_written():
    where = location_of(term_months_enforced)
    assert where.file == inspect.getsourcefile(inspect.unwrap(term_months_enforced))
    assert where.file.endswith(
        "test_clarity_evidence_on_an_enforced_function_is_located_in_its_own_file.py")
