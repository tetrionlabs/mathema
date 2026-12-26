# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An enforced finite set refuses some input of the declared likeness.

`@enforce_domain` holding `term: str` to four strings refuses every
other string ("2m" is text and is refused), and the engine proves it
(`excluded_outside_domain[term]`). The engine also runs every one of the
four members (`is_language_defined[term]`, "every member of term
tried"); those members are the function's working domain, not every
text, so that run does not say the function accepts all text, and the
two do not contradict: refusal is settled, 1 bit.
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


def test_an_enforced_set_refuses_some_text_and_nothing_conflicts():
    fs = score_function(term_months_enforced, check_seconds=CAP)
    groups = {g.id: g for g in fs.groups}
    assert groups["domain.refuses"].figure.settled == pytest.approx(1.0)
    assert not any("rules out every answer" in n for n in fs.notes)
