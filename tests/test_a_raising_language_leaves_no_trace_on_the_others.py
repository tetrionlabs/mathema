# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A language whose hook raises skips the claim that ranges over it.
What was recorded about the function's calls while that claim was
adjudicated is forgotten, so no other claim's verdict rests on it, and
the skipped row stands where its claim was declared."""
import pytest

from mathema import policy
from mathema.conjecture import check_conjectures, claim
from mathema.languages import StringLanguage, register_language, unregister_language


class _HazardsRaise(StringLanguage):
    """A language whose `hazards()` files a call that answered two ways,
    then raises."""

    def __init__(self):
        super().__init__("hazards_raise", char_ok=str.isalpha, pool="abc",
                         outside_pool="1 ")

    def hazards(self):
        policy.record_unrepeatable({"s": "a"}, (2.0, None), (3.0, None))
        raise RuntimeError("the hazards table is missing")


@pytest.fixture
def broken_language():
    register_language("hazards_raise", _HazardsRaise())
    try:
        yield
    finally:
        unregister_language("hazards_raise")


def size(s: str) -> int:
    return len(s)


DETERMINISTIC = "f('ab') == f('ab')"


def _rows():
    return check_conjectures(size, [
        claim("f('ab') == 2", name="first"),
        claim("for s in L[hazards_raise], f(s) >= 0", name="over_broken"),
        claim(DETERMINISTIC, name="is_deterministic"),
        claim("f('abc') == 3", name="last")])


def test_the_skipped_claims_calls_do_not_reach_is_deterministic(broken_language):
    (alone,) = check_conjectures(size, [claim(DETERMINISTIC, name="is_deterministic")])
    rows = {p.name: p for p in _rows()}
    assert rows["over_broken"].verdict == "skipped", rows["over_broken"].note
    assert rows["is_deterministic"].verdict == alone.verdict, \
        rows["is_deterministic"].note


def test_the_skipped_row_stands_where_its_claim_was_declared(broken_language):
    assert [p.name for p in _rows()] == ["first", "over_broken", "is_deterministic",
                                         "last"]
