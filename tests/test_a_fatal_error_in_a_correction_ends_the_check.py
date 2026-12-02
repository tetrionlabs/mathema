# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Running out of memory or stack while a correction is adjudicated ends
the check, as it does anywhere else: a `MemoryError` or `RecursionError`
never just drops the correction."""
import pytest

from mathema import _corrections, families
from mathema.conjecture import check_conjectures, claim


def one(x):
    return [x + 1]


class _FatalInCorrections:
    """A family from `brokenpkg` whose `can_handle` raises `error` only
    while a correction is adjudicated."""

    supplied_names = frozenset()

    def __init__(self, error):
        self.error = error

    def can_handle(self, fn, facts, claim_name):
        if _corrections.adjudicating():
            raise self.error
        return False

    def routes(self):
        return {}


_FatalInCorrections.__module__ = "brokenpkg.family"
for _value in vars(_FatalInCorrections).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_a_fatal_error_in_a_correction_ends_the_check(error):
    families.register("cost", _FatalInCorrections(error("out of it")))
    try:
        with pytest.raises(error):
            check_conjectures(one, [claim("for x in [1, 5], f(x) == x + 1",
                                          name="cost", route="probe")])
    finally:
        families._REGISTRY.pop("cost", None)
