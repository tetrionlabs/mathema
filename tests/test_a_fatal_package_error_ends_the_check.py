# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A package's code that runs the process out of memory or stack ends
the check, as it would anywhere: a `MemoryError` or `RecursionError`
never becomes a claim's row."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return x + 1


class _Fatal:
    supplied_names = frozenset({"cost"})

    def __init__(self, error):
        self.error = error

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        raise self.error


_Fatal.__module__ = "brokenpkg.family"
for _value in vars(_Fatal).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_a_fatal_error_from_a_package_ends_the_check(error):
    families.register("cost", _Fatal(error("out of it")))
    try:
        with pytest.raises(error):
            check_conjectures(gain, [claim("for x in [1, 5], cost(f(x)) >= 0",
                                           name="cost", route="probe")])
    finally:
        families._REGISTRY.pop("cost", None)
