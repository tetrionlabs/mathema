# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A package's raise costs only the claim it was raised for: every
other claim in the check is adjudicated once, so the function under
check is called exactly as often as it is in a check of those claims
alone."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim

CALLS = {"f": 0}


def square_plus_one(x: float) -> float:
    CALLS["f"] += 1
    return x * x + 1


class _CanHandleRaises:
    def can_handle(self, fn, facts, claim_name):
        raise RuntimeError("can_handle is broken")

    def routes(self):
        return {}


_CanHandleRaises.__module__ = "brokenpkg.family"
for _value in vars(_CanHandleRaises).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


@pytest.fixture
def broken_cost():
    families.register("cost", _CanHandleRaises())
    try:
        yield
    finally:
        families._REGISTRY.pop("cost", None)


def _calls(claims) -> int:
    CALLS["f"] = 0
    check_conjectures(square_plus_one, claims)
    return CALLS["f"]


def test_each_other_claim_is_adjudicated_once(broken_cost):
    ordinary = [claim(f"for x in [-5, 5], f(x) >= {k % 3}", name=f"lower_{k}")
                for k in range(9)]
    mixed = []
    for k, c in enumerate(ordinary):
        mixed.append(c)
        if k % 3 == 2:
            mixed.append(claim("for x in [-5, 5], f(x) >= 0", name=f"cost[{k}]"))
    _calls(ordinary[:1])
    alone = _calls(ordinary)
    rows = check_conjectures(square_plus_one, mixed)
    assert [p.verdict for p in rows if p.name.startswith("cost")] == ["skipped"] * 3
    assert _calls(mixed) == alone
