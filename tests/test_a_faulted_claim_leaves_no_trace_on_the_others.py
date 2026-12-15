# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When a package's raise keeps a claim from a verdict, the other claims
are adjudicated again without it. What the aborted pass recorded about
the function's calls is forgotten first, so no other claim's verdict
rests on a call made for the claim that got none: `is_deterministic` is
not falsified by it. The faulted claim's row stands where the claim was
declared."""
import pytest

from mathema import families, policy
from mathema.conjecture import check_conjectures, claim


def gain(x: float) -> float:
    return 2.0 * x


class _RecordsThenRaises:
    """A family from `brokenpkg` registered as `cost` whose probe files a
    call that answered two ways, then raises."""

    supplied_names = frozenset({"cost"})

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "cost"

    def routes(self):
        return {"probe:algorithmic": self.probe}

    def probe(self, fn, facts, cj, domain, rng, trials):
        policy.record_unrepeatable({"x": 1.0}, (2.0, None), (3.0, None))
        raise RuntimeError("the probe fails after it ran the function")


_RecordsThenRaises.__module__ = "brokenpkg.family"
for _value in vars(_RecordsThenRaises).values():
    if callable(_value):
        _value.__module__ = "brokenpkg.family"


@pytest.fixture
def cost_family():
    families.register("cost", _RecordsThenRaises())
    try:
        yield
    finally:
        families._REGISTRY.pop("cost", None)


COST = "for x in [1, 5], cost(f(x)) >= 0"
DETERMINISTIC = "for x in [1, 5], f(x) == f(x)"


def test_a_faulted_claims_calls_do_not_falsify_is_deterministic(cost_family):
    alone = check_conjectures(gain, [claim(DETERMINISTIC, name="is_deterministic")])[0]
    rows = {p.name: p for p in check_conjectures(gain, [
        claim(COST, name="cost", route="probe"),
        claim(DETERMINISTIC, name="is_deterministic")])}
    assert rows["cost"].verdict == "unknown", rows["cost"].note
    assert rows["is_deterministic"].verdict == alone.verdict, rows["is_deterministic"].note


def test_the_faulted_row_stands_where_its_claim_was_declared(cost_family):
    rows = check_conjectures(gain, [
        claim("for x in [1, 5], f(x) >= 2", name="first"),
        claim(COST, name="cost", route="probe"),
        claim("for x in [1, 5], f(x) <= 10", name="last")], float_companions=False)
    assert [p.name for p in rows] == ["first", "cost", "last"]
