# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim draws from its own stream, seeded from its text.

The points a claim is checked at are the same whether it is checked
alone or after other claims of the same function, on the generic probe
route and on a family's own probe.
"""
from mathema.claims import check_conjectures, claim

_CALLS: list = []


def square(x: float) -> float:
    _CALLS.append(x)
    return x * x


def _calls_of_last(claims) -> list:
    _CALLS.clear()
    check_conjectures(square, claims[:-1])
    before = len(_CALLS)
    _CALLS.clear()
    rows = check_conjectures(square, claims)
    assert all(r.verdict == "holds" for r in rows), [(r.verdict, r.note) for r in rows]
    return [repr(c) for c in _CALLS[before:]]


def _alone(cj) -> list:
    _CALLS.clear()
    (row,) = check_conjectures(square, [cj])
    assert row.verdict == "holds", (row.verdict, row.note)
    return [repr(c) for c in _CALLS]


def test_a_probe_claim_draws_alike_alone_and_after_others():
    last = claim("for x in [-1, 1], f(x) <= 1", route="probe")
    earlier = [claim("for x in [-3, 3], f(x) >= 0", route="probe"),
               claim("for x in [0, 2], f(x) <= 4", route="probe")]
    alone = _alone(last)
    assert alone
    assert _calls_of_last([*earlier, last]) == alone


def test_a_family_claim_draws_alike_alone_and_after_others():
    last = claim("d(f(x), x) >= 0", name="monotonic_increasing[x]",
                 route="probe")
    earlier = [claim("for x in [0, 3], f(x) >= 0", route="probe")]

    def increasing(x: float) -> float:
        _CALLS.append(x)
        return x ** 3

    _CALLS.clear()
    (row,) = check_conjectures(increasing, [last])
    assert row.verdict == "holds", (row.verdict, row.note)
    alone = [repr(c) for c in _CALLS]
    _CALLS.clear()
    check_conjectures(increasing, earlier)
    before = len(_CALLS)
    _CALLS.clear()
    rows = check_conjectures(increasing, [*earlier, last])
    assert rows[-1].verdict == "holds", (rows[-1].verdict, rows[-1].note)
    assert alone and [repr(c) for c in _CALLS[before:]] == alone
