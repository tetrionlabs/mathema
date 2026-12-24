# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The `is_representation_safe` probe tries every machine spelling of a
whole number, the bool spelling of 0 and 1 included, except where the
`enforce_domain` wrapper guards the parameter as a number: a bool is
not a number there, so the probe draws only the spellings the guard
takes, and the row is not falsified by the guard's own refusal. With no
guard, the bool spelling is still tried."""
import mathema
from mathema import enforce_domain

_SEEN: list = []


@enforce_domain()
def doubled(x: float) -> float:
    _SEEN.append(x)
    return 2.0 * x


def doubled_plain(x: float) -> float:
    _SEEN.append(x)
    return 2.0 * x


def _row(fn):
    _SEEN.clear()
    rows = {p.name: p for p in mathema.check(fn).probes}
    return rows["is_representation_safe[x]"], list(_SEEN)


def test_a_guarded_number_parameter_is_never_given_a_bool():
    row, seen = _row(doubled)
    assert not [v for v in seen if isinstance(v, bool)]
    assert row.verdict in ("holds", "proven"), (row.verdict, row.counterexample)
    assert "DomainError" not in f"{row.counterexample} {row.note}"


def test_without_a_guard_the_bool_spelling_is_still_tried():
    _, seen = _row(doubled_plain)
    assert [v for v in seen if isinstance(v, bool)]
