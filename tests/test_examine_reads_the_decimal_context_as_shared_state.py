# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`decimal`'s context is state the whole thread shares: `setcontext`,
and a change made through `getcontext()`, are writes, `localcontext` is
not pure, and arithmetic on `Decimal` values sets the context's
flags, a write to that shared state."""
import decimal as _loaded_decimal  # noqa: F401  (the functions import it)

from mathema._examine import examine


def decimal_set(x):
    import decimal
    decimal.setcontext(decimal.Context(prec=3))
    return x


def decimal_get_and_change(x):
    import decimal
    decimal.getcontext().prec = 5
    return x


def decimal_local(x):
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 5
    return x


def decimal_pure(x: str) -> str:
    import decimal
    return str(decimal.Decimal(x) + decimal.Decimal("1"))


def test_setting_the_decimal_context_is_a_write():
    e = examine(decimal_set)
    assert any("decimal.setcontext" in s.text for s in e.writes), e.writes


def test_changing_the_decimal_context_through_getcontext_is_a_write():
    e = examine(decimal_get_and_change)
    assert e.writes or e.unknown_writes, (e.unknowns, e.hidden_reads)


def test_a_local_decimal_context_is_not_pure():
    e = examine(decimal_local)
    assert e.writes or e.unknowns or e.unknown_writes, e


def test_decimal_arithmetic_sets_the_context_flags():
    e = examine(decimal_pure)
    assert e.writes and {s.effect for s in e.writes} == {"state.write"}, \
        e.writes
    assert not (e.unknowns or e.hidden_reads or e.unknown_writes), e
