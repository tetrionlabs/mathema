# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`decimal`'s context is state the whole thread shares: `setcontext`,
and a change made through `getcontext()`, are writes, `localcontext` is
not pure, and arithmetic on `Decimal` values sets the context's
flags, a write to that shared state. So does comparing a `Decimal`
with a float: `in`, a lookup by a `Decimal` key, `count`, `index` and
`remove` on a container that may hold a float, and `in` against a
numpy array; and `operator`, `heapq`, `bisect` and `Counter` given a
`Decimal`. Against ints only, a comparison sets no flag."""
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


# a Decimal compared with a float sets FloatOperation, and arithmetic
# through operator, heapq, bisect or a Counter sets the flags as an
# operator does

import bisect  # noqa: E402
import collections  # noqa: E402
import heapq  # noqa: E402
import operator  # noqa: E402
from decimal import Decimal  # noqa: E402

import pytest  # noqa: E402

np = pytest.importorskip("numpy")


def k_in_dict_display(h: Decimal):
    return h in {0.5: 1}


def k_dict_get(h: Decimal):
    return {0.5: "a"}.get(h)


def k_dict_sub(h: Decimal):
    return {0.5: "a"}[h]


def k_list_count_float(h: Decimal):
    return [0.5].count(h)


def k_list_index_float(h: Decimal):
    return [0.5].index(h)


def k_tuple_count(h: Decimal):
    return (0.5,).count(h)


def k_tuple_index(h: Decimal):
    return (0.5,).index(h)


def k_list_remove(h: Decimal):
    xs = [0.5]
    xs.remove(h)
    return xs


def k_operator_mul(d: Decimal):
    return operator.mul(d, d)


def k_operator_eq(h: Decimal):
    return operator.eq(h, 0.5)


def k_counter(h: Decimal):
    return collections.Counter([0.5])[h]


def k_counter_made(h: Decimal):
    return collections.Counter([h, 0.5])


def k_heap(dl: "list[Decimal]"):
    xs = [0.5, *dl]
    heapq.heapify(xs)
    return xs


def k_bisect(h: Decimal):
    return bisect.bisect([0.25, 0.75], h)


def k_numpy_in(h: Decimal):
    return h in np.array([0.5])


def ok_int_keys(h: Decimal):
    return h in {1: "a"}


def ok_int_count(h: Decimal):
    return [1, 2].count(h)


FLAGS = ["k_in_dict_display", "k_dict_get", "k_dict_sub",
         "k_list_count_float", "k_list_index_float", "k_tuple_count",
         "k_tuple_index", "k_list_remove", "k_operator_mul", "k_operator_eq",
         "k_counter", "k_counter_made", "k_heap", "k_bisect", "k_numpy_in"]


@pytest.mark.parametrize("name", FLAGS)
def test_a_decimal_compared_with_a_float_or_reduced_sets_the_flags(name):
    e = examine(globals()[name])
    assert any("context flags" in s.text for s in e.writes), (name, e)


@pytest.mark.parametrize("name", ["ok_int_keys", "ok_int_count"])
def test_a_decimal_compared_with_ints_only_is_pure(name):
    e = examine(globals()[name])
    assert not (e.writes or e.unknowns or e.unknown_writes), (name, e)
