# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`decimal`'s context is state the whole thread shares: `setcontext`,
and a change made through `getcontext()`, are writes, `localcontext` is
not pure, and arithmetic on `Decimal` values sets the context's
flags, a write to that shared state. So does comparing a `Decimal`
with a float: `in`, a lookup by a `Decimal` key, `count`, `index` and
`remove` on a container that may hold a float, and `in` against a
numpy array; and `operator`, `heapq`, `bisect` and `Counter` given a
`Decimal`. Against ints only, a comparison sets no flag. What holds
`Decimal` values and passes them on (a lookup of a float in a mapping
keyed by one, a Series over them, a lambda mapped or reduced over them,
a mapping's values, zip or enumerate over them) is not read as
pure."""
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


def decimal_reads_flags(x: int) -> bool:
    import decimal
    if x == 2:
        decimal.Decimal(1) / 3
    return decimal.getcontext().flags[decimal.Inexact]


def test_reading_the_decimal_context_is_a_hidden_read():
    # the flags are sticky: what a call returns depends on the Decimal
    # operations every call before it made in the thread
    e = examine(decimal_reads_flags)
    assert e.hidden_reads, e


def test_a_function_reading_the_flags_it_sets_is_not_deterministic():
    from mathema.conjecture import check_conjectures, claim
    (p,) = check_conjectures(decimal_reads_flags, [
        claim("for x in {1, 2, 3}, is_deterministic(f)")])
    assert p.verdict != "proven", (p.verdict, p.sketch)


def test_a_sweep_does_not_read_the_flags_one_point_leaves_for_another():
    from mathema.conjecture import check_conjectures, claim
    (p,) = check_conjectures(decimal_reads_flags, [
        claim("for x in {1, 3}, f(x) == False")])
    # a run in a thread whose flags an earlier call set returns True at
    # x = 3, a real counterexample; the sweep decides nothing here
    assert p.verdict != "proven" and not (p.route or "").startswith(
        "derive:brute_force"), (p.verdict, p.route, p.sketch)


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


# what holds Decimal values passes them on: a Decimal key looked up by a
# float, a Series built over them, a lambda mapped or reduced over them,
# a mapping's values, and zip or enumerate over them

import functools  # noqa: E402

pd = pytest.importorskip("pandas")


def e_dict_dec_key_float_lookup(h: Decimal):
    return {h: 1}.get(0.5)


def e_pandas_sum(ds: "list[Decimal]"):
    return pd.Series(ds).sum() / 1


def e_map_lambda(ds: "list[Decimal]"):
    return list(map(lambda v: v / 3, ds))


def e_reduce_lambda(ds: "list[Decimal]"):
    return functools.reduce(lambda a, b: a / b, ds)


def e_dict_values_sum(m: "dict[str, Decimal]"):
    return sum(m.values()) / 3


def e_zip_mul(ds: "list[Decimal]"):
    return [a * b for a, b in zip(ds, ds)]


def e_enumerate_div(ds: "list[Decimal]"):
    return [v / 3 for i, v in enumerate(ds)]


PASSED_ON = ["e_dict_dec_key_float_lookup", "e_pandas_sum", "e_map_lambda",
             "e_reduce_lambda", "e_dict_values_sum", "e_zip_mul",
             "e_enumerate_div"]


@pytest.mark.parametrize("name", PASSED_ON)
def test_decimal_values_passed_on_are_not_read_as_pure(name):
    e = examine(globals()[name])
    assert e.writes or e.unknowns or e.unknown_writes, (name, e)


_CTX = _loaded_decimal.getcontext()


def flags_from_a_module_level_context(x: int) -> int:
    """x, plus 1 at x = 1 once an earlier call at x = 3 mixed a float in."""
    if x == 3:
        _loaded_decimal.Decimal(x) < 1.5
        return x
    return x + int(bool(_CTX.flags[_loaded_decimal.FloatOperation]))


def test_a_module_level_context_reading_the_flags_is_not_proven():
    # the context held at module level is the thread's own: a flag one
    # call sets is read by every later call
    from mathema.conjecture import check_conjectures, claim
    (p,) = check_conjectures(flags_from_a_module_level_context, [
        claim("for x in {1, 2, 3}, f(x) == x")])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)
