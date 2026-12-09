# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A value other calls also see is read as such. A result a cache shares
between callers, changed and then read in the same call, is a hidden
read: the next call gets the changed object back. A thread's work on an
object the call also reads runs beside the call until the thread is
joined, so a read before the join is unknown, and only a join every path
reaches counts as joining it."""
import functools
import threading

import pytest

from mathema.conjecture import check_conjectures, claim


def _fill(out, x):
    out.append(x)


def _double(x):
    return x * 2


@functools.lru_cache(maxsize=None)
def _table(n):
    return [0] * n


def _get(n):
    return _table(n)


def _bump(t):
    t.append(1)


def changes_a_cached_list(n: int) -> int:
    t = _table(n)
    t.append(1)
    return len(t)


def passes_cached_to_mutator(n: int) -> int:
    t = _table(n)
    _bump(t)
    return len(t)


def mutates_via_helper(n: int) -> int:
    t = _get(n)
    t.append(1)
    return len(t)


def reads_before_join(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    n = len(out)
    t.join()
    return n


def join_dead_branch(x: float) -> float:
    t = threading.Thread(target=_double, args=(x,))
    t.start()
    if False:
        t.join()
    return x


def joins_after_a_return(x: float, early: bool) -> float:
    t = threading.Thread(target=_double, args=(x,))
    t.start()
    if early:
        return x
    t.join()
    return x


def _verdict(fn, law):
    return check_conjectures(fn, [claim(law)])[0]


@pytest.mark.parametrize("fn", [changes_a_cached_list, passes_cached_to_mutator,
                                mutates_via_helper],
                         ids=lambda f: f.__name__)
def test_a_changed_cached_result_read_again_is_not_deterministic(fn):
    row = _verdict(fn, "is_deterministic(f)")
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "shares between callers" in (row.counterexample or ""), row.counterexample


def test_a_read_before_the_join_is_unknown():
    row = _verdict(reads_before_join, "is_deterministic(f)")
    assert row.verdict == "unknown", (row.verdict, row.note)


@pytest.mark.parametrize("fn", [join_dead_branch, joins_after_a_return],
                         ids=lambda f: f.__name__)
def test_a_join_some_path_skips_does_not_join(fn):
    row = _verdict(fn, "is_state_safe(f)")
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert "outlives the call" in (row.note or ""), row.note
