# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""examine reads work handed to a thread, to `asyncio.run`, and results a
cache shares between callers (issue #29).

A `threading.Thread` started in the body runs its target with the
arguments it was given, so its effects are the target's; a thread the
body does not join keeps working after the call returns, which is
unknown. `asyncio.run(g(...))` runs the coroutine `g(...)` builds, so its
effects are `g`'s body. A result `functools.lru_cache` or
`functools.cache` hands back is the one object every caller with the
same arguments gets, so changing it changes state other calls see."""
import asyncio
import functools
import threading

import pytest

from mathema.conjecture import check_conjectures, claim

LOG: list = []


def _record(x):
    LOG.append(x)


def _double(x):
    return x * 2


def _fill(out, x):
    out.append(x)


def starts_a_writer_and_joins_it(x: float) -> float:
    t = threading.Thread(target=_record, args=(x,))
    t.start()
    t.join()
    return x


def starts_pure_work_and_joins_it(x: float) -> float:
    t = threading.Thread(target=_double, args=(x,))
    t.start()
    t.join()
    return x


def starts_pure_work_and_leaves_it(x: float) -> float:
    threading.Thread(target=_double, args=(x,)).start()
    return x


def fills_its_own_list_in_a_thread(x: float) -> float:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    t.join()
    return out[0]


def fills_its_argument_in_a_thread(xs: list, x: float) -> int:
    t = threading.Thread(target=_fill, args=(xs, x))
    t.start()
    t.join()
    return len(xs)


def starts_its_argument(work, x: float) -> float:
    t = threading.Thread(target=work, args=(x,))
    t.start()
    t.join()
    return x


async def _append_to(xs, v):
    xs.append(v)


async def _twice(v):
    return v * 2


async def _records(v):
    LOG.append(v)


async def _awaits_a_recorder(v):
    await _records(v)
    return v


def runs_an_appender(xs: list, v: float) -> int:
    asyncio.run(_append_to(xs, v))
    return len(xs)


def runs_pure_coroutine(v: float) -> float:
    return asyncio.run(_twice(v))


def runs_a_recorder_through_an_await(v: float) -> float:
    return asyncio.run(_awaits_a_recorder(v))


def runs_what_it_is_given(coro) -> float:
    return asyncio.run(coro)


@functools.lru_cache(maxsize=None)
def _table(n):
    return [0] * n


@functools.cache
def _names(n):
    return {"n": n}


def changes_a_cached_list(n: int) -> int:
    t = _table(n)
    t.append(1)
    return len(t)


def changes_a_cached_dict(n: int) -> int:
    d = _names(n)
    d["seen"] = True
    return len(d)


def changes_an_element_of_a_cached_list(n: int) -> int:
    _table(n)[0] += 1
    return n


def reads_a_cached_list(n: int) -> int:
    return len(_table(n))


def _row(fn, law):
    return check_conjectures(fn, [claim(law)])[0]


@pytest.mark.parametrize("fn, law, verdict, words", [
    (starts_a_writer_and_joins_it, "is_state_safe(f)", "falsified", "LOG"),
    (starts_pure_work_and_joins_it, "is_state_safe(f)", "proven", ""),
    (starts_pure_work_and_joins_it, "is_deterministic(f)", "proven", ""),
    (starts_pure_work_and_leaves_it, "is_state_safe(f)", "unknown",
     "outlives the call"),
    (fills_its_own_list_in_a_thread, "is_state_safe(f)", "proven", ""),
    (fills_its_argument_in_a_thread, "is_state_safe(f)", "falsified",
     "its argument xs"),
    (starts_its_argument, "is_state_safe(f)", "unknown", "work"),
], ids=lambda v: getattr(v, "__name__", None))
def test_a_thread_is_read_as_its_target(fn, law, verdict, words):
    row = _row(fn, law)
    assert row.verdict == verdict, (row.verdict, row.counterexample, row.note)
    assert words in f"{row.counterexample or ''} {row.note or ''}", \
        (row.counterexample, row.note)


@pytest.mark.parametrize("fn, law, verdict, words", [
    (runs_an_appender, "is_state_safe(f)", "falsified", "its argument xs"),
    (runs_pure_coroutine, "is_state_safe(f)", "proven", ""),
    (runs_pure_coroutine, "is_deterministic(f)", "proven", ""),
    (runs_a_recorder_through_an_await, "is_state_safe(f)", "falsified",
     "LOG"),
    (runs_what_it_is_given, "is_state_safe(f)", "unknown", "coro"),
], ids=lambda v: getattr(v, "__name__", None))
def test_a_coroutine_run_by_asyncio_is_read_as_its_body(fn, law, verdict,
                                                        words):
    row = _row(fn, law)
    assert row.verdict == verdict, (row.verdict, row.counterexample, row.note)
    assert words in f"{row.counterexample or ''} {row.note or ''}", \
        (row.counterexample, row.note)


@pytest.mark.parametrize("fn", [changes_a_cached_list, changes_a_cached_dict,
                                changes_an_element_of_a_cached_list],
                         ids=lambda f: f.__name__)
def test_a_change_to_a_cached_result_is_a_change_to_shared_state(fn):
    row = _row(fn, "is_state_safe(f)")
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "shares between callers" in (row.counterexample or ""), \
        row.counterexample


def test_a_read_of_a_cached_result_changes_nothing():
    row = _row(reads_a_cached_list, "is_state_safe(f)")
    assert row.verdict == "proven", (row.verdict, row.note)
