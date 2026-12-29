# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function that ends the process at once (`os._exit`, `os.abort`) or
sends it a signal (`signal.raise_signal`, `signal.pthread_kill`) is not
called by a check, and the refusal names the call. A function that
exits through `SystemExit` (`sys.exit`) is called, and the exit is read
as the raise it is. A function that waits (`time.sleep`,
`asyncio.sleep`, an `Event` or a `Condition` waited on, a `Queue` read,
`select.select`) is not called either, and its claims read unknown
naming the wait."""
import asyncio
import os
import queue
import select
import signal
import sys
import threading
import time

import pytest

from mathema._examine import call_refusal
from mathema.conjecture import check_conjectures, claim


def exits_at_once(x: float) -> float:
    os._exit(1)


def aborts(x: float) -> float:
    os.abort()


def raises_a_signal(x: float) -> float:
    signal.raise_signal(signal.SIGTERM)
    return x


def signals_a_thread(x: float) -> float:
    signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
    return x


@pytest.mark.parametrize("fn, called", [
    (exits_at_once, "os._exit"), (aborts, "os.abort"),
    (raises_a_signal, "signal.raise_signal"),
    (signals_a_thread, "signal.pthread_kill")])
def test_hard_termination_is_refused_naming_the_call(fn, called):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert refusal["effect"] == "proc.terminate", refusal
    assert called in refusal["site"], refusal


def exits_with_two(x: float) -> float:
    sys.exit(2)


def test_an_exit_through_systemexit_is_called_and_read_as_a_raise():
    assert call_refusal(exits_with_two) is None
    (row,) = check_conjectures(exits_with_two, [claim(
        "for x in [0, 1], raises(f(x), SystemExit)")])

    assert row.verdict in ("proven", "holds"), (row.verdict, row.note)


def sleeps(x: float) -> float:
    time.sleep(0.01)
    return x


def sleeps_async(x: float) -> float:
    asyncio.sleep(0.01)
    return x


def waits_on_an_event(x: float) -> float:
    threading.Event().wait(0.01)
    return x


def waits_on_a_condition(x: float) -> float:
    condition = threading.Condition()
    with condition:
        condition.wait(0.01)
    return x


def reads_a_queue(x: float) -> float:
    try:
        queue.Queue().get(timeout=0.01)
    except queue.Empty:
        pass
    return x


def selects(x: float) -> float:
    select.select([], [], [], 0)
    return x


@pytest.mark.parametrize("fn, called", [
    (sleeps, "time.sleep"), (sleeps_async, "asyncio.sleep"),
    (waits_on_an_event, "wait"), (waits_on_a_condition, "wait"),
    (reads_a_queue, "get"), (selects, "select.select")])
def test_a_wait_is_refused_naming_the_wait(fn, called):
    refusal = call_refusal(fn)

    assert refusal is not None
    assert refusal["effect"] == "env.wait", refusal
    assert called in refusal["site"], refusal


@pytest.mark.parametrize("fn", [sleeps, sleeps_async, waits_on_an_event])
def test_a_claim_over_a_waiting_function_reads_unknown(fn):
    (row,) = check_conjectures(fn, [claim("for x in [0, 1], f(x) == x")])

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert row.note.startswith("not called: "), row.note
    assert "env.wait" in row.note, row.note
