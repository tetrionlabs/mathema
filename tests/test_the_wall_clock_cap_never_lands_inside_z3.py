# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The wall-clock cap stops guarded work that uses z3 without its
expiry ever starting inside z3's own Python code. z3's objects pair a
C call with Python bookkeeping (a solver is made and then counted, a
context is freed and then marked freed), so an expiry raised between
the two leaves z3 holding a freed or miscounted object, and the process
later aborts. An expiry that falls due inside z3 is raised once the
guarded code is back outside it, and still stops the work."""
import signal
import threading
import time

import pytest

from mathema._timeout import _with_timeout


def _z3_frames(exc) -> list:
    """The z3 functions the expiry `exc` passed through on its way out."""
    names = []
    tb = exc.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__", "")
        if module == "z3" or module.startswith("z3."):
            names.append(f"{module}.{tb.tb_frame.f_code.co_name}")
        tb = tb.tb_next
    return names


def _cap_around_solver_making(monkeypatch, made_hook, seconds):
    """The expiry that stops work making a z3 solver and then spinning,
    `made_hook` run as z3 returns the new solver, before z3 counts it."""
    z3 = pytest.importorskip("z3")
    real = z3.z3.Z3_mk_solver

    def making(c):
        made = real(c)
        made_hook()
        return made
    monkeypatch.setattr(z3.z3, "Z3_mk_solver", making)

    def work():
        ctx = z3.Context()
        z3.Solver(ctx=ctx)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30:
            sum(range(1000))
        return "never stopped"
    t0 = time.monotonic()
    with pytest.raises(TimeoutError) as stopped:
        _with_timeout(work, seconds)
    assert time.monotonic() - t0 < 10
    return stopped.value.__context__


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no SIGALRM on this platform")
def test_an_alarm_falling_due_inside_z3_on_the_main_thread_stops_the_work_outside_z3(
        monkeypatch):
    pytest.importorskip("z3")
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("the alarm cap runs on the main thread")
    expiry = _cap_around_solver_making(
        monkeypatch, lambda: signal.raise_signal(signal.SIGALRM), 30)
    assert expiry is not None
    assert _z3_frames(expiry) == []


def test_a_watchdog_falling_due_inside_z3_off_the_main_thread_stops_the_work_outside_z3(
        monkeypatch):
    pytest.importorskip("z3")
    out: dict = {}

    def run():
        try:
            out["expiry"] = _cap_around_solver_making(
                monkeypatch, lambda: time.sleep(0.5), 0.1)
        except BaseException as e:  # noqa: BLE001
            out["error"] = e
    worker = threading.Thread(target=run)
    worker.start()
    worker.join(60)
    assert "error" not in out, out.get("error")
    assert out["expiry"] is not None
    assert _z3_frames(out["expiry"]) == []
