# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The wall-clock cap stops guarded work that uses z3 without its
expiry starting inside z3's own Python code. z3's objects pair a C call
with Python bookkeeping (a solver is made and then counted, a context is
freed and then marked freed), so an expiry raised between the two leaves
z3 holding a freed or miscounted object, and the process later aborts.
An expiry that falls due while z3's own code runs is held back and tried
again on a short tick, for at most `Z3_HOLD_SECONDS` past its deadline:
work that keeps calling z3 is stopped by then, work that stays inside z3
longer is stopped at that bound wherever it is, work outside z3 is
stopped at its deadline, and a call that returns, or raises its own
error, while the expiry is held back is a timeout."""
import gc
import os
import signal
import subprocess
import sys
import threading
import time
import types
import weakref

import pytest

from mathema._timeout import Z3_HOLD_SECONDS, _with_timeout

#: How far past its bound a stop may come on a busy machine.
_MARGIN = 1.5
#: Seconds a child process may run before it is killed as hung.
_KILL_AFTER = 90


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


def _on_a_thread(where, body):
    """`body()` run on the main thread or on a new one, its result or the
    exception it raised."""
    if where == "main":
        if threading.current_thread() is not threading.main_thread():
            pytest.skip("this runs on the main thread")
        try:
            return body(), None
        except BaseException as e:  # noqa: BLE001
            return None, e
    out: dict = {}

    def run():
        try:
            out["value"] = body()
        except BaseException as e:  # noqa: BLE001
            out["error"] = e
    worker = threading.Thread(target=run)
    worker.start()
    worker.join(120)
    assert not worker.is_alive()
    return out.get("value"), out.get("error")


def _cap_around_solver_making(monkeypatch, made_hook, seconds, where):
    """The expiry that stops work making a z3 solver and then spinning,
    `made_hook` run as z3 returns the new solver, before z3 counts it."""
    z3 = pytest.importorskip("z3")
    real = z3.z3.Z3_mk_solver
    made = []

    def making(c):
        solver = real(c)
        made.append(solver)
        made_hook()
        return solver
    monkeypatch.setattr(z3.z3, "Z3_mk_solver", making)

    def work():
        ctx = z3.Context()
        z3.Solver(ctx=ctx)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30:
            sum(range(1000))
        return "never stopped"

    def capped():
        t0 = time.monotonic()
        with pytest.raises(TimeoutError) as stopped:
            _with_timeout(work, seconds)
        assert time.monotonic() - t0 < 10
        return stopped.value.__context__
    expiry, error = _on_a_thread(where, capped)
    assert error is None, error
    assert made, "the solver was never made through the hook"
    return expiry


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no SIGALRM on this platform")
def test_an_alarm_falling_due_inside_z3_on_the_main_thread_stops_the_work_outside_z3(
        monkeypatch):
    expiry = _cap_around_solver_making(
        monkeypatch, lambda: signal.raise_signal(signal.SIGALRM), 30, "main")
    assert expiry is not None
    assert _z3_frames(expiry) == []


def test_a_watchdog_falling_due_inside_z3_off_the_main_thread_stops_the_work_outside_z3(
        monkeypatch):
    expiry = _cap_around_solver_making(monkeypatch, lambda: time.sleep(0.5), 0.1, "thread")
    assert expiry is not None
    assert _z3_frames(expiry) == []


# ---- work that keeps calling z3 is stopped within the hold ----------------

_LOOPS = r"""
import sys, threading, time
import z3
from mathema._timeout import _with_timeout
loop, where, cap = sys.argv[1], sys.argv[2], float(sys.argv[3])


def contexts(until):
    keep = []
    while time.monotonic() < until:
        keep.append(z3.Context())


def conjunctions(until):
    x = z3.Int("x")
    e = z3.BoolVal(True)
    i = 0
    while time.monotonic() < until:
        i += 1
        if i % 50 == 0:
            e = z3.BoolVal(True)
        e = z3.And(e, x > (i * 7) % 13)


def sums(until):
    x = z3.Int("x")
    while time.monotonic() < until:
        x + 1


def nested(until):
    return _with_timeout(lambda: contexts(until), 5)


work = dict(contexts=contexts, conjunctions=conjunctions, sums=sums, nested=nested)[loop]
out = {}


def run():
    t0 = time.monotonic()
    try:
        _with_timeout(lambda: work(t0 + 30), cap)
        out["took"] = "ran on"
    except TimeoutError:
        out["took"] = time.monotonic() - t0


if where == "main":
    run()
else:
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
print("TOOK", out["took"])
"""


def _child_took(loop, where, cap):
    """How long the child process running `loop` under a cap of `cap`
    seconds, on the main thread or a worker, took to be stopped."""
    pytest.importorskip("z3")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        done = subprocess.run([sys.executable, "-c", _LOOPS, loop, where, str(cap)],
                              capture_output=True, text=True, timeout=_KILL_AFTER,
                              env={**os.environ, "PYTHONPATH": root})
    except subprocess.TimeoutExpired:
        pytest.fail(f"{loop} on the {where} thread was still running after {_KILL_AFTER} s")
    assert done.returncode == 0, done.stdout + done.stderr
    took = done.stdout.split("TOOK", 1)[1].strip()
    assert took != "ran on", "the cap never stopped the work"
    return float(took)


@pytest.mark.parametrize("where", ["main", "thread"])
@pytest.mark.parametrize("loop", ["contexts", "conjunctions", "sums"])
def test_work_that_keeps_calling_z3_stops_within_the_hold(loop, where):
    cap = 0.3
    took = _child_took(loop, where, cap)
    assert took < cap + Z3_HOLD_SECONDS + _MARGIN, took


@pytest.mark.parametrize("where", ["main", "thread"])
def test_an_inner_cap_does_not_hold_an_outer_one_past_its_own_bound(where):
    cap = 0.3
    took = _child_took("nested", where, cap)
    assert took < cap + Z3_HOLD_SECONDS + _MARGIN, took


def _spin():
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10:
        sum(range(100))
    return "ran on"


@pytest.mark.parametrize("where", ["main", "thread"])
def test_work_that_stays_inside_z3_is_stopped_at_the_hold(where):
    cap = 0.2

    def capped():
        t0 = time.monotonic()
        try:
            _with_timeout(_as_z3(_spin), cap)
        except TimeoutError as e:
            return time.monotonic() - t0, _z3_frames(e.__context__)
        return None, []
    (took, frames), error = _on_a_thread(where, capped)
    assert error is None, error
    assert took is not None, "the cap never stopped the work"
    assert cap + Z3_HOLD_SECONDS - 0.05 <= took < cap + Z3_HOLD_SECONDS + _MARGIN, took
    assert frames == ["z3.stand_in._spin"], frames


@pytest.mark.parametrize("where", ["main", "thread"])
def test_work_outside_z3_is_stopped_at_its_deadline(where):
    cap = 0.3
    took, error = _on_a_thread(where, lambda: _timed(lambda: _with_timeout(_spin, cap)))
    assert error is None, error
    assert took is not None and took < cap + 0.5, took


def _timed(call):
    """The seconds `call()` took to raise TimeoutError, or None when it
    returned."""
    t0 = time.monotonic()
    try:
        call()
    except TimeoutError:
        return time.monotonic() - t0
    return None


# ---- a call that ends after its cap fell due is a timeout -------------------

def _as_z3(func):
    """`func` as code of a module named z3: the cap treats its frame as
    z3's own."""
    return types.FunctionType(func.__code__, {**func.__globals__, "__name__": "z3.stand_in"},
                              func.__name__, func.__defaults__, func.__closure__)


def _slow_return():
    time.sleep(0.6)
    return "returned"


def _slow_error():
    time.sleep(0.6)
    raise ValueError("raised after the cap")


@pytest.mark.parametrize("where", ["main", "thread"])
def test_a_call_that_returns_after_its_cap_fell_due_is_a_timeout(where):
    value, error = _on_a_thread(where, lambda: _with_timeout(_as_z3(_slow_return), 0.1))
    assert isinstance(error, TimeoutError), (value, error)


@pytest.mark.parametrize("where", ["main", "thread"])
def test_an_error_raised_after_its_cap_fell_due_is_a_timeout(where):
    value, error = _on_a_thread(where, lambda: _with_timeout(_as_z3(_slow_error), 0.1))
    assert isinstance(error, TimeoutError), (value, error)


@pytest.mark.parametrize("where", ["main", "thread"])
def test_a_long_z3_check_under_a_short_cap_is_a_timeout(where):
    z3 = pytest.importorskip("z3")
    x, y = z3.Ints("x y")
    solver = z3.Solver()
    solver.set("timeout", 1500)
    solver.add(x > 1, y > 1, x * y == 1_000_000_007 * 998_244_353)

    value, error = _on_a_thread(where, lambda: _with_timeout(solver.check, 0.2))
    assert isinstance(error, TimeoutError), (value, error)


def _z3_sums(z3, until):
    x = z3.Int("x")
    while time.monotonic() < until:
        x + 1
    return "ran on"


# ---- the cap leaves the process as it found it ------------------------------

def test_a_trace_function_in_place_is_in_place_after_the_cap_stops_z3_work():
    z3 = pytest.importorskip("z3")
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("this runs on the main thread")
    before = sys.gettrace()
    events = []

    def tracer(frame, event, arg):
        if before is not None:
            before(frame, event, arg)
        events.append(event)
        return None
    sys.settrace(tracer)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            _with_timeout(lambda: _z3_sums(z3, t0 + 20), 0.2)
        assert sys.gettrace() is tracer
    finally:
        sys.settrace(before)


@pytest.mark.parametrize("where", ["main", "thread"])
def test_the_work_and_its_result_are_released_when_the_cap_returns(where):
    class Result:
        pass

    def body():
        box = [Result()]
        held = weakref.ref(box[0])
        out = _with_timeout(lambda: box[0], 5)
        box.clear()
        del out
        return held
    enabled = gc.isenabled()
    gc.disable()
    try:
        held, error = _on_a_thread(where, body)
        assert error is None, error
        assert held() is None
    finally:
        if enabled:
            gc.enable()


def test_every_solver_watchdog_is_gone_once_its_check_returns(monkeypatch):
    z3 = pytest.importorskip("z3")
    from mathema import regular, relate
    from mathema.koine import solver_question
    from tests._relate_corpus import exact, lit, text
    timers = []
    real = threading.Timer

    class Recorded(real):
        def __init__(self, interval, function, *a, **k):
            super().__init__(interval, function, *a, **k)
            timers.append((getattr(function, "__qualname__", ""), self))
    monkeypatch.setattr(threading, "Timer", Recorded)
    a = lit("a")
    member = relate.Side("L", lambda v: v == "a", ("a",))
    ctx = z3.Context()
    solver = z3.Solver(ctx=ctx)
    solver.add(z3.Int("x", ctx) > 0)
    for _ in range(10):
        regular.find_member([[0, 127]], [a], [])
        solver_question._checked(z3, solver, 5000)
        relate.decide(relate.Question("=", exact(text(a)), exact(text(a))), member, member)
    sites = {name.split(".<locals>")[0] for name, _ in timers}
    assert {"find_member", "_Solving.check", "Context.interrupt"} <= sites, sites
    assert [name for name, t in timers if t.is_alive()] == []


@pytest.mark.parametrize("where", ["main", "thread"])
def test_many_short_caps_over_z3_work_end_only_in_a_timeout_or_a_value(where):
    z3 = pytest.importorskip("z3")
    from mathema import _timeout

    def work():
        while True:
            c = z3.Context()
            s = z3.Solver(ctx=c)
            s.add(z3.Sum([z3.Int(f"x{i}", c) for i in range(8)]) > 3)
            sum(range(50))

    def once(i):
        try:
            _with_timeout(work, (i % 30) / 1000)
            return "value"
        except TimeoutError:
            return "timeout"
        except BaseException as e:  # noqa: BLE001
            return type(e).__name__

    def many():
        thresholds = gc.get_threshold()
        gc.set_threshold(10, 2, 2)
        try:
            ends = [once(i) for i in range(300)]
        finally:
            gc.set_threshold(*thresholds)
        return ends, len(_timeout._STACKS.get(threading.get_ident(), []))
    (ends, left), error = _on_a_thread(where, many)
    assert error is None, error
    assert set(ends) <= {"value", "timeout"}, sorted(set(ends))
    assert left == 0
