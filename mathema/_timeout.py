# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Wall-clock timeout helper (`_with_timeout`) and its two shared cap
constants. Stdlib-only, no dependency on anything else in the package;
this is what lets both `diagnostics.py` and `symbolic/_proof_support.py`
reach into it without creating an import cycle between them (diagnostics
imports the symbolic package; symbolic/_proof_support is documented as
leaf-level and must not import diagnostics back).
"""
from __future__ import annotations

import contextlib
import contextvars
import heapq
import itertools
import os
import signal
import sys
import threading
import time


def _seconds_from_env(name: str, default: int) -> int:
    """Intent:
        One budget constant, seeded from its environment variable the
        same way `MATHEMA_UNICODE` seeds the render mode: read once at
        import, whole seconds, floor 1. An unset or unreadable value
        keeps the default.
    """
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return max(1, value)


# Wall-clock caps for _with_timeout(), one place, reused by diagnostics.py,
# probing.py, and symbolic/_prove.py/_proof_support.py rather than each
# hardcoding its own number. MATHEMA_FAST_TIMEOUT and
# MATHEMA_EXTENSIVE_TIMEOUT (whole seconds) override the defaults for a
# whole process; the knob for a claim whose computation is long but
# finite.
FAST_TIMEOUT_SECONDS = _seconds_from_env("MATHEMA_FAST_TIMEOUT", 3)
EXTENSIVE_TIMEOUT_SECONDS = _seconds_from_env("MATHEMA_EXTENSIVE_TIMEOUT", 15)
# The cap on each per-function step of a `mathema badges` run (its
# coverage pass, its docsync, its clarity), whole seconds;
# MATHEMA_BADGES_STEP_TIMEOUT overrides it for a whole process.
BADGES_STEP_TIMEOUT_SECONDS = _seconds_from_env("MATHEMA_BADGES_STEP_TIMEOUT",
                                                60)

_EXPIRED = "exceeded the wall-clock cap"

#: Seconds until an expiry held back while z3's own code runs is tried again.
_REFIRE_SECONDS = 0.005
#: Seconds after the cap raises its expiry that it raises it again if
#: the guarded call is still running, so an expiry something swallowed
#: (a finalizer, a library's `except Exception` around a ctypes call that
#: reports it as `ArgumentError`) still stops the call.
_RAISE_AGAIN_SECONDS = 0.05
#: Seconds past its deadline an expiry is held back while z3's own code
#: runs; past them it is raised where the guarded code is, inside z3 or
#: not.
Z3_HOLD_SECONDS = 2.0


def _inside_z3(frame, stop) -> bool:
    """Intent:
        Whether a frame from `frame` out to the guard's own frame `stop`
        (not included) runs z3's Python code. z3 pairs each C call with
        Python bookkeeping (a solver is made and then counted, a context
        is freed and then marked freed), and an exception raised between
        the two leaves an object freed or miscounted, which aborts the
        process when z3 next touches it.
    """
    while frame is not None and frame is not stop:
        module = frame.f_globals.get("__name__")
        if isinstance(module, str) and (module == "z3" or module.startswith("z3.")):
            return True
        frame = frame.f_back
    return False


def _runs_own(frame, stop) -> bool:
    """Intent:
        Whether a frame from `frame` out to the guard's own frame `stop`
        (not included) runs this module's code: the thread is still
        arming or releasing a cap.
    """
    while frame is not None and frame is not stop:
        if frame.f_globals.get("__name__") == __name__:
            return True
        frame = frame.f_back
    return False


_LOWERING_CAP: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_lowering_cap", default=None)


def lowering_cap() -> int:
    """The wall-clock cap for lowering-time sympy work (the limit and
    antiderivative evaluation inside law parsing): the active tier's
    budget when one is set, try_prove sets the extensive budget under
    `extensive=True`, so a limit that outruns the fast cap gets the
    extensive one before the claim reports unliftable, and the fast
    budget otherwise."""
    cap = _LOWERING_CAP.get()
    return FAST_TIMEOUT_SECONDS if cap is None else cap


@contextlib.contextmanager
def tier_budget(seconds: int):
    """Intent:
        Scope `lowering_cap()` to `seconds` for the enclosed work,
        how the proof entry point hands its tier's budget down to the
        lowering sites without threading a parameter through the
        recursive law parser.
    """
    token = _LOWERING_CAP.set(seconds)
    try:
        yield
    finally:
        _LOWERING_CAP.reset(token)


def _wraps_expiry(error: BaseException) -> bool:
    """Intent:
        Whether `error` is the expiry as ctypes reports it: an expiry
        raised while ctypes converts a call's arguments (inside z3's
        bindings, once a hold is over) comes out as `ArgumentError`
        naming `_WallClockExpired`.
    """
    return (type(error).__name__ == "ArgumentError"
            and type(error).__module__ == "ctypes"
            and f"{_WallClockExpired.__name__}: " in str(error))


#: The SIGALRM caps running on the main thread, innermost last.
_MAIN_CAPS: list = []


class _AlarmCap:
    """Intent:
        One SIGALRM cap's state: the guarding call's own frame while it
        runs, its monotonic deadline, and whether an expiry is held back
        while z3's own code runs.
    """
    __slots__ = ("stop", "deadline", "held")

    def __init__(self, stop) -> None:
        self.stop = stop
        self.deadline = 0.0
        self.held = False


def _with_timeout(func, seconds: int = 5):
    """Intent:
        Run func with a wall-clock cap of `seconds`.

    Raises:
        TimeoutError: func was still running when the cap expired.

    Notes:
        A sympy.solve or .equals() call can hang on an equation with no
        closed-form answer. Inside func the expiry is the
        BaseException `_WallClockExpired`; this boundary converts it to
        TimeoutError. On the main thread of a POSIX process the cap is
        a SIGALRM interval timer; on any other thread, or without
        SIGALRM, a watchdog thread raises the expiry in the guarded
        thread (see `_with_watchdog`).

        An expiry that falls due while z3's own Python code runs (see
        `_inside_z3`) is held back and tried again every
        `_REFIRE_SECONDS`, for at most `Z3_HOLD_SECONDS` past the
        deadline: a func that leaves z3 within that time is stopped
        outside it, with z3's state whole. A func still inside z3 when
        the hold ends is stopped there, and z3's state is then not
        assured. An expiry raised and then swallowed (by a finalizer, or
        by a library around a ctypes call that reports it as
        `ArgumentError`) is raised again every `_RAISE_AGAIN_SECONDS`
        while func runs. A cap nested in another takes the enclosing
        deadline when that is sooner, so one armed while the enclosing
        cap holds back is due at once with the enclosing bound, and the
        enclosing cap is armed again from its own deadline on the way
        out. While the cap's own bookkeeping runs (arming or releasing a
        nested cap, which calls no z3 and no code of func's, only the
        unraisable hook that was installed before) the expiry waits for
        it to end. A func that returns, or raises an `Exception`, while
        an expiry is held back raises TimeoutError. The default is a
        fallback only; real call sites pass their own value.
    """
    if (not hasattr(signal, "SIGALRM")
            or threading.current_thread() is not threading.main_thread()):
        return _with_watchdog(func, seconds)
    cap = _AlarmCap(sys._getframe())
    outer = _MAIN_CAPS[-1] if _MAIN_CAPS else None

    def _handler(signum, frame):
        if _runs_own(frame, cap.stop) or (
                _inside_z3(frame, cap.stop)
                and time.monotonic() < cap.deadline + Z3_HOLD_SECONDS):
            cap.held = True
            signal.setitimer(signal.ITIMER_REAL, _REFIRE_SECONDS)
            return
        cap.held = False
        signal.setitimer(signal.ITIMER_REAL, _RAISE_AGAIN_SECONDS)
        # a BaseException, deliberately: the alarm fires inside
        # arbitrary library code (sympy's solve internals carry their
        # own broad `except Exception` blocks), and an Exception-class
        # timeout raised there can be swallowed by the library and the
        # computation carries on unguarded; a live 35s+ hang under a
        # 15s cap traced to exactly that. BaseException passes through
        # `except Exception`; the boundary below converts it to the
        # TimeoutError every caller already handles.
        raise _WallClockExpired(_EXPIRED)

    try:
        previous = signal.signal(signal.SIGALRM, _handler)
    except ValueError:
        cap.stop = None
        return _with_watchdog(func, seconds)
    # a nested cap must not silently cancel an enclosing one. An
    # enclosing cap of this module is put back from its own deadline on
    # the way out; any other alarm standing is remembered and restored
    # (minus what this call consumed), so an inner 3-second helper
    # inside a 15-second guard leaves the guard armed
    outer_remaining = 0.0 if outer is not None else signal.getitimer(signal.ITIMER_REAL)[0]
    started = time.monotonic()
    # the inner cap never outlives the enclosing deadline: one armed
    # while the enclosing cap holds its expiry back is due at once, and
    # held back no longer than the enclosing cap's own bound
    cap.deadline = started + float(seconds)
    if outer is not None:
        cap.deadline = min(cap.deadline, outer.deadline)
    elif outer_remaining > 0:
        cap.deadline = min(cap.deadline, started + outer_remaining)
    effective = max(cap.deadline - started, 0.001)

    # the alarm can land inside a finalizer (a GC-closed generator in
    # sympy's caches, typically), where the interpreter cannot
    # propagate an exception: the raise would be reported as
    # "Exception ignored in ..." with a full traceback, then dropped,
    # which both reads as a crash and silently LOSES the cap (the
    # guarded call runs on unbounded). The scoped hook swallows exactly
    # that report and re-arms the timer, so the cap fires again a
    # moment later, in code that can propagate it. Every other
    # unraisable still reaches whatever hook was already installed.
    prior_hook = sys.unraisablehook

    def _rearm_swallowed_alarm(unraisable):
        if ((isinstance(unraisable.exc_value, _WallClockExpired)
                or _wraps_expiry(unraisable.exc_value))
                and threading.current_thread() is threading.main_thread()):
            cap.held = True
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            return
        prior_hook(unraisable)

    sys.unraisablehook = _rearm_swallowed_alarm
    _MAIN_CAPS.append(cap)
    signal.setitimer(signal.ITIMER_REAL, effective)
    try:
        try:
            out = func()
        finally:
            # an alarm already pending as the timer is disarmed is
            # delivered here, inside the boundary, so it too becomes
            # the TimeoutError below
            signal.setitimer(signal.ITIMER_REAL, 0)
        if cap.held:
            raise _WallClockExpired(_EXPIRED)
        return out
    except _WallClockExpired as e:
        raise TimeoutError(str(e)) from None
    except Exception as e:
        if cap.held or _wraps_expiry(e):
            raise TimeoutError(str(_WallClockExpired(_EXPIRED))) from None
        raise
    finally:
        cap.stop = None
        if _MAIN_CAPS and _MAIN_CAPS[-1] is cap:
            _MAIN_CAPS.pop()
        sys.unraisablehook = prior_hook
        # no tick of this cap outlives its handler
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if outer is not None:
            # the enclosing cap, from its own deadline: one already
            # past fires as soon as its own handler is back in place
            signal.setitimer(signal.ITIMER_REAL,
                             max(outer.deadline - time.monotonic(), 0.001))
        elif outer_remaining > 0:
            left = outer_remaining - (time.monotonic() - started)
            # an outer deadline that already passed fires as soon as
            # its own handler is back in place
            signal.setitimer(signal.ITIMER_REAL, max(left, 0.001))


class _WallClockExpired(BaseException):
    """Intent:
        The alarm's own in-flight exception, BaseException so no
        library-internal `except Exception` can absorb it before it
        reaches `_with_timeout`'s boundary, where it becomes the
        public TimeoutError. `fired` counts every one made in this
        process, so a caller can tell whether any cap fired while its
        work ran, wherever that cap was caught.
    """

    fired = 0

    def __init__(self, *args) -> None:
        super().__init__(*args)
        _WallClockExpired.fired += 1


class _Guard:
    """Intent:
        One watchdog cap: the thread it guards, the monotonic time the
        watchdog next looks at it, the deadline it was armed with,
        whether it can still fire, whether an expiry has been raised in
        its thread, whether one is held back while z3's own code runs,
        whether its bookkeeping (stack entry, hook count) has been
        released, and the guarding call's own frame while it is armed.
    """
    __slots__ = ("thread_id", "deadline", "due", "armed", "fired", "held", "released",
                 "frame")

    def __init__(self, thread_id: int, deadline: float, frame=None):
        self.thread_id = thread_id
        self.deadline = deadline
        self.due = deadline
        self.armed = True
        self.fired = False
        self.held = False
        self.released = False
        self.frame = frame


# Shared watchdog state, all of it guarded by _WATCH: the heap of
# (deadline, sequence, guard) entries the watchdog thread sleeps on,
# the per-thread stacks of nested guards, and the unraisable hook's
# install count.
_WATCH = threading.Condition()
_HEAP: list = []
_SEQUENCE = itertools.count()
_STACKS: dict = {}
_watchdog: threading.Thread | None = None
_hook_users = 0
_hook_prior = None


def _raise_in_thread(thread_id: int, exc) -> None:
    """Intent:
        Schedule `exc` (a class, or None to clear) to be raised in the
        thread `thread_id` at its next bytecode boundary, through
        CPython's PyThreadState_SetAsyncExc. Only one exception can be
        pending per thread; a new one replaces it.
    """
    import ctypes
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id),
        None if exc is None else ctypes.py_object(exc))


def _watchdog_available() -> bool:
    """Intent:
        Whether this interpreter can raise an exception in another
        thread: CPython with ctypes.
    """
    if sys.implementation.name != "cpython":
        return False
    try:
        import ctypes
    except ImportError:
        return False
    return hasattr(ctypes, "pythonapi")


def _fire(guard: _Guard) -> None:
    """Intent:
        Raise the expiry in the guard's thread if the guard is still
        armed. While that thread is still arming or releasing a cap in
        this module, and while it runs z3's own code (`_inside_z3`) for
        at most `Z3_HOLD_SECONDS` past its deadline, the guard is put
        back on the heap `_REFIRE_SECONDS` later instead. Called with
        _WATCH held.
    """
    if not guard.armed:
        return
    now = time.monotonic()
    frame = sys._current_frames().get(guard.thread_id)
    if ((guard.thread_id != threading.get_ident() and _runs_own(frame, guard.frame))
            or (now < guard.due + Z3_HOLD_SECONDS and _inside_z3(frame, guard.frame))):
        guard.held = True
        guard.deadline = now + _REFIRE_SECONDS
        _schedule(guard)
        return
    guard.held = False
    guard.fired = True
    _raise_in_thread(guard.thread_id, _WallClockExpired)
    guard.deadline = now + _RAISE_AGAIN_SECONDS
    _schedule(guard)


def _schedule(guard: _Guard) -> None:
    """Intent:
        Put the guard on the watchdog's heap at its deadline, starting
        the watchdog thread on first use. Called with _WATCH held.
    """
    global _watchdog
    heapq.heappush(_HEAP, (guard.deadline, next(_SEQUENCE), guard))
    if _watchdog is None or not _watchdog.is_alive():
        _watchdog = threading.Thread(target=_watch, name="mathema-deadline",
                                     daemon=True)
        _watchdog.start()
    _WATCH.notify()


def _watch() -> None:
    """Intent:
        The watchdog loop: sleep until the earliest armed deadline,
        then raise the expiry in that guard's thread.
    """
    with _WATCH:
        while True:
            while _HEAP and not _HEAP[0][2].armed:
                heapq.heappop(_HEAP)
            if not _HEAP:
                _WATCH.wait()
                continue
            wait = _HEAP[0][0] - time.monotonic()
            if wait > 0:
                _WATCH.wait(wait)
                continue
            _fire(heapq.heappop(_HEAP)[2])


def _refire_swallowed_expiry(unraisable) -> None:
    """Intent:
        The unraisable hook installed while any watchdog guard is
        armed. An expiry raised inside a finalizer cannot propagate and
        is reported here instead; when it belongs to a thread with an
        armed guard the report is dropped and the expiry is raised
        again 50ms later, in code that can propagate it. Every other
        report goes to the hook that was installed before.
    """
    if isinstance(unraisable.exc_value, _WallClockExpired) or _wraps_expiry(unraisable.exc_value):
        with _WATCH:
            stack = _STACKS.get(threading.get_ident())
            if stack:
                guard = stack[-1]
                guard.held = True
                guard.deadline = time.monotonic() + 0.05
                _schedule(guard)
                return
    prior = _hook_prior or sys.__unraisablehook__
    prior(unraisable)


def _arm(seconds) -> _Guard:
    """Intent:
        Arm a watchdog guard on the calling thread, `seconds` from now
        and never past the deadline of a guard it is nested in, and
        make sure the unraisable hook is installed.
    """
    global _hook_users, _hook_prior
    thread_id = threading.get_ident()
    deadline = time.monotonic() + float(seconds)
    with _WATCH:
        stack = _STACKS.setdefault(thread_id, [])
        if stack:
            deadline = min(deadline, stack[-1].due)
        guard = _Guard(thread_id, deadline, sys._getframe(1))
        stack.append(guard)
        if sys.unraisablehook is not _refire_swallowed_expiry:
            _hook_prior = sys.unraisablehook
            sys.unraisablehook = _refire_swallowed_expiry
        _hook_users += 1
        _schedule(guard)
    return guard


def _disarm(guard: _Guard) -> None:
    """Intent:
        Stop the guard from firing, release it and every guard still
        nested above it on its thread's stack, and clear any expiry
        still pending in the thread. The last release restores the
        unraisable hook. Safe to call again after an interrupted call.
    """
    global _hook_users, _hook_prior
    with _WATCH:
        guard.armed = False
        guard.frame = None
        if guard.released:
            return
        stack = _STACKS.get(guard.thread_id, [])
        above = stack[stack.index(guard):] if guard in stack else [guard]
        pending = any(g.fired for g in stack)
        for g in above:
            g.armed = False
            g.frame = None
            if g in stack:
                stack.remove(g)
            if not g.released:
                g.released = True
                _hook_users -= 1
        clear_here = pending and guard.thread_id == threading.get_ident()
        if pending and not clear_here:
            _raise_in_thread(guard.thread_id, None)
        if not stack:
            _STACKS.pop(guard.thread_id, None)
        if _hook_users <= 0:
            _hook_users = 0
            if sys.unraisablehook is _refire_swallowed_expiry:
                sys.unraisablehook = _hook_prior
            _hook_prior = None
    if clear_here:
        _consume_pending_expiry()


class _ExpiryConsumed(BaseException):
    """Intent:
        The stand-in exception `_consume_pending_expiry` delivers to
        its own thread in place of an expiry that may still be pending.
    """


def _consume_pending_expiry() -> None:
    """Intent:
        Clear an expiry that may still be pending on the calling thread
        by replacing it with `_ExpiryConsumed` and taking that at once,
        so the interpreter's pending-exception signal is cleared the way
        a delivered exception clears it.

    Notes:
        Clearing the pending exception directly (`_raise_in_thread`
        with None) leaves that signal raised on CPython 3.11 with no
        exception to clear it, and opcode tracing on any thread then
        spins forever.
    """
    try:
        _raise_in_thread(threading.get_ident(), _ExpiryConsumed)
        for _ in range(1_000_000):
            pass
    except _ExpiryConsumed:
        return
    _raise_in_thread(threading.get_ident(), None)


def _fire_overdue(thread_id: int) -> None:
    """Intent:
        Raise the expiry again for the innermost guard still armed on
        the thread if its deadline has passed, so code that handled an
        inner guard's TimeoutError is still stopped by the enclosing
        guard.
    """
    with _WATCH:
        stack = _STACKS.get(thread_id)
        if stack and stack[-1].deadline <= time.monotonic():
            _fire(stack[-1])


def _with_watchdog(func, seconds):
    """Intent:
        `_with_timeout` for a thread that cannot take SIGALRM: a
        watchdog thread raises `_WallClockExpired` in this thread at
        the deadline, and this boundary converts it to TimeoutError.

    Notes:
        The expiry is delivered at the guarded thread's next bytecode
        boundary, so pure-Python work (nearly all of sympy) is cut at
        the deadline, but a single long C-level call (a big-integer
        gcd, `time.sleep`, a blocking read) runs to its end before the
        expiry lands. While this thread runs z3's own code, or is still
        arming or releasing a cap, the watchdog holds the expiry back
        and looks again every `_REFIRE_SECONDS`, for at most
        `Z3_HOLD_SECONDS` past the deadline; it raises the expiry when a
        look finds the thread outside them, and the thread can enter z3
        between that look and the raise, so here, unlike on the main
        thread, an expiry raised within the hold can still land inside
        z3. A func still inside z3 when the hold ends is stopped there,
        and z3's state is then not assured. A func that returns, or raises an `Exception`, while
        an expiry is held back raises TimeoutError. Outside CPython
        there is no way to raise in another thread, and func runs
        uncapped.
    """
    if not _watchdog_available():
        return func()
    guard = _arm(seconds)
    try:
        try:
            out = func()
        finally:
            _disarm(guard)
        if guard.held:
            raise _WallClockExpired(_EXPIRED)
        return out
    except _WallClockExpired:
        _disarm(guard)
        raise TimeoutError(_EXPIRED) from None
    except Exception as e:
        if guard.held or _wraps_expiry(e):
            raise TimeoutError(str(_WallClockExpired(_EXPIRED))) from None
        raise
    finally:
        _fire_overdue(guard.thread_id)


def _reset_after_fork() -> None:
    """Intent:
        A forked child has none of the parent's threads: start it with
        no watchdog, no guards and a fresh condition.
    """
    global _WATCH, _watchdog, _hook_users, _hook_prior
    _WATCH = threading.Condition()
    _HEAP.clear()
    _STACKS.clear()
    _watchdog = None
    if _hook_users and sys.unraisablehook is _refire_swallowed_expiry:
        sys.unraisablehook = _hook_prior
    _hook_users = 0
    _hook_prior = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)
