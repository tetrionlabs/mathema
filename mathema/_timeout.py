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

#: Seconds until a watchdog that cannot reach another thread's frames
#: looks again at a thread that was running z3's own code.
_REFIRE_SECONDS = 0.005


def _is_z3(frame) -> bool:
    """Intent:
        Whether `frame` runs z3's Python code. z3 pairs each C call with
        Python bookkeeping (a solver is made and then counted, a context
        is freed and then marked freed), and an exception raised between
        the two leaves an object freed or miscounted, which aborts the
        process when z3 next touches it.
    """
    module = frame.f_globals.get("__name__")
    return isinstance(module, str) and (module == "z3" or module.startswith("z3."))


def _is_own(frame) -> bool:
    """Intent:
        Whether `frame` runs this module's code, where an expiry waiting
        for a point outside z3 is not raised: the cap's own bookkeeping
        runs to its end.
    """
    return frame.f_globals.get("__name__") == __name__


def _delivery_point(frame, stop) -> tuple:
    """Intent:
        Where an expiry falling due at `frame` can be raised, walking
        out to the guard's own frame `stop` (not included): whether any
        frame on the way runs z3's Python code, and the frames outside
        the outermost one that does (every frame when none does). Once
        one of those frames runs its next instruction, every frame
        inside it has returned, so no z3 code is on the stack there.
    """
    in_z3 = False
    frames: list = []
    while frame is not None and frame is not stop:
        if _is_z3(frame):
            in_z3 = True
            frames = []
        else:
            frames.append(frame)
        frame = frame.f_back
    return in_z3, frames


def _clean_to(frame, stop) -> bool:
    """Intent:
        Whether `stop` is on the stack from `frame` outward and no frame
        between them runs z3's Python code or this module's.
    """
    while frame is not None:
        if frame is stop:
            return True
        if _is_z3(frame) or _is_own(frame):
            return False
        frame = frame.f_back
    return False


class _Delivery:
    """Intent:
        An expiry that fell due while z3's own code ran on a thread, to
        be raised at the first point outside it: the frames any of whose
        next instruction is such a point, the guard frame it belongs
        to, and, where it is delivered through the trace function, the
        trace state to put back.
    """
    __slots__ = ("frames", "ids", "stop", "saved", "prior_trace")

    def __init__(self, frames: list, stop) -> None:
        self.frames = frames
        self.ids = {id(f) for f in frames}
        self.stop = stop
        self.saved: list = []
        self.prior_trace = None


# Expiries waiting to be delivered, by thread, all guarded by
# _DELIVERY_LOCK, and the sys.monitoring tool and code objects watching
# for their delivery points (Python 3.12 and later).
_DELIVERIES: dict = {}
_DELIVERY_LOCK = threading.RLock()
_MONITORING = hasattr(sys, "monitoring")
_monitor_tool: "int | None" = None
_monitored: set = set()


def _deliver(thread_id: int, delivery: _Delivery) -> None:
    """Intent:
        Raise the expiry `delivery` holds, in its own thread, at a point
        with no z3 code on the stack, after taking it off the waiting
        expiries.
    """
    with _DELIVERY_LOCK:
        if _DELIVERIES.get(thread_id) is delivery:
            del _DELIVERIES[thread_id]
            _settle(delivery)
    raise _WallClockExpired(_EXPIRED)


def _on_instruction(code, offset):
    """Intent:
        The sys.monitoring callback for an instruction in a watched
        code object: the delivery point when it runs in a frame the
        thread's waiting expiry watches.
    """
    delivery = _DELIVERIES.get(threading.get_ident())
    if delivery is None:
        return None
    frame = sys._getframe(1)
    if (id(frame) in delivery.ids and any(f is frame for f in delivery.frames)
            and not _is_own(frame)):
        _deliver(threading.get_ident(), delivery)
    return None


def _on_start(code, offset):
    """Intent:
        The sys.monitoring callback for a function starting: the
        delivery point when no z3 code is on the stack out to the guard.
    """
    delivery = _DELIVERIES.get(threading.get_ident())
    if delivery is None:
        return None
    if _clean_to(sys._getframe(1), delivery.stop):
        _deliver(threading.get_ident(), delivery)
    return None


def _trace_call(frame, event, arg):
    """Intent:
        The trace function while an expiry waits on a thread that has no
        sys.monitoring: a function starting with no z3 code on the stack
        out to the guard is the delivery point. It traces no new frame.
    """
    delivery = _DELIVERIES.get(threading.get_ident())
    if delivery is not None and _clean_to(frame, delivery.stop):
        _deliver(threading.get_ident(), delivery)
    return None


def _trace_frame(frame, event, arg):
    """Intent:
        The trace function of a frame a waiting expiry watches: any
        event there is the delivery point.
    """
    delivery = _DELIVERIES.get(threading.get_ident())
    if delivery is not None and id(frame) in delivery.ids and not _is_own(frame):
        _deliver(threading.get_ident(), delivery)
    return _trace_frame


def _claim_monitor_tool() -> "int | None":
    """Intent:
        A sys.monitoring tool id for watching delivery points, claimed
        from those no other tool holds, with its callbacks registered;
        None when every id is taken. Called with _DELIVERY_LOCK held.
    """
    global _monitor_tool
    if _monitor_tool is not None:
        return _monitor_tool
    monitoring = sys.monitoring
    for tool in (4, 3, 2, 0, 5, 1):
        if monitoring.get_tool(tool) is None:
            monitoring.use_tool_id(tool, "mathema wall-clock cap")
            monitoring.register_callback(tool, monitoring.events.INSTRUCTION, _on_instruction)
            monitoring.register_callback(tool, monitoring.events.PY_START, _on_start)
            _monitor_tool = tool
            return tool
    return None


def _watch_monitored() -> None:
    """Intent:
        Watch exactly the code objects of the frames the waiting
        expiries watch, and function starts while any expiry waits;
        release the tool when none does. Called with _DELIVERY_LOCK
        held.
    """
    global _monitor_tool, _monitored
    tool = _monitor_tool
    if tool is None:
        return
    monitoring = sys.monitoring
    codes = {f.f_code for d in _DELIVERIES.values() for f in d.frames}
    for code in codes - _monitored:
        monitoring.set_local_events(tool, code, monitoring.events.INSTRUCTION)
    for code in _monitored - codes:
        monitoring.set_local_events(tool, code, 0)
    _monitored = codes
    monitoring.set_events(tool, monitoring.events.PY_START if _DELIVERIES else 0)
    if not _DELIVERIES:
        monitoring.register_callback(tool, monitoring.events.INSTRUCTION, None)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
        _monitor_tool = None


def _deliver_later(thread_id: int, frames: list, stop) -> "str | None":
    """Intent:
        Arrange for the expiry falling due now on thread `thread_id` to
        be raised at its first point with no z3 code on the stack out to
        `stop`: the next instruction of one of `frames`, or the start of
        a function with no z3 code outside it. Through sys.monitoring
        from Python 3.12, for any thread; before it, through the trace
        function, for the calling thread alone: "monitoring" or "trace",
        or None when neither reaches the thread.
    """
    with _DELIVERY_LOCK:
        if _MONITORING and _claim_monitor_tool() is not None:
            _DELIVERIES[thread_id] = _Delivery(frames, stop)
            _watch_monitored()
            return "monitoring"
        if thread_id != threading.get_ident():
            return None
        delivery = _Delivery(frames, stop)
        delivery.prior_trace = sys.gettrace()
        for f in frames:
            delivery.saved.append((f, f.f_trace, f.f_trace_opcodes))
            f.f_trace = _trace_frame
            f.f_trace_opcodes = True
        _DELIVERIES[thread_id] = delivery
        sys.settrace(_trace_call)
        return "trace"


def _settle(delivery: _Delivery) -> None:
    """Intent:
        Stop watching for `delivery`, taken off the waiting expiries:
        its code objects unwatched, and the trace functions it set put
        back as they were. Called with _DELIVERY_LOCK held.
    """
    if delivery.saved:
        for f, trace, opcodes in delivery.saved:
            f.f_trace = trace
            f.f_trace_opcodes = opcodes
        sys.settrace(delivery.prior_trace)
    elif _MONITORING:
        _watch_monitored()
    delivery.frames, delivery.ids, delivery.saved = [], set(), []


def _end_delivery(thread_id: int, stop) -> None:
    """Intent:
        Take off the waiting expiries the one of the guard whose frame
        is `stop` on thread `thread_id`, if it is still waiting, and
        stop watching for it.
    """
    with _DELIVERY_LOCK:
        delivery = _DELIVERIES.get(thread_id)
        if delivery is not None and delivery.stop is stop:
            del _DELIVERIES[thread_id]
            _settle(delivery)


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

        An expiry that falls due while z3's own Python code runs is
        raised at the first point after with no z3 code on the stack
        (see `_delivery_point`): the next instruction of the frame that
        called into z3, or the start of a function outside z3, so the
        stop comes at most the rest of the one z3 call in progress late.
        On the main thread this holds on every supported Python, through
        `sys.monitoring` from 3.12 and the trace function before it (a
        trace function in place is suspended from that moment and put
        back at this boundary). A func that returns, or raises an
        `Exception`, after its cap fell due raises TimeoutError. The
        default is a fallback only; real call sites pass their own
        value.
    """
    if (not hasattr(signal, "SIGALRM")
            or threading.current_thread() is not threading.main_thread()):
        return _with_watchdog(func, seconds)
    cap = {"stop": sys._getframe(), "fell due": False, "trace": None}
    prior_trace = sys.gettrace()

    def _handler(signum, frame):
        in_z3, frames = _delivery_point(frame, cap["stop"])
        cap["fell due"] = True
        if in_z3:
            route = _deliver_later(threading.get_ident(), frames, cap["stop"])
            cap["trace"] = cap["trace"] or route == "trace"
            if route is not None:
                return
            signal.setitimer(signal.ITIMER_REAL, _REFIRE_SECONDS)
            return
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
        cap["stop"] = None
        return _with_watchdog(func, seconds)
    # a nested cap must not silently cancel an enclosing one: the time
    # already standing on the outer alarm is remembered and restored
    # (minus what this call consumed) on the way out, so an inner
    # 3-second helper inside a 15-second guard leaves the guard armed
    outer_remaining = signal.getitimer(signal.ITIMER_REAL)[0]
    started = time.monotonic()
    # the inner cap never outlives the enclosing deadline
    effective = (min(float(seconds), outer_remaining)
                 if outer_remaining > 0 else float(seconds))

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
        if (isinstance(unraisable.exc_value, _WallClockExpired)
                and threading.current_thread() is threading.main_thread()):
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            return
        prior_hook(unraisable)

    sys.unraisablehook = _rearm_swallowed_alarm
    signal.setitimer(signal.ITIMER_REAL, effective)
    try:
        try:
            out = func()
        finally:
            # an alarm already pending as the timer is disarmed is
            # delivered here, inside the boundary, so it too becomes
            # the TimeoutError below
            signal.setitimer(signal.ITIMER_REAL, 0)
        if cap["fell due"]:
            raise _WallClockExpired(_EXPIRED)
        return out
    except _WallClockExpired as e:
        raise TimeoutError(str(e)) from None
    except Exception:
        if cap["fell due"]:
            raise TimeoutError(str(_WallClockExpired(_EXPIRED))) from None
        raise
    finally:
        _end_delivery(threading.get_ident(), cap["stop"])
        if cap["trace"]:
            sys.settrace(prior_trace)
        cap["stop"] = None
        sys.unraisablehook = prior_hook
        signal.signal(signal.SIGALRM, previous)
        if outer_remaining > 0:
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
        One watchdog cap: the thread it guards, the monotonic deadline,
        whether it can still fire, whether an expiry has been raised
        in its thread, whether its deadline has passed while it was
        armed, whether its bookkeeping (stack entry, hook
        count) has been released, and the guarding call's own frame
        while it is armed.
    """
    __slots__ = ("thread_id", "deadline", "armed", "fired", "fell_due", "released", "frame")

    def __init__(self, thread_id: int, deadline: float, frame=None):
        self.thread_id = thread_id
        self.deadline = deadline
        self.armed = True
        self.fired = False
        self.fell_due = False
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
        armed, at a point with no z3 code on that thread's stack
        (`_deliver_later`) where sys.monitoring reaches the thread.
        Without it the expiry is raised at once when no z3 code is on
        the stack, and otherwise the guard is put back on the heap a
        moment later. Called with _WATCH held.
    """
    if not guard.armed:
        return
    guard.fell_due = True
    in_z3, frames = _delivery_point(sys._current_frames().get(guard.thread_id), guard.frame)
    if guard.thread_id != threading.get_ident() and _MONITORING:
        if _deliver_later(guard.thread_id, frames, guard.frame) is not None:
            return
    if in_z3:
        guard.deadline = time.monotonic() + _REFIRE_SECONDS
        _schedule(guard)
        return
    guard.fired = True
    _raise_in_thread(guard.thread_id, _WallClockExpired)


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
    if isinstance(unraisable.exc_value, _WallClockExpired):
        with _WATCH:
            stack = _STACKS.get(threading.get_ident())
            if stack:
                guard = stack[-1]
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
            deadline = min(deadline, stack[-1].deadline)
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
        _end_delivery(guard.thread_id, guard.frame)
        guard.frame = None
        if guard.released:
            return
        stack = _STACKS.get(guard.thread_id, [])
        above = stack[stack.index(guard):] if guard in stack else [guard]
        pending = any(g.fired for g in stack)
        for g in above:
            g.armed = False
            _end_delivery(g.thread_id, g.frame)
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
        From Python 3.12 the expiry is raised in this thread through
        `sys.monitoring` at its first point with no z3 code on the stack
        (see `_deliver_later`), the same point as on the main thread.
        Before 3.12 the watchdog raises it at this thread's next bytecode
        boundary, and only when no z3 code is on the stack as it looks;
        it looks again every `_REFIRE_SECONDS` while z3 code is there,
        so work that keeps calling z3 can run past its cap until a look
        finds it outside z3, and a thread that enters z3 as the expiry is
        raised takes it inside z3. Pure-Python work (nearly all of sympy)
        is cut at the deadline, but a single long C-level call (a
        big-integer gcd, `time.sleep`, a blocking read) runs to its end
        before the expiry lands. A func that returns, or raises an
        `Exception`, after its cap fell due raises TimeoutError. Outside
        CPython there is no way to raise in another thread, and func
        runs uncapped.
    """
    if not _watchdog_available():
        return func()
    guard = _arm(seconds)
    try:
        try:
            out = func()
        finally:
            _disarm(guard)
        if guard.fell_due:
            raise _WallClockExpired(_EXPIRED)
        return out
    except _WallClockExpired:
        _disarm(guard)
        raise TimeoutError(_EXPIRED) from None
    except Exception:
        if guard.fell_due:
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
