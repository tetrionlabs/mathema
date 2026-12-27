# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A check run whole in a child process.

A function whose effects examine cannot read, or that changes state the
process keeps between calls, is checked in a fork of the checking
process (`run`). Each call of user code in the child runs in a fresh
temporary folder, which is also its HOME and TMPDIR, with the
environment `_contained` keeps for an isolated child; mathema's own
work between calls keeps the folder and the environment the check
started with. Module state the function changes ends with the child. While a call of user code runs in the child (`user_call`), an
audit hook refuses the effects a check never calls a function for: a
file changed outside the child's folder (its path resolved, symlinks
and `..` followed), a connection, a bind or a name lookup (loopback
included), a program started, the working folder changed, or a wait.
The first refusal is the child's answer, whatever the code under test
does with the `CallRefused` it raises.

The child sends back what the check returned or raised, pickled, with
the warnings it issued and what it wrote to `sys.stdout` and
`sys.stderr`; the checking process issues and writes them again. A
child that ends without an answer, or that runs past the failsafe wall
clock and is stopped, is read from outside: how it ended is the answer.

The hook sees what Python's audit events report: native code, `ctypes`
and C extensions that make system calls of their own are not seen.
"""
from __future__ import annotations

import io
import os
import pickle
import select
import shutil
import signal
import sys
import tempfile
import time
import warnings
from typing import Any

#: the effects whose function a check runs in a child: what examine
#: cannot read, and state the process keeps between calls
CHILD_RUN_EFFECTS = frozenset({"unknown", "code.dynamic", "code.native",
                               "state.write"})

# :draft a whole check's failsafe in a child: in-process a check has no
# such limit, so the child's only stops one that never ends
CHECK_FAILSAFE_SECONDS = 600.0

_STATE: "dict[str, Any]" = {"child": False, "calls": 0, "home": "",
                           "refused": None, "started": "", "own_env": {},
                           "call_env": {}}


def in_child() -> bool:
    """Whether this process is a child running a check."""
    return _STATE["child"]


def available() -> bool:
    """Whether a check can be run in a child here (the platform forks)."""
    return hasattr(os, "fork")


def runs_in_child(refusal: "dict | None") -> bool:
    """Intent:
        Whether a refusal (`_examine.call_refusal`) names only effects
        a child process admits the calls of (`CHILD_RUN_EFFECTS`).
    """
    if refusal is None:
        return False
    return set(refusal.get("effects") or (refusal["effect"],)) \
        <= CHILD_RUN_EFFECTS


def enter_call() -> None:
    """A call of user code starts: the child's hook watches it, and in
    a child the call runs in the child's folder and environment."""
    if _STATE["child"] and not _STATE["calls"]:
        _swap(_STATE["home"], _STATE["call_env"])
    _STATE["calls"] += 1


def calls_running() -> bool:
    """Whether a call of user code is running."""
    return _STATE["calls"] > 0


def leave_call() -> None:
    """A call of user code ends; in a child, mathema's own work goes on
    in the folder and environment the check started with."""
    _STATE["calls"] -= 1
    if _STATE["child"] and not _STATE["calls"]:
        _swap(_STATE["started"], _STATE["own_env"])


def _swap(folder: str, env: dict) -> None:
    """Make `folder` the working folder and `env` the environment."""
    os.chdir(folder)
    if dict(os.environ) != env:
        os.environ.clear()
        os.environ.update(env)


def run(thunk, name: str) -> tuple:
    """Intent:
        Run `thunk()` in a fork of this process and answer what it
        gave: `("ok", value)`, `("raised", exception)`, or
        `("refused", refusal)` for an effect the child refused or for
        how a child that gave no answer ended, a refusal in the form
        `_examine.call_refusal` gives (`name` names the function in
        it).
    """
    read_end, write_end = os.pipe()
    with warnings.catch_warnings():
        # the fork copies only the calling thread, which is the one that
        # runs the check
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        os.close(read_end)
        _serve(thunk, write_end)
    os.close(write_end)
    data, stopped = _read_all(read_end, CHECK_FAILSAFE_SECONDS, pid)
    os.close(read_end)
    _pid, status = os.waitpid(pid, 0)
    try:
        answer, seen, out, err = pickle.loads(data) if data else (
            None, [], "", "")
    except Exception as exc:
        answer, seen, out, err = (("refused", {
            "effect": "unknown",
            "site": f"the child process that ran {name}'s check sent an "  # :draft
                    f"answer that could not be read ({type(exc).__name__})",
            "effects": ["unknown"]}), [], "", "")
    for message, category, filename, lineno in seen:
        warnings.warn_explicit(message, category, filename, lineno)
    sys.stdout.write(out)
    sys.stderr.write(err)
    if answer is not None:
        return answer
    return ("refused", _ended(name, status, stopped))


def _ended(name: str, status: int, stopped: bool) -> dict:
    """The refusal naming how a child that gave no answer ended."""
    if stopped:
        return {"effect": "unknown",
                "site": f"the child process that ran {name}'s check did "  # :draft
                        f"not finish within its budget and was stopped",
                "effects": ["unknown"]}
    if os.WIFSIGNALED(status):
        number = os.WTERMSIG(status)
        try:
            how = f"signal {number} ({signal.Signals(number).name})"
        except ValueError:
            how = f"signal {number}"
    else:
        how = f"exit status {os.WEXITSTATUS(status)}"
    return {"effect": "proc.terminate",
            "site": f"a call of {name} ended its process abruptly ({how})",  # :draft
            "effects": ["proc.terminate"]}


def _read_all(fd: int, limit: float, pid: int) -> tuple:
    """Everything the child writes to `fd` until it closes it, and
    whether the child ran past `limit` seconds and was killed."""
    chunks: list = []
    deadline = time.monotonic() + limit
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            os.kill(pid, signal.SIGKILL)
            return b"", True
        ready, _w, _x = select.select([fd], [], [], left)
        if not ready:
            continue
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            return b"".join(chunks), False
        chunks.append(chunk)


def _serve(thunk, fd: int) -> None:
    """The child's side of `run`: isolate, run, answer, exit."""
    code = 0
    try:
        home = os.path.realpath(tempfile.mkdtemp(prefix="mathema-child-"))
        from ._contained import scrubbed_environment
        env = scrubbed_environment(dict(os.environ), home)
        # no proxy: the platform's own proxy lookup is not safe in a fork
        # (macOS), and a child reaches no other computer
        env["no_proxy"] = "*"
        tempfile.tempdir = home
        # an import the code under test makes writes no bytecode cache
        sys.dont_write_bytecode = True
        _STATE.update(child=True, calls=0, home=home, refused=None,
                      started=os.getcwd(), own_env=dict(os.environ),
                      call_env=env)
        sys.addaudithook(_audit)
        out, err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = out, err
        with warnings.catch_warnings(record=True) as seen:
            try:
                answer = ("ok", thunk())
            except BaseException as exc:
                answer = ("raised", exc)
        if _STATE["refused"] is not None:
            answer = ("refused", _STATE["refused"])
        shown = [(w.message, w.category, w.filename, w.lineno) for w in seen]
        try:
            data = pickle.dumps((answer, shown, out.getvalue(),
                                 err.getvalue()))
        except Exception:
            shown = [(str(m), c, f, n) for m, c, f, n in shown]
            try:
                data = pickle.dumps((answer, shown, out.getvalue(),
                                     err.getvalue()))
            except Exception as exc:
                data = pickle.dumps((("raised", RuntimeError(
                    f"the check's answer could not be sent back from its "  # :draft
                    f"child process ({type(exc).__name__}: {exc})")),
                    shown, out.getvalue(), err.getvalue()))
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        shutil.rmtree(home, ignore_errors=True)
    except BaseException:
        code = 70
    finally:
        os._exit(code)


#: the audit events that change a file at their path arguments, with the
#: effect each is and which arguments are paths
_FILE_EVENTS = {
    "os.remove": ("files.delete", (0,)), "os.rmdir": ("files.delete", (0,)),
    "shutil.rmtree": ("files.delete", (0,)),
    "os.rename": ("files.move", (0, 1)), "os.replace": ("files.move", (0, 1)),
    "shutil.move": ("files.move", (0, 1)),
    "os.mkdir": ("files.create", (0,)), "os.symlink": ("files.create", (1,)),
    "os.link": ("files.create", (1,)),
    "os.chmod": ("files.settings", (0,)), "os.chown": ("files.settings", (0,)),
    "os.utime": ("files.settings", (0,)), "os.chflags": ("files.settings", (0,)),
    "os.truncate": ("files.write", (0,)),
    "shutil.copyfile": ("files.write", (1,)),
    "shutil.copymode": ("files.settings", (1,)),
    "shutil.copystat": ("files.settings", (1,)),
    "shutil.copytree": ("files.write", (1,)),
}
#: the audit events that reach or look up another computer
_NET_EVENTS = {
    "socket.connect": "net.connect", "socket.sendto": "net.connect",
    "socket.sendmsg": "net.connect", "socket.bind": "net.connect",
    "socket.getaddrinfo": "net.lookup", "socket.gethostbyname": "net.lookup",
    "socket.gethostbyaddr": "net.lookup", "socket.getnameinfo": "net.lookup",
    "http.client.connect": "net.connect", "urllib.Request": "net.connect",
}
#: the audit events that start or signal another program, change the
#: working folder, or wait
_OTHER_EVENTS = {
    "subprocess.Popen": "proc.start", "os.system": "proc.start",
    "os.exec": "proc.start", "os.spawn": "proc.start",
    "os.posix_spawn": "proc.start", "os.fork": "proc.start",
    "os.forkpty": "proc.start", "os.startfile": "proc.start",
    "pty.spawn": "proc.start", "os.kill": "proc.start",
    "os.killpg": "proc.start", "os.chdir": "state.chdir",
    "time.sleep": "env.wait",
}
_WRITE_FLAGS = (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND
                | os.O_TRUNC)


def _audit(event: str, args: tuple) -> None:
    """The child's audit hook: while a call of user code runs, an event
    `_refused_event` names is recorded and refused."""
    if not _STATE["calls"]:
        return
    found = _refused_event(event, args)
    if found is None:
        return
    effect, target = found
    refusal = {"effect": effect,
               "site": f"a call attempted {event} ({target}) in its child "  # :draft
                       f"process, which refused it",
               "effects": [effect]}
    if _STATE["refused"] is None:
        _STATE["refused"] = refusal
    from ._exits import CallRefused
    raise CallRefused(refusal)


def _refused_event(event: str, args: tuple) -> "tuple | None":
    """Intent:
        `(effect, target)` for an audit event the child refuses, the
        target being the path or address it names; None for one it
        admits.
    """
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) \
            or (isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
        if writes and isinstance(path, (str, bytes, os.PathLike)):
            outside = _outside(path)
            if outside is not None:
                return "files.write", outside
        return None
    if event in _FILE_EVENTS:
        effect, at = _FILE_EVENTS[event]
        for index in at:
            if index < len(args) and isinstance(
                    args[index], (str, bytes, os.PathLike)):
                outside = _outside(args[index])
                if outside is not None:
                    return effect, outside
        return None
    if event in _NET_EVENTS:
        shown = args[1:] if event.startswith("socket.") and event not in (
            "socket.getaddrinfo", "socket.gethostbyname",
            "socket.gethostbyaddr", "socket.getnameinfo") else args
        return _NET_EVENTS[event], repr(tuple(shown))[:200]
    if event in _OTHER_EVENTS:
        return _OTHER_EVENTS[event], repr(tuple(args))[:200]
    return None


def _outside(path) -> "str | None":
    """The resolved `path` when it lies outside the child's folder and
    is not the null device, else None."""
    try:
        resolved = os.path.realpath(os.fsdecode(path))
    except Exception:
        return str(path)
    home = _STATE["home"]
    if resolved == home or resolved.startswith(home + os.sep) \
            or resolved == os.path.realpath(os.devnull):
        return None
    return resolved
