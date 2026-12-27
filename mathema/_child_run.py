# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A check run whole in a child process.

A function whose effects examine cannot read, or that changes state the
process keeps between calls, is checked in a fork of the checking
process (`run`). Each call of user code in the child runs in a fresh
temporary folder, which is also its HOME and TMPDIR, with the
environment `_contained` keeps for an isolated child, which is also the
process's own environment, the one native code reads; mathema's own
work between calls keeps the folder and `os.environ` the check started
with, and hands that environment to a program it starts. Module state
the function changes ends with the child.

On the thread a call of user code runs on (`_exits.user_call`), while it
runs, and on every thread such a call starts, an audit hook refuses the
effects a check never calls a function for: a file changed outside the
child's folder (its path resolved, symlinks and `..` followed), a
connection, a bind or a name lookup (loopback included), a program
started, the working folder changed, or a wait. mathema's own threads
are not watched. The first refusal is the child's answer, whatever the
code under test does with the `CallRefused` it raises.

The child sends back what the check returned or raised in a bounded
plain-data form (`_plain_answer`), with the warnings it issued and what
it wrote to `sys.stdout` and `sys.stderr`; the checking process checks
its shape, size and depth, builds the result from it, issues and writes
them again, and never unpickles. An answer that is not of that form is
read as a refusal naming the child's malformed result. A
child that ends without an answer, or that runs past the failsafe wall
clock and is stopped, is read from outside: how it ended is the answer.

The hook sees what Python's audit events report: native code, `ctypes`
and C extensions that make system calls of their own are not seen.
"""
from __future__ import annotations

import io
import os
import select
import shutil
import signal
import sys
import tempfile
import threading
import time
import warnings
from typing import Any

from . import _plain_answer

#: the effects whose function a check runs in a child: what examine
#: cannot read, and state the process keeps between calls
CHILD_RUN_EFFECTS = frozenset({"unknown", "code.dynamic", "code.native",
                               "state.write"})

# :draft a whole check's failsafe in a child: in-process a check has no
# such limit, so the child's only stops one that never ends
CHECK_FAILSAFE_SECONDS = 600.0

#: the most bytes a child's answer may hold, and how deep it may nest
MAX_ANSWER_BYTES = 64 << 20
MAX_ANSWER_DEPTH = 64

_STATE: "dict[str, Any]" = {"child": False, "calls": 0, "home": "",
                           "refused": None, "started": "", "own_env": {},
                           "call_env": {}, "call_thread": None,
                           "user_threads": set()}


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
        _STATE["call_thread"] = threading.get_ident()
    _STATE["calls"] += 1


def _attributed() -> bool:
    """Whether the running thread acts for user code: it runs a call of
    user code, or a call of user code started it (`_watch_threads`)."""
    ident = threading.get_ident()
    return ident in _STATE["user_threads"] or (
        _STATE["calls"] > 0 and ident == _STATE["call_thread"])


def _watch_threads() -> None:
    """Make every thread a thread acting for user code starts, through
    `threading` or `_thread`, act for it too, from its first line; a
    thread whose name begins `mathema-` is mathema's own."""
    import _thread
    started = threading.Thread.start
    start_new = _thread.start_new_thread

    def registered(run):
        def acting(*args, **kwargs):
            _STATE["user_threads"].add(threading.get_ident())
            return run(*args, **kwargs)
        return acting

    def start(self):
        if _attributed() and not str(self.name).startswith("mathema-"):
            self.run = registered(self.run)
        return started(self)

    def start_new_thread(function, args, kwargs=None):
        if _attributed():
            function = registered(function)
        return start_new(function, args, *(() if kwargs is None
                                           else (kwargs,)))

    threading.Thread.start = start  # type: ignore[method-assign]
    _thread.start_new_thread = start_new_thread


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
    """Make `folder` the working folder and a copy of `env` what
    `os.environ` holds."""
    os.chdir(folder)
    os.environ._data = dict(env)  # type: ignore[attr-defined]


def _scrub_process_environment(env: dict) -> None:
    """Make `env` the process's own environment, the one native code
    reads and a program started inherits; `os.environ` is left as it
    is."""
    data = os.environ._data  # type: ignore[attr-defined]
    for key in [k for k in data if k not in env]:
        os.unsetenv(key)
    for key, value in env.items():
        os.putenv(key, value)


def _encoded(env: dict) -> dict:
    """`env` as `os.environ` holds its variables."""
    return {os.environ.encodekey(k): os.environ.encodevalue(v)  # type: ignore[attr-defined]
            for k, v in env.items()}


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
    parent = os.getpid()
    with warnings.catch_warnings():
        # the fork copies only the calling thread, which is the one that
        # runs the check
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        os.close(read_end)
        _serve(thunk, write_end, parent)
    os.close(write_end)
    try:
        # the child leads a process group of its own, which every
        # process it starts joins
        os.setpgid(pid, pid)
    except OSError:
        pass
    try:
        data, stopped, oversized = _read_all(
            read_end, CHECK_FAILSAFE_SECONDS, pid, MAX_ANSWER_BYTES)
    finally:
        os.close(read_end)
        status = _stopped(pid)
    if oversized:
        return ("refused", _malformed(name, f"its size passed "
                                            f"{MAX_ANSWER_BYTES} bytes"))
    if not data:
        return ("refused", _ended(name, status, stopped))
    try:
        answer, seen, out, err = _read_answer(data)
    except _plain_answer.Malformed as exc:
        return ("refused", _malformed(name, str(exc)))
    for message, category, filename, lineno in seen:
        warnings.warn_explicit(message, category, filename, lineno)
    sys.stdout.write(out)
    sys.stderr.write(err)
    if answer[0] == "malformed":
        return ("refused", _malformed(name, answer[1]))
    return answer


def _stopped(pid: int) -> int:
    """Stop every process left in the child's group and reap the child:
    its wait status."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        return os.waitpid(pid, 0)[1]
    except ChildProcessError:
        return 0


def _malformed(name: str, reason: str) -> dict:
    """The refusal naming a child's answer that is not of the plain
    form."""
    return {"effect": "unknown",
            "site": f"the child process that ran {name}'s check sent a "  # :draft
                    f"malformed result ({reason[:200]})",
            "effects": ["unknown"]}


_ANSWERS = ("ok", "raised", "refused", "malformed")


def _read_answer(data: bytes) -> tuple:
    """Intent:
        The child's answer read from the JSON text `data`: `(answer,
        warnings, out, err)`, `answer` being `(kind, value)` as `run`
        gives it, each warning `(text, category, file, line)` with the
        category one whose issuing runs no project code (else
        `UserWarning`, its text naming the category).

    Raises:
        Malformed: `data` is not an answer of the plain form.
    """
    import json
    limit = MAX_ANSWER_DEPTH
    try:
        found = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise _plain_answer.Malformed("it is not JSON") from exc
    if type(found) is not dict or set(found) != {
            "answer", "value", "warnings", "out", "err"} \
            or found["answer"] not in _ANSWERS \
            or type(found["out"]) is not str or type(found["err"]) is not str \
            or type(found["warnings"]) is not list:
        raise _plain_answer.Malformed("it is not an answer")
    kind, value = found["answer"], found["value"]
    if kind == "ok":
        answer = ("ok", _plain_answer.built(value, 0, limit))
    elif kind == "raised":
        answer = ("raised", _plain_answer.built_exception(value, limit))
    elif kind == "refused":
        answer = ("refused", _refusal(value))
    else:
        if type(value) is not str:
            raise _plain_answer.Malformed("a malformed answer with no reason")
        answer = ("malformed", value)
    seen = []
    for item in found["warnings"]:
        if type(item) is not list or len(item) != 4 \
                or not all(type(v) is str for v in item[:3]) \
                or type(item[3]) is not int:
            raise _plain_answer.Malformed("a warning not of the plain form")
        text, category, filename, lineno = item
        cls = _plain_answer.warning_class(category)
        if cls is None:
            text, cls = f"{category}: {text}", UserWarning
        seen.append((text, cls, filename, lineno))
    return answer, seen, found["out"], found["err"]


def _refusal(value) -> dict:
    """A refusal read from the plain form, checked to be one."""
    if type(value) is not dict or not {"effect", "site"} <= set(value) \
            or not set(value) <= {"effect", "site", "effects"} \
            or type(value["effect"]) is not str \
            or type(value["site"]) is not str \
            or not all(type(e) is str for e in value.get("effects", [])) \
            or type(value.get("effects", [])) is not list:
        raise _plain_answer.Malformed("a refusal not of the plain form")
    return dict(value)


def _watch_parent(parent: int) -> None:
    """Start a thread that ends the child's process group once the
    process that forked it has ended."""
    # it waits on an event rather than sleeping: a sleep is an audited
    # wait, which the child's hook refuses while a call of user code runs
    tick = threading.Event()

    def watch():
        while os.getppid() == parent:
            tick.wait(0.5)
        os.killpg(0, signal.SIGKILL)
    threading.Thread(target=watch, name="mathema-child-parent",
                     daemon=True).start()


def _answer_text(answer: tuple, seen: list, out: str, err: str) -> str:
    """The JSON text the child sends: its answer in the plain form
    (`_plain_answer`), the warnings it issued and what it wrote."""
    import json
    kind, value = answer
    limit = MAX_ANSWER_DEPTH
    try:
        if kind == "malformed":
            raise _plain_answer.Malformed(value)
        if kind == "ok":
            sent = _plain_answer.plain(value, 0, limit)
        elif kind == "raised":
            sent = _plain_answer.raised(value, limit)
        else:
            sent = value
        shown = [[_plain_answer._repr_text(w.message) if not isinstance(
                    w.message, Warning) else _warning_text(w.message),
                  _plain_answer._type_name(w.category), str(w.filename),
                  int(w.lineno)] for w in seen]
        return json.dumps({"answer": kind, "value": sent, "warnings": shown,
                           "out": out, "err": err}, allow_nan=False)
    except _plain_answer.Malformed as exc:
        return json.dumps({"answer": "malformed", "value": str(exc),
                           "warnings": [], "out": out, "err": err})


def _warning_text(message: Warning) -> str:
    try:
        return str(message)[:_plain_answer.SHOWN_CHARS]
    except Exception:
        return _plain_answer._repr_text(message)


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


def _read_all(fd: int, limit: float, pid: int, most: int) -> tuple:
    """Everything the child writes to `fd` until it closes it, whether
    the child ran past `limit` seconds, and whether it wrote more than
    `most` bytes; reading stops at either."""
    chunks: list = []
    size = 0
    deadline = time.monotonic() + limit
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return b"", True, False
        ready, _w, _x = select.select([fd], [], [], left)
        if not ready:
            continue
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            return b"".join(chunks), False, False
        size += len(chunk)
        if size > most:
            return b"", False, True
        chunks.append(chunk)


def _serve(thunk, fd: int, parent: int) -> None:
    """The child's side of `run`: isolate, run, answer, exit. The child
    leads a process group of its own and ends it, itself included, when
    the checking process ends first."""
    code = 0
    try:
        try:
            os.setpgid(0, 0)
        except OSError:
            pass
        _watch_parent(parent)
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
                      started=os.getcwd(), own_env=dict(
                          os.environ._data),  # type: ignore[attr-defined]
                      call_env=_encoded(env))
        _scrub_process_environment(_STATE["call_env"])
        _watch_threads()
        sys.addaudithook(_audit)
        out, err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = out, err
        with warnings.catch_warnings(record=True) as seen:
            try:
                answer = ("ok", thunk())
            except BaseException as exc:
                answer = ("raised", exc)
        # what is sent may run the project's own code (a `repr`): it is
        # read as a call of user code is run
        enter_call()
        try:
            text = _answer_text(answer, seen, out.getvalue(), err.getvalue())
        except BaseException as exc:
            text = _answer_text(("malformed", f"reading it raised "
                                              f"{type(exc).__name__}"),
                                [], out.getvalue(), err.getvalue())
        finally:
            leave_call()
        if _STATE["refused"] is not None:
            text = _answer_text(("refused", _STATE["refused"]), [],
                                out.getvalue(), err.getvalue())
        data = text.encode("utf-8")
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
    """The child's audit hook: on a thread acting for user code
    (`_attributed`), an event `_refused_event` names is recorded and
    refused; mathema's own threads are not watched."""
    if not _attributed():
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
