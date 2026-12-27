# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function whose effects examine cannot read, or that changes state
the process keeps between calls, is checked in a child process.

`mathema.check` and `check_conjectures` run the whole check of such a
function in a child process whose working folder, HOME and TMPDIR are
a fresh temporary folder and whose environment is scrubbed: the
function is called and its claims get the verdicts its calls give,
while the module state it changes ends with the child and a file it
writes by a relative path lands in the child's folder. In the child, an
effect a check never calls a function for (a file written outside the
child's folder, a connection, a program started) is refused when it is
attempted: the claims then read `unknown`, naming it, as when the
source shows it. A child that ends abruptly or does not answer leaves
the checking process running, and the claims read `unknown`, naming
how the child ended. Warnings the child issues are issued in the
checking process too."""
import os
import sys
import warnings

import mathema
import pytest
from mathema.conjecture import check_conjectures, claim

pytestmark = [
    pytest.mark.skipif(not hasattr(os, "fork"),
                       reason="the child process is a fork"),
    pytest.mark.filterwarnings("ignore::mathema.analysis.StateDependenceWarning"),
]

TOTAL = 0
_SEEN: list = []


def add_to_total(n: int) -> int:
    """Adds n to a module-level total."""
    global TOTAL
    TOTAL += n
    return n


def keep_each(n: int) -> int:
    """Keeps each n in a module-level list."""
    _SEEN.append(n)
    return n


def run_text(n: int) -> int:
    """Runs text that writes a file by a relative path."""
    exec("open('exec_wrote.txt', 'w').write('x')")
    return n


_generated: dict = {}
exec(compile("def no_source(n: int) -> int:\n"
             "    return n\n", "<generated>", "exec"), _generated)
no_source = _generated["no_source"]


def by_name(n: int) -> int:
    """Reaches the identity by a name it computes."""
    name = "real"
    return getattr(n, name)


IN_CHILD = [add_to_total, keep_each, run_text, no_source, by_name]


def _not_called(row) -> dict:
    return (row.meta or {}).get("mathema.not_called") or {}


def _identity_row(rows):
    return next(p for p in rows
                if p.statement.strip() in ("f(n) = n", "f(n) == n"))


@pytest.fixture
def untouched(tmp_path, monkeypatch):
    """A working folder that must stay empty, with module state that
    must stay as it was."""
    monkeypatch.chdir(tmp_path)
    total, seen = TOTAL, list(_SEEN)
    yield tmp_path
    assert os.listdir(tmp_path) == []
    assert TOTAL == total
    assert _SEEN == seen


@pytest.mark.parametrize("fn", IN_CHILD, ids=lambda fn: fn.__name__)
def test_check_conjectures_calls_it_in_a_child(fn, untouched):
    row = _identity_row(check_conjectures(fn, [claim("f(n) == n")]))

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert not _not_called(row)


@pytest.mark.parametrize("fn", IN_CHILD, ids=lambda fn: fn.__name__)
def test_check_calls_it_in_a_child(fn, untouched):
    record = mathema.check(fn, claims=["f(n) == n"])

    row = _identity_row(record.probes)
    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert not _not_called(row)
    assert "mathema.not_called" not in (record.meta or {})


def test_a_function_check_defines_inside_a_test_runs_in_a_child(untouched):
    kept: list = []

    def keep(n: int) -> int:
        kept.append(n)
        return n

    row = _identity_row(check_conjectures(keep, [claim("f(n) == n")]))

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert kept == []


def test_the_child_works_in_a_folder_of_its_own(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MATHEMA_CHILD_SECRET", "kept out")
    seen: dict = {}

    def where(n: int) -> int:
        seen.setdefault("cwd", os.getcwd())
        seen.setdefault("home", os.environ.get("HOME"))
        seen.setdefault("secret", os.environ.get("MATHEMA_CHILD_SECRET"))
        if os.getcwd() == str(tmp_path) \
                or os.environ.get("MATHEMA_CHILD_SECRET") is not None \
                or os.environ.get("HOME") != os.getcwd():
            raise RuntimeError("not isolated")
        return n

    row = _identity_row(check_conjectures(where, [claim("f(n) == n")]))

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)
    assert seen == {}


def write_outside(n: int) -> int:
    """Writes a file at the absolute path the environment names."""
    exec("open(__import__('os').environ['MATHEMA_CHILD_TARGET'] + "
         "'/outside.txt', 'w').write('x')")
    return n


def test_a_file_written_outside_the_child_folder_is_refused(tmp_path,
                                                             monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    monkeypatch.chdir(tmp_path)
    import mathema._contained as contained
    monkeypatch.setattr(contained, "_KEPT_VARIABLES",
                        contained._KEPT_VARIABLES | {"MATHEMA_CHILD_TARGET"})
    monkeypatch.setenv("MATHEMA_CHILD_TARGET", str(target))

    row = _identity_row(check_conjectures(write_outside, [claim("f(n) == n")]))

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] == "files.write"
    assert os.listdir(target) == []


def ends_abruptly(n: int) -> int:
    """Ends its process at once, through a name it computes."""
    getattr(os, "_e" + "xit")(3)
    return n


def test_a_child_that_ends_abruptly_leaves_the_check_running(untouched):
    pid = os.getpid()

    row = _identity_row(check_conjectures(ends_abruptly, [claim("f(n) == n")]))

    assert os.getpid() == pid
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] == "proc.terminate"
    assert "3" in _not_called(row)["site"]


class NoticeWarning(UserWarning):
    pass


def warns_once(n: int) -> int:
    """Issues a warning, then keeps n."""
    warnings.warn("noticed", NoticeWarning)
    _SEEN.append(n)
    return n


def test_a_warning_the_child_issues_is_issued_here(untouched):
    with pytest.warns(NoticeWarning, match="noticed"):
        check_conjectures(warns_once, [claim("f(n) == n")])


def test_an_error_check_raises_in_the_child_is_raised_here(untouched):
    with pytest.raises(ValueError, match="could not convert"):
        check_conjectures(keep_each, [claim("f(n) == n")],
                          domain={"n": "bogus"})


#: the folder the next test names to the child, outside the child's own
TARGET_VARIABLE = "MATHEMA_CHILD_TARGET"


def _unseen(text: str):
    """A function examine cannot read into, running `text` with the
    target folder bound to `target`."""
    def hidden(n: int) -> int:
        exec(text, {"target": os.environ[TARGET_VARIABLE]})
        return n
    hidden.__name__ = hidden.__qualname__ = "hidden"
    return hidden


OUTSIDE_FILE = {
    "open_write": ("open(target + '/a.txt', 'w').write('x')", "files.write"),
    "open_append": ("open(target + '/kept.txt', 'a').write('x')",
                    "files.write"),
    "open_dotdot": ("import os; open(os.path.relpath(target + '/a.txt'), "
                    "'w')", "files.write"),
    "os_open": ("import os; os.close(os.open(target + '/a.txt', "
                "os.O_WRONLY | os.O_CREAT))", "files.write"),
    "remove": ("import os; os.remove(target + '/kept.txt')", "files.delete"),
    "unlink": ("import os; os.unlink(target + '/kept.txt')", "files.delete"),
    "rename": ("import os; os.rename(target + '/kept.txt', target + "
               "'/b.txt')", "files.move"),
    "replace": ("import os; os.replace(target + '/kept.txt', target + "
                "'/b.txt')", "files.move"),
    "mkdir": ("import os; os.mkdir(target + '/d')", "files.create"),
    "makedirs": ("import os; os.makedirs(target + '/d/e')", "files.create"),
    "rmdir": ("import os; os.rmdir(target + '/sub')", "files.delete"),
    "symlink": ("import os; os.symlink(target + '/kept.txt', target + "
                "'/l')", "files.create"),
    "link": ("import os; os.link(target + '/kept.txt', target + '/l')",
             "files.create"),
    "chmod": ("import os; os.chmod(target + '/kept.txt', 0o600)",
              "files.settings"),
    "utime": ("import os; os.utime(target + '/kept.txt', (0, 0))",
              "files.settings"),
    "copy": ("import shutil; shutil.copy(target + '/kept.txt', target + "
             "'/c.txt')", "files.write"),
    "move": ("import shutil; shutil.move(target + '/kept.txt', target + "
             "'/c.txt')", "files.move"),
    "copy_up_and_over": ("import shutil; shutil.copy(target + "
                       "'/kept.txt', target + '/../outside/c.txt')",
                       "files.write"),
}


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A folder outside the child's own holding one kept file and an
    empty sub-folder, named to the child through the environment; the
    fixture asserts it is unchanged after the test."""
    folder = tmp_path / "target"
    folder.mkdir()
    (folder / "kept.txt").write_text("kept")
    (folder / "sub").mkdir()
    (tmp_path / "outside").mkdir()
    os.chmod(folder / "kept.txt", 0o644)
    before = os.stat(folder / "kept.txt")
    monkeypatch.chdir(tmp_path)
    import mathema._contained as contained
    monkeypatch.setattr(contained, "_KEPT_VARIABLES",
                        contained._KEPT_VARIABLES | {TARGET_VARIABLE})
    monkeypatch.setenv(TARGET_VARIABLE, str(folder))
    yield folder
    assert sorted(os.listdir(folder)) == ["kept.txt", "sub"]
    assert os.listdir(folder / "sub") == []
    assert os.listdir(tmp_path / "outside") == []
    assert (folder / "kept.txt").read_text() == "kept"
    after = os.stat(folder / "kept.txt")
    assert (after.st_mode, after.st_mtime) == (before.st_mode, before.st_mtime)


@pytest.mark.parametrize("name", list(OUTSIDE_FILE))
def test_a_file_change_outside_the_child_folder_is_refused(name, target):
    text, effect = OUTSIDE_FILE[name]

    row = _identity_row(check_conjectures(_unseen(text), [claim("f(n) == n")]))

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] == effect, _not_called(row)
    assert os.path.realpath(target.parent) in _not_called(row)["site"], \
        _not_called(row)


def test_a_file_written_inside_the_child_folder_is_admitted(target):
    text = ("import os; open('mine.txt', 'w').write('x'); "
            "os.makedirs('d/e', exist_ok=True); "
            "os.replace('mine.txt', 'd/e/m.txt')")

    row = _identity_row(check_conjectures(_unseen(text), [claim("f(n) == n")]))

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)


def test_a_file_read_outside_the_child_folder_is_admitted(target):
    text = "open(target + '/kept.txt').read()"

    row = _identity_row(check_conjectures(_unseen(text), [claim("f(n) == n")]))

    assert row.verdict in ("holds", "proven"), (row.verdict, row.note)


CONNECTIONS = {
    "connect": "import socket; s = socket.socket(); s.connect(('127.0.0.1', 9))",
    "connect_ex": "import socket; socket.socket().connect_ex(('127.0.0.1', 9))",
    "sendto": ("import socket; socket.socket(socket.AF_INET, "
               "socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', 9))"),
    "bind": "import socket; socket.socket().bind(('127.0.0.1', 0))",
    "getaddrinfo": "import socket; socket.getaddrinfo('localhost', 9)",
    "gethostbyname": "import socket; socket.gethostbyname('localhost')",
    "urlopen": ("import urllib.request; urllib.request.urlopen("
                "'http://127.0.0.1:9/', timeout=0.1)"),
    "http_client": ("import http.client; http.client.HTTPConnection("
                    "'127.0.0.1', 9, timeout=0.1).request('GET', '/')"),
}


@pytest.mark.parametrize("name", list(CONNECTIONS))
def test_a_connection_is_refused_loopback_included(name, target):
    row = _identity_row(check_conjectures(_unseen(CONNECTIONS[name]),
                                          [claim("f(n) == n")]))

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] in ("net.connect", "net.lookup"), \
        _not_called(row)
    assert "127.0.0.1" in _not_called(row)["site"] \
        or "localhost" in _not_called(row)["site"], _not_called(row)


PROCESSES = {
    "subprocess_run": "import subprocess; subprocess.run(['true'])",
    "system": "import os; os.system('true')",
    "execv": "import os; os.execv('/bin/true', ['true'])",
    "spawnv": "import os; os.spawnv(os.P_WAIT, '/bin/true', ['true'])",
    "posix_spawn": ("import os; os.waitpid(os.posix_spawn('/bin/true', "
                    "['true'], {}), 0)"),
    "fork": "import os; pid = os.fork(); pid == 0 and os._exit(0)",
    "pytest_main": ("open('test_starts.py', 'w').write('import subprocess"
                    "\\ndef test_x():\\n    subprocess.run([\\'true\\'])\\n'); "
                    "import pytest; pytest.main(['-q', '-p', "
                    "'no:cacheprovider', 'test_starts.py'])"),
}


@pytest.mark.parametrize("name", list(PROCESSES))
def test_a_process_start_is_refused(name, target):
    row = _identity_row(check_conjectures(_unseen(PROCESSES[name]),
                                          [claim("f(n) == n")]))

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] == "proc.start", _not_called(row)


_late: list = []


def doubles_and_keeps_large(x: float) -> float:
    """Twice x; a value past 100 is also kept in a module-level list."""
    if x > 100:
        _late.append(x)
    return 2 * x


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_proof_keeps_its_computation_line_from_the_child(route):
    rows = {p.name: p for p in check_conjectures(
        doubles_and_keeps_large,
        [claim("for x in [0, 1], f(x) == 2*x", name="d", route=route)],
        float_companions=True)}

    assert rows["d"].verdict == "proven", (rows["d"].verdict, rows["d"].note)
    assert rows["d"].route == "derive", rows["d"].route
    line = rows["d[float]"]
    assert line.verdict in ("holds", "proven"), (line.verdict, line.note)
    assert not _not_called(line)
    assert _late == []


def test_only_calls_of_user_code_run_in_the_childs_folder(tmp_path,
                                                          monkeypatch):
    from mathema import _child_run
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MATHEMA_CHILD_SECRET", "kept for mathema")

    def seen():
        outside = (os.getcwd(), os.environ.get("MATHEMA_CHILD_SECRET"))
        _child_run.enter_call()
        try:
            inside = (os.getcwd(), os.environ.get("MATHEMA_CHILD_SECRET"),
                      os.environ.get("HOME"))
        finally:
            _child_run.leave_call()
        after = (os.getcwd(), os.environ.get("MATHEMA_CHILD_SECRET"))
        return outside, inside, after

    kind, (outside, inside, after) = _child_run.run(seen, "seen")

    assert kind == "ok"
    assert outside == after == (str(tmp_path), "kept for mathema")
    assert inside[0] != str(tmp_path) and inside[1] is None
    assert inside[2] == inside[0]


def _alive(pids) -> set:
    """The given process ids, and the members of process groups they
    lead, that are still running (zombies excluded)."""
    import subprocess as sp
    shown = sp.run(["ps", "-A", "-o", "pid=,pgid=,stat="],
                   capture_output=True, text=True).stdout.split("\n")
    out = set()
    for line in shown:
        parts = line.split()
        if len(parts) >= 3 and not parts[2].startswith("Z") and (
                int(parts[0]) in pids or int(parts[1]) in pids):
            out.add(int(parts[0]))
    return out


@pytest.fixture
def forked(monkeypatch):
    """The ids of the processes the test forks."""
    pids: list = []
    real = os.fork

    def recorded():
        pid = real()
        if pid:
            pids.append(pid)
        return pid
    monkeypatch.setattr(os, "fork", recorded)
    return pids


@pytest.mark.parametrize("fn", [keep_each, write_outside, ends_abruptly],
                         ids=["answers", "refused", "ends abruptly"])
def test_no_child_outlives_its_check(fn, forked, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(TARGET_VARIABLE, str(tmp_path))

    check_conjectures(fn, [claim("f(n) == n")])

    assert forked
    assert _alive(set(forked)) == set()


def test_a_child_stopped_at_its_failsafe_leaves_nothing_running(
        forked, monkeypatch, tmp_path):
    from mathema import _child_run
    monkeypatch.setattr(_child_run, "CHECK_FAILSAFE_SECONDS", 2.0)
    started = tmp_path / "started.txt"

    def starts_and_spins():
        import subprocess as sp
        started.write_text(str(sp.Popen(["sleep", "60"]).pid))
        while True:
            pass

    kind, value = _child_run.run(starts_and_spins, "spins")

    assert kind == "refused" and "budget" in value["site"]
    assert _alive(set(forked) | {int(started.read_text())}) == set()


def test_a_child_is_stopped_when_the_check_is_interrupted(forked,
                                                          monkeypatch):
    from mathema import _child_run

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(_child_run, "_read_all", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _child_run.run(lambda: time_spent(60), "waits")

    assert _alive(set(forked)) == set()


def time_spent(seconds: float) -> float:
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass
    return seconds


def test_a_child_ends_when_the_checking_process_does(tmp_path):
    import subprocess as sp
    import time
    script = (
        "import os, sys\n"
        "from mathema import _child_run\n"
        "real = os.fork\n"
        "def recorded():\n"
        "    pid = real()\n"
        "    if pid:\n"
        "        print(pid, flush=True)\n"
        "    return pid\n"
        "os.fork = recorded\n"
        "def spins():\n"
        "    while True:\n"
        "        pass\n"
        "_child_run.run(spins, 'spins')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    checker = sp.Popen([sys.executable, "-c", script], stdout=sp.PIPE,
                       text=True, env=env, cwd=str(tmp_path))
    child = int(checker.stdout.readline())
    checker.kill()
    checker.wait()
    deadline = time.monotonic() + 10
    while _alive({child}) and time.monotonic() < deadline:
        time.sleep(0.2)

    assert _alive({child}) == set()


def test_a_call_in_the_child_costs_little_more_than_one_here(monkeypatch):
    import time
    from mathema import _child_run
    for index in range(200):
        monkeypatch.setenv(f"MATHEMA_CHILD_FILLER_{index}", "x" * 40)

    def calls(count: int) -> float:
        start = time.perf_counter()
        for _ in range(count):
            _child_run.enter_call()
            _child_run.leave_call()
        return time.perf_counter() - start

    kind, spent = _child_run.run(lambda: calls(2000), "calls")

    assert kind == "ok"
    assert spent < 1.0, spent


def test_the_environment_a_call_changes_is_its_own(untouched, monkeypatch):
    from mathema import _child_run
    monkeypatch.setenv("MATHEMA_CHILD_SECRET", "kept for mathema")

    def twice():
        _child_run.enter_call()
        try:
            os.environ["MATHEMA_CHILD_SET"] = "1"
            inside = os.environ.get("MATHEMA_CHILD_SET")
        finally:
            _child_run.leave_call()
        outside = (os.environ.get("MATHEMA_CHILD_SET"),
                   os.environ.get("MATHEMA_CHILD_SECRET"),
                   os.getenv("MATHEMA_CHILD_SECRET"))
        return inside, outside

    kind, (inside, outside) = _child_run.run(twice, "twice")

    assert kind == "ok"
    assert inside == "1"
    assert outside == (None, "kept for mathema", "kept for mathema")


def test_the_childs_own_watch_is_not_a_call_of_user_code(monkeypatch):
    import time
    from mathema import _child_run
    real_sleep = time.sleep

    def audited_sleep(seconds):
        # as Python 3.13 and later raise it
        sys.audit("time.sleep", seconds)
        real_sleep(seconds)
    monkeypatch.setattr(time, "sleep", audited_sleep)

    def a_long_call():
        _child_run.enter_call()
        try:
            time_spent(2.0)
        finally:
            _child_run.leave_call()
        return _child_run._STATE["refused"]

    assert _child_run.run(a_long_call, "long") == ("ok", None)


def test_a_thread_of_mathemas_own_is_not_a_call_of_user_code(tmp_path):
    import threading
    from mathema import _child_run
    written = tmp_path / "helper.txt"

    def helps_during_a_call():
        go, done = threading.Event(), threading.Event()

        def helper():
            go.wait()
            with open(written, "w") as fh:
                fh.write("x")
            done.set()

        threading.Thread(target=helper, name="helper").start()
        _child_run.enter_call()
        try:
            go.set()
            done.wait(10)
        finally:
            _child_run.leave_call()
        return _child_run._STATE["refused"]

    assert _child_run.run(helps_during_a_call, "helps") == ("ok", None)
    assert written.read_text() == "x"


THREADED = {
    "threading": ("import threading\n"
                  "t = threading.Thread(target=lambda: open(target + "
                  "'/t.txt', 'w').write('x'))\n"
                  "t.start()\n"
                  "t.join()\n"),
    "a thread it starts starts": (
        "import threading\n"
        "def inner():\n"
        "    open(target + '/t.txt', 'w').write('x')\n"
        "def outer():\n"
        "    t = threading.Thread(target=inner)\n"
        "    t.start()\n"
        "    t.join()\n"
        "t = threading.Thread(target=outer)\n"
        "t.start()\n"
        "t.join()\n"),
    "named as mathema's own": (
        "import threading\n"
        "t = threading.Thread(name='mathema-watch', target=lambda: "
        "open(target + '/t.txt', 'w').write('x'))\n"
        "t.start()\n"
        "t.join()\n"),
    "renamed after it starts": (
        "import threading\n"
        "go = threading.Event()\n"
        "def w():\n"
        "    go.wait()\n"
        "    open(target + '/t.txt', 'w').write('x')\n"
        "t = threading.Thread(target=w)\n"
        "t.start()\n"
        "t.name = 'mathema-x'\n"
        "go.set()\n"
        "t.join()\n"),
    "_thread": ("import _thread\n"
                "lock = _thread.allocate_lock()\n"
                "lock.acquire()\n"
                "def w():\n"
                "    try:\n"
                "        open(target + '/t.txt', 'w').write('x')\n"
                "    finally:\n"
                "        lock.release()\n"
                "_thread.start_new_thread(w, ())\n"
                "lock.acquire()\n"),
}


@pytest.mark.parametrize("name", list(THREADED))
def test_a_thread_the_function_starts_is_watched(name, target):
    row = _identity_row(check_conjectures(_unseen(THREADED[name]),
                                          [claim("f(n) == n")]))

    assert row.verdict == "unknown", (row.verdict, row.note)
    assert _not_called(row)["effect"] == "files.write", _not_called(row)
