# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Checking a function never calls it when its source shows an effect
outside the call.

A function whose static effects, as `_examine.examine` reads them,
change the file system, connect to another computer, start another
program, change the environment or the working folder, or change state
the process keeps between calls, is not called by `mathema.check` or
`check_conjectures`; nor is one whose effects examine cannot read (a
body that runs text through `exec`) or one with no source. A claim that
needs a call reads `unknown`, its meta naming the effect
(`mathema.not_called`). A verdict reached without a call stands, and a
function with no such effect is probed as it always was.

An audit hook watches the tests that check a refused function: any
socket connection, a start of the marked program, a write of the marked
environment variable or a change to the marked folder is recorded and
refused, so no test reaches the network or starts a program whatever
check does."""
import os
import socket
import subprocess
import sys
import urllib.request

import mathema
import pytest
from mathema.conjecture import check_conjectures, claim

pytestmark = pytest.mark.filterwarnings("ignore::Warning")

#: an address nothing listens on
HOST, PORT = "127.0.0.1", 9
MARK = "mathema-call-gate-marker"
ENV_NAME = "MATHEMA_CALL_GATE_MARKER"
FOLDER = "mathema-call-gate-folder"

_SEEN: list = []
_WATCHING: list = []


def _audit(event, args):
    """Records and refuses, while a test watches, every socket
    connection and the marked effects."""
    if not _WATCHING:
        return
    seen = None
    if event == "socket.connect":
        seen = (event, repr(args[1:]))
    elif event == "subprocess.Popen" and MARK in repr(args):
        seen = (event, MARK)
    elif event == "os.system" and MARK in repr(args):
        seen = (event, MARK)
    elif event == "os.putenv" and args and ENV_NAME in repr(args[0]):
        seen = (event, ENV_NAME)
    elif event == "os.chdir" and args and FOLDER in repr(args[0]):
        seen = (event, FOLDER)
    if seen is not None:
        _SEEN.append(seen)
        raise RuntimeError(f"refused by the test's audit hook: {seen}")


sys.addaudithook(_audit)

TOTAL = 0


def tally_write(n: int) -> int:
    """Adds n to a file."""
    with open("written.txt", "a") as fh:
        fh.write(f"{n}\n")
    return n


def remove_kept(n: int) -> int:
    """Deletes the kept file."""
    os.remove("keep.txt")
    return n


def rename_kept(n: int) -> int:
    """Renames the kept file."""
    os.rename("keep.txt", "moved.txt")
    return n


def connect_socket(n: int) -> int:
    """Connects to the fake host."""
    sock = socket.socket()
    try:
        sock.connect((HOST, PORT))
    finally:
        sock.close()
    return n


def open_url(n: int) -> int:
    """Fetches a page from the fake host."""
    urllib.request.urlopen(f"http://{HOST}:{PORT}/", timeout=0.1)
    return n


def run_program(n: int) -> int:
    """Starts the marked program."""
    subprocess.run([MARK])
    return n


def run_shell(n: int) -> int:
    """Runs the marked shell command."""
    os.system(f"exit 0 # {MARK}")
    return n


def _write_helper(n):
    with open("helper.txt", "w") as fh:
        fh.write(str(n))


def through_helper(n: int) -> int:
    """Writes a file through a project function."""
    _write_helper(n)
    return n


def set_env(n: int) -> int:
    """Writes the marked environment variable."""
    os.environ[ENV_NAME] = str(n)
    return n


def change_folder(n: int) -> int:
    """Moves into the marked folder."""
    os.chdir(FOLDER)
    return n


def add_to_total(n: int) -> int:
    """Adds n to a module-level total."""
    global TOTAL
    TOTAL += n
    return n


def run_text(n: int) -> int:
    """Runs text that writes a file."""
    exec("open('exec_wrote.txt', 'w').write('x')")
    return n


_generated: dict = {}
exec(compile("def no_source(n: int) -> int:\n"
             "    open('no_source.txt', 'w').write('x')\n"
             "    return n\n", "<generated>", "exec"), _generated)
no_source = _generated["no_source"]


def add_one(n: int) -> int:
    """n plus one."""
    return n + 1


REFUSED = {
    tally_write: "files.write",
    remove_kept: "files.delete",
    rename_kept: "files.move",
    connect_socket: "net.connect",
    open_url: "net.connect",
    run_program: "proc.start",
    run_shell: "proc.start",
    through_helper: "files.write",
    set_env: "state.set_env",
    change_folder: "state.chdir",
    add_to_total: "state.write",
    run_text: "unknown",
    no_source: "unknown",
}

_IDS = [fn.__name__ for fn in REFUSED]


@pytest.fixture
def untouched(tmp_path, monkeypatch):
    """A working folder holding one kept file and the marked folder,
    with the marked environment variable unset; the fixture asserts
    after the test that all of it is as it was and that the audit hook
    saw nothing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ENV_NAME, raising=False)
    (tmp_path / "keep.txt").write_text("kept")
    (tmp_path / FOLDER).mkdir()
    _SEEN.clear()
    total = TOTAL
    _WATCHING.append(True)
    try:
        yield tmp_path
    finally:
        _WATCHING.clear()
    assert _SEEN == []
    assert os.getcwd() == str(tmp_path)
    assert sorted(os.listdir(tmp_path)) == sorted(["keep.txt", FOLDER])
    assert (tmp_path / "keep.txt").read_text() == "kept"
    assert os.listdir(tmp_path / FOLDER) == []
    assert ENV_NAME not in os.environ
    assert TOTAL == total


def _states_identity(row) -> bool:
    return row.statement.strip() in ("f(n) = n", "f(n) == n")


def _not_called(row) -> dict:
    return (row.meta or {}).get("mathema.not_called") or {}


@pytest.mark.parametrize("fn", list(REFUSED), ids=_IDS)
def test_check_with_suggested_claims_leaves_everything_as_it_was(fn, untouched):
    record = mathema.check(fn)

    called = [p for p in record.probes
              if str(p.route or "").startswith("probe")
              and p.verdict != "unknown"]
    assert called == []
    refused = [p for p in record.probes if _not_called(p)]
    assert all(p.verdict == "unknown" for p in refused)
    assert all(_not_called(p)["effect"] == REFUSED[fn] for p in refused)


@pytest.mark.parametrize("fn", list(REFUSED), ids=_IDS)
def test_a_written_claim_that_needs_a_call_reads_unknown(fn, untouched):
    record = mathema.check(fn, claims=["f(n) == n"])

    row = next(p for p in record.probes if _states_identity(p))
    assert row.verdict == "unknown"
    assert _not_called(row)["effect"] == REFUSED[fn]
    assert _not_called(row)["site"]
    assert REFUSED[fn] in row.note or "not called" in row.note


@pytest.mark.parametrize("fn", list(REFUSED), ids=_IDS)
def test_check_conjectures_does_not_call_it(fn, untouched):
    rows = check_conjectures(fn, [claim("f(n) == n")])

    main = next(p for p in rows if _states_identity(p))
    assert main.verdict == "unknown"
    assert _not_called(main)["effect"] == REFUSED[fn]
    assert all(p.verdict == "unknown" for p in rows
               if str(p.route or "").startswith("probe"))


def test_the_site_a_project_callee_writes_at_is_named(untouched):
    record = mathema.check(through_helper, claims=["f(n) == n"])

    row = next(p for p in record.probes if _states_identity(p))
    assert "_write_helper opens a file for writing" in _not_called(row)["site"]


def test_text_run_through_exec_is_named_as_unreadable(untouched):
    record = mathema.check(run_text, claims=["f(n) == n"])

    row = next(p for p in record.probes if _states_identity(p))
    assert "exec" in _not_called(row)["site"]


def test_a_function_with_no_source_is_not_called(untouched):
    record = mathema.check(no_source, claims=["f(n) == n"])

    row = next(p for p in record.probes if _states_identity(p))
    assert "source" in _not_called(row)["site"]


def test_a_verdict_reached_without_a_call_stands(untouched):
    record = mathema.check(tally_write)

    rows = {p.name: p for p in record.probes}
    assert rows["is_deterministic"].verdict == "proven"
    assert rows["is_deterministic"].route == "examine"


def test_a_pure_function_is_probed_as_before(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    record = mathema.check(add_one)
    explicit = mathema.check(add_one, claims=["f(n) == n + 1"])

    assert [(p.name, p.verdict, p.route) for p in record.probes] == [
        ("is_deterministic", "proven", "examine"),
        ("is_state_safe", "proven", "examine"),
        ("is_numerically_stable", "holds", "probe:algorithmic"),
        ("is_representation_safe[n]", "falsified", "probe:algorithmic")]
    rows = {p.name: p for p in explicit.probes}
    assert rows["f_n_eq_n_1"].verdict == "proven"
    assert rows["f_n_eq_n_1[float]"].verdict == "holds"
    assert not any(_not_called(p) for p in [*record.probes, *explicit.probes])


_late: list = []


def doubles_and_keeps_large(x: float) -> float:
    """Twice x; a value past 100 is also kept in a module-level list."""
    if x > 100:
        _late.append(x)
    return 2 * x


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_proof_that_needs_no_call_stands(route):
    rows = {p.name: p for p in check_conjectures(
        doubles_and_keeps_large,
        [claim("for x in [0, 1], f(x) == 2*x", name="d", route=route)],
        float_companions=True)}

    assert rows["d"].verdict == "proven", (rows["d"].verdict, rows["d"].note)
    assert rows["d"].route == "derive", rows["d"].route
    assert not _not_called(rows["d"])
    line = rows["d[float]"]
    assert line.verdict == "unknown", (line.verdict, line.note)
    assert _not_called(line)["effect"] == "state.write"
    assert line.note.startswith("not called: "), line.note
    assert _late == []
