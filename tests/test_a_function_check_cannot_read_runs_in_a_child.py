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
