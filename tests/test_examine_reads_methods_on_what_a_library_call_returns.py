# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A method called on what a library call returns is read by the type
that call is known to return: a class's constructor returns an instance
of the class, and mathema lists the return types of common library
functions. A method that type lists as pure changes nothing, a method
with an effect entry has that effect (`Path(p).rename(q)` moves a file,
`Path(p).write_text(s)` writes one), and any other method, or any
method on a result whose type is not known, is unknown."""
import http.client
import sqlite3
import urllib.request
from pathlib import Path

from mathema._examine import examine


def local_path_rename(x):
    Path("a.txt").rename("b.txt")
    return x


def local_path_write(x):
    Path("a.txt").write_text("hello")
    return x


def urlopen_read(u):
    return urllib.request.urlopen(u).read()


def https_request(url):
    return http.client.HTTPSConnection(url).request("GET", "/")


def sqlite_execute(x):
    c = sqlite3.connect("db.sqlite")
    c.execute("create table t(a)")
    return x


def path_pure(p: str) -> str:
    q = Path(p)
    return q.with_suffix(".bak").as_posix() + q.joinpath("x").as_posix()


def _found(fn) -> list:
    e = examine(fn)
    return [s.text for s in (*e.writes, *e.unknown_writes, *e.hidden_reads,
                             *e.unknowns)]


def test_a_path_built_in_the_call_and_renamed_moves_a_file():
    e = examine(local_path_rename)
    assert any("rename" in s.text for s in e.writes), _found(local_path_rename)
    assert any(s.effect.startswith("files.") for s in e.writes)


def test_a_path_built_in_the_call_and_written_writes_a_file():
    e = examine(local_path_write)
    files = [s for s in e.writes if s.effect.startswith("files.")]
    assert files, _found(local_path_write)
    assert files[0].path == "Path('a.txt')", files[0]


def test_a_url_opened_and_read_is_network():
    e = examine(urlopen_read)
    assert any(s.effect == "net.connect" for s in (*e.writes, *e.hidden_reads)), \
        _found(urlopen_read)


def test_a_method_on_a_connection_it_has_no_entry_for_is_unknown():
    e = examine(https_request)
    assert e.unknowns or e.writes, _found(https_request)


def test_a_method_on_a_database_connection_is_not_pure():
    e = examine(sqlite_execute)
    assert e.unknowns or e.writes, _found(sqlite_execute)


def test_a_pure_method_of_a_path_built_in_the_call_is_pure():
    assert _found(path_pure) == []
