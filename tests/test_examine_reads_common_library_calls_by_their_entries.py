# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Common library calls are read by their entries rather than left
unknown: building a `pathlib.Path` is pure and writing through one is a
file write; a compiled pattern's `match` and `sub` with a text are pure;
pandas constructors and scipy.special's functions are pure; `getattr`
and `setattr` with a literal name are the attribute read and store they
spell; the name an `except` clause binds is the exception caught; a
relative import inside the body is unknown;
a project dataclass is built by its generated `__init__`; and an
`isinstance` test of a value type fixes its type, under an assumption
the proof records."""
import ast
import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mathema._examine import examine

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    tags: tuple = field(default_factory=tuple)


def build_path(p: str) -> str:
    q = Path(p)
    return q.with_suffix(".txt").name + q.parent.as_posix()


def open_write(p: str) -> None:
    with open(p, "w") as fh:
        fh.write("x")


def pattern_use(text: str) -> str:
    m = _WORD.match(text)
    return _WORD.sub("-", text) + (m.group(0) if m else "")


def literal_getattr(obj: Point) -> float:
    return getattr(obj, "x") + getattr(obj, "y", 0.0)


def literal_setattr(obj):
    setattr(obj, "x", 1.0)


def caught(text: str) -> str:
    try:
        return str(json.loads(text))
    except ValueError as e:
        return str(e)


def make_point(x: float) -> float:
    p = Point(x, 2.0)
    return p.x + p.y


def narrowed(query) -> list:
    if isinstance(query, str):
        return [q.strip() for q in query.split(",")]
    return [str(q).strip() for q in query]


def narrowed_out(query) -> str:
    if not isinstance(query, str):
        raise TypeError("a text")
    return query.strip().lower()


def build_node(name: str) -> str:
    return ast.unparse(ast.Name(id=name, ctx=ast.Load()))


_WRITTEN: list = []


@functools.cache
def _cached_writer(x: int) -> int:
    _WRITTEN.append(x)
    return x


def calls_cached(x: int) -> int:
    return _cached_writer(x)


def _clean(fn) -> list:
    e = examine(fn)
    return [s.text for s in (*e.writes, *e.unknown_writes, *e.hidden_reads,
                             *e.unknowns, *e.order_sensitive)]


@pytest.mark.parametrize("fn", [build_path, literal_getattr, caught,
                                make_point, build_node],
                         ids=lambda f: f.__name__)
def test_what_its_entries_show_pure_is_pure(fn):
    assert _clean(fn) == []


def test_a_compiled_pattern_read_from_the_module_reads_only_that_value():
    assert _clean(pattern_use) == [
        "pattern_use reads the module-level _WORD, a value other code can "
        "change"]


def test_a_cached_project_function_is_examined_through_its_cache():
    e = examine(calls_cached)
    assert any("_WRITTEN" in s.text for s in e.writes), e.unknowns


def test_a_file_opened_for_writing_names_its_path():
    (site,) = examine(open_write).writes
    assert (site.effect, site.path) == ("files.write", "p")


def test_setattr_with_a_literal_name_is_the_store_it_spells():
    e = examine(literal_setattr)
    assert [s.text for s in e.writes] == [
        "literal_setattr changes its argument obj (obj.x = ...)"]


def test_a_relative_import_in_the_body_is_unknown():
    from mathema._rules import reasoning_version_in_force
    # `from ._scan import ...` in the body: a project module, never read
    e = examine(reasoning_version_in_force)
    assert any("mathema._scan" in s.text for s in e.unknowns), e.unknowns


def test_pandas_constructors_are_pure():
    pd = pytest.importorskip("pandas")

    def frames(d: dict, xs: list) -> int:
        return len(pd.DataFrame(d)) + len(pd.Series(xs)) + len(pd.Index(xs))
    assert _clean(frames) == []


def test_scipy_special_functions_are_pure():
    special = pytest.importorskip("scipy.special")

    def specials(x: float, n: int) -> float:
        return float(special.gamma(x) + special.erf(x) + special.comb(n, 2)
                     + special.logsumexp([x, 1.0]))
    assert _clean(specials) == []


def test_an_isinstance_test_of_text_fixes_its_type_under_an_assumption():
    e = examine(narrowed)
    assert not (e.writes or e.unknowns or e.unknown_writes), e.unknowns
    assert any("isinstance" in a for a in e.assumes), e.assumes
