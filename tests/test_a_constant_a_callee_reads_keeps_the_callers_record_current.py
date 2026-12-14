# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record is fresh only while every module-level value its function's
computation reads holds the value it held when the record was
adjudicated: the function's own constants and every value a function,
method, lambda, closure or wrapped helper it reaches reads, claimed or
not, in its own module or another. Changing such a value makes `mathema
verify` adjudicate the caller again, and a reach the walk cannot read
whole is never fresh."""
import json
import sys
import textwrap

import pytest

_SOURCE = '''
SCALE = 2.0


def helper(x: float) -> float:
    return SCALE * x


def caller(x: float) -> float:
    return helper(x) + 1
'''

_CLAIMS = '''
scaled_pkg.m.caller:
  claims:
    - name: atleast
      statement: 'for x in [0, 5], f(x) >= 1'
'''


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


def _forget():
    for name in ("scaled_pkg", "scaled_pkg.m", "scaled_pkg.c", "scaled_pkg.t",
                 "scaled_pkg.fill"):
        sys.modules.pop(name, None)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from mathema.verify import verify_project
    _write(tmp_path / "scaled_pkg" / "__init__.py", "")
    _write(tmp_path / "scaled_pkg" / "m.py", _SOURCE)
    _write(tmp_path / "claims" / "m.claims.yaml", _CLAIMS)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget()
    first = verify_project(str(tmp_path))
    assert first.adjudicated == 1, first.lines
    yield tmp_path
    _forget()


def _verdicts(root) -> dict:
    import yaml
    record = root / ".mathema" / "verified" / "scaled_pkg.m.caller.yaml"
    entry = yaml.safe_load(record.read_text())["scaled_pkg.m.caller"]
    return {c.get("name"): c.get("verdict") for c in entry.get("claims") or []}


def test_an_unchanged_constant_keeps_the_record_fresh(project):
    from mathema.verify import verify_project
    _forget()
    again = verify_project(str(project))
    assert again.fresh == 1 and again.adjudicated == 0, again.lines


def test_a_constant_an_unclaimed_callee_reads_makes_the_caller_stale(project):
    from mathema.verify import verify_project
    assert _verdicts(project)["atleast"] == "proven"
    source = (project / "scaled_pkg" / "m.py").read_text()
    (project / "scaled_pkg" / "m.py").write_text(source.replace("SCALE = 2.0",
                                                                "SCALE = -2.0"))
    _forget()
    again = verify_project(str(project))
    assert again.fresh == 0 and again.adjudicated == 1, again.lines
    assert _verdicts(project)["atleast"] == "falsified"


#: (source, the edit) for each way a caller reaches a module-level value
#: through code its own form does not hash
_REACHES = {
    "method": ('''
SCALE = 2.0


class H:
    def run(self, x: float) -> float:
        return SCALE * x


def caller(x: float) -> float:
    return H().run(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
    "staticmethod": ('''
SCALE = 2.0


class H:
    @staticmethod
    def run(x: float) -> float:
        return SCALE * x


def caller(x: float) -> float:
    return H.run(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
    "class_attribute": ('''
SCALE = 2.0


class H:
    K = SCALE


def helper(x: float) -> float:
    return H.K * x


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
    "tuple": ('''
SCALE = (2.0,)


def helper(x: float) -> float:
    return SCALE[0] * x


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = (2.0,)", "SCALE = (-2.0,)")),
    "fraction": ('''
from fractions import Fraction

SCALE = Fraction(2)


def helper(x: float) -> float:
    return float(SCALE) * x


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = Fraction(2)", "SCALE = Fraction(-2)")),
    "lambda": ('''
SCALE = 2.0
helper = lambda x: SCALE * x  # noqa: E731


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
    "closure": ('''
SCALE = 2.0


def make():
    def inner(x):
        return SCALE * x
    return inner


helper = make()


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
    "lru_cache": ('''
import functools

SCALE = 2.0


@functools.lru_cache(maxsize=None)
def helper(x: float) -> float:
    return SCALE * x


def caller(x: float) -> float:
    return helper(x) + 1
''', ("SCALE = 2.0", "SCALE = -2.0")),
}


def _project_of(tmp_path, monkeypatch, source):
    from mathema.verify import verify_project
    _write(tmp_path / "scaled_pkg" / "__init__.py", "")
    _write(tmp_path / "scaled_pkg" / "m.py", source)
    _write(tmp_path / "claims" / "m.claims.yaml", _CLAIMS)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget()
    first = verify_project(str(tmp_path))
    assert first.adjudicated == 1, first.lines
    return tmp_path


@pytest.mark.parametrize("name", sorted(_REACHES))
def test_a_value_reached_through_any_callee_makes_the_caller_stale(name, tmp_path,
                                                                   monkeypatch):
    from mathema.verify import verify_project
    source, (old, new) = _REACHES[name]
    root = _project_of(tmp_path, monkeypatch, source)
    _forget()
    assert verify_project(str(root)).fresh == 1
    (root / "scaled_pkg" / "m.py").write_text(source.replace(old, new))
    _forget()
    again = verify_project(str(root))
    _forget()
    assert again.fresh == 0 and again.adjudicated == 1, (name, again.lines)


def test_a_walk_past_its_backstop_is_never_current(tmp_path, monkeypatch):
    # past the backstop the walk cannot compare what the caller reaches,
    # so the record is adjudicated again on every run
    from mathema import _reached_values, verify
    chain = "SCALE = 2.0\n\n\ndef g5(x: float) -> float:\n    return SCALE * x\n"
    for i in range(4, -1, -1):
        chain += f"\n\ndef g{i}(x: float) -> float:\n    return g{i + 1}(x)\n"
    chain += "\n\ndef caller(x: float) -> float:\n    return g0(x) + 1\n"
    monkeypatch.setattr(_reached_values, "BACKSTOP_SECONDS", -1.0)
    root = _project_of(tmp_path, monkeypatch, chain)
    for _ in range(2):
        _forget()
        again = verify.verify_project(str(root))
        _forget()
        assert again.fresh == 0 and again.adjudicated == 1, again.lines
        assert any("cannot be compared" in line for line in again.lines), again.lines


def test_a_value_of_another_module_a_callee_reads_makes_the_caller_stale(tmp_path,
                                                                         monkeypatch):
    from mathema.verify import verify_project
    _write(tmp_path / "scaled_pkg" / "c.py", "SCALE = 2.0\n")
    root = _project_of(tmp_path, monkeypatch, '''
from scaled_pkg import c


def helper(x: float) -> float:
    return c.SCALE * x


def caller(x: float) -> float:
    return helper(x) + 1
''')
    (root / "scaled_pkg" / "c.py").write_text("SCALE = -2.0\n")
    _forget()
    again = verify_project(str(root))
    _forget()
    assert again.fresh == 0 and again.adjudicated == 1, again.lines


def test_a_cache_the_code_fills_keeps_an_unchanged_record_current(tmp_path, monkeypatch):
    # a module-level list the running code fills stands as the source
    # that defines it, so filling it is no change
    from mathema.verify import verify_project
    root = _project_of(tmp_path, monkeypatch, '''
_SEEN: list = []


def helper(x: float) -> float:
    if not _SEEN:
        _SEEN.append(2.0)
    return _SEEN[0] * x


def caller(x: float) -> float:
    return helper(x) + 1
''')
    for _ in range(2):
        _forget()
        again = verify_project(str(root))
        _forget()
        assert again.fresh == 1 and again.adjudicated == 0, again.lines


#: (source, extra files, how the value changes) for values computed at
#: import from the environment, a data file or another module's code,
#: and values a plain object or a library module holds
_BY_VALUE = {
    "environment_list": ('''
import os

SCALES = [float(os.environ.get("SCALED_PKG_SCALE", "2"))]


def helper(x: float) -> float:
    return SCALES[0] * x


def caller(x: float) -> float:
    return helper(x) + 1
''', {}, ("env", "-2")),
    "data_file": ('''
import json
import pathlib

TABLE = json.loads((pathlib.Path(__file__).parent / "data.json").read_text())


def helper(x: float) -> float:
    return TABLE["s"] * x


def caller(x: float) -> float:
    return helper(x) + 1
''', {"data.json": json.dumps({"s": 2.0})}, ("data.json", json.dumps({"s": -2.0}))),
    "filled_by_another_module": ('''
from scaled_pkg import t
import scaled_pkg.fill  # noqa: F401


def helper(x: float) -> float:
    return t.TABLE[0] * x


def caller(x: float) -> float:
    return helper(x) + 1
''', {"t.py": "TABLE = []\n", "fill.py": "from scaled_pkg import t\nt.TABLE.append(2.0)\n"},
        ("fill.py", "from scaled_pkg import t\nt.TABLE.append(-2.0)\n")),
    "hidden_repr": ('''
import os


class Cfg:
    def __init__(self, s):
        self.s = s

    def __repr__(self):
        return "Cfg()"


CFG = Cfg(float(os.environ.get("SCALED_PKG_SCALE", "2")))


def helper(x: float) -> float:
    return CFG.s * x


def caller(x: float) -> float:
    return helper(x) + 1
''', {}, ("env", "-2")),
    "library_module_attribute": ('''
import math
import os

math.scaled_pkg_scale = float(os.environ.get("SCALED_PKG_SCALE", "2"))


def helper(x: float) -> float:
    return math.scaled_pkg_scale * x


def caller(x: float) -> float:
    return helper(x) + 1
''', {}, ("env", "-2")),
}


def _seeded(tmp_path, monkeypatch, source, files):
    for name, text in files.items():
        _write(tmp_path / "scaled_pkg" / name, text)
    monkeypatch.delenv("SCALED_PKG_SCALE", raising=False)
    return _project_of(tmp_path, monkeypatch, source)


@pytest.mark.parametrize("name", sorted(_BY_VALUE))
def test_a_value_computed_or_held_anywhere_is_compared_by_value(name, tmp_path,
                                                                monkeypatch):
    from mathema.verify import verify_project
    source, files, (where, changed) = _BY_VALUE[name]
    root = _seeded(tmp_path, monkeypatch, source, files)
    _forget()
    unchanged = verify_project(str(root))
    assert unchanged.fresh == 1, (name, unchanged.lines)
    if where == "env":
        monkeypatch.setenv("SCALED_PKG_SCALE", changed)
    else:
        (root / "scaled_pkg" / where).write_text(changed)
    _forget()
    again = verify_project(str(root))
    _forget()
    assert again.fresh == 0 and again.adjudicated == 1, (name, again.lines)


#: callers whose reach holds something no snapshot compares
_NEVER_CURRENT = {
    "a_lock": '''
import threading

SCALE = 2.0
_LOCK = threading.Lock()


def other() -> None:
    return None if _LOCK is None else None


def helper(x: float) -> float:
    return SCALE * x


def caller(x: float) -> float:
    other()
    return helper(x) + 1
''',
    "a_computed_attribute": '''
import importlib


def helper(x: float) -> float:
    return getattr(importlib.import_module("scaled_pkg.c"), "SCA" + "LE") * x


def caller(x: float) -> float:
    return helper(x) + 1
''',
}


@pytest.mark.parametrize("name", sorted(_NEVER_CURRENT))
def test_a_reach_no_snapshot_compares_is_never_current(name, tmp_path, monkeypatch):
    from mathema.verify import verify_project
    _write(tmp_path / "scaled_pkg" / "c.py", "SCALE = 2.0\n")
    root = _project_of(tmp_path, monkeypatch, _NEVER_CURRENT[name])
    for _ in range(2):
        _forget()
        again = verify_project(str(root))
        _forget()
        assert again.fresh == 0 and again.adjudicated == 1, (name, again.lines)
        assert any("cannot be compared" in line for line in again.lines), again.lines
