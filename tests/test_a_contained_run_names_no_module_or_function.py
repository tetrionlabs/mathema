# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Why a contained run could not be made is said in fixed words. A
module name or a qualified name can be built from data (a plugin
loaded under a name a loader made up, a `__module__` or `__qualname__`
assigned at run time), so a row never quotes either: it says which
step failed, and names only the type of an exception from the fixed
list of built-in types."""
import importlib.util
import os
import sys
import types

import pytest

from mathema.conjecture import check_conjectures, claim

_KEY = "MATHEMA_TEST_INVENTED_NAME_MARK"
os.environ.setdefault(_KEY, "".join(["C8NM", "PLANT", "x4k2"]))
_MARK = os.environ[_KEY]
_STATE = "for x in [0, 1], not is_state_safe(f)"
_RESULTS = "for x in [0, 1], not is_deterministic(f)"
_BODY = "_log = []\n\n\ndef appends(x):\n    _log.append(x)\n    return x\n"

_log: list = []


def _normal(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def appends_under_a_module_set_at_run_time(x):
    _log.append(x)
    return x


appends_under_a_module_set_at_run_time.__module__ = _MARK
sys.modules.setdefault(_MARK, sys.modules[__name__])


def appends_under_a_qualname_set_in_the_parent(x):
    _log.append(x)
    return x


@pytest.fixture
def qualname_in_the_parent(monkeypatch):
    """The function under a qualname set in the checking process only:
    a child importing the module afresh finds nothing at that name."""
    fn = appends_under_a_qualname_set_in_the_parent
    monkeypatch.setattr(fn, "__qualname__", _MARK)
    monkeypatch.setitem(globals(), _MARK, fn)
    return fn


def appends_from_a_module_with_no_file(x):
    # a write after a statement that can raise is not read as made by
    # every call, so the row turns on whether a child can run f
    y = 1 / (x + 1)
    _log.append(y)
    return x


_NO_FILE = "nofile" + _MARK
appends_from_a_module_with_no_file.__module__ = _NO_FILE
_no_file = types.ModuleType(_NO_FILE)
_no_file.appends_from_a_module_with_no_file = appends_from_a_module_with_no_file
sys.modules.setdefault(_NO_FILE, _no_file)


def _loaded(name: str, path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def plugin(tmp_path):
    """A function of a plugin loaded from a file under a module name
    made from data, which no child can import by that name."""
    path = tmp_path / "plugin_body.py"
    path.write_text(_BODY)
    name = "plug" + _MARK
    yield _loaded(name, path).appends
    sys.modules.pop(name, None)


@pytest.fixture
def other_file(tmp_path, monkeypatch):
    """A function of a module loaded from one file, where a child
    importing the module by its name finds another file."""
    name = "other" + _MARK
    found = tmp_path / "on_path"
    found.mkdir()
    (found / f"{name}.py").write_text(_BODY)
    loaded = tmp_path / "loaded_body.py"
    loaded.write_text(_BODY)
    monkeypatch.syspath_prepend(str(found))
    yield _loaded(name, loaded).appends
    sys.modules.pop(name, None)


def _row(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    return next(r for r in rows if not r.name.endswith("[float]"))


def _everything(p) -> str:
    meta = getattr(p, "meta", None) or {}
    return " ".join(str(v) for v in (
        p.sketch, p.note, getattr(p, "counterexample", None), repr(p),
        repr(getattr(p, "__dict__", {})), *meta.keys(), *meta.values()))


_NOT_IMPORTED = ("a child process could not import the function's module "
                 "(ModuleNotFoundError)")
_NOT_FOUND = ("a child process found no function at the function's own "
              "name in its module")
_ANOTHER = ("a child process importing the function's module loaded "
            "another file")
_NO_FILE_REASON = "its module was not loaded from a file"


def _assert_unknown_without_the_mark(p, said):
    assert _normal(_MARK) not in _normal(_everything(p)), _everything(p)
    assert p.verdict == "unknown", (p.verdict, p.sketch, p.note)
    assert said in (p.note or ""), p.note


@pytest.mark.parametrize("text", [_STATE, _RESULTS])
def test_a_module_set_at_run_time_is_not_named(text):
    _assert_unknown_without_the_mark(
        _row(appends_under_a_module_set_at_run_time, text), _NOT_IMPORTED)


def test_a_qualname_set_at_run_time_is_not_named(qualname_in_the_parent):
    _assert_unknown_without_the_mark(
        _row(qualname_in_the_parent, _STATE), _NOT_FOUND)


def test_a_plugin_module_named_from_data_is_not_named(plugin):
    _assert_unknown_without_the_mark(_row(plugin, _STATE), _NOT_IMPORTED)


def test_a_module_that_loads_another_file_is_not_named(other_file):
    _assert_unknown_without_the_mark(_row(other_file, _STATE), _ANOTHER)


def test_a_module_with_no_file_is_not_named():
    _assert_unknown_without_the_mark(
        _row(appends_from_a_module_with_no_file, _STATE), _NO_FILE_REASON)
