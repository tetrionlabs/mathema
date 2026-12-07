# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The examination never loads a module and reads nothing from one it
might not have loaded. An `import` in a function's body of a module the
process has not loaded (a project module, the standard library's `this`
or `antigravity`, a name that does not exist) leaves the call unknown,
and the module stays unloaded. A body import of a project module is
unknown even when the process has loaded it, since its first import
runs its top level, so the answer is the same whatever was loaded
before. A loaded module is read only when it is on core's list of
modules whose import runs nothing observable; any other (`this`,
`antigravity`, a namespace package, a module with no file) is unknown
loaded or not. An import bound to a name the body declares `global`
rebinds the module-level name."""
import importlib
import json
import os
import subprocess
import sys
import textwrap

import pytest

from mathema._examine import examine


def lazy_missing(url):
    import mathema_no_such_module_for_examine as requests
    return requests.get(url)


def lazy_this():
    import this
    return this.s


def lazy_antigravity():
    import antigravity
    return antigravity


def test_a_module_that_does_not_exist_is_unknown():
    e = examine(lazy_missing)
    assert any("mathema_no_such_module_for_examine" in s.text
               for s in e.unknowns), e.unknowns
    assert not (e.hidden_reads or e.writes), e


@pytest.mark.parametrize("fn, name", [(lazy_this, "this"),
                                      (lazy_antigravity, "antigravity")],
                         ids=["this", "antigravity"])
def test_a_standard_module_not_loaded_is_unknown_and_stays_unloaded(fn, name):
    if name in sys.modules:
        pytest.skip(f"{name} is already loaded in this process")
    e = examine(fn)
    assert any(name in s.text for s in e.unknowns), e.unknowns
    assert name not in sys.modules


_HELPER = '''
import os

with open(os.environ["EXAMINE_BODY_MARK"], "a") as _f:
    _f.write("loaded")


def pure(x):
    return x + 1
'''

_CALLER = '''
def uses_helper(x):
    from .helper import pure
    return pure(x)


def uses_helper_module(x):
    import bodypkg.helper as helper
    return helper.pure(x)
'''

_SCRIPT = '''
import json, os, sys
sys.path[:0] = [{root!r}, {repo!r}]
os.environ["EXAMINE_BODY_MARK"] = {mark!r}
if sys.argv[1] == "preload":
    import bodypkg.helper  # noqa: F401
from mathema._examine import examine
import bodypkg.caller as caller
out = {{}}
for name in ("uses_helper", "uses_helper_module"):
    e = examine(getattr(caller, name))
    out[name] = sorted(s.text for s in (*e.writes, *e.unknown_writes,
                                        *e.hidden_reads, *e.unknowns))
out["loaded"] = "bodypkg.helper" in sys.modules
print(json.dumps(out))
'''


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / "bodypkg"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "helper.py").write_text(_HELPER)
    (root / "caller.py").write_text(_CALLER)
    monkeypatch.setenv("EXAMINE_BODY_MARK", str(tmp_path / "mark"))
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in ("bodypkg.caller", "bodypkg.helper", "bodypkg"):
        sys.modules.pop(name, None)


def test_a_loaded_project_module_reached_by_a_body_import_is_unknown(
        package):
    importlib.import_module("bodypkg.helper")
    caller = importlib.import_module("bodypkg.caller")
    for fn in (caller.uses_helper, caller.uses_helper_module):
        e = examine(fn)
        assert any("bodypkg" in s.text for s in e.unknowns), \
            (fn.__name__, e.unknowns)


def test_the_reading_is_the_same_whether_or_not_it_was_loaded(package):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def run(mode):
        script = textwrap.dedent(_SCRIPT).format(
            root=str(package), repo=repo, mark=str(package / "mark2"))
        done = subprocess.run([sys.executable, "-c", script, mode],
                              capture_output=True, text=True, check=True)
        return json.loads(done.stdout.splitlines()[-1])
    preloaded, fresh = run("preload"), run("fresh")
    assert preloaded.pop("loaded") is True
    assert fresh.pop("loaded") is False
    assert preloaded == fresh
    assert all(texts for texts in fresh.values()), fresh


def lazy_listed(x):
    import json
    import math
    from decimal import Decimal  # noqa: F401
    return json.dumps(x) + str(math.floor(1.5))


def imports_this():
    import this  # noqa: F401
    return 1


def imports_antigravity():
    import antigravity  # noqa: F401
    return 1


def test_a_loaded_module_off_the_import_pure_list_is_unknown(monkeypatch):
    import sysconfig
    import types
    stdlib = sysconfig.get_paths()["stdlib"]
    for name, fn in (("this", imports_this),
                     ("antigravity", imports_antigravity)):
        stand_in = types.ModuleType(name)
        stand_in.__file__ = os.path.join(stdlib, f"{name}.py")
        monkeypatch.setitem(sys.modules, name, stand_in)
        e = examine(fn)
        assert any(f"imports {name}" in s.text for s in e.unknowns), \
            (name, e.unknowns)


def test_a_loaded_module_on_the_import_pure_list_is_read():
    e = examine(lazy_listed)
    assert not (e.unknowns or e.writes or e.unknown_writes
                or e.hidden_reads), e


def rebinds_a_global():
    global json
    import pickle as json  # noqa: F401
    return 1


def rebinds_a_global_from():
    global loads
    from pickle import loads  # noqa: F401
    return 1


def test_an_import_bound_to_a_global_name_writes_the_module_global():
    for fn in (rebinds_a_global, rebinds_a_global_from):
        e = examine(fn)
        assert e.writes, (fn.__name__, e)


def uses_namespace_package():
    from examine_namespace_probe import sub
    return sub.f()


def uses_module_without_a_file():
    import examine_fileless_probe
    return examine_fileless_probe.VALUE


def test_a_namespace_package_or_a_module_without_a_file_is_unknown(
        tmp_path, monkeypatch):
    import types
    (tmp_path / "examine_namespace_probe").mkdir()
    (tmp_path / "examine_namespace_probe" / "sub.py").write_text(
        "def f():\n    return 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module("examine_namespace_probe.sub")
    monkeypatch.setitem(sys.modules, "examine_fileless_probe",
                        types.ModuleType("examine_fileless_probe"))
    try:
        for fn in (uses_namespace_package, uses_module_without_a_file):
            e = examine(fn)
            assert e.unknowns, (fn.__name__, e)
    finally:
        sys.modules.pop("examine_namespace_probe.sub", None)
        sys.modules.pop("examine_namespace_probe", None)
