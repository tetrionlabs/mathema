# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The examination never loads a module and reads nothing from one it
might not have loaded. An `import` in a function's body of a module the
process has not loaded (a project module, the standard library's `this`
or `antigravity`, a name that does not exist) leaves the call unknown,
and the module stays unloaded. A body import of a project module is
unknown even when the process has loaded it, since its first import
runs its top level, so the answer is the same whatever was loaded
before."""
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
