# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The examination reads source and never runs it. A function that
imports a module the process has not loaded is examined without loading
that module: the module's top level does not run, so a file it would
write is not written and a counter it would bump is not bumped, and
the call through it is unknown. numpy's lazy submodules (`testing`,
`ctypeslib`, `f2py`), reached by a body import or an attribute, are
read without running numpy's module `__getattr__`."""
import builtins
import importlib
import sys
import textwrap

from mathema._examine import examine

_PROBE = '''
import builtins
import pathlib

builtins.__dict__["_examine_probe_loads"] = (
    builtins.__dict__.get("_examine_probe_loads", 0) + 1)
pathlib.Path(__file__).with_name("probe_was_loaded.txt").write_text("loaded")


def lookup(x):
    return x
'''

_CALLER = '''
def uses_probe(x):
    import examine_probe_with_a_top_level as probe
    return probe.lookup(x)


def uses_probe_from(x):
    from examine_probe_with_a_top_level import lookup
    return lookup(x)
'''


def test_examining_a_lazy_import_never_runs_the_module(tmp_path, monkeypatch):
    (tmp_path / "examine_probe_with_a_top_level.py").write_text(_PROBE)
    (tmp_path / "examine_probe_caller.py").write_text(
        textwrap.dedent(_CALLER))
    monkeypatch.syspath_prepend(str(tmp_path))
    caller = importlib.import_module("examine_probe_caller")
    before = builtins.__dict__.get("_examine_probe_loads", 0)
    for fn in (caller.uses_probe, caller.uses_probe_from):
        e = examine(fn)
        assert any("does not" in s.text for s in e.unknowns), \
            (fn.__name__, e.unknowns)
    assert "examine_probe_with_a_top_level" not in sys.modules
    assert not (tmp_path / "probe_was_loaded.txt").exists()
    assert builtins.__dict__.get("_examine_probe_loads", 0) == before


_LAZY = '''
def from_testing():
    from numpy import testing
    return 1


def from_ctypeslib():
    from numpy import ctypeslib
    return 1


def attribute_f2py():
    import numpy
    return numpy.f2py is not None
'''

_LAZY_SCRIPT = '''
import json, sys
sys.path[:0] = [{root!r}, {repo!r}]
import numpy  # noqa: F401
import examine_lazy_numpy_caller as caller
from mathema._examine import examine
out = {{}}
for name in ("from_testing", "from_ctypeslib", "attribute_f2py"):
    before = set(sys.modules)
    e = examine(getattr(caller, name))
    out[name] = {{"loaded": sorted(set(sys.modules) - before),
                 "unknown": bool(e.unknowns)}}
out["absent"] = [m for m in ("numpy.testing", "numpy.ctypeslib",
                             "numpy.f2py") if m not in sys.modules]
print(json.dumps(out))
'''


def test_examining_numpy_lazy_submodules_loads_none_of_them(tmp_path):
    import json
    import os
    import subprocess
    pytest = importlib.import_module("pytest")
    pytest.importorskip("numpy")
    (tmp_path / "examine_lazy_numpy_caller.py").write_text(_LAZY)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = _LAZY_SCRIPT.format(root=str(tmp_path), repo=repo)
    done = subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, check=True)
    out = json.loads(done.stdout.splitlines()[-1])
    absent = out.pop("absent")
    for name, seen in out.items():
        assert seen["loaded"] == [], (name, seen)
        assert seen["unknown"], (name, seen)
    assert absent == ["numpy.testing", "numpy.ctypeslib", "numpy.f2py"]
