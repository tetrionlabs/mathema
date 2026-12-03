# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The examination reads source and never runs it. A function that
imports a module the process has not loaded is examined without loading
that module: the module's top level does not run, so a file it would
write is not written and a counter it would bump is not bumped, and
the call through it is unknown."""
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
