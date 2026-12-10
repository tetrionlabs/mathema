# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""examine reads each library call by its own definition in core's
effect table, never by a label on its whole module or by a method's
name alone. A module's members are listed one by one, so a member
that changes its argument (`bisect.insort`, `heapq.heappush`), runs
code it builds (`typing.get_type_hints`, `dataclasses.make_dataclass`),
reads its file object (`json.load`), changes shared state (`re.purge`,
`register` on an abstract class) or draws at random
(`statistics.NormalDist.samples`) is not pure; and a method named like
a pure one (`get`, `map`, `apply`, `rename`, `error`, ...) on an
object of unknown type is unknown, and one named like a draw
(`normal`, `choice`) advances the generator it is called on. Each
definition names its effect in the effect vocabulary: `time.sleep`
waits. Every builtin exception class has a pure definition."""
import importlib
import sys
import textwrap

import pytest

from mathema import _effect_table
from mathema._examine import examine

_MODULE_MEMBERS = '''
import abc
import bisect
import collections.abc
import dataclasses
import heapq
import json
import re
import statistics
import typing


def uses_get_type_hints(obj):
    return typing.get_type_hints(obj)


def uses_purge(x):
    re.purge()
    return x


def uses_json_load(fp):
    return json.load(fp)


def uses_heappush(h: list):
    heapq.heappush(h, 1)


def uses_register(cls):
    collections.abc.Sequence.register(cls)


def uses_make_dataclass(x):
    return dataclasses.make_dataclass("P", ["x"])


def uses_insort(xs: list):
    bisect.insort(xs, 1)


def uses_samples(n: int):
    return statistics.NormalDist(0.0, 1.0).samples(n)
'''

#: methods two independent checkers found read as pure by their name
_METHODS = """
    sort_index set_index get normal integers where map drop_duplicates
    mask standard_normal error random_sample exception choice drop gauss
    dropna replace join reset_index fillna randint uniform log rename
    sort_values random apply
""".split()


@pytest.fixture(scope="module")
def members(tmp_path_factory):
    root = tmp_path_factory.mktemp("members")
    (root / "examine_module_members.py").write_text(_MODULE_MEMBERS)
    body = "".join(f"\n\ndef calls_{m}(x):\n    return x.{m}(1)\n"
                   for m in _METHODS)
    body += "\n\ndef calls_scatter(x):\n    return x.scatter(1)\n"
    body += ("\n\ndef text_partition(s: str):\n"
             "    return s.partition(',')\n")
    (root / "examine_method_names.py").write_text(textwrap.dedent(body))
    sys.path.insert(0, str(root))
    try:
        yield (importlib.import_module("examine_module_members"),
               importlib.import_module("examine_method_names"))
    finally:
        sys.path.remove(str(root))


def _found(fn) -> list:
    e = examine(fn)
    return [s.text for s in (*e.writes, *e.unknown_writes, *e.hidden_reads,
                             *e.unknowns)]


@pytest.mark.parametrize("name", [
    "uses_get_type_hints", "uses_purge", "uses_json_load", "uses_heappush",
    "uses_register", "uses_make_dataclass", "uses_insort", "uses_samples"])
def test_a_module_member_with_an_effect_is_not_pure(members, name):
    assert _found(getattr(members[0], name)), name


@pytest.mark.parametrize("method", _METHODS)
def test_a_method_named_like_a_pure_one_on_an_unknown_object_is_not_pure(
        members, method):
    # unknown, or for a draw's name a write: it advances the generator
    e = examine(getattr(members[1], f"calls_{method}"))
    assert any(f"x.{method}" in s.text for s in (*e.unknowns, *e.writes)), \
        (e.unknowns, e.writes)


def test_a_method_whose_name_mutates_some_types_is_not_a_known_write(members):
    e = examine(members[1].calls_scatter)
    assert not e.writes and e.unknowns, (e.writes, e.unknowns)


def test_partition_of_a_text_changes_nothing(members):
    assert _found(members[1].text_partition) == []


def test_sleep_waits():
    found = _effect_table.definition("time.sleep")
    assert found is not None and "env.wait" in found.effect_kinds()


def test_no_module_is_read_by_one_label():
    labelled = {n for n, d in _effect_table.TABLE.items()
                if n.startswith("module ") and d.entry}
    assert labelled == set(), sorted(labelled)


def test_every_builtin_exception_class_is_defined_pure():
    import builtins
    missing = [n for n, v in vars(builtins).items()
               if isinstance(v, type) and issubclass(v, BaseException)
               and getattr(_effect_table.definition(n), "entry", "") != "pure"]
    assert missing == []


def test_a_conditioned_shell_definition_fits_the_table_shape():
    shell = {
        "shell rm": _effect_table.Definition(
            kinds=("files.delete", "msg.ask_person"), status="agreed",
            confidence="high",
            operands=(("path", ("files.delete",)),)),
        "shell rm?-f": _effect_table.Definition(
            kinds=("files.delete",), condition="-f",
            combines="removes-prompt", platform="any",
            status="adjudicated", confidence="high"),
    }
    found = _effect_table.variants("shell rm", shell)
    assert set(found) == {"", "-f"}
    assert found["-f"].combines == "removes-prompt"
    assert "files.delete" in found[""].effect_kinds()
    # a conditioned or shell name is not a callable examine reads
    assert not any("?" in n or n.startswith("shell ")
                   for n in _effect_table.entries())
