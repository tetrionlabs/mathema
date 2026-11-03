# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A recorded call rebuilds a value when the rebuilt value has the same type
and, where the class defines its own repr, the same repr; where it does not,
the same state, read from what the value's pickling gives. A set is the
same when it holds the same elements, whatever order its repr shows them
in. A path and a compiled pattern have recipes of their own."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

from mathema._witness import ENCODED, is_opaque, recorded_args, replayed_argument
from tests.test_acceptance import _env


class Plain:
    def __init__(self, x=0.0):
        self.x = x


def _round_trip(value):
    (entry,) = recorded_args([value])
    assert not is_opaque(entry), entry
    return entry, replayed_argument(entry) if isinstance(entry, dict) \
        and ENCODED in entry else entry


def test_a_class_with_no_repr_of_its_own_is_rebuilt_by_its_state():
    entry, back = _round_trip(Plain(1.5))
    assert type(back) is Plain and back.x == 1.5
    assert entry["value"]["construct"].endswith("Plain")


def test_a_different_state_is_not_the_same_value():
    from mathema._witness import _same_value
    assert not _same_value(Plain(1.5), Plain(2.5))
    assert _same_value(Plain(1.5), Plain(1.5))


@pytest.mark.parametrize("value", [
    pathlib.PurePosixPath("a/b.txt"), pathlib.PurePosixPath("/"),
    pathlib.Path("rel/x"),
])
def test_a_path_is_rebuilt(value):
    entry, back = _round_trip(value)
    assert type(back) is type(value) and back == value


@pytest.mark.parametrize("value", [
    re.compile("a+b"), re.compile("x.y", re.IGNORECASE | re.DOTALL),
    re.compile(b"[0-9]+"),
])
def test_a_compiled_pattern_is_rebuilt(value):
    entry, back = _round_trip(value)
    assert back.pattern == value.pattern and back.flags == value.flags


@pytest.mark.parametrize("value", [{8, 0}, {1, 9, 17}, frozenset({8, 0}),
                                   {frozenset({"a", "z"}), frozenset({"m"})}])
def test_a_set_is_rebuilt_whatever_order_its_repr_shows(value):
    entry, back = _round_trip(value)
    assert back == value and type(back) is type(value)


def test_a_set_of_strings_is_rebuilt_under_every_hash_seed():
    script = ("from mathema._witness import recorded_args, is_opaque\n"
              "v = set(['b', 'a', 'c'])\n"
              "print(is_opaque(recorded_args([v])[0]))")
    seen = set()
    for seed in range(1, 41):
        out = subprocess.run([sys.executable, "-c", script],
                             capture_output=True, text=True,
                             env={**_env(), "PYTHONHASHSEED": str(seed)})
        assert out.returncode == 0, out.stderr
        seen.add(out.stdout.strip())
    assert seen == {"False"}
