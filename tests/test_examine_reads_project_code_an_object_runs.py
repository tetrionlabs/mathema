# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
# ruff: noqa: N818
"""Project code runs when a function builds or raises one of its
exceptions: the exception class's `__init__` and `__new__` run at the
`raise`, whether the body calls the class or names it bare. Examine
reads that code, so `is_state_safe` is never proven for a function
whose exception writes module state.

A default argument is an object the function holds, as a module-level
value is: an operator, an item or an attribute read on a parameter that
defaults to a project object runs that object's class's code whenever a
call leaves the parameter out, and examine reads it; the default is
one object every call shares, read as a module-level value is.

Whether a class is project code is decided by the files its own
functions were compiled from, never by the `__module__` it names, which
a class may set to anything. A class none of whose functions has a
source file is never read as library code."""
import collections
import types

import pytest

from mathema._examine import examine
from mathema.conjecture import check_conjectures, claim

SEEN: list = []


class Recorded(Exception):
    def __init__(self, *args):
        SEEN.append(args)
        super().__init__(*args)


class RecordedOnNew(Exception):
    def __new__(cls, *args):
        SEEN.append(args)
        return super().__new__(cls, *args)


class RecordedSub(Recorded):
    pass


class Plain(ValueError):
    pass


class Worded(ValueError):
    def __init__(self, *, text):
        super().__init__(text)


class RecordingMixin:
    def __init__(self, *args):
        SEEN.append(args)
        super().__init__(*args)


class RecordedValueError(RecordingMixin, ValueError):
    pass


class Mixed(Worded, RecordedValueError):
    pass


def raises_recorded(x: int):
    try:
        raise Recorded(x)
    except Recorded:
        return x


def raises_recorded_bare(x: int):
    try:
        raise Recorded
    except Recorded:
        return x


def raises_recorded_from(x: int):
    try:
        raise ValueError(x) from Recorded
    except ValueError:
        return x


def builds_recorded(x: int):
    Recorded(x)
    return x


def raises_on_new(x: int):
    try:
        raise RecordedOnNew(x)
    except RecordedOnNew:
        return x


def raises_inherited(x: int):
    try:
        raise RecordedSub(x)
    except RecordedSub:
        return x


def raises_plain(x: int):
    try:
        raise Plain(x)
    except Plain:
        return x


class Counted:
    def __init__(self, n):
        self.n = n

    def __add__(self, other):
        SEEN.append(other)
        return self.n

    def __getitem__(self, key):
        SEEN.append(key)
        return self.n

    @property
    def total(self):
        SEEN.append(self)
        return self.n


class Quiet:
    def __init__(self, n):
        self.n = n

    def __add__(self, other):
        return self.n + other


def adds_default(x: int, v=Counted(1)):
    return v + x


def indexes_default(x: int, v=Counted(1)):
    return v[x]


def reads_default_property(x: int, v=Counted(1)):
    return v.total + x


def adds_keyword_default(x: int, *, v=Counted(1)):
    return v + x


def adds_quiet_default(x: int, v=Quiet(1)):
    return v + x


def adds_listed_default(x: int, v=[Counted(1)]):  # noqa: B006
    return v[0] + x


def adds_tupled_default(x: int, v=(Counted(1),)):
    return v[0] + x


def adds_keyed_default(x: int, v={"a": Counted(1)}):  # noqa: B006
    return v["a"] + x


def adds_frozen_default(x: int, v=frozenset({Counted(1)})):
    return next(iter(v)) + x


def adds_queued_default(x: int, v=collections.deque([Counted(1)])):
    return v[0] + x


def adds_namespace_default(x: int, v=types.SimpleNamespace(c=Counted(1))):
    return v.c + x


class Slotted:
    __slots__ = ("c",)

    def __init__(self, c):
        self.c = c


def adds_slotted_default(x: int, v=Slotted(Counted(1))):
    return v.c + x


def counts_generator_default(x: int, it=(i for i in range(3))):
    return x + 1


class Spoofed:
    __module__ = "random"

    def __add__(self, other):
        SEEN.append(other)
        return 1


class SpoofedInit:
    __module__ = "random"

    def __init__(self, n):
        SEEN.append(n)
        self.n = n

    def __add__(self, other):
        SEEN.append(other)
        return self.n


def _compiled_without_a_file():
    namespace = {"SEEN": SEEN}
    exec(compile("def __add__(self, other):\n    SEEN.append(other)\n    return 1\n",
                 "<generated>", "exec"), namespace)
    return type("Generated", (), {"__add__": namespace["__add__"],
                                  "__module__": "random"})


Generated = _compiled_without_a_file()


def adds_spoofed(x: int):
    return Spoofed() + x


def adds_spoofed_param(w: Spoofed, x: int):
    return w + x


def adds_spoofed_built(x: int):
    return SpoofedInit(1) + x


def adds_generated(x: int):
    return Generated() + x


def raises_worded(x: int):
    try:
        raise Worded(text=str(x))
    except Worded:
        return x


def raises_mixed(x: int):
    try:
        raise Mixed(text=str(x))
    except Mixed:
        return x


def _state(fn) -> str:
    e = examine(fn)
    if e.writes or e.unknown_writes:
        return "write"
    return "unknown" if e.unknowns else "proven"


WRITING_EXCEPTIONS = ["raises_recorded", "raises_recorded_bare", "raises_recorded_from",
                      "builds_recorded", "raises_on_new", "raises_inherited",
                      "raises_mixed"]


@pytest.mark.parametrize("name", WRITING_EXCEPTIONS)
def test_an_exception_whose_construction_writes_state_is_not_state_safe(name):
    fn = globals()[name]
    assert _state(fn) != "proven", name
    (row,) = check_conjectures(fn, [claim("is_state_safe(f)")])
    assert row.verdict != "proven", (name, row.sketch)


def test_raising_a_plain_project_exception_is_still_state_safe():
    assert _state(raises_plain) == "proven", examine(raises_plain).unknowns


def test_super_init_reaching_a_builtin_exception_is_state_safe():
    # super().__init__ follows the resolution order of the class built:
    # raising Worded reaches ValueError's own, raising Mixed reaches the
    # mixin's first
    assert _state(raises_worded) == "proven", examine(raises_worded).unknowns


WRITING_DEFAULTS = ["adds_default", "indexes_default", "reads_default_property",
                    "adds_keyword_default", "adds_listed_default", "adds_tupled_default",
                    "adds_keyed_default", "adds_frozen_default", "adds_queued_default",
                    "adds_namespace_default", "adds_slotted_default"]


@pytest.mark.parametrize("name", WRITING_DEFAULTS)
def test_a_default_whose_class_code_writes_state_is_not_state_safe(name):
    fn = globals()[name]
    assert _state(fn) != "proven", name
    (row,) = check_conjectures(fn, [claim("is_state_safe(f)")])
    assert row.verdict != "proven", (name, row.sketch)


def test_a_default_of_a_library_object_is_read_as_before():
    # a generator held as a default runs no project code
    assert _state(counts_generator_default) == "proven", \
        examine(counts_generator_default).unknowns


def test_a_default_whose_class_code_writes_nothing_is_read_as_a_held_value():
    # the default is one object every call shares, as a module-level
    # value is: other code can change it, so the reading is unknown and
    # names no write
    assert _state(adds_quiet_default) == "unknown", examine(adds_quiet_default).writes


SPOOFED = ["adds_spoofed", "adds_spoofed_param", "adds_spoofed_built", "adds_generated"]


@pytest.mark.parametrize("name", SPOOFED)
def test_a_class_naming_a_library_module_is_read_by_where_it_was_defined(name):
    fn = globals()[name]
    assert _state(fn) != "proven", name
    (row,) = check_conjectures(fn, [claim("is_state_safe(f)")])
    assert row.verdict != "proven", (name, row.sketch)
