# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The comparison reads a value without calling anything its own class
defines. A value of a subclass of each type the comparison reads, with
every method and attribute the subclass can override recording that it
was called, is read with no call recorded: a date, a datetime, a time
and a timedelta are read through the fields of their base type, and an
OrderedDict's order through its base type's iterator, with its values
taken from the mapping and never looked up by key.

A witness made by the comparison's own call is no witness: a date
whose `isoformat` counts its calls, written back as it was, or
returned equal by two calls, and an OrderedDict whose key counts its
hashes into a module-level list, are not proven to change state or to
differ."""
import array
import collections
import datetime
import decimal
import inspect
import random
import types

import pytest

from mathema import _contained
from mathema.conjecture import check_conjectures, claim

_calls: list = []

#: names whose override changes how an object is made or how its
#: attributes are found, read by other tests
_LEFT = {"__new__", "__init__", "__init_subclass__", "__subclasshook__",
         "__class__", "__getattribute__", "__setattr__", "__delattr__",
         "__dict__", "__doc__", "__module__", "__weakref__", "__slots__",
         "__qualname__", "__name__", "__annotations__", "__firstlineno__",
         "__static_attributes__", "__abstractmethods__"}


def _recording(base, name):
    held = inspect.getattr_static(base, name)
    if isinstance(held, (types.GetSetDescriptorType,
                         types.MemberDescriptorType, property)):
        def read(self):
            _calls.append((base.__name__, name))
            return held.__get__(self, type(self))
        # a slot (the pure-Python Decimal's `_sign`, `_int`, ...) is
        # written by the base class's constructor, unrecorded
        written = (held.__set__ if isinstance(held, types.MemberDescriptorType)
                   else None)
        return property(read, written)
    if isinstance(held, (classmethod, staticmethod)) or not callable(held):
        return None

    def method(*args, **kwargs):
        _calls.append((base.__name__, name))
        return getattr(base, name)(*args, **kwargs)
    return method


def _traced(base):
    """A subclass of `base` whose every overridable method and
    attribute records a call in `_calls`."""
    names = {}
    for name in dir(base):
        if name in _LEFT:
            continue
        made = _recording(base, name)
        if made is not None:
            names[name] = made
    return type(f"Traced{base.__name__}", (base,), names)


_Key = _traced(object)


def _values() -> list:
    t = {kind: _traced(kind) for kind in (
        collections.deque, collections.OrderedDict, decimal.Decimal,
        datetime.date, datetime.datetime, datetime.time,
        datetime.timedelta, list, dict, str, int, float, array.array,
        collections.defaultdict, collections.Counter, tuple, set,
        frozenset, bytes, bytearray)}
    key = _Key()
    return [
        t[collections.deque]([1, key]),
        t[collections.OrderedDict]([("a", key), ("b", 2)]),
        t[collections.OrderedDict]([(key, 1)]),
        t[decimal.Decimal]("1.5"),
        t[datetime.date](2020, 1, 2),
        t[datetime.datetime](2020, 1, 2, 3, 4, 5, 6,
                             tzinfo=datetime.timezone.utc),
        t[datetime.datetime](2020, 1, 2, 3, 4, 5, fold=1),
        t[datetime.time](3, 4, 5, 6),
        t[datetime.timedelta](1, 2, 3),
        t[list]([1, key]),
        t[dict]({key: 1, "b": key}),
        t[str]("ab"),
        t[int](7),
        t[float](1.5),
        t[array.array]("d", [1.0, 2.0]),
        t[collections.defaultdict](list, {key: 1}),
        t[collections.Counter]({key: 2}),
        t[tuple]((1, key)),
        t[set]({1, key}),
        t[frozenset]({1, key}),
        t[bytes](b"ab"),
        t[bytearray](b"ab"),
    ]


_VALUES = _values()


@pytest.mark.parametrize("value", _VALUES,
                         ids=[type(v).__name__ + str(i)
                              for i, v in enumerate(_VALUES)])
def test_reading_a_value_calls_nothing_its_class_defines(value):
    _calls.clear()
    try:
        _contained.snapshot(value)
    except _contained.NotCompared:
        pass
    assert _calls == [], _calls


def test_every_type_the_comparison_reads_is_traced():
    assert not [v for v in _VALUES if not type(v).__name__.startswith(
        "Traced")]
    assert {type(v).__mro__[1] for v in _VALUES} >= {
        collections.deque, collections.OrderedDict, decimal.Decimal,
        datetime.date, datetime.datetime, datetime.time,
        datetime.timedelta, list, dict, str, int, float, array.array,
        collections.defaultdict, collections.Counter, tuple, set,
        frozenset, bytes, bytearray}


def test_a_date_and_a_datetime_are_read_by_their_fields():
    def read(value):
        return _contained.snapshot(value)
    assert read(datetime.date(2020, 1, 2)) != read(datetime.date(2020, 1, 3))
    assert read(datetime.timedelta(1, 2, 3)) != read(
        datetime.timedelta(1, 2, 4))
    assert read(datetime.datetime(2020, 1, 2, 3, fold=0)) != read(
        datetime.datetime(2020, 1, 2, 3, fold=1))
    assert read(datetime.datetime(2020, 1, 2, 3)) != read(
        datetime.datetime(2020, 1, 2, 3, tzinfo=datetime.timezone.utc))
    assert read(datetime.time(3, 4, 5, 6)) == read(datetime.time(3, 4, 5, 6))


def test_an_ordered_dict_is_read_in_its_own_order():
    one = collections.OrderedDict([("a", 1), ("b", 2)])
    other = collections.OrderedDict([("a", 1), ("b", 2)])
    other.move_to_end("a")
    assert _contained.snapshot(one) != _contained.snapshot(other)
    assert _contained.snapshot(one) == _contained.snapshot(
        collections.OrderedDict([("a", 1), ("b", 2)]))


_tick = [0]


class TickDate(datetime.date):
    def isoformat(self):
        _tick[0] += 1
        return str(_tick[0])


_d = TickDate(2020, 1, 1)


def writes_a_counting_date_back(x):
    global _d
    _d = _d
    return x


def returns_an_equal_counting_date(x):
    random.random()
    return TickDate(2020, 1, 1)


class HashCounts:
    def __hash__(self):
        _hashes.append(1)
        return 7


_hashes: list = []
_od = collections.OrderedDict({HashCounts(): 1})


def writes_an_ordered_dict_with_a_counting_key_back(x):
    global _od, _hashes
    _od = _od
    _hashes = _hashes
    return x


@pytest.mark.parametrize("fn, text", [
    (writes_a_counting_date_back, "for x in [0, 1], not is_state_safe(f)"),
    (returns_an_equal_counting_date,
     "for x in [0, 1], not is_deterministic(f)"),
    (writes_an_ordered_dict_with_a_counting_key_back,
     "for x in [0, 1], not is_state_safe(f)"),
])
def test_a_change_only_the_comparison_could_make_is_no_witness(fn, text):
    rows = check_conjectures(fn, [claim(text)])
    p = next(r for r in rows if not r.name.endswith("[float]"))
    assert p.verdict != "proven", (p.verdict, p.sketch, p.note)
    assert p.verdict == "unknown", (p.verdict, p.sketch, p.note)
