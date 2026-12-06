# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
# ruff: noqa: E702, E731, F841
"""Building an object runs more than its `__init__`, and examine reads
each part or reports the construction unknown:

- a project dataclass is read by its generated `__init__` only when
  its class is made by `type`, it adds no `__new__`, no `__setattr__`
  (or is frozen), no field's class-level default is a descriptor with
  `__set__`, and no class defines `__del__`;
- any other project class is read by its `__init__` only when its
  metaclass adds no `__call__`, it adds no `__new__` and no `__del__`;
- `type(name, bases, namespace)` runs the bases' `__init_subclass__`.

A dataclass or class with none of these is still read as pure."""
from dataclasses import dataclass, field

import pytest

from mathema._examine import examine

STATE: list = []


class Meta(type):
    def __call__(cls, *a, **k):
        STATE.append(1)
        return super().__call__(*a, **k)


@dataclass
class DMeta(metaclass=Meta):
    x: int = 0


@dataclass
class DSetattr:
    x: int = 0

    def __setattr__(self, k, v):
        STATE.append(2)
        object.__setattr__(self, k, v)


@dataclass
class DSubSetattr(DSetattr):
    y: int = 0


class Desc:
    def __set_name__(self, owner, name):
        self.name = "_" + name

    def __get__(self, obj, cls=None):
        return 0 if obj is None else getattr(obj, self.name, 0)

    def __set__(self, obj, v):
        STATE.append(3)
        obj.__dict__[self.name] = v


@dataclass
class DDesc:
    x: Desc = Desc()


class BaseNew:
    def __new__(cls, *a, **k):
        STATE.append(4)
        return super().__new__(cls)


@dataclass
class DBaseNew(BaseNew):
    x: int = 0


@dataclass
class DNew:
    x: int = 0

    def __new__(cls, *a, **k):
        STATE.append(5)
        return super().__new__(cls)


@dataclass
class DDel:
    x: int = 0

    def __del__(self):
        STATE.append(6)


class NewAndInit:
    def __new__(cls, *a):
        STATE.append(7)
        return super().__new__(cls)

    def __init__(self, *a):
        self.v = 1


class ByMeta(metaclass=Meta):
    pass


class ByMetaInit(metaclass=Meta):
    def __init__(self):
        self.v = 1


class SubInit(BaseNew):
    def __init__(self):
        self.v = 1


class Del:
    def __del__(self):
        STATE.append(8)


class DelInit:
    def __init__(self):
        self.v = 1

    def __del__(self):
        STATE.append(9)


class InitSub:
    def __init_subclass__(cls, **kw):
        STATE.append(10)


@dataclass
class Plain:
    x: int = 0
    xs: list = field(default_factory=list)


@dataclass(frozen=True)
class Frozen:
    x: int = 0


class PlainInit:
    def __init__(self):
        self.v = 1


class Bare:
    pass


def d_meta():
    return DMeta().x


def d_setattr():
    return DSetattr().x


def d_sub_setattr():
    return DSubSetattr().y


def d_desc():
    return DDesc(5).x


def d_base_new():
    return DBaseNew().x


def d_new():
    return DNew().x


def d_del():
    DDel()
    return 1


def c_new_and_init():
    return NewAndInit().v


def c_meta_call():
    return ByMeta()


def c_meta_call_init():
    return ByMetaInit().v


def c_base_new_sub_init():
    return SubInit().v


def c_del():
    Del()
    return 1


def c_del_init():
    return DelInit().v


def c_ctor_via_name():
    k = NewAndInit
    return k()


def c_make_class_type():
    return type("K", (InitSub,), {})


def ok_plain():
    return Plain().x + len(Plain(1).xs)


def ok_frozen():
    return Frozen(2).x


def ok_plain_init():
    return PlainInit().v


def ok_bare():
    return Bare()


def _state(fn) -> str:
    e = examine(fn)
    if e.writes or e.unknown_writes:
        return "write"
    return "unknown" if e.unknowns else "proven"


DATACLASS_MORE = ["d_meta", "d_setattr", "d_sub_setattr", "d_desc",
                  "d_base_new", "d_new", "d_del"]
CLASS_MORE = ["c_new_and_init", "c_meta_call", "c_meta_call_init",
              "c_base_new_sub_init", "c_del", "c_del_init", "c_ctor_via_name"]
PLAIN = ["ok_plain", "ok_frozen", "ok_plain_init", "ok_bare"]


@pytest.mark.parametrize("name", DATACLASS_MORE)
def test_a_dataclass_built_by_more_than_its_generated_init_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", CLASS_MORE)
def test_a_class_built_by_more_than_its_init_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


def test_making_a_class_with_type_runs_its_bases_init_subclass():
    assert _state(c_make_class_type) != "proven"


@pytest.mark.parametrize("name", PLAIN)
def test_a_plain_dataclass_or_class_is_still_built_purely(name):
    fn = globals()[name]
    assert _state(fn) == "proven", (name, examine(fn).unknowns)
