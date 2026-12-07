# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Examination reads attributes statically and never runs the code it
examines. A descriptor, a property on a class or its metaclass, a
`__getattr__` on a class or its metaclass, and a `__getattribute__`
each record that they ran; examining functions that read through them
records no run at all, and each such read is unknown rather than
proven. A property on a module's own class, a property of a function
mathema's own wrapper holds, and a class that names a mathema module as
its own are unknown in the same way."""
import sys
import types

import pytest

from mathema._examine import examine
from mathema._exits import exiting_as_raise

RAN: list = []


class Cfg:
    @property
    def value(self):
        RAN.append("property")
        return 1

    def __getattr__(self, n):
        RAN.append("getattr:" + n)
        return 2


class Prop:
    @property
    def value(self):
        RAN.append("plain property")
        return 1


class Desc:
    def __get__(self, o, t=None):
        RAN.append("descriptor")
        return 3


class MetaP(type):
    @property
    def mp(cls):
        RAN.append("metaclass property")
        return 4


class MetaG(type):
    def __getattr__(cls, n):
        RAN.append("metaclass getattr:" + n)
        return lambda *a: 5


class WithDesc:
    d = Desc()


class ByMetaP(metaclass=MetaP):
    pass


class ByMetaG(metaclass=MetaG):
    pass


class GA:
    def __getattribute__(self, n):
        RAN.append("getattribute:" + n)
        return 6


class _PropertyModule(types.ModuleType):
    @property
    def VALUE(self):
        RAN.append("module property")
        return 1


class CallObj:
    def __call__(self, x):
        return x

    @property
    def p(self):
        RAN.append("wrapped property")
        return [0]


class Spoof:
    __module__ = "mathema.fake"

    def __getattr__(self, n):
        RAN.append("spoofed getattr:" + n)
        return [0]


CFG = Cfg()
PROP = Prop()
GAI = GA()
WRAPPED = exiting_as_raise(CallObj())
SPOOF = Spoof()
MOD = types.ModuleType("examine_property_module")
MOD.VALUE = 0
MOD.__class__ = _PropertyModule


def k_wrapper_prop():
    return WRAPPED.p


def k_spoofed_module():
    return SPOOF.missing


def f_inst_property():
    return PROP.value


def f_inst_getattr():
    return CFG.missing


def f_class_desc():
    return WithDesc.d


def f_metaprop():
    return ByMetaP.mp


def f_meta_getattr_call():
    return ByMetaG.nothere(1)


def f_getattribute():
    return GAI.x


def f_method_on_property():
    return PROP.value.bit_length()


def f_module_property():
    return MOD.VALUE


CASES = ["f_inst_property", "f_inst_getattr", "f_class_desc", "f_metaprop",
         "f_meta_getattr_call", "f_getattribute", "f_method_on_property",
         "f_module_property", "k_wrapper_prop", "k_spoofed_module"]


@pytest.mark.parametrize("name", CASES)
def test_examining_runs_none_of_the_examined_code(name):
    RAN.clear()
    e = examine(globals()[name])
    assert RAN == [], (name, RAN)
    assert e.unknowns or e.unknown_writes, (name, e)


@pytest.mark.parametrize("name", CASES)
def test_each_sentinel_records_a_run_when_its_code_runs(name):
    RAN.clear()
    try:
        globals()[name]()
    except Exception:
        pass
    assert RAN, name
    assert sys.modules.get("examine_property_module") is None
