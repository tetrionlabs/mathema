# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Examination reads attributes statically and never runs the code it
examines. A descriptor, a property on a class or its metaclass, a
`__getattr__` on a class or its metaclass, and a `__getattribute__`
each record that they ran; examining functions that read through them
records no run at all, and each such read is unknown rather than
proven. A property on a module's own class, a property of a function
mathema's own wrapper holds, and a class that names a mathema module as
its own are unknown in the same way. Calling an instance whose class
defines `__getattr__`, building a class whose metaclass has properties,
a class whose `__class__` is a property, reading a default's truth, and
an annotation written as text run nothing either, nor does a name the
exit wrapper holds besides its function, or a class whose metaclass
answers `__mro__`, `__module__` or every attribute with its own code,
used as an annotation or built."""
import sys
import types

import pytest

from mathema._examine import examine, writes_at_defaults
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


# callables and classes whose reading would run their own code: an
# instance with `__getattr__` called, a decorator handing back such an
# instance, a metaclass with properties standing for `__init__` and the
# dataclass fields, a class whose `__class__` is a property, a default
# whose truth runs `__bool__`, and an annotation text that is a call

def _hit(tag):
    RAN.append(tag)


class CallGA:
    def __call__(self, *a):
        return 1

    def __getattr__(self, n):
        RAN.append("callable getattr:" + n)
        raise AttributeError(n)


class MetaProps(type):
    @property
    def __init__(cls):
        RAN.append("metaclass __init__")
        return object.__init__

    @property
    def __dataclass_fields__(cls):
        RAN.append("metaclass dataclass fields")
        return {}


class KProps(metaclass=MetaProps):
    pass


class ClassProp:
    x = 1

    @property
    def __class__(self):
        RAN.append("__class__ property")
        return ClassProp


class Truthy:
    def __bool__(self):
        RAN.append("__bool__")
        return True


CGA = CallGA()
CP = ClassProp()
TRUTHY = Truthy()


def _decorate(fn):
    return CallGA()


@_decorate
def decorated():
    return 1


def g_call_ga():
    return CGA()


def g_decorated():
    return decorated()


def g_map_ga(xs: list):
    return list(map(CGA, xs))


def g_meta_props():
    return KProps()


def g_class_prop():
    return CP.x


def g_guard(e=TRUTHY):
    if e:
        STATE.append(1)
    return 1


def ann_eval(x: "_hit('annotation evaluated')") -> int:
    return x.bit_length()


STATE: list = []

HOOKED = ["g_call_ga", "g_decorated", "g_map_ga", "g_meta_props",
          "g_class_prop", "g_guard", "ann_eval"]


@pytest.mark.parametrize("name", HOOKED)
def test_examining_and_reading_defaults_run_none_of_the_examined_code(name):
    RAN.clear()
    fn = globals()[name]
    e = examine(fn)
    writes_at_defaults(fn, e)
    assert RAN == [], (name, RAN)
    assert e.unknowns or e.unknown_writes or e.writes, (name, e)


# a name mathema's exit wrapper holds besides its function, and classes
# whose metaclass answers `__mro__`, `__module__` or every attribute
# with code of its own, used as an annotation or built

class MroProp(type):
    @property
    def __mro__(cls):
        RAN.append("metaclass __mro__")
        return type.__dict__["__mro__"].__get__(cls)


class ByMroProp(metaclass=MroProp):
    def m(self):
        return 1


class MetaGetattribute(type):
    def __getattribute__(cls, n):
        RAN.append("metaclass getattribute:" + n)
        return type.__getattribute__(cls, n)


class ByMetaGetattribute(metaclass=MetaGetattribute):
    def m(self):
        return 1


class ModuleProp(type):
    @property
    def __module__(cls):
        RAN.append("metaclass __module__")
        return __name__


class ByModuleProp(metaclass=ModuleProp):
    def m(self):
        return 1


def _plain(x):
    return x


WP = exiting_as_raise(_plain)
WP.extra = CallObj()


def w_wrapper_extra():
    return WP.extra.p


def m_annot(x: ByMroProp):
    return x.m()


def m_ctor():
    return ByMroProp().m()


def g_annot_ga(x: ByMetaGetattribute):
    return x.m()


def g_annot_mod(x: ByModuleProp):
    return x.m()


METACLASS = ["w_wrapper_extra", "m_annot", "m_ctor", "g_annot_ga",
             "g_annot_mod"]


@pytest.mark.parametrize("name", METACLASS)
def test_a_wrapper_extra_or_a_class_whose_metaclass_runs_code_is_unread(name):
    RAN.clear()
    e = examine(globals()[name])
    assert RAN == [], (name, RAN)
    assert e.unknowns or e.unknown_writes, (name, e)
