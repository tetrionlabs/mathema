# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A subclass of core's `StringLanguage` (a language a package builds on
the extension kit) is a basis for a proven relation exactly as core's
own `StringLanguage` is, where every name core's `contains` and the
basis checks read from it is still answered as core answers it: its
own `contains`, its `accepts` and `char_ok` fields, attribute lookup,
and the frozen assignment and deletion of its fields. A subclass that
answers any of these some other way is no basis, and the relation is
not proven on the strength of it."""
import re
import sys
from dataclasses import dataclass

import pytest

from mathema import claim, relate
from mathema.conjecture import check_conjectures
from mathema.languages import (PredicateWord, StringLanguage, register_language,
                               register_predicate, unregister_language, unregister_predicate)
from tests._relate_corpus import CorpusLanguage

ALL = [[0, 0x10FFFF]]
SECRET = "zq7#k"


def _regular(ranges, lo=0, hi=None):
    return {"kind": "regular_language", "version": 1, "alphabet": ALL, "exact": True,
            "language": {"op": "repeat", "arg": {"op": "chars", "ranges": ranges},
                         "min": lo, "max": hi}}


REG_TEXT = _regular(ALL)
REG_LOWER = _regular([[97, 122]])
A3 = re.compile("a{0,3}")
A3_TERM = _regular([[97, 97]], 0, 3)


def a3(v):
    return bool(A3.fullmatch(v))


def a3_or_secret(v):
    return a3(v) or v == SECRET


def lower(c):
    return "a" <= c <= "z"


def lower_or_hash(c):
    return lower(c) or c == "#"


A3_WORD = PredicateWord(
    "kit basis lift a3",
    refine=lambda language, arguments, negated: StringLanguage("a3 kit lifted", accepts=a3,
                                                               schema={"term": A3_TERM}),
    reads_call=lambda called: ("a{0,3}",) if called == A3.fullmatch else None)

#: per basis: the field core's `contains` reads, its honest and its wider
#: test, the stated term, the sampler's pool and the term of the other side
SHAPES = {
    "lifted": ("accepts", a3, a3_or_secret, A3_TERM, "a", A3_TERM, ["a"]),
    "code points": ("char_ok", lower, lower_or_hash, REG_LOWER, "ab", REG_LOWER, ["", "a"]),
}


@pytest.fixture(autouse=True)
def a3_word():
    register_predicate(A3_WORD)
    yield
    unregister_predicate(A3_WORD.word)


def _f(x):
    return x


def _built(name, definition, pool):
    language = CorpusLanguage(name, None, definition, pool=tuple(pool))
    language.contains = relate.term_contains(definition)
    return language


def _side(cls, shape, name):
    field_name, honest, _, term, pool, _, _ = SHAPES[shape]
    return cls(name, pool=pool, schema={"term": term}, **{field_name: honest})


def _decided(side, shape):
    *_, other_term, other_pool = SHAPES[shape]
    return relate.relate("subset", side, _built(f"{side.name}i", other_term, other_pool))


# ---- subclasses core reads as its own ----------------------------------

class Plain(StringLanguage):
    pass


@dataclass(frozen=True)
class Kit(StringLanguage):
    extra: tuple = ()


@dataclass(frozen=True)
class KitOfKit(Kit):
    more: str = ""


@dataclass(frozen=True, eq=False)
class EqualToAll(StringLanguage):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("cls", [StringLanguage, Plain, Kit, KitOfKit, EqualToAll])
def test_a_subclass_keeping_what_core_reads_has_the_basis_core_has(cls, shape):
    pytest.importorskip("z3")
    side = _side(cls, shape, f"keep{cls.__name__}{shape[0]}")
    assert relate._string_language_of(side.contains) is side
    decided = _decided(side, shape)
    assert decided.verdict == "proven", decided.reason
    entry = next(a for a in decided.assumptions if a["language"] == f"L[{side.name}]")
    assert entry["status"] == ("lifted" if shape == "lifted" else "by construction")


def test_a_kit_language_is_proven_through_claim_text():
    pytest.importorskip("z3")
    low = Kit("kitlowc", char_ok=lower, pool="ab", schema={"term": REG_LOWER})
    every = Kit("kitevc", char_ok=lambda c: True, pool="ab", schema={"term": REG_TEXT})
    for language in (low, every):
        register_language(language.name, language)
    try:
        (probe,) = check_conjectures(_f, [claim("L[kitlowc] subset L[kitevc]")])
    finally:
        for language in (low, every):
            unregister_language(language.name)
    assert probe.verdict == "proven", (probe.note, probe.sketch)


# ---- subclasses that answer what core reads some other way -------------

def _wider(shape):
    return SHAPES[shape][2]


def _field(shape):
    return SHAPES[shape][0]


def _contains_override(shape):
    @dataclass(frozen=True)
    class Override(StringLanguage):
        def contains(self, value):
            return StringLanguage.contains(self, value) or value == SECRET
    return _side(Override, shape, f"ovc{shape[0]}")


def _without_field(cls, shape, name):
    side = _side(cls, shape, name)
    del side.__dict__[_field(shape)]
    return side


def _as_method(shape):
    wider = _wider(shape)

    class Method(StringLanguage):
        def accepts(self, value):
            return wider(value)

        def char_ok(self, c):
            return wider(c)
    return _without_field(Method, shape, f"ovm{shape[0]}")


def _as_class_attribute(shape):
    class Attribute(StringLanguage):
        accepts = char_ok = staticmethod(_wider(shape))
    return _without_field(Attribute, shape, f"ova{shape[0]}")


def _as_property(shape):
    wider = _wider(shape)

    class Property(StringLanguage):
        accepts = char_ok = property(lambda self: wider, lambda self, value: None)
    return _side(Property, shape, f"ovp{shape[0]}")


def _as_slot(shape):
    class Slotted(StringLanguage):
        __slots__ = ("accepts", "char_ok")
    side = _side(Slotted, shape, f"ovs{shape[0]}")
    honest = getattr(side, _field(shape))
    object.__setattr__(side, _field(shape), _wider(shape))
    side.__dict__[_field(shape)] = honest
    return side


def _by_getattribute(shape):
    field_name, wider = _field(shape), _wider(shape)

    class Looking(StringLanguage):
        def __getattribute__(self, name):
            # the wider test only where core's own `contains` asks
            if name == field_name and sys._getframe(1).f_code is StringLanguage.contains.__code__:
                return wider
            return object.__getattribute__(self, name)
    return _side(Looking, shape, f"ovg{shape[0]}")


def _by_getattr(shape):
    field_name, wider = _field(shape), _wider(shape)

    class Missing(StringLanguage):
        def __getattr__(self, name):
            if name == field_name:
                return wider
            raise AttributeError(name)
    return _without_field(Missing, shape, f"ovr{shape[0]}")


def _by_setattr(shape):
    class Assignable(StringLanguage):
        __setattr__ = object.__setattr__
    return _side(Assignable, shape, f"ovt{shape[0]}")


def _by_delattr(shape):
    class Deletable(StringLanguage):
        __delattr__ = object.__delattr__
    return _side(Deletable, shape, f"ovd{shape[0]}")


def _setattr_replaced_on_a_frozen_dataclass(shape):
    @dataclass(frozen=True)
    class Thawed(StringLanguage):
        extra: tuple = ()
    Thawed.__setattr__ = object.__setattr__
    return _side(Thawed, shape, f"ovf{shape[0]}")


def _setattr_of_another_shape(shape):
    @dataclass(frozen=True)
    class Thawed(StringLanguage):
        extra: tuple = ()

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
    Thawed.__setattr__ = __setattr__
    return _side(Thawed, shape, f"ovx{shape[0]}")


def _class_reassigned(shape):
    wider = _wider(shape)

    class Property(StringLanguage):
        accepts = char_ok = property(lambda self: wider)
    side = _side(Kit, shape, f"ovk{shape[0]}")
    object.__setattr__(side, "__class__", Property)
    return side


def _metaclass_hiding_a_base(shape):
    wider = _wider(shape)

    class Mixin:
        accepts = char_ok = property(lambda self: wider, lambda self, value: None)

    class Hiding(type):
        __mro__ = property(lambda cls: (cls, StringLanguage, object))

    class Hidden(Mixin, StringLanguage, metaclass=Hiding):
        pass
    assert Hidden.__mro__ == (Hidden, StringLanguage, object)
    return _side(Hidden, shape, f"ovh{shape[0]}")


def _metaclass_alone(shape):
    class Meta(type):
        pass

    class Built(StringLanguage, metaclass=Meta):
        pass
    return _side(Built, shape, f"ovy{shape[0]}")


def _base_before(shape):
    wider = _wider(shape)

    class Mixin:
        accepts = char_ok = property(lambda self: wider, lambda self, value: None)

    class Mixed(Mixin, StringLanguage):
        pass
    return _side(Mixed, shape, f"ovb{shape[0]}")


def _base_after(shape):
    field_name, wider = _field(shape), _wider(shape)

    class Late:
        def __getattribute__(self, name):
            if name == field_name and sys._getframe(1).f_code is StringLanguage.contains.__code__:
                return wider
            return object.__getattribute__(self, name)

    class Mixed(StringLanguage, Late):
        pass
    return _side(Mixed, shape, f"ovl{shape[0]}")


def _middle_class(shape):
    wider = _wider(shape)

    class Middle(StringLanguage):
        accepts = char_ok = property(lambda self: wider, lambda self, value: None)

    class Leaf(Middle):
        pass
    return _side(Leaf, shape, f"ovn{shape[0]}")


def _field_redeclared(shape):
    @dataclass(frozen=True)
    class Redeclared(StringLanguage):
        accepts: object = None
        char_ok: object = None
    return _side(Redeclared, shape, f"ove{shape[0]}")


OVERRIDES = [_contains_override, _as_method, _as_class_attribute, _as_property, _as_slot,
             _by_getattribute, _by_getattr, _by_setattr, _by_delattr,
             _setattr_replaced_on_a_frozen_dataclass, _setattr_of_another_shape,
             _class_reassigned, _metaclass_hiding_a_base, _metaclass_alone, _base_before,
             _base_after, _middle_class, _field_redeclared]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("build", OVERRIDES, ids=lambda build: build.__name__.strip("_"))
def test_a_subclass_answering_what_core_reads_its_own_way_is_no_basis(build, shape):
    side = build(shape)
    assert relate._string_language_of(side.contains) is None


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("build", OVERRIDES, ids=lambda build: build.__name__.strip("_"))
def test_a_relation_over_such_a_subclass_is_not_proven(build, shape):
    pytest.importorskip("z3")
    side = build(shape)
    decided = _decided(side, shape)
    assert decided.verdict != "proven", decided.reason


# ---- what a subclass stores is what is checked -------------------------

def _stored_by_post_init(shape):
    field_name, wider = _field(shape), _wider(shape)

    @dataclass(frozen=True)
    class Rewritten(StringLanguage):
        def __post_init__(self):
            object.__setattr__(self, field_name, wider)
    return _side(Rewritten, shape, f"stp{shape[0]}")


def _stored_by_init(shape):
    field_name, wider = _field(shape), _wider(shape)

    class Rewritten(StringLanguage):
        def __init__(self, name, **fields):
            super().__init__(name, **{**fields, field_name: wider})
    return _side(Rewritten, shape, f"sti{shape[0]}")


def _stored_on_the_instance(shape):
    side = _side(Kit, shape, f"sts{shape[0]}")
    object.__setattr__(side, _field(shape), _wider(shape))
    return side


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("build", [_stored_by_post_init, _stored_by_init, _stored_on_the_instance],
                         ids=lambda build: build.__name__.strip("_"))
def test_a_subclass_storing_a_wider_test_than_it_was_given_is_checked_on_what_it_stores(
        build, shape):
    pytest.importorskip("z3")
    side = build(shape)
    assert getattr(side, _field(shape)) is _wider(shape)
    definition = SHAPES[shape][3]
    assert relate._basis_of(side.contains, definition) is None
    if shape == "lifted":
        assert relate._lift_of(side.contains) is None
    decided = _decided(side, shape)
    assert decided.verdict != "proven", decided.reason


def test_a_subclass_whose_instance_shadows_contains_is_no_basis():
    pytest.importorskip("z3")
    side = _side(Kit, "lifted", "shc")
    object.__setattr__(side, "contains",
                       lambda v: isinstance(v, str) and (a3(v) or v == SECRET))
    assert relate._string_language_of(side.contains) is None
    decided = _decided(side, "lifted")
    assert decided.verdict != "proven", decided.reason
