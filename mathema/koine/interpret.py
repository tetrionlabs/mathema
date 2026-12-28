# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The reference interpreter: what a KOINE document means at a point.

`interpret(document, point)` evaluates the body and returns one of
three outcomes: a `Value`; a `NoValue` naming its class
(`nonvalue::mathematical::singular`, `nonvalue::mathematical::domain`,
`nonvalue::machine::overflow`); or a `Refusal`, the body's own
`statement::require` or `statement::fail`, with the neutral kind and
the failure's type name. The document's `manifest` lines play no part
here: how a runtime shows a non-value is a separate question.

Arithmetic is Python's: exact integers, binary64 reals, the operator
and function realisations in `functions`. Representations narrower
than that (`f32`, fixed-width integers) are not modelled and make a
document not runnable. A point the interpreter cannot run (an index
past the end, an unresolved call, a non-finite operand, loops running
past `MAX_ITERATIONS`) raises
`InterpretError`, a fourth state: nothing to say, rather than "no
value".
"""
from __future__ import annotations

import array
import builtins
import dataclasses
import functools
import gc
import hashlib
import math
import sys
import types
import weakref
from collections import Counter, OrderedDict, UserString, deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, Callable

from .._representation_words import PYTHON_CARRIED
from .document import Document
from .functions import IMPLEMENTATIONS
from .syntax import Bool, Int, Name, Real, Str, Term, inline


@dataclass(frozen=True)
class Value:
    value: Any


@dataclass(frozen=True)
class NoValue:
    cls: str
    detail: str = ""


@dataclass(frozen=True)
class Refusal:
    kind: str
    type: str
    message: str = ""


class InterpretError(Exception):
    """The document cannot be evaluated at this point; not an outcome."""


SINGULAR = "nonvalue::mathematical::singular"
DOMAIN = "nonvalue::mathematical::domain"
OVERFLOW = "nonvalue::machine::overflow"

RUNNABLE_REPRS = frozenset(f"representation::{r}" for r in PYTHON_CARRIED)


def interpret(doc: Document, point, calls: dict[str, Callable] | None = None):
    """Intent:
        The outcome of `doc`'s body at `point`: a mapping from
        parameter name to value, or a positional list in parameter
        order. `calls` resolves `call::function` and `call::library`
        keys to callables.

    Raises:
        InterpretError: the document is not runnable at this point.
    """
    for p in doc.parameters:
        for r in list(p.args[2:3]) + [p.get("element")]:
            if isinstance(r, Term) and r.head not in RUNNABLE_REPRS:
                raise InterpretError(f"{r.head} is not modelled")
    names = doc.parameter_names
    if isinstance(point, dict):
        missing = [n for n in names if n not in point]
        if missing:
            raise InterpretError(f"point is missing {missing}")
        env = {n: point[n] for n in names}
    else:
        values = list(point)
        if len(values) != len(names):
            raise InterpretError(f"point has {len(values)} values for {len(names)} parameters")
        env = dict(zip(names, values))
    machine = _Machine(calls or {})
    try:
        machine.block(doc.body, env)
    except _Return as r:
        return Value(r.value)
    except _NoValueSignal as nv:
        return NoValue(nv.cls, nv.detail)
    except _RefusalSignal as rf:
        return rf.refusal
    raise InterpretError("the body ended without a return")


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _NoValueSignal(Exception):
    def __init__(self, cls: str, detail: str = ""):
        self.cls, self.detail = cls, detail


class _RefusalSignal(Exception):
    def __init__(self, refusal: Refusal):
        self.refusal = refusal


@dataclass
class _Local:
    params: list
    value: Any


def _refusal(failure: Term) -> Refusal:
    kind = failure.head.rpartition("::")[2]
    type_name = failure.args[0].value if failure.args and isinstance(failure.args[0], Str) else ""
    message = failure.get("message")
    return Refusal(kind, type_name, message.value if isinstance(message, Str) else "")


#: loop iterations one interpretation may run, across all its loops;
#: a point needing more is one the interpreter does not run
MAX_ITERATIONS = 100_000


class _Machine:
    def __init__(self, calls: dict):
        self.calls = calls
        self.iterations = 0

    def _spend(self, count: int) -> None:
        self.iterations += count
        if self.iterations > MAX_ITERATIONS:
            raise InterpretError(f"the loops need more than {MAX_ITERATIONS} iterations")

    def block(self, stmts, env: dict) -> None:
        for st in stmts:
            self.statement(st, env)

    def statement(self, st: Term, env: dict) -> None:
        h, a = st.head, st.args
        if h == "statement::bind":
            env[a[0].id] = self.expr(a[1], env)
        elif h == "statement::bind_many":
            values = [self.expr(v, env) for v in a[1].items]
            for n, v in zip(a[0].items, values):
                env[n.id] = v
        elif h == "statement::update":
            env[a[0].id] = self.apply(a[1].head, [env[a[0].id], self.expr(a[2], env)])
        elif h == "statement::define":
            env[a[0].id] = _Local([p.id for p in a[1].items], a[2])
        elif h == "statement::branch":
            chosen = a[1] if _truth(self.expr(a[0], env)) else a[2]
            self.block(chosen.items, env)
        elif h == "statement::loop::range":
            start = _integral(self.expr(a[1], env), "start")
            stop = _integral(self.expr(a[2], env), "stop")
            steps = range(start, stop, a[3].value)
            self._spend(len(steps))
            for i in steps:
                env[a[0].id] = i
                self.block(a[4].items, env)
        elif h == "statement::loop::each":
            seq = _sequence(self.sequence(a[1], env))
            index = st.get("index")
            self._spend(max(0, len(seq) - a[2].value))
            for i in range(a[2].value, len(seq)):
                env[a[0].id] = seq[i]
                if index is not None:
                    env[index.id] = i
                self.block(a[3].items, env)
        elif h == "statement::require":
            if not _truth(self.expr(a[0], env)):
                raise _RefusalSignal(_refusal(a[1]))
        elif h == "statement::fail":
            raise _RefusalSignal(_refusal(a[0]))
        elif h == "statement::return":
            raise _Return(self.expr(a[0], env))
        elif h == "statement::evaluate":
            self.expr(a[0], env)
        else:
            raise InterpretError(f"unknown statement {h}")

    def sequence(self, node, env: dict):
        if isinstance(node, Name):
            return env[node.id]
        return self.expr(node, env)

    def apply(self, head: str, args: list):
        fn = IMPLEMENTATIONS.get(head)
        if fn is None:
            raise InterpretError(f"no implementation of {head}")
        args = [_number(x) for x in args]
        for x in args:
            if _is_a(x, float) and not math.isfinite(x):
                raise InterpretError(f"{head} of a non-finite operand")
        try:
            result = fn(*args)
        except ZeroDivisionError:
            raise _NoValueSignal(SINGULAR, head) from None
        except OverflowError:
            raise _NoValueSignal(OVERFLOW, head) from None
        except ValueError:
            raise _NoValueSignal(DOMAIN, head) from None
        except TypeError as e:
            raise InterpretError(f"{head}: {e}") from None
        if _is_a(result, float) and math.isinf(result):
            raise _NoValueSignal(OVERFLOW, head)
        if _is_a(result, float) and math.isnan(result):
            raise _NoValueSignal(DOMAIN, head)
        return result

    def expr(self, node, env: dict):
        if isinstance(node, Int):
            return node.value
        if isinstance(node, Real):
            return float(node.text)
        if isinstance(node, (Bool, Str)):
            return node.value
        if isinstance(node, Name):
            if node.id not in env:
                raise InterpretError(f"{node.id} is unbound")
            return env[node.id]
        if not isinstance(node, Term):
            raise InterpretError(f"not an expression: {node!r}")
        h, a = node.head, node.args
        if h in IMPLEMENTATIONS:
            return self.apply(h, [self.expr(x, env) for x in a])
        if h == "constant::pi":
            return math.pi
        if h == "constant::e":
            return math.e
        if h == "constant::infinity":
            return math.inf
        if h == "value::absent":
            return None
        if h == "value::field":
            value = env.get(a[0].id)
            for member in a[1:]:
                value = _field(value, member.id)
            return value
        if h == "value::index":
            seq = _sequence(self.sequence(a[0], env))
            i = _integral(self.expr(a[1], env), "index")
            if not -len(seq) <= i < len(seq):
                raise InterpretError(f"index {i} is outside a sequence of {len(seq)}")
            return seq[i]
        if h == "value::length":
            return len(_sequence(self.sequence(a[0], env)))
        if h == "value::tuple":
            return tuple(self.expr(x, env) for x in a)
        if h == "value::item":
            of = self.expr(a[0], env)
            if not _is_a(of, tuple):
                raise InterpretError("item of a non-tuple")
            try:
                return tuple.__getitem__(of, a[1].value)
            except IndexError:
                raise InterpretError(f"tuple item {a[1].value} of {tuple.__len__(of)}") from None
        if h == "value::conditional":
            return self.expr(a[1] if _truth(self.expr(a[0], env)) else a[2], env)
        if h.startswith("operator::comparison::"):
            return _compare(h.rpartition("::")[2], self.expr(a[0], env), self.expr(a[1], env))
        if h == "operator::logic::not":
            return not _truth(self.expr(a[0], env))
        if h == "operator::truth::ambiguous":
            raise InterpretError(f"the truth of {inline(a[0])} is ambiguous")
        if h in ("operator::logic::and", "operator::logic::or"):
            stop_on = h.endswith("::or")
            for operand in a:
                if _truth(self.expr(operand, env)) == stop_on:
                    return stop_on
            return not stop_on
        if h in ("operator::membership::in", "operator::membership::not_in"):
            item = self.expr(a[0], env)
            found = any(_compare("equal", item, self.expr(m, env)) for m in a[1].items)
            return found if h.endswith("::in") else not found
        if h == "call::local":
            local = env.get(a[0].id)
            if not isinstance(local, _Local):
                raise InterpretError(f"{a[0].id} is not a local function")
            inner = dict(env)
            inner.update(zip(local.params, [self.expr(x, env) for x in a[1:]]))
            return self.expr(local.value, inner)
        if h in ("call::function", "call::library"):
            key = a[0].value
            target = self.calls.get(key)
            if target is None:
                raise InterpretError(f"no callable resolves {key!r}")
            args = [self.expr(x, env) for x in a[1:]]
            pins = {k: self.expr(v, env) for k, v in node.named}
            try:
                return target(*args, **pins)
            except ZeroDivisionError:
                raise _NoValueSignal(SINGULAR, key) from None
            except OverflowError:
                raise _NoValueSignal(OVERFLOW, key) from None
            except Exception as e:
                raise _RefusalSignal(Refusal("raise", _type_name(e), str(e))) from None
        raise InterpretError(f"unknown expression {h}")


def _truth(v) -> bool:
    if _is_truth(v):
        return bool(_held(v))
    raise InterpretError(f"a boolean was expected, got {_type_name(v)}")


def _number(v):
    """`v`, a number, as a value of the built-in or numpy number type it
    is built on (`_exact_number`), so the operators applied to it are
    that type's own, never a subclass's."""
    if _is_a(v, bool) or not _is_a(v, int, float, complex):
        raise InterpretError(f"a number was expected, got {_type_name(v)}")
    return _exact_number(v)


_COMPLEX_PARTS = (complex.__dict__["real"], complex.__dict__["imag"])


def _exact_number(v):
    """`v` as a value of the number type its own value is stored by: an
    `int`, `float` or `complex`, numpy's scalar type, a `Fraction` of two
    `int`s or a `Decimal`, read through that type's own slots, so no
    method of a subclass of it answers.

    Raises:
        InterpretError: `v` is of a subclass of numpy's long double
            types, whose value no Python number holds, or a `Fraction`
            whose parts are not integers.
    """
    kind = type(v)
    if kind is int or kind is float or kind is complex:
        return v
    numpy = sys.modules.get("numpy")
    if numpy is not None and _is_a(v, numpy.generic):
        return _exact_numpy(v, kind, numpy)
    for c in _class_mro(kind):
        if c is int:
            return int.__index__(v)
        if c is float:
            return float.__float__(v)
        if c is complex:
            return complex(_COMPLEX_PARTS[0].__get__(v, complex),
                           _COMPLEX_PARTS[1].__get__(v, complex))
        if c is Fraction:
            parts = [_FRACTION_PARTS[i].__get__(v, Fraction) for i in (0, 1)]
            if kind is Fraction and type(parts[0]) is int and type(parts[1]) is int:
                return v
            if not all(_is_a(n, int) and not _is_a(n, bool) for n in parts):
                raise InterpretError("a Fraction whose parts are not integers is not compared")
            return Fraction(int.__index__(parts[0]), int.__index__(parts[1]))
        if c is Decimal:
            return v if kind is Decimal else Decimal(v)
    return v


_FRACTION_PARTS = (Fraction.__dict__["_numerator"], Fraction.__dict__["_denominator"])


def _exact_numpy(v, kind: type, numpy):
    """The numpy scalar `v` as a value of the numpy scalar type it is
    built on."""
    base = next((c for c in _class_mro(kind) if c is not object and id(c) in _numpy_types(numpy)),
                None)
    if base is None or kind is base:
        return v
    if base is numpy.longdouble or base is numpy.clongdouble:
        raise InterpretError(f"a subclass of numpy's {_TYPE_NAME.__get__(base, type)} "
                             "is not compared")
    if base is numpy.float64:
        return base(float.__float__(v))
    if base is numpy.complex128:
        return base(complex(_COMPLEX_PARTS[0].__get__(v, complex),
                            _COMPLEX_PARTS[1].__get__(v, complex)))
    return base(numpy.generic.item(v))


_numpy_type_ids: dict = {}


def _numpy_types(numpy) -> frozenset:
    """The `id`s of numpy's own scalar types."""
    found = _numpy_type_ids.get("ids")
    if found is None:
        found = frozenset(id(k) for k in numpy.sctypeDict.values())
        _numpy_type_ids["ids"] = found
    return found


def _is_number_value(v) -> bool:
    """Whether `v` is a number other than a truth value: of a type built
    on `int`, `float`, `complex`, `Fraction`, `Decimal` or numpy's
    number types."""
    if _is_a(v, bool):
        return False
    if _is_a(v, int, float, complex, Fraction, Decimal):
        return True
    numpy = sys.modules.get("numpy")
    return numpy is not None and _is_a(v, numpy.number)


def _integral(v, what: str) -> int:
    if _is_a(v, bool):
        raise InterpretError(f"{what} must be an integer")
    if _is_a(v, int):
        return int.__index__(v)
    if _is_a(v, float) and float.is_integer(v):
        return int(float.__float__(v))
    raise InterpretError(f"{what} must be an integer, got {v!r}")


def _sequence(v):
    base = _slot_base(v)
    if base is list or base is tuple:
        return v if type(v) is base else list(base.__iter__(v))
    try:
        return list(v)
    except TypeError:
        raise InterpretError(f"a sequence was expected, got {_type_name(v)}") from None


def _field(value, name: str):
    if _is_a(value, dict):
        if dict.__contains__(value, name):
            return dict.__getitem__(value, name)
    elif hasattr(value, name):
        return getattr(value, name)
    raise InterpretError(f"no field {name!r}")


_TYPE_DICT = type.__dict__["__dict__"]
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_NAME = type.__dict__["__name__"]
_TYPE_MODULE = type.__dict__["__module__"]
_TYPE_QUALNAME = type.__dict__["__qualname__"]
_MODULE_DICT = types.ModuleType.__dict__["__dict__"]
_NAMESPACE_DICT = types.SimpleNamespace.__dict__["__dict__"]
_USER_STRING_DICT = UserString.__dict__["__dict__"]


_BUILT_IN_KINDS = frozenset(id(k) for k in (
    int, float, complex, str, bytes, bool, type(None), tuple, list, dict, set, frozenset))
"""The `id`s of built-in types whose namespace and order no one can
change: none defines `__class__` or a `__getattribute__` of Python's,
nor carries dataclass fields."""


def _class_dict(c: type):
    """`c`'s own namespace, read through `type`'s descriptor, so a
    metaclass cannot answer for it."""
    return _TYPE_DICT.__get__(c, type(c))


def _class_mro(c: type) -> tuple:
    """`c`'s method resolution order as Python uses it, read through
    `type`'s descriptor."""
    return _TYPE_MRO.__get__(c, type(c))


def _type_name(v) -> str:
    """The name of `v`'s type, read through `type`'s descriptor."""
    kind = type(v)
    return _TYPE_NAME.__get__(kind, type(kind))


def _is_a(v, *kinds: type) -> bool:
    """Whether `v`'s type is one of `kinds` or inherits from one, read
    from its method resolution order by identity, so neither `v`'s
    `__class__` nor any class's metaclass is asked."""
    for c in _class_mro(type(v)):
        for kind in kinds:
            if c is kind:
                return True
    return False


_SLOT_BASES = (OrderedDict, dict, list, tuple, set, frozenset, deque, array.array)
"""Built-in collection types whose own length, iteration and item
reading are called on a value of a type that inherits from one, so a
subclass's overrides do not answer for what the value holds."""


def _slot_base(v) -> type | None:
    """The first of `_SLOT_BASES` in `v`'s method resolution order, or
    None."""
    kind = type(v)
    exact = _EXACT_BASES.get(id(kind))
    if exact is not None:
        return exact[0]
    for c in _class_mro(kind):
        for base in _SLOT_BASES:
            if c is base:
                return base
    return None


_EXACT_BASES = {id(k): (b,) for k, b in (
    (int, None), (float, None), (complex, None), (str, None), (bytes, None), (bool, None),
    (type(None), None), (dict, dict), (list, list), (tuple, tuple), (set, set),
    (frozenset, frozenset))}
"""For built-in types no one can change, by their `id`, the one-item
tuple of the `_SLOT_BASES` member they are (None for a scalar)."""


def _is_array(v) -> bool:
    """Whether `v` is a numpy array; numpy is not imported for this."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and _is_a(v, numpy.ndarray)


def _held(v):
    """The value a numpy array of no axes holds, read as that value
    (`array(True)` is numpy's `True`), through any such arrays nested
    in one another; any other value as it is.

    Raises:
        InterpretError: `v` is a numpy masked array, masked or not, or
            an array of no axes that holds itself.
    """
    if not _is_array(v):
        return v
    ndarray = sys.modules["numpy"].ndarray
    ndim, read = _class_dict(ndarray)["ndim"], _class_dict(ndarray)["__getitem__"]
    masked = sys.modules.get("numpy.ma")
    seen = set()
    while _is_array(v) and ndim.__get__(v, ndarray) == 0:
        if masked is not None and _is_a(v, masked.MaskedArray):
            raise InterpretError("a numpy masked array is not compared, masked or not")
        if id(v) in seen:
            raise InterpretError("a numpy array of no axes that holds itself is not compared")
        seen.add(id(v))
        v = read(v, ())
    if masked is not None and _is_a(v, masked.MaskedArray):
        raise InterpretError("a numpy masked array is not compared, masked or not")
    return v


def _is_structured(v) -> bool:
    """Whether `v` is a numpy structured scalar: an `np.void` with named
    fields."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and _is_a(v, numpy.void) and _void_dtype(v).names is not None


def _void_dtype(v):
    """The dtype of the numpy void scalar `v`, by numpy's own descriptor."""
    void = sys.modules["numpy"].void
    return _class_dict(void)["dtype"].__get__(v, void)


def _is_truth(v) -> bool:
    """Whether `v` is a truth value: of type `bool` or numpy's `bool_`,
    alone or in a numpy array of no axes, or sympy's `S.true` or
    `S.false` itself; neither library's is a subclass of `bool`, nor a
    number. The type is read with `type`, so a value's `__class__` does
    not answer."""
    v = _held(v)
    kind = type(v)
    if kind is bool:
        return True
    numpy = sys.modules.get("numpy")
    if numpy is not None and kind is numpy.bool_:
        return True
    boolalg = sys.modules.get("sympy.logic.boolalg")
    return boolalg is not None and (v is boolalg.true or v is boolalg.false)


def _collection_kind(v) -> str | None:
    """The JSON kind of a collection: `record` for a mapping, `set` for
    a set, `list` for a mutable sequence and `tuple` for any other
    sequence; a typed `array.array` is a kind of its own. Text and
    bytes, and any value that is not a collection, have None. A value of
    a type inheriting from one of `_SLOT_BASES` has that base's kind; a
    value of one of the types `_ABC_KINDS` lists, by exact type, the
    kind it lists.

    Raises:
        InterpretError: `v` inherits from one of `_SLOT_BASES` and its
            class defines an equality of its own, or it is a mapping,
            set or sequence only by `collections.abc`, as a class that
            inherits one of its classes or is registered with one.
    """
    exact = _EXACT_BASES.get(id(type(v)))
    if exact is not None:
        return None if exact[0] is None else _BASE_KINDS[exact[0]]
    if _is_a(v, str, bytes, bytearray, memoryview, UserString):
        return None
    base = _slot_base(v)
    if base is not None:
        if id(_equality_owner(v)) not in _COLLECTION_OWNERS:
            raise InterpretError(f"the {_type_name(v)} class defines its own equality, "
                                 "which is not read kind first")
        return _BASE_KINDS[base]
    listed = _abc_kinds().get(id(type(v)))
    if listed is not None:
        return listed
    if isinstance(v, (Mapping, AbstractSet, Sequence)):
        raise InterpretError(f"the {_type_name(v)} is a collection only by collections.abc, "
                             "which is not compared")
    return None


_COLLECTION_OWNERS = frozenset(id(k) for k in (
    dict, OrderedDict, Counter, list, tuple, set, frozenset, deque, array.array))
"""The `id`s of the classes whose equality a collection built on one of
`_SLOT_BASES` may keep and still be read by the items it holds."""


_abc_kind_table: dict = {}


def _abc_kinds() -> dict:
    """The collections read by exact type, which only `collections.abc`
    knows as mappings, sets or sequences, by the `id` of their type:
    `mappingproxy`, `UserDict` and `ChainMap` are records, `range` a
    tuple, `UserList` a list, and the key and item views of a `dict` or
    an `OrderedDict` sets."""
    if not _abc_kind_table:
        from collections import ChainMap, UserDict, UserList
        empty: dict = {}
        ordered: OrderedDict = OrderedDict()
        for kind, name in ((types.MappingProxyType, "record"), (range, "tuple"),
                           (type(empty.keys()), "set"), (type(empty.items()), "set"),
                           (type(ordered.keys()), "set"), (type(ordered.items()), "set"),
                           (UserDict, "record"), (UserList, "list"), (ChainMap, "record")):
            _abc_kind_table[id(kind)] = name
    return _abc_kind_table


_SCALAR_KEYS = frozenset(id(k) for k in (int, float, complex, str, bytes, bool, type(None)))
"""The `id`s of the types whose hash and equality the interpreter lets
Python's own lookup run, to find a key's partner."""


def _contents(v, kind: str) -> tuple:
    """What the collection `v` holds, read without running any method of
    its own, as its count beside its items: a record's `(key, value)`
    pairs and a set's members as lists, a sequence's items as an
    iterator, so a sequence is not read before its count is known. A
    value on one of `_SLOT_BASES` is read through that base's own slots,
    a `range` by its start, stop and step, a `mappingproxy` through the
    `dict` it shows, `UserDict`, `UserList` and `ChainMap` through the
    `.data` or `.maps` their own namespace holds.

    Raises:
        InterpretError: a `mappingproxy` shows a mapping that is not a
            `dict` or an `OrderedDict`, a `UserDict` or `UserList` holds
            other than a `dict` or a `list`, or a `ChainMap` holds other
            than a list of `dict`s with keys of `_SCALAR_KEYS`, or
            merges a truth value's key with a number's.
    """
    base = _slot_base(v)
    if base is not None:
        if kind == "record":
            items = list(base.items(v))
            return len(items), items
        if kind == "set":
            members = list(base.__iter__(v))
            return len(members), members
        return base.__len__(v), base.__iter__(v)
    kind_of = type(v)
    if kind_of is range:
        return _range_size(v), range.__iter__(v)
    if kind_of is types.MappingProxyType:
        shown = [m for m in gc.get_referents(v) if type(m) is dict or type(m) is OrderedDict]
        if len(shown) != 1:
            raise InterpretError("a mappingproxy showing a mapping that is not a dict "
                                 "is not compared")
        items = list(type(shown[0]).items(shown[0]))
        return len(items), items
    from collections import ChainMap, UserDict, UserList
    if kind_of is UserDict or kind_of is UserList or kind_of is ChainMap:
        own = _class_dict(kind_of)["__dict__"].__get__(v, kind_of)
        if kind_of is ChainMap:
            items = _merged(own.get("maps"))
            return len(items), items
        data = own.get("data")
        if kind_of is UserDict and type(data) is dict:
            items = list(dict.items(data))
            return len(items), items
        if kind_of is UserList and type(data) is list:
            return list.__len__(data), list.__iter__(data)
        raise InterpretError(f"a {_type_name(v)} holding other than a "
                             f"{'dict' if kind_of is UserDict else 'list'} is not compared")
    members = list(kind_of.__iter__(v))
    return len(members), members


_RANGE_PARTS = (range.__dict__["start"], range.__dict__["stop"], range.__dict__["step"])


def _range_size(v: range) -> int:
    """The count of `v`'s items, from its start, stop and step, however
    large."""
    start, stop, step = (part.__get__(v, range) for part in _RANGE_PARTS)
    if step > 0:
        return max(0, (stop - start + step - 1) // step)
    return max(0, (start - stop - step - 1) // -step)


def _merged(maps) -> list:
    """The `(key, value)` pairs a `ChainMap` over `maps` shows: each key
    with its value from the first map holding it."""
    if type(maps) is not list or not all(type(m) is dict for m in maps):
        raise InterpretError("a ChainMap holding other than a list of dicts is not compared")
    keys: dict = {}
    values: dict = {}
    for m in reversed(maps):
        for key, value in dict.items(m):
            if id(type(key)) not in _SCALAR_KEYS:
                raise InterpretError("a ChainMap with a key of a type other than a number, "
                                     "text, bytes, a truth value or None is not compared")
            if key in keys and (type(keys[key]) is bool) != (type(key) is bool):
                raise InterpretError("a ChainMap that merges a truth value's key with a "
                                     "number's is not compared")
            keys.setdefault(key, key)
            values[key] = value
    return [(keys[key], values[key]) for key in keys]


_BASE_KINDS = {OrderedDict: "record", dict: "record", list: "list", tuple: "tuple",
               set: "set", frozenset: "set", deque: "list", array.array: "array"}
"""The JSON kind of each of `_SLOT_BASES`."""


_PLAIN_EQUALITY = (
    ("builtins", ("str", "bytes", "bytearray", "int", "float", "complex")),
    ("types", ("NoneType",)),
    ("fractions", ("Fraction",)),
    ("decimal", ("Decimal",)),
    ("datetime", ("date", "datetime", "time", "timedelta", "timezone")),
    ("uuid", ("UUID",)),
    ("pathlib", ("PurePath",)),
    ("ipaddress", ("IPv4Address", "IPv6Address", "IPv4Network", "IPv6Network",
                   "IPv4Interface", "IPv6Interface")),
    ("collections", ("UserString",)),
    ("pandas", ("Timestamp", "Timedelta", "Period")),
)
"""The scalar types, each named by its module and its name there, whose
own equality the interpreter runs as it is: text and bytes, Python's
numbers, `None`, dates and times, UUIDs, pure paths, IP addresses,
networks and interfaces, `UserString` holding its text as
`_holds_text` reads it, and pandas' timestamps, time deltas and
periods. None of them holds items of a caller's choosing. A value
compares by one of these equalities when its type's equality is the
very one a listed type has, as for a subclass that adds attributes of
its own and keeps the equality, which reads none of them. Beside these,
numpy's scalar types other than its truth values and structured scalars
compare by numpy's equality, and sympy's expressions and logical values
that are not matrices by sympy's, where the value and every node of its
argument tree pass `_is_sympy_tree`. Numbers of a subclass, or a
`Fraction` or `Decimal` built on one, are compared by the value their
built-in or numpy type holds (`_exact_number`). A type is looked up only once its module is loaded, so no library is
imported for this."""


_plain_owners_by_module: dict = {}


def _plain_owners(module_name: str, names: tuple) -> dict:
    """The classes owning the equality of the types `names` of the
    module `module_name`, by their `id`, or none while that module is
    not loaded. Membership is by identity, so no class's own hash or
    equality runs to test it."""
    owners = _plain_owners_by_module.get(module_name)
    if owners is None:
        module = sys.modules.get(module_name)
        if module is None:
            return {}
        owners = {id(c): c for c in (_type_equality_owner(getattr(module, n)) for n in names)}
        _plain_owners_by_module[module_name] = owners
    return owners


def _numpy_scalar_owners(numpy) -> dict:
    """The classes owning the equality of numpy's scalar types, its truth
    values, structured scalars and object scalars apart, by their `id`."""
    owners = _plain_owners_by_module.get("numpy scalars")
    if owners is None:
        apart = {id(numpy.bool_), id(numpy.void), id(numpy.object_)}
        owners = {id(c): c for c in (_type_equality_owner(k) for k in numpy.sctypeDict.values()
                                     if id(k) not in apart)}
        _plain_owners_by_module["numpy scalars"] = owners
    return owners


def _plain_form(v, owner: type) -> str:
    """`plain` when `v`'s equality, owned by `owner`, is one the
    interpreter runs as it is (see `_PLAIN_EQUALITY`); `holding` when it
    is of such a kind but holds a value that equality would compare and
    the interpreter does not, a `UserString` that does not hold its text
    as `_holds_text` reads it, or a sympy value with an argument that
    `_is_sympy_tree` does not accept; `own` for any other, a sympy value
    whose own type `_is_sympy_kind` does not accept included."""
    if any(id(owner) in _plain_owners(m, names) for m, names in _PLAIN_EQUALITY):
        if _is_a(v, UserString) and not _holds_text(v):
            return "holding"
        return "plain"
    numpy = sys.modules.get("numpy")
    if numpy is not None and _is_a(v, numpy.generic) \
            and id(owner) in _numpy_scalar_owners(numpy):
        return "plain"
    sympy = sys.modules.get("sympy")
    if sympy is None or not _is_a(v, sympy.Expr, sympy.logic.boolalg.Boolean) \
            or _is_a(v, sympy.MatrixBase, sympy.MatrixExpr) \
            or not _is_sympy_kind(type(v)):
        return "own"
    return "plain" if _is_sympy_tree(v, sympy) else "holding"


def _holds_text(v) -> bool:
    """Whether the `UserString` `v` holds, in its own namespace, a
    `.data` of type `str`, with no class it inherits from defining
    `data`, so the `.data` its equality reads is that text."""
    if any("data" in _class_dict(c) for c in _class_mro(type(v))):
        return False
    return type(_USER_STRING_DICT.__get__(v, UserString).get("data")) is str


_SYMPY_EQUALITY_NAMES = frozenset({
    "__eq__", "__ne__", "__hash__", "_hashable_content", "args", "_args", "is_Number",
    "__class__", "__getattribute__", "_do_eq_sympify", "_mhash", "class_key"})
"""The names whose definition below sympy's own classes can change what
sympy's equality answers: the equality and hash themselves, the content
and arguments `Basic.__eq__` compares, the `is_Number` test that lets
two numbers of different types be compared, `_do_eq_sympify` for a
value that is not sympy's, the cached hash, `class_key`, which the
equality of undefined functions' classes compares, and the class and
attribute lookup that answer for an instance."""

_SYMPY_EQUALITY_METHODS = ("__eq__", "__ne__", "__hash__", "_hashable_content",
                           "_do_eq_sympify")
"""The methods whose code `_harvested_names` reads the attribute names
from."""

_METACLASS_EQUALITY_NAMES = frozenset({"__eq__", "__ne__", "__hash__", "__getattribute__"})
"""The names whose definition on a metaclass changes `type(a) != type(b)`
in `Basic.__eq__`, or how a class's attributes are looked up."""

_BOOKKEEPING = frozenset({"__module__", "__qualname__", "__doc__", "__dict__", "__weakref__",
                          "__slots__", "__firstlineno__", "__static_attributes__",
                          "__annotations__", "__orig_bases__", "__parameters__"})
"""The names Python writes into a class's namespace for its own record
of the class, which no equality reads."""

_sympy_shapes: dict = {}
"""Per sympy type, by its `id`, the shape `_sympy_shape` read of it,
beside a weak reference to the type, which drops the entry when the
type goes. A shape is kept only when every class it reads as not
sympy's is named in a module outside sympy, so no reading that hung on
which sympy modules were loaded is kept."""


def _is_sympy_kind(kind: type) -> bool:
    """Whether sympy's equality, run on values of `kind`, answers only
    what sympy's own classes define: each class in `kind`'s method
    resolution order that is not sympy's (`_found_in_sympy`) defines
    none of the names `_sympy_shape` collects, nor, below a sympy
    number or a sympy class whose equality code `_equality_reach` does
    not find bounded, anything beyond `_BOOKKEEPING`; each class of
    `kind`'s
    metaclass that is not sympy's defines none of
    `_METACLASS_EQUALITY_NAMES`; and an undefined function's class holds
    flags and `_kwargs` of `True`, `False` or None only. A class that
    fails to read does not answer so."""
    try:
        return _read_sympy_kind(kind)
    except Exception:
        return False


def _read_sympy_kind(kind: type) -> bool:
    """`_is_sympy_kind`, raising whatever reading the class raises."""
    kept = _sympy_shapes.get(id(kind))
    if kept is None or kept[0]() is not kind:
        shape, lasting = _sympy_shape(kind)
        if lasting:
            key = id(kind)
            _sympy_shapes[key] = (
                weakref.ref(kind, lambda _, key=key: _sympy_shapes.pop(key, None)), shape)
    else:
        shape = kept[1]
    users, metas, names, numeric = shape[:4]
    if users and not numeric:
        numeric = not _equality_reach(shape[5])[1]
    function = sys.modules.get("sympy.core.function")
    for c in users:
        for key, value in _class_dict(c).items():
            if type(key) is not str or key in names or (numeric and key not in _BOOKKEEPING):
                return False
            if function is not None and type(c) is function.UndefinedFunction \
                    and not _function_entry_ok(key, value):
                return False
    for m in metas:
        if any(type(key) is not str or key in _METACLASS_EQUALITY_NAMES
               for key in _class_dict(m)):
            return False
    return True


def _function_entry_ok(key: str, value) -> bool:
    """Whether an entry of an undefined function's class leaves its
    equality as sympy wrote it: an `is_` flag of `True`, `False` or
    None, and `_kwargs` mapping text to such flags, which the equality
    of the classes compares."""
    if key.startswith("is_"):
        return value is None or type(value) is bool
    if key == "_kwargs":
        return type(value) is dict and all(
            type(k) is str and (f is None or type(f) is bool) for k, f in value.items())
    return True


def _sympy_shape(kind: type) -> tuple:
    """The reading of `kind` that `_is_sympy_kind` checks the
    namespaces against: the classes of its method resolution order that
    are not sympy's, those of its metaclass that are neither sympy's nor
    `type`, the names those classes may not define, whether a sympy
    number is among its classes, and the descriptor of its instances'
    own namespace, or None; beside whether the reading may be kept."""
    numbers = sys.modules.get("sympy.core.numbers")
    ours, users, lasting = [], [], True
    for c in _class_mro(kind):
        if c is object:
            continue
        if _found_in_sympy(c):
            ours.append(c)
        else:
            users.append(c)
            module = _TYPE_MODULE.__get__(c, type(c))
            lasting = lasting and not (type(module) is str and module.partition(".")[0] == "sympy")
    metas = []
    for m in _class_mro(type(kind)):
        if m is type or m is object or _found_in_sympy(m):
            continue
        metas.append(m)
    numeric = numbers is not None and any(
        c is numbers.Number or c is numbers.NumberSymbol for c in ours)
    names = _SYMPY_EQUALITY_NAMES | _other_side_names() | _harvested_names(tuple(ours))
    holder = None
    for c in _class_mro(kind):
        found = _class_dict(c).get("__dict__")
        if found is not None:
            holder = found
            break
    return (tuple(users), tuple(metas), names, numeric, holder, tuple(ours)), lasting


def _code_names(fn) -> set:
    """The names `fn`'s code reads that are neither builtins, nor its
    module's globals, nor sympy's assumption properties
    (`is_<assumption>`), which sympy derives from the facts and
    `_eval_is_<assumption>` methods a class declares; `fn` is read
    through `classmethod`, `staticmethod` and `property`."""
    if type(fn) is classmethod or type(fn) is staticmethod:
        fn = fn.__func__
    if type(fn) is property:
        fn = fn.fget
    if type(fn) is not types.FunctionType:
        return set()
    facts = _assumption_properties()
    out = set()
    for name in fn.__code__.co_names:
        if name not in _BUILTIN_NAMES and name not in fn.__globals__ and name not in facts:
            out.add(name)
    return out


def _assumption_properties() -> frozenset:
    """The `is_<assumption>` property names of sympy's assumptions."""
    assumptions = sys.modules.get("sympy.core.assumptions")
    defined = getattr(assumptions, "_assume_defined", ()) if assumptions is not None else ()
    return frozenset("is_" + name for name in defined)


_BUILTIN_NAMES = frozenset(vars(builtins))

_harvests: dict = {}


def _harvested_names(ours: tuple) -> frozenset:
    """The attribute names the equality methods of the sympy classes
    `ours` read, and, through those of them that are methods or
    properties of the same classes, the names those read in turn, until
    no new name is read."""
    key = tuple(id(c) for c in ours)
    found = _harvests.get(key)
    if found is not None and all(a is b for a, b in zip(found[0], ours)):
        return found[1]
    names: set = set()
    frontier = set()
    for c in ours:
        own = _class_dict(c)
        for method in _SYMPY_EQUALITY_METHODS:
            if method in own:
                frontier |= _code_names(own[method])
    while frontier:
        names |= frontier
        following = set()
        for name in frontier:
            for c in ours:
                attribute = _class_dict(c).get(name)
                if attribute is not None:
                    following |= _code_names(attribute)
        frontier = following - names
    result = frozenset(names)
    _harvests[key] = (ours, result)
    return result


_other_names: list = []


def _other_side_names() -> frozenset:
    """The names the equality of sympy's numbers reads from the value it
    is compared with, which a class that is not a number may still be
    asked for."""
    if _other_names:
        return _other_names[0]
    numbers = sys.modules.get("sympy.core.numbers")
    basic = sys.modules.get("sympy.core.basic")
    if numbers is None or basic is None:
        return frozenset()
    names: set = set()
    for c in [basic.Basic] + [v for v in _MODULE_DICT.__get__(numbers, types.ModuleType).values()
                              if _is_a(v, type)]:
        own = _class_dict(c)
        for method in ("__eq__", "__ne__"):
            if method in own:
                names |= _code_names(own[method])
    _other_names.append(frozenset(names))
    return _other_names[0]


def _found_in_sympy(c: type) -> bool:
    """Whether `c` is the very object found under its qualified name in
    the sympy module its `__module__` names, both read as plain text."""
    module = _TYPE_MODULE.__get__(c, type(c))
    qualname = _TYPE_QUALNAME.__get__(c, type(c))
    if type(module) is not str or type(qualname) is not str \
            or module.partition(".")[0] != "sympy":
        return False
    found = sys.modules.get(module)
    for part in qualname.split("."):
        if type(found) is types.ModuleType:
            found = _MODULE_DICT.__get__(found, types.ModuleType).get(part)
        elif found is not None and _is_a(found, type):
            found = _class_dict(found).get(part)
        else:
            return False
    return found is c


def _holds_no_equality_names(node, kind: type, dispatched: frozenset = frozenset(),
                             open_ended: bool = False) -> bool:
    """Whether `node`'s own namespace, where its type gives it one,
    holds none of the names its classes are read for, read through the
    namespace's own descriptor: such an entry would answer in place of
    its class. For a type with a class of a caller's those are the names
    `_sympy_shape` collects for it, for a type all sympy's own
    `_SYMPY_EQUALITY_NAMES` and the names sympy's numbers read from the
    value they are compared with, and for either `dispatched`, the names
    sympy's code would ask of it beneath the parent it is read under.
    With `open_ended`, beneath a parent whose equality code is not
    bounded, no entry may stand in for a method or property any of its
    classes defines. Any other entry is the value's own data, which
    sympy's equality reads as it is."""
    shape = _shape_of(kind)
    holder = shape[4]
    if holder is None:
        return True
    if type(holder) is not types.GetSetDescriptorType:
        return False
    own = holder.__get__(node, kind)
    if not own:
        return True
    names = (shape[2] if shape[0] else (_SYMPY_EQUALITY_NAMES | _other_side_names())) | dispatched
    if any(type(key) is not str or key in names for key in own):
        return False
    if open_ended:
        for c in _class_mro(kind):
            space = _class_dict(c)
            for key in own:
                found = space.get(key)
                if found is not None and (_unwrapped(found) is not None or callable(found)):
                    return False
    return True


def _shape_of(kind: type) -> tuple:
    """The shape `_sympy_shape` reads of `kind`, the kept one where there
    is one."""
    kept = _sympy_shapes.get(id(kind))
    return kept[1] if kept is not None and kept[0]() is kind else _sympy_shape(kind)[0]


def _unwrapped(attribute):
    """The function behind a method, class method, static method or
    property, or None."""
    if type(attribute) is classmethod or type(attribute) is staticmethod:
        attribute = attribute.__func__
    if type(attribute) is property:
        attribute = attribute.fget
    return attribute if type(attribute) is types.FunctionType else None


def _codes(code):
    """`code` and the code objects nested in it, lambdas and
    comprehensions included."""
    yield code
    for const in code.co_consts:
        if type(const) is types.CodeType:
            yield from _codes(const)


def _follow(ours: tuple, functions: list, start: frozenset) -> tuple:
    """The attribute names `functions` and the names `start` lead to
    through the attributes of the sympy classes `ours`, followed until
    no new name is read, beside whether all that code is bounded: it
    calls no callable it finds among its module's globals, no builtin of
    `_BY_NAME`, and asks no assumption (`is_<assumption>`), any of which
    can ask a value for anything."""
    facts = _assumption_properties()
    names: set = set()
    bounded = True
    done: set = set(_basic_equality_ids())
    stack = list(functions)
    pending = list(start)
    while pending or stack:
        while pending:
            name = pending.pop()
            if name in names:
                continue
            names.add(name)
            if name in facts:
                bounded = False
            for c in ours:
                attribute = _class_dict(c).get(name)
                if attribute is not None:
                    stack.append(attribute)
        if not stack:
            continue
        fn = _unwrapped(stack.pop())
        if fn is None or id(fn) in done:
            continue
        done.add(id(fn))
        for code in _codes(fn.__code__):
            for name in code.co_names:
                if name in _BUILTIN_NAMES:
                    bounded = bounded and name not in _BY_NAME
                    continue
                if name in fn.__globals__:
                    if callable(fn.__globals__[name]):
                        bounded = False
                    continue
                pending.append(name)
    return frozenset(names - _SYMPY_EQUALITY_NAMES), bounded


def _basic_equality_ids() -> frozenset:
    """The `id`s of `Basic`'s own five equality methods, which ask the
    values they compare only for `_SYMPY_EQUALITY_NAMES`: reached by
    name from other code, they are not read again."""
    basic = sys.modules["sympy.core.basic"].Basic
    own = _class_dict(basic)
    return frozenset(id(_unwrapped(own[m])) for m in _SYMPY_EQUALITY_METHODS if m in own)


_BY_NAME = frozenset({"getattr", "setattr", "delattr", "hasattr", "vars", "eval", "exec",
                      "__import__", "globals", "locals"})
"""The builtins that read or run what a name held in a value says, so
code calling one asks for names no reading of the code can list."""

_reaches: dict = {}


def _equality_reach(ours: tuple) -> tuple:
    """What the equality code of the sympy classes `ours` asks beyond
    `_SYMPY_EQUALITY_NAMES`, `Basic`'s own five equality methods apart,
    which ask an argument only for those: `_follow`'s names and whether
    the code is bounded. Those names may be asked of any value beneath
    a value of a type with these classes."""
    basic = sys.modules["sympy.core.basic"].Basic
    methods = tuple((c, m, own[m]) for c in ours if c is not basic
                    for own in (_class_dict(c),) for m in _SYMPY_EQUALITY_METHODS if m in own)
    key = tuple(id(c) for c in ours)
    found = _reaches.get(key)
    if found is not None and len(found[0]) == len(ours) \
            and all(a is b for a, b in zip(found[0], ours)) and len(found[1]) == len(methods) \
            and all(a[2] is b[2] for a, b in zip(found[1], methods)):
        return found[2]
    functions = [attribute for c, m, attribute in methods if not _is_audited(c, m, attribute)]
    reach = _follow(ours, functions, frozenset())
    _reaches[key] = (ours, methods, reach)
    return reach


_AUDITED_EQUALITY = {
    ("sympy.core.containers", "Tuple", "__eq__"): {
        "3.10": "5924cc58a79361cb68347c9d4b587d4ecef642e5b850cc1a43d7f1ffee113f49",
        "3.11": "5858c806a651161c0812d08fa241104f3efc8138367293ad0245030bdbaa94a6",
        "3.12": "e2ef8be0b8372d322f4b96ebcdaec6fdef6f2d87db828d4e7f86cde190e0b2f5",
        "3.13": "fb330e473081e166e9af5a266f83dcaccd3a61ac274df5d83ac550af6fa82cb6",
        "3.14": "c83c5f5642436dd1a40531944d1066a2e344a12df209fcbd22089b559148308a"},
    ("sympy.core.containers", "Tuple", "__ne__"): {
        "3.10": "7ba540e67d16fdb58c25ce348ceb28bc6e8098d8b3f82bd4c58540dd2409d4cc",
        "3.11": "218d35c103e264cab2cedfce76f7160f7d558bd36ac9802fff434b66e116fe52",
        "3.12": "bcb6e1dd7258ee188b22790cc22f4fbb7bc57206b5541f238b748a4470669da9",
        "3.13": "db0b2d5a43416c2c14eb72b0e0a487caa31c8a5870b031e89493ab262effda01",
        "3.14": "890fbded040e999849b38257b3840ea96df576f0f0c24563f5d3ccf9304ec8af"},
    ("sympy.core.containers", "Tuple", "__hash__"): {
        "3.10": "aa1a6ed724d571d12b3064e7f33398d3437bac8ef7c275f5f4b67cc2fe38af8c",
        "3.11": "670e4a53365b998a1403a4e5067c835755590a6347ff5671908f1c7b63a1604e",
        "3.12": "80201e2e2bd7a70b3f4fea7114c075002bbcbaf5d91459d4ce75bad5b177e5dd",
        "3.13": "7c803acdcb242712dc2e7ad6c94a69b37c22d4da95725f4bd7af110ad9aca1b1",
        "3.14": "278c6cd305c2c9458d34d71506aa7244ada890ee28a30d3924b927769e5417d2"},
}
"""The equality methods of sympy 1.13.3 read by hand and found to ask
the values beneath them for nothing beyond `_SYMPY_EQUALITY_NAMES`,
each by its module, class and name, beside the digest
(`_code_digest`) of its code under each Python version it was read
under. `Tuple.__eq__` and `Tuple.__ne__` compare `self.args` with the
other value, by `Basic`'s own `__eq__` and `__ne__` through `super()`
when it is a sympy value and by the tuple's own comparison when it is
not, `Basic` being read only by `isinstance`; `Tuple.__hash__` hashes
`self.args`. A method whose digest is not listed for the running
Python is read from its code as any other."""


def _is_audited(c: type, method: str, attribute) -> bool:
    """Whether `attribute`, found under `method` in sympy's own class
    `c`, is a method `_AUDITED_EQUALITY` lists for `c`, with the listed
    code under the running Python, and, where it reads `__class__`
    through `super()`, the very class it is found in."""
    fn = _unwrapped(attribute)
    if fn is None or fn is not attribute or not _found_in_sympy(c):
        return False
    module = _TYPE_MODULE.__get__(c, type(c))
    qualname = _TYPE_QUALNAME.__get__(c, type(c))
    digests = _AUDITED_EQUALITY.get((module, qualname, method))
    if digests is None:
        return False
    expected = digests.get("%d.%d" % sys.version_info[:2])
    code = fn.__code__
    if expected is None or code.co_freevars not in ((), ("__class__",)):
        return False
    if code.co_freevars and (fn.__closure__ is None
                             or fn.__closure__[0].cell_contents is not c):
        return False
    return _code_digest(code) == expected


def _code_digest(code) -> str:
    """A digest of `code`: its instructions, names, variables, argument
    counts, flags and constants, the code nested in it digested the
    same way."""
    made = hashlib.sha256()

    def feed(part) -> None:
        made.update(part.co_code)
        made.update(repr((part.co_names, part.co_varnames, part.co_freevars, part.co_cellvars,
                          part.co_argcount, part.co_posonlyargcount, part.co_kwonlyargcount,
                          part.co_flags)).encode())
        for const in part.co_consts:
            if type(const) is types.CodeType:
                made.update(b"code")
                feed(const)
            else:
                made.update(repr(const).encode())

    feed(code)
    return made.hexdigest()


def _is_sympy_tree(v, sympy) -> bool:
    """Whether every node of `v`'s argument tree, `v` included, is a
    sympy value of a type `_is_sympy_kind` accepts, holding in its own
    namespace none of the names its classes are read for. Sympy's
    equality compares the arguments of two values with Python's `==`,
    and a value built without sympy reading its arguments
    (`sympy.Expr(True)`) holds them as given. A parent whose sympy
    classes' equality asks more of its arguments than `Basic`'s does
    (`_equality_reach`, `Subs` asking `xreplace` and `has` of the
    expression it holds) is read with what it asks: a node of a type
    with a class of a caller's anywhere beneath it is refused when that
    code is not bounded, and else when its classes or its own namespace
    define a name the asked names lead to through its sympy classes.
    Arguments are read through `sympy.Basic`'s own `args`. Each node is
    read once for each set of names it is read under, from a stack, so
    a deep tree or one that shares its subtrees is read in time and
    space bounded by its count of distinct nodes. Each type is read
    once per tree, no code of the values or their classes running while
    the tree is read; a type `_sympy_settled` keeps is not read
    again."""
    basic = sympy.Basic
    args = _class_dict(basic)["args"]
    contexts: list = [(frozenset(), True)]
    numbered: dict = {contexts[0]: 0}
    read: dict = {}
    asked: dict = {}
    checked: dict = {}
    joined: dict = {}
    seen: list = [set()]
    stacks: list = [[v]]
    pending = [0]
    while pending:
        at = pending[-1]
        stack = stacks[at]
        if not stack:
            pending.pop()
            continue
        node = stack.pop()
        marks = seen[at]
        if id(node) in marks:
            continue
        marks.add(id(node))
        kind = type(node)
        key = id(kind)
        settled = _sympy_settled.get(key)
        if settled is not None and settled[0]() is kind:
            reach = checked.get(key)
            if reach is None:
                reach = checked[key] = _equality_reach(settled[1])
        else:
            known = read.get(key)
            if known is None:
                known = read[key] = _read_tree_kind(kind, basic)
            accepted, holds, reach, callers = known
            if not accepted:
                return False
            dispatched: frozenset = frozenset()
            open_ended = False
            if at:
                names, bounded = contexts[at]
                if bounded and (callers or holds):
                    found = asked.get((key, at))
                    if found is None:
                        found = asked[(key, at)] = _asked_of(kind, names, callers)
                    dispatched, bounded = found
                    if dispatched is None:
                        return False
                if callers and not bounded:
                    return False
                open_ended = not bounded
            if holds and not _holds_no_equality_names(node, kind, dispatched, open_ended):
                return False
        children = args.__get__(node, basic)
        if not children:
            continue
        child = at
        if reach[0] or not reach[1]:
            child = joined.get((at, key), -1)
            if child < 0:
                names, bounded = contexts[at]
                merged = (names | reach[0], bounded and reach[1])
                child = numbered.get(merged, -1)
                if child < 0:
                    child = numbered[merged] = len(contexts)
                    contexts.append(merged)
                    seen.append(set())
                    stacks.append([])
                joined[(at, key)] = child
        stacks[child].extend(children)
        if child != at:
            pending.append(child)
    return True


def _asked_of(kind: type, names: frozenset, callers: tuple) -> tuple:
    """The names asking `names` of a value of `kind` leads to through
    its sympy classes, beside whether that code is bounded; None for the
    names when one of its classes of a caller's, `callers`, defines one
    of them."""
    shape = _shape_of(kind)
    led, bounded = _follow(shape[5], [], names)
    led = led | names
    if any(key in led for c in callers for key in _class_dict(c)):
        return None, bounded
    return led, bounded


_TYPE_DICTOFFSET = type.__dict__["__dictoffset__"]

_sympy_settled: dict = {}
"""The sympy types, by their `id`, whose every class and metaclass is
sympy's own, which `_is_sympy_kind` accepted, and whose instances have
no namespace of their own: nothing a caller writes into a class of
theirs, or into one of their instances, can change their reading, so
they are not read again. Each entry is a weak reference to the type,
which drops it when the type goes, beside its sympy classes, whose
equality methods are read again once in each tree, so a method
replaced later is seen; no failure is kept."""


def _read_tree_kind(kind: type, basic: type) -> tuple:
    """Whether values of `kind` are sympy values `_is_sympy_kind`
    accepts, whether they may hold a namespace of their own, read from
    `kind`'s layout through `type`'s own descriptor, what their sympy
    classes' equality asks of the values beneath them
    (`_equality_reach`), and their classes of a caller's, an undefined
    function's class as `sympy.Function` makes it apart
    (`_made_by_function`); a type with no class or metaclass of a
    caller's and no instance namespace is kept in `_sympy_settled`."""
    accepted = any(c is basic for c in _class_mro(kind)) and _is_sympy_kind(kind)
    try:
        holds = _TYPE_DICTOFFSET.__get__(kind, type(kind)) != 0
    except Exception:
        holds = True
    if not accepted:
        return False, holds, (frozenset(), True), ()
    shape = _shape_of(kind)
    reach = _equality_reach(shape[5])
    callers = tuple(c for c in shape[0] if not _made_by_function(c))
    if not holds:
        kept = _sympy_shapes.get(id(kind))
        if kept is not None and kept[0]() is kind and not kept[1][0] and not kept[1][1]:
            key = id(kind)
            _sympy_settled[key] = (weakref.ref(
                kind, lambda _, key=key: _sympy_settled.pop(key, None)), shape[5])
    return accepted, holds, reach, callers


_FUNCTION_WRITTEN = frozenset({"__doc__", "__module__", "_sage_", "_nargs", "_prop_handler",
                               "_explicit_class_assumptions", "default_assumptions", "name",
                               "_kwargs"})
"""The names `sympy.Function`, and the metaclasses it goes through,
write into an undefined function's class beside its `is_<assumption>`
flags."""


def _made_by_function(c: type) -> bool:
    """Whether `c` is an undefined function's class holding only what
    `sympy.Function` writes (`_FUNCTION_WRITTEN`, its assumption flags)
    and Python's `_BOOKKEEPING`, each entry as `_function_entry_ok`
    reads it: a class sympy made, though not found under a module."""
    function = sys.modules.get("sympy.core.function")
    if function is None or type(c) is not function.UndefinedFunction:
        return False
    facts = _assumption_properties()
    for key, value in _class_dict(c).items():
        if type(key) is not str or not (key in _FUNCTION_WRITTEN or key in _BOOKKEEPING
                                        or key in facts):
            return False
        if not _function_entry_ok(key, value):
            return False
    return True


def _type_equality_owner(kind: type) -> type:
    """The class whose `__eq__` is in force for instances of `kind`."""
    return next(c for c in _class_mro(kind) if "__eq__" in _class_dict(c))


def _equality_owner(v) -> type:
    """The class whose `__eq__` is in force for `v`: the first in its
    type's method resolution order that defines one."""
    return _type_equality_owner(type(v))


def _dataclass_eq_fields(owner: type) -> tuple | None:
    """The names of the fields `owner`'s own `__eq__` compares, in
    order, when that `__eq__` matches, part by part, the code
    `dataclasses` writes for a class with those compared fields (see
    `_CODE_PARTS`); else None. Matching needs `owner`'s own namespace to
    hold parameters of `dataclasses`' own type with `eq` set to `True`,
    a function as `__eq__`, and a `dict` of fields, each of exactly
    `dataclasses.Field`, named by plain text under its own name, with
    `compare` a `bool`, and no metaclass of `owner` to define
    `__dataclass_fields__`. Every class is read through `type`'s own
    descriptors, and nothing the class or its metaclass defines runs
    while it is read. The reading is kept per class beside the code it
    was made from and the fields it read, and made again when any of
    them changes; a class that fails to read does not match."""
    try:
        return _read_dataclass_eq(owner)
    except Exception:
        return None


_dataclass_readings: dict = {}
"""Per class, by its `id`, the reading `_read_dataclass_eq` made of it:
a weak reference to the class, which drops the entry when the class
goes, a weak reference to the code of its `__eq__`, each field's
identity, name, `compare` flag and kind, and the compared names, or
None. No class is kept alive, nor hashed, by its entry."""


def _read_dataclass_eq(owner: type) -> tuple | None:
    """`_dataclass_eq_fields`, raising whatever reading the class
    raises."""
    own = _class_dict(owner)
    params = own.get("__dataclass_params__")
    fields = own.get("__dataclass_fields__")
    eq = own["__eq__"]
    if type(params) is not dataclasses._DataclassParams or params.eq is not True \
            or type(fields) is not dict or type(eq) is not types.FunctionType \
            or any("__dataclass_fields__" in _class_dict(m) for m in _class_mro(type(owner))):
        return None
    state, names = [], []
    for key, f in fields.items():
        if type(f) is not dataclasses.Field or type(key) is not str \
                or type(f.name) is not str or f.name != key or type(f.compare) is not bool:
            return None
        state.append((id(f), key, f.compare, id(f._field_type)))
        if f.compare and f._field_type is dataclasses._FIELD:
            names.append(key)
    kept = _dataclass_readings.get(id(owner))
    if kept is not None and kept[0]() is owner and kept[1]() is eq.__code__ \
            and kept[2] == state:
        return kept[3]
    compared = tuple(names)
    reading = compared if _function_shape(eq) == _generated_eq_shape(compared) else None
    key = id(owner)
    _dataclass_readings[key] = (
        weakref.ref(owner, lambda _, key=key: _dataclass_readings.pop(key, None)),
        weakref.ref(eq.__code__), state, reading)
    return reading


_CODE_PARTS = ("co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
               "co_stacksize", "co_flags", "co_code", "co_consts", "co_names",
               "co_varnames", "co_freevars", "co_cellvars", "co_name", "co_qualname",
               "co_filename", "co_exceptiontable")
"""The parts of a code object compared to match one function's code to
another's: every part but its line numbers, which depend on the other
methods written beside it. A part a Python version does not have reads
as None."""


def _function_shape(fn: types.FunctionType) -> tuple:
    """The function `fn`'s code read as `_CODE_PARTS`."""
    return tuple(getattr(fn.__code__, part, None) for part in _CODE_PARTS)


@functools.lru_cache(maxsize=256)
def _generated_eq_shape(names: tuple) -> tuple | None:
    """The shape of the `__eq__` `dataclasses` writes for a class whose
    compared fields are `names`, in order, or None when `dataclasses`
    makes no such class."""
    try:
        model = dataclasses.make_dataclass(
            "_Model", [(n, object) for n in names], init=False, repr=False, eq=True)
    except Exception:
        return None
    return _function_shape(_class_dict(model)["__eq__"])


def _object_form(v) -> str:
    """How a value that is not a truth value or a collection is
    compared: the first of `_object_reading`."""
    return _object_reading(v)[0]


def _object_reading(v) -> tuple:
    """How a value that is not a truth value or a collection is
    compared, read from who wrote the equality in force for its type,
    beside the names of the fields a `dataclass` is compared by (None
    for any other form):

    - `identity`: `object`'s own, so the value equals only itself;
    - `dataclass`: one matching the code `dataclasses` writes, read
      field by field;
    - `namespace`: `types.SimpleNamespace`'s, attribute by attribute;
    - `structured`: a numpy structured scalar, field by field;
    - `plain`: one `_PLAIN_EQUALITY` lists, run as it is;
    - `holding`: one it lists, on a value holding one it does not read,
      which is not run;
    - `own`: any other, which is not run."""
    owner = _equality_owner(v)
    if owner is object:
        return "identity", None
    names = None if id(owner) in _BUILT_IN_KINDS else _dataclass_eq_fields(owner)
    if names is not None:
        return "dataclass", names
    if owner is types.SimpleNamespace:
        return "namespace", None
    if _is_structured(v):
        return "structured", None
    return _plain_form(v, owner), None


def _same(a, b) -> bool:
    """Intent:
        Whether `a` and `b` are the same value, kind first: a truth
        value equals only a truth value, as in JSON, so `True` is not
        `1` and `False` is not `0`, at any depth of a tuple, a list, a
        set or a record; numpy's and sympy's truth values are truth
        values. A numpy array of no axes is read as the value it holds.
        Numbers compare by value (`1 == 1.0`), and a NaN equals
        nothing. Collections are equal when they are of one
        kind and their items are equal: a namedtuple or a range is a
        tuple, a deque a list, a mapping proxy a record.
        Two `OrderedDict`s also need their keys in one order, and two
        `Counter`s read a missing key as a count of 0, as Python
        compares them. Inside a collection an item, or a record's key,
        that is the very same object as its partner is equal to it, as
        in Python's comparison of containers.

        Any other value compares as `_object_form` reads it: two
        instances of one dataclass whose equality matches the code
        `dataclasses` writes by the fields that code compares, two
        `SimpleNamespace`s by their attributes, two numpy structured
        scalars by their fields, of one name and order, each under this
        same rule; an object with `object`'s equality only
        to itself; and a value of a type `_PLAIN_EQUALITY` lists by that
        type's equality. Values of different forms, or a collection and
        a value that is not one, are unequal.

    Raises:
        InterpretError: the comparison has to compare a numpy array of
            one or more axes, a numpy masked array, a value whose class
            defines `__class__` or its own attribute lookup, or a value
            of any other type, whose equality is not run; or has no single
            truth value; or the equality of a listed type raises; or
            the two values hold themselves, or are nested deeper than
            the interpreter's stack.
    """
    try:
        return _same_on(a, b, set())
    except RecursionError:
        raise InterpretError("the values are nested too deeply to compare") from None


def _refuse_claimed_class(v) -> None:
    """Raises InterpretError when `v`'s type, or a class it inherits
    from other than `object`, defines `__class__`, or a
    `__getattribute__` that is not of the type of a built-in type's own
    slot: such a value can give a class other than its type to the
    `isinstance` of `collections.abc` and to the equality `dataclasses`
    writes."""
    if id(type(v)) in _BUILT_IN_KINDS:
        return
    numpy = sys.modules.get("numpy")
    if numpy is not None and type(v) is numpy.record:
        return
    for c in _class_mro(type(v)):
        if c is object:
            continue
        own = _class_dict(c)
        lookup = own.get("__getattribute__")
        if "__class__" in own or (
                lookup is not None and type(lookup) is not types.WrapperDescriptorType):
            raise InterpretError(f"the {_type_name(v)} class defines its own __class__ "
                                 "or attribute lookup, which is not read kind first")


def _same_on(a, b, path: set) -> bool:
    """`_same`, with `path` the pairs of collections and objects being
    compared around this one: meeting a pair again means both values
    contain themselves. Two values of the exact built-in types of
    `_SCALAR_KEYS` are compared at once, by the same rule: a truth value
    equals only a truth value, and any other two by Python's own
    equality of those types."""
    left, right = type(a), type(b)
    if id(left) in _SCALAR_KEYS and id(right) in _SCALAR_KEYS:
        if left is bool or right is bool:
            return left is right and a == b
        return a == b
    for v in (a, b):
        _refuse_claimed_class(v)
    a, b = _held(a), _held(b)
    for v in (a, b):
        _refuse_claimed_class(v)
    if _is_array(a) or _is_array(b):
        raise InterpretError("an equality with a numpy array of one or more axes "
                             "has no single truth value")
    if _is_truth(a) or _is_truth(b):
        return _is_truth(a) and _is_truth(b) and bool(a) == bool(b)
    kind, other = _collection_kind(a), _collection_kind(b)
    if kind is None or other is None:
        first = (None, None) if kind else _object_reading(a)
        same_class = first[0] == "dataclass" and type(b) is type(a)
        second = first if same_class else (None, None) if other else _object_reading(b)
        forms = (first[0], second[0])
        if "own" in forms:
            owned = a if forms[0] == "own" else b
            raise InterpretError(f"the {_type_name(owned)} class defines its own "
                                 "equality, which is not read kind first")
        if "holding" in forms:
            held = a if forms[0] == "holding" else b
            raise InterpretError(f"the {_type_name(held)} holds a value whose equality "
                                 "is not read kind first")
        if kind is None and other is None:
            return _objects_same(a, b, forms, path, first[1])
        return False
    if kind != other:
        return False
    counts = _is_a(a, Counter) and _is_a(b, Counter)
    if type(a) is range and type(b) is range:
        return range.__eq__(a, b)
    (size, xs), (other_size, ys) = _contents(a, kind), _contents(b, kind)
    if not counts and size != other_size:
        return False
    with _entered(a, b, path):
        if counts:
            return _counts_same(xs, ys, path)
        if _is_a(a, OrderedDict) and _is_a(b, OrderedDict):
            return all(_items_same(k, j, path) and _items_same(x, y, path)
                       for (k, x), (j, y) in zip(xs, ys))
        if kind == "record":
            pairs = _partners([k for k, _ in xs], [j for j, _ in ys], path)
            return pairs is not None and all(
                _items_same(xs[i][1], ys[j][1], path) for i, j in pairs)
        if kind == "set":
            return _partners(xs, ys, path) is not None
        return all(_items_same(x, y, path) for x, y in zip(xs, ys))


def _objects_same(a, b, forms: tuple, path: set, names: tuple | None = None) -> bool:
    """`_same_on` for two values that are neither truth values nor
    collections, their forms read by `_object_reading`, and `names` the
    fields that reading found `a`'s dataclass equality compares."""
    if forms == ("plain", "plain"):
        if _is_number_value(a) and _is_number_value(b):
            a, b = _exact_number(a), _exact_number(b)
        try:
            result = a == b
        except RecursionError:
            raise
        except Exception as e:
            raise InterpretError(f"the equality of a {_type_name(a)} and a "
                                 f"{_type_name(b)} raised {_type_name(e)}") from None
        if _is_truth(result):
            return bool(result)
        raise InterpretError(f"the equality of a {_type_name(a)} and a "
                             f"{_type_name(b)} has no single truth value")
    if forms[0] != forms[1] or "identity" in forms:
        return a is b
    if forms[0] == "dataclass":
        if type(a) is not type(b) or names is None:
            return False
        with _entered(a, b, path):
            return all(_items_same(getattr(a, n), getattr(b, n), path) for n in names)
    if forms[0] == "structured":
        names = _void_dtype(a).names
        if names != _void_dtype(b).names:
            return False
        void = sys.modules["numpy"].void
        read = _class_dict(void)["__getitem__"]
        with _entered(a, b, path):
            return all(_items_same(read(a, n), read(b, n), path) for n in names)
    with _entered(a, b, path):
        return _same_on(_NAMESPACE_DICT.__get__(a, types.SimpleNamespace),
                        _NAMESPACE_DICT.__get__(b, types.SimpleNamespace), path)


class _entered:
    """Holds the pair `(a, b)` on `path` while their items are
    compared; entering a pair already on it raises InterpretError."""

    def __init__(self, a, b, path: set):
        self.pair, self.path = (id(a), id(b)), path

    def __enter__(self):
        if self.pair in self.path:
            raise InterpretError("a value that contains itself is not compared")
        self.path.add(self.pair)

    def __exit__(self, *exc):
        self.path.discard(self.pair)


def _items_same(x, y, path: set) -> bool:
    return x is y or _same_on(x, y, path)


def _counts_same(xs: list, ys: list, path: set) -> bool:
    """Two `Counter`s, given as their `(key, count)` pairs, are equal
    when every key of either has an equal count in the other, a missing
    key counting 0."""
    pairs = _partners([k for k, _ in xs], [j for j, _ in ys], path, every=False)
    paired = {j for _, j in pairs if j is not None}
    return all(_items_same(xs[i][1], 0 if j is None else ys[j][1], path) for i, j in pairs) \
        and all(_items_same(ys[j][1], 0, path) for j in range(len(ys)) if j not in paired)


def _partners(xs: list, ys: list, path: set, every: bool = True) -> list | None:
    """Each item of `xs`, by its index, paired with the index of a
    different equal in `ys`. With `every`, None when one has no equal
    left; without it, such an item is paired with None. Python's own
    lookup proposes a partner only among items of `_SCALAR_KEYS`, whose
    hash and equality are Python's; any other item is matched by a scan
    under this module's equality, so no hash or equality of an item's
    own runs."""
    index: dict = {}
    for j, y in enumerate(ys):
        if id(type(y)) in _SCALAR_KEYS:
            index.setdefault(y, []).append(j)
    paired: set = set()
    pairs = []
    for i, x in enumerate(xs):
        partner = None
        if id(type(x)) in _SCALAR_KEYS:
            partner = next((j for j in index.get(x, ())
                            if j not in paired and _items_same(x, ys[j], path)), None)
        if partner is None:
            partner = next((j for j in range(len(ys))
                            if j not in paired and _items_same(x, ys[j], path)), None)
        if partner is None and every:
            return None
        if partner is not None:
            paired.add(partner)
        pairs.append((i, partner))
    return pairs




def _compare(op: str, a, b) -> bool:
    if op == "equal":
        return _same(a, b)
    if op == "not_equal":
        return not _same(a, b)
    a, b = _number(a), _number(b)
    return bool({"less": a < b, "less_equal": a <= b,
                 "greater": a > b, "greater_equal": a >= b}[op])

