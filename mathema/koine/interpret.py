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
import dataclasses
import functools
import math
import sys
import types
import weakref
from collections import Counter, OrderedDict, UserString
from collections.abc import Mapping, MutableSequence, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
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
        for x in args:
            _number(x)
            if isinstance(x, float) and not math.isfinite(x):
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
        if isinstance(result, float) and math.isinf(result):
            raise _NoValueSignal(OVERFLOW, head)
        if isinstance(result, float) and math.isnan(result):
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
            if not isinstance(of, tuple):
                raise InterpretError("item of a non-tuple")
            try:
                return of[a[1].value]
            except IndexError:
                raise InterpretError(f"tuple item {a[1].value} of {len(of)}") from None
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
    if isinstance(v, bool) or not isinstance(v, (int, float, complex)):
        raise InterpretError(f"a number was expected, got {_type_name(v)}")
    return v


def _integral(v, what: str) -> int:
    if isinstance(v, bool):
        raise InterpretError(f"{what} must be an integer")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    raise InterpretError(f"{what} must be an integer, got {v!r}")


def _sequence(v):
    if isinstance(v, (list, tuple)):
        return v
    try:
        return list(v)
    except TypeError:
        raise InterpretError(f"a sequence was expected, got {_type_name(v)}") from None


def _field(value, name: str):
    if isinstance(value, dict) and name in value:
        return value[name]
    if not isinstance(value, dict) and hasattr(value, name):
        return getattr(value, name)
    raise InterpretError(f"no field {name!r}")


_TYPE_DICT = type.__dict__["__dict__"]
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_NAME = type.__dict__["__name__"]
_TYPE_MODULE = type.__dict__["__module__"]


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


def _is_array(v) -> bool:
    """Whether `v` is a numpy array; numpy is not imported for this."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(v, numpy.ndarray)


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
    masked = sys.modules.get("numpy.ma")
    seen = set()
    while _is_array(v) and v.ndim == 0:
        if masked is not None and isinstance(v, masked.MaskedArray):
            raise InterpretError("a numpy masked array is not compared, masked or not")
        if id(v) in seen:
            raise InterpretError("a numpy array of no axes that holds itself is not compared")
        seen.add(id(v))
        v = v[()]
    if masked is not None and isinstance(v, masked.MaskedArray):
        raise InterpretError("a numpy masked array is not compared, masked or not")
    return v


def _is_structured(v) -> bool:
    """Whether `v` is a numpy structured scalar: an `np.void` with named
    fields."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(v, numpy.void) and v.dtype.names is not None


def _is_truth(v) -> bool:
    """Whether `v` is a truth value: Python's `bool`, numpy's, alone or
    in a numpy array of no axes, or sympy's `S.true` and `S.false`;
    neither library's is a subclass of `bool`, nor a number."""
    v = _held(v)
    if isinstance(v, bool):
        return True
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(v, numpy.bool_):
        return True
    boolalg = sys.modules.get("sympy.logic.boolalg")
    return boolalg is not None and isinstance(v, boolalg.BooleanAtom)


def _collection_kind(v) -> str | None:
    """The JSON kind of a collection: `record` for a mapping, `set` for
    a set, `list` for a mutable sequence and `tuple` for any other
    sequence; a typed `array.array` is a kind of its own. Text and
    bytes, and any value that is not a collection, have None."""
    if isinstance(v, (str, bytes, bytearray, memoryview, UserString)):
        return None
    if isinstance(v, Mapping):
        return "record"
    if isinstance(v, AbstractSet):
        return "set"
    if isinstance(v, array.array):
        return "array"
    if isinstance(v, (list, MutableSequence)):
        return "list"
    if isinstance(v, Sequence):
        return "tuple"
    return None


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
networks and interfaces, `UserString` whose `.data` is text, and
pandas' timestamps, time deltas and periods. None of them holds items
of a caller's choosing. A value compares by one of these equalities when
its type's equality is the very one a listed type has, as for a subclass
that adds attributes of its own and keeps the equality, which reads none
of them. Beside these, numpy's scalar types other than its truth values
and structured scalars compare by numpy's equality, and sympy's
expressions and logical values that are not matrices by sympy's, where
every node of their argument tree is a sympy value whose equality sympy
defines. A type is looked up only once its module is loaded, so no
library is imported for this."""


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
    the interpreter does not, a `UserString` whose `.data` is not text
    or a sympy value with an argument that is not a sympy value; `own`
    for any other."""
    if any(id(owner) in _plain_owners(m, names) for m, names in _PLAIN_EQUALITY):
        if isinstance(v, UserString) and not _is_text(getattr(v, "data", None)):
            return "holding"
        return "plain"
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(v, numpy.generic) \
            and id(owner) in _numpy_scalar_owners(numpy):
        return "plain"
    sympy = sys.modules.get("sympy")
    if sympy is None or not isinstance(v, (sympy.Expr, sympy.logic.boolalg.Boolean)) \
            or isinstance(v, (sympy.MatrixBase, sympy.MatrixExpr)) \
            or not _is_sympy_owned(owner):
        return "own"
    return "plain" if _is_sympy_tree(v, sympy) else "holding"


def _is_sympy_owned(owner: type) -> bool:
    """Whether `owner` is a class of sympy's own."""
    try:
        module = _TYPE_MODULE.__get__(owner, type(owner))
    except Exception:
        return False
    return type(module) is str and module.partition(".")[0] == "sympy"


def _is_text(v) -> bool:
    """Whether `v` is a `str` compared by `str`'s own equality."""
    return isinstance(v, str) and _equality_owner(v) is str


def _is_sympy_tree(v, sympy) -> bool:
    """Whether every node of `v`'s argument tree, `v` included, is a
    sympy value whose equality a class of sympy's own defines. Sympy's
    equality compares the arguments of two values with Python's `==`,
    and a value built without sympy reading its arguments
    (`sympy.Expr(True)`) holds them as given. Each node is read once,
    from a stack, so a deep tree or one that shares its subtrees is read
    in time and space bounded by its count of distinct nodes."""
    seen: set = set()
    stack = [v]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if not isinstance(node, sympy.Basic) or not _is_sympy_owned(_equality_owner(node)):
            return False
        stack.extend(node.args)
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
            or type(fields) is not dict or not isinstance(eq, types.FunctionType) \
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


def _function_shape(fn) -> tuple | None:
    """`fn`'s code read as `_CODE_PARTS`, or None when `fn` is not a
    plain function."""
    if not isinstance(fn, types.FunctionType):
        return None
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
    `__getattribute__` that is not one of a built-in type's own: such a
    value can give a class other than its type to `isinstance` and to
    the equality `dataclasses` writes."""
    if id(type(v)) in _BUILT_IN_KINDS:
        return
    for c in _class_mro(type(v)):
        if c is object:
            continue
        own = _class_dict(c)
        lookup = own.get("__getattribute__")
        if "__class__" in own or (
                lookup is not None and not isinstance(lookup, types.WrapperDescriptorType)):
            raise InterpretError(f"the {_type_name(v)} class defines its own __class__ "
                                 "or attribute lookup, which is not read kind first")


def _same_on(a, b, path: set) -> bool:
    """`_same`, with `path` the pairs of collections and objects being
    compared around this one: meeting a pair again means both values
    contain themselves."""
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
    counts = isinstance(a, Counter) and isinstance(b, Counter)
    if not counts and len(a) != len(b):
        return False
    with _entered(a, b, path):
        if counts:
            return _counts_same(a, b, path)
        if isinstance(a, OrderedDict) and isinstance(b, OrderedDict):
            return all(_items_same(k, j, path) and _items_same(a[k], b[j], path)
                       for k, j in zip(a, b))
        if kind in ("record", "set"):
            pairs = _partners(a, b, path)
            return pairs is not None and (
                kind == "set" or all(_items_same(a[k], b[j], path) for k, j in pairs))
        return all(_items_same(x, y, path) for x, y in zip(a, b))


def _objects_same(a, b, forms: tuple, path: set, names: tuple | None = None) -> bool:
    """`_same_on` for two values that are neither truth values nor
    collections, their forms read by `_object_reading`, and `names` the
    fields that reading found `a`'s dataclass equality compares."""
    if forms == ("plain", "plain"):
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
        names = a.dtype.names
        if names != b.dtype.names:
            return False
        with _entered(a, b, path):
            return all(_items_same(a[n], b[n], path) for n in names)
    with _entered(a, b, path):
        return _same_on(vars(a), vars(b), path)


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


def _counts_same(a: Counter, b: Counter, path: set) -> bool:
    """Two `Counter`s are equal when every key of either has an equal
    count in the other, a missing key counting 0."""
    pairs = _partners(a, b, path, every=False)
    paired = {id(j) for _, j in pairs if j is not _MISSING}
    return all(_items_same(a[k], 0 if j is _MISSING else b[j], path) for k, j in pairs) \
        and all(_items_same(b[j], 0, path) for j in b if id(j) not in paired)


def _partners(a, b, path: set, every: bool = True) -> list | None:
    """Each key or member of `a` paired with a different equal in `b`.
    With `every`, None when one has no equal left; without it, such a
    key is paired with `_MISSING`. Python's own lookup finds the usual
    partner; a key it does not pair is matched by a scan, since values
    equal item by item need not hash alike (`range(1, 3)` and
    `(1, 2)`)."""
    try:
        index = {k: k for k in b}
    except TypeError:
        index = None
    paired: set = set()
    pairs = []
    for k in a:
        partner = _MISSING
        if index is not None:
            try:
                found = index.get(k, _MISSING)
            except TypeError:
                found = _MISSING
            if found is not _MISSING and id(found) not in paired \
                    and _items_same(k, found, path):
                partner = found
        if partner is _MISSING:
            partner = next((j for j in b
                            if id(j) not in paired and _items_same(k, j, path)), _MISSING)
        if partner is _MISSING and every:
            return None
        if partner is not _MISSING:
            paired.add(id(partner))
        pairs.append((k, partner))
    return pairs


_MISSING = object()


def _compare(op: str, a, b) -> bool:
    if op == "equal":
        return _same(a, b)
    if op == "not_equal":
        return not _same(a, b)
    _number(a)
    _number(b)
    return bool({"less": a < b, "less_equal": a <= b,
                 "greater": a > b, "greater_equal": a >= b}[op])

