# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The module-level values a function's computation reads, through every
project function it reaches, compared by content.

A record's form hashes the function's own code, never a value it reads
from a module, and a callee's form never covers the values the callee
reads either. `reached_values` walks the project code a function can run
(its own code, each function, method, lambda, closure, default and
wrapped function it names, the classes it names and their attributes,
the attributes it reads from project modules, and the plain data it
reads from library modules) and lists each value it finds there as
`{"kind": "reached", "name": <where it is held>, "value": <a snapshot>}`.
A snapshot reads the value by its content, at any depth: a number or a
text exactly, a container item by item, an object by its class and its
attributes, never by its `repr`. A record whose stored list differs from
the live one is adjudicated again.

Where the walk cannot compare the reach by content (an object with no
attributes to read, such as a lock or a context variable; a name the
code computes, through `getattr` with a computed name, `import_module`
or `globals()`; a walk past its wall-clock backstop `BACKSTOP_SECONDS`)
it lists one `{"kind": "reached", "name": UNCOMPARABLE, "why": <reason>}`
entry, and a record whose live list holds one is never current.

Library code (the standard library, installed packages, and mathema
itself unless the function read is mathema's own) is not walked: a
library's code moves with its version.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import textwrap
import time
import types

#: the wall-clock backstop on one walk, in seconds; past it the walk stops
#: and the record is never current. Measured 2026-12-12: the slowest walk
#: over mathema's own 284 claimed keys took 0.051 s (15 project functions
#: at most), and over the 1,485-claim benchmark's 635 keys 0.012 s (310
#: functions at most); the backstop is about 100 times the slowest.
BACKSTOP_SECONDS = 5.0
#: the name of the entry that says the reach cannot be compared
UNCOMPARABLE = "<uncomparable>"
#: a snapshot longer than this is kept as its hash
_LONG = 200
_SCALARS = (bool, int, float, complex, str, bytes, type(None))
#: the names through which code reaches a value by a name it computes
_DYNAMIC_NAMES = frozenset({"import_module", "__import__", "globals", "vars"})
_ATTRIBUTE_CALLS = frozenset({"getattr", "hasattr", "setattr", "delattr"})


#: objects that stand for code, not data: the walk reads what code it can
#: and compares no content for them
_CODE_TYPES = (types.FunctionType, types.ModuleType, type, types.MethodType,
               staticmethod, classmethod, property, types.BuiltinFunctionType,
               types.BuiltinMethodType, types.MethodDescriptorType,
               types.WrapperDescriptorType, types.GetSetDescriptorType,
               types.MemberDescriptorType, types.ClassMethodDescriptorType,
               types.MethodWrapperType)


class _Uncomparable(Exception):
    """The walk met something it cannot compare by content."""


def _library_code(filename: str) -> bool:
    from ._examine import _INSTALLED, _library_file
    return _library_file(filename, _INSTALLED)


def _mathema_module(name) -> bool:
    return isinstance(name, str) and (name == "mathema" or name.startswith(
        "mathema.")) and not name.startswith("mathema.lexicon")


def _codes(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _codes(const)


def _short(text: str) -> str:
    if len(text) <= _LONG:
        return text
    return "sha256:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _computes_a_name(fn, names: set) -> bool:
    """Whether the function's code reaches a value by a name it computes:
    it names `import_module`, `__import__`, `globals` or `vars`, or calls
    `getattr`, `hasattr`, `setattr` or `delattr` with a name that is no
    text literal (read from its source; where the source cannot be read,
    any such call counts)."""
    if names & _DYNAMIC_NAMES:
        return True
    if not names & _ATTRIBUTE_CALLS:
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn.__code__)))
    except (OSError, TypeError, SyntaxError):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _ATTRIBUTE_CALLS:
            named = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(named, ast.Constant) and isinstance(named.value, str)):
                return True
    return False


def _library_value(cls) -> "str | None":
    """The name of a library value type whose content is read from its
    own fields, or None."""
    import datetime
    import decimal
    import enum
    import fractions
    import pathlib
    import re
    import uuid
    if issubclass(cls, enum.Enum):
        return "enum"
    for kind, types_ in (("fraction", (fractions.Fraction,)),
                         ("decimal", (decimal.Decimal,)),
                         ("time", (datetime.date, datetime.time,
                                   datetime.timedelta, datetime.timezone)),
                         ("pattern", (re.Pattern,)), ("uuid", (uuid.UUID,)),
                         ("path", (pathlib.PurePath,)),
                         ("range", (range, slice))):
        if issubclass(cls, types_):
            return kind
    return None


class _Walk:
    def __init__(self, backstop: float, budget: "int | None",
                 mathema_is_project: bool = False) -> None:
        #: whether mathema's own code is project code here: the function
        #: read is mathema's own
        self.mathema_is_project = mathema_is_project
        self.deadline = time.monotonic() + backstop
        self.budget = budget
        self.found: dict = {}
        self.seen: set = set()
        self.functions = 0

    def project_code(self, module_name, filename: str) -> bool:
        if _mathema_module(module_name) and not self.mathema_is_project:
            return False
        return not _library_code(filename)

    def function(self, fn) -> None:
        if id(fn) in self.seen:
            return
        self.seen.add(id(fn))
        code = fn.__code__
        if not self.project_code(fn.__globals__.get("__name__"), code.co_filename):
            return
        self.functions += 1
        if self.budget is not None and self.functions > self.budget:
            raise _Uncomparable("the walk spent its budget")
        if time.monotonic() > self.deadline:
            raise _Uncomparable("the walk ran past its wall-clock backstop")
        names: set = set()
        for c in _codes(code):
            names.update(c.co_names)
        if _computes_a_name(fn, names):
            raise _Uncomparable(f"{fn.__qualname__} reaches a value by a name "
                                f"it computes")
        env = fn.__globals__
        module = env.get("__name__", "")
        for name in sorted(names):
            if name in env:
                self.value(env[name], f"{module}.{name}", names)
        for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
            try:
                held = cell.cell_contents
            except ValueError:
                continue
            self.value(held, f"{module}.{fn.__qualname__}.<cell {name}>", names)
        for i, held in enumerate(fn.__defaults__ or ()):
            self.value(held, f"{module}.{fn.__qualname__}.<default {i}>", names)
        for name, held in sorted((fn.__kwdefaults__ or {}).items()):
            self.value(held, f"{module}.{fn.__qualname__}.<default {name}>", names)
        wrapped = fn.__dict__.get("__wrapped__")
        if wrapped is not None:
            self.value(wrapped, f"{module}.{fn.__qualname__}.<wrapped>", names)

    def record(self, label: str, snapshot: str) -> None:
        self.found.setdefault(label, _short(snapshot))

    def value(self, v, label: str, names: set) -> None:
        """Read the code `v` can run and record its content."""
        self.code_in(v, label, names)
        if not isinstance(v, _CODE_TYPES):
            self.record(label, self.snapshot(v, label, names))

    def code_in(self, v, label: str, names: set) -> None:
        """Walk the project code an object stands for or holds."""
        if isinstance(v, _SCALARS):
            return
        if isinstance(v, types.FunctionType):
            self.function(v)
            return
        if isinstance(v, types.ModuleType):
            self.module(v, names)
            return
        if isinstance(v, types.MethodType):
            self.code_in(v.__func__, label, names)
            return
        if isinstance(v, (staticmethod, classmethod)):
            self.code_in(v.__func__, label, names)
            return
        if isinstance(v, property):
            for part in (v.fget, v.fset, v.fdel):
                if part is not None:
                    self.code_in(part, label, names)
            return
        if isinstance(v, type):
            self.cls(v, label, names)
            return
        if isinstance(v, functools.partial):
            self.code_in(v.func, label, names)
            return
        wrapped = inspect.getattr_static(v, "__wrapped__", None)
        if wrapped is not None and callable(v):
            self.code_in(wrapped, label, names)
        cls = type(v)
        if self.project_class(cls):
            self.cls(cls, label, names)

    def snapshot(self, v, label: str, names: set, depth: int = 0,
                 path: "tuple" = ()) -> str:
        """A text standing for the value's content at any depth: a number
        or a text by its exact form; a list, tuple, set, frozenset, dict
        or deque item by item; a function, class or module by its name
        (the walk reads its code); a library value type by its own
        fields; any other object by its class and its attributes, never
        its `repr`.

        Raises:
            _Uncomparable: the value holds an object with no attributes
                to read (a lock, a context variable, a file).
        """
        import collections
        if depth > 60:
            raise _Uncomparable(f"{label} is nested too deeply to compare")
        if id(v) in path:
            return "<cycle>"
        path = (*path, id(v))
        if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > 4000:
            return "int:" + hashlib.sha256(
                v.to_bytes((v.bit_length() + 8) // 8, "big", signed=True)).hexdigest()
        if isinstance(v, _SCALARS):
            return f"{type(v).__name__}:{v!r}"
        if isinstance(v, (types.FunctionType, type, types.ModuleType,
                          types.BuiltinFunctionType, types.MethodType,
                          functools.partial)):
            if not isinstance(v, (types.ModuleType, type)):
                self.code_in(v, label, names)
            module = v.__name__ if isinstance(v, types.ModuleType) else \
                getattr(v, "__module__", "?")
            return f"<{module}.{getattr(v, '__qualname__', '')}>"

        def inner(item):
            return self.snapshot(item, label, names, depth + 1, path)
        cls = type(v)
        if isinstance(v, (list, tuple, collections.deque)):
            return f"{cls.__name__}[{', '.join(inner(i) for i in v)}]"
        if isinstance(v, (set, frozenset)):
            return f"{cls.__name__}{{{', '.join(sorted(inner(i) for i in v))}}}"
        if isinstance(v, dict):
            items = ", ".join(f"{inner(k)}: {inner(i)}" for k, i in v.items())
            return f"{cls.__name__}{{{items}}}"
        root = (cls.__module__ or "").split(".", 1)[0]
        if root == "numpy" and hasattr(v, "tobytes") and hasattr(v, "dtype"):
            if getattr(v.dtype, "hasobject", False):
                return f"ndarray[{', '.join(inner(i) for i in v.tolist())}]"
            return (f"numpy {v.dtype} {getattr(v, 'shape', '')} "
                    f"{hashlib.sha256(v.tobytes()).hexdigest()}")
        kind = _library_value(cls)
        if kind == "enum":
            return f"<{cls.__module__}.{cls.__qualname__}.{v.name}>"
        if kind == "fraction":
            return f"Fraction({v.numerator}, {v.denominator})"
        if kind == "decimal":
            return f"Decimal({v.as_tuple()})"
        if kind == "time":
            return f"{cls.__name__}({v.isoformat() if hasattr(v, 'isoformat') else str(v)})"
        if kind == "pattern":
            return f"Pattern({v.pattern!r}, {v.flags})"
        if kind == "uuid":
            return f"UUID({v.hex})"
        if kind == "path":
            return f"{cls.__name__}({str(v)!r})"
        if kind == "range":
            return f"{cls.__name__}({v.start!r}, {v.stop!r}, {v.step!r})"
        fields = self.attributes(v)
        if fields is None:
            raise _Uncomparable(f"{label} holds a {cls.__module__}.{cls.__qualname__}, "
                                f"which has no attributes to compare")
        shown = ", ".join(f"{k}={inner(i)}" for k, i in sorted(fields.items()))
        return f"<{cls.__module__}.{cls.__qualname__} {shown}>"

    def attributes(self, v) -> "dict | None":
        """An object's own attributes, read without running its code: its
        `__dict__` and the slots its classes declare; None for an object
        that has neither."""
        found: dict = {}
        has = False
        try:
            held = object.__getattribute__(v, "__dict__")
        except (AttributeError, TypeError):
            held = None
        if isinstance(held, dict):
            found.update(held)
            has = True
        for k in type.__dict__["__mro__"].__get__(type(v)):
            slots = type.__dict__["__dict__"].__get__(k).get("__slots__", ())
            for slot in ((slots,) if isinstance(slots, str) else slots):
                if slot in ("__dict__", "__weakref__"):
                    continue
                has = True
                try:
                    found[slot] = object.__getattribute__(v, slot)
                except AttributeError:
                    found[slot] = "<unset>"
        return found if has else None

    def project_class(self, cls) -> bool:
        from ._examine import _project_class
        try:
            return _project_class(cls)
        except Exception as e:
            raise _Uncomparable(f"the class {getattr(cls, '__name__', '?')} "
                                f"could not be placed") from e

    def cls(self, cls, label: str, names: set) -> None:
        if id(cls) in self.seen:
            return
        self.seen.add(id(cls))
        for k in type.__dict__["__mro__"].__get__(cls):
            if k is object or not self.project_class(k):
                continue
            for attr, held in list(type.__dict__["__dict__"].__get__(k).items()):
                if attr.startswith("__") and attr.endswith("__") and not \
                        isinstance(held, (types.FunctionType, staticmethod,
                                          classmethod, property)):
                    continue
                self.value(held, f"{label}.{attr}", names)

    def module(self, module, names: set) -> None:
        name = module.__dict__.get("__name__")
        path = module.__dict__.get("__file__")
        if (id(module), frozenset(names)) in self.seen:
            return
        self.seen.add((id(module), frozenset(names)))
        held = module.__dict__
        project = isinstance(path, str) and self.project_code(name, path)
        for attr in sorted(names):
            if attr not in held or (attr.startswith("__") and attr.endswith("__")):
                continue
            if project:
                self.value(held[attr], f"{name}.{attr}", names)
            elif _plain_data(held[attr]):
                # project code may set a library module's data at import
                self.record(f"{name}.{attr}",
                            self.snapshot(held[attr], f"{name}.{attr}", names))


def _plain_data(v, depth: int = 0) -> bool:
    """Whether `v` is a number, a text, or a list, tuple, set, frozenset
    or dict of them at any depth."""
    if depth > 20:
        return False
    if isinstance(v, _SCALARS):
        return True
    if isinstance(v, (list, tuple, set, frozenset)):
        return all(_plain_data(i, depth + 1) for i in v)
    if isinstance(v, dict):
        return all(_plain_data(k, depth + 1) and _plain_data(i, depth + 1)
                   for k, i in v.items())
    return False


def reached_values(fn, budget: "int | None" = None) -> list:
    """Intent:
        The `{"kind": "reached", ...}` entries for every module-level
        value the project code `fn` can run reads, sorted by where each
        is held; or one `UNCOMPARABLE` entry naming why the reach
        cannot be compared by content.
    """
    return read_reach(fn, budget)[0]


def read_reach(fn, budget: "int | None" = None) -> "tuple[list, int]":  # :draft
    """`reached_values` with the number of project functions the walk
    read. `budget` is where a deterministic work budget plugs in once
    core counts its work; until then None, and only the wall-clock
    backstop stops the walk."""
    module = getattr(inspect.unwrap(fn), "__module__", None)
    walk = _Walk(BACKSTOP_SECONDS, budget, _mathema_module(module))
    try:
        for start in (fn, inspect.unwrap(fn)):
            walk.code_in(start, "<function>", set())
    except (_Uncomparable, RecursionError) as e:
        why = str(e) if isinstance(e, _Uncomparable) else \
            "the reach is nested too deeply to read"
    except Exception as e:
        why = f"the walk failed ({type(e).__name__})"
    else:
        return [{"kind": "reached", "name": n, "value": walk.found[n]}
                for n in sorted(walk.found)], walk.functions
    return [{"kind": "reached", "name": UNCOMPARABLE, "why": why}], walk.functions
