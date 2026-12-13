# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The module-level values a function's computation reads, through every
project function it reaches.

A record's form hashes the function's own code, never a value it reads
from a module, and a callee's form never covers the values the callee
reads either. `reached_values` walks the project code a function can run
(its own code, each function, method, lambda, closure, default and
wrapped function it names, the classes it names and their attributes,
and the attributes it reads from project modules) and lists each value
it finds there as `{"kind": "reached", "name": <where it is held>,
"value": <a snapshot>}`; a list, dict or set, which the running code may
fill, stands as the digest of the source file of the module that holds
it. A record whose stored list differs from the
live one is adjudicated again.

Where the walk cannot read the reach value by value (a value with no
stable snapshot, an object whose lookup runs code, a walk past its
wall-clock backstop `BACKSTOP_SECONDS`) it lists one coarser entry in their
place, `{"kind": "reached", "name": SOURCES, "value": <digest>, "why":
<reason>}`: the digest of the source files of every project module
reachable from the function through module-level names. A record is
then current while none of that source changes. Library code (the
standard library, installed packages, and mathema itself unless the
function read is mathema's own) is not walked: a library's values move
with its version.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import re
import time
import types

#: the wall-clock backstop on one walk, in seconds; past it the walk stops
#: and the record stands on `source_digest`. Measured 2026-12-12: the
#: slowest walk over mathema's own 284 claimed keys took 0.051 s (15
#: project functions at most), and over the 1,485-claim benchmark's 635
#: keys 0.012 s (310 functions at most); the backstop is about 100 times
#: the slowest.
BACKSTOP_SECONDS = 5.0
#: the name of the entry that stands for the reach as its modules' source
SOURCES = "<project sources>"
#: a snapshot longer than this is kept as its hash
_LONG = 200
_ADDRESS = re.compile(r"0x[0-9a-fA-F]{4,}")
_SCALARS = (bool, int, float, complex, str, bytes, type(None))


class _Unread(Exception):
    """The walk met something it cannot read."""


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


def _home_source(label: str, home: "str | None") -> str:
    """The digest of the source file `home` of the module the code that
    reads the value is in, else of the loaded module the value's label
    names first (`pkg.mod.NAME` reads `pkg.mod`)."""
    import sys
    paths = [home] if isinstance(home, str) else []
    parts = label.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = sys.modules.get(".".join(parts[:cut]))
        path = getattr(module, "__file__", None) if module is not None else None
        if isinstance(path, str):
            paths.append(path)
            break
    for path in paths:
        try:
            with open(path, "rb") as f:
                return "source sha256:" + hashlib.sha256(f.read()).hexdigest()
        except OSError:
            continue
    raise _Unread(f"the source that defines {label} could not be read")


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
        #: the source file of the module whose code is being read
        self.home: "str | None" = None

    def function(self, fn) -> None:
        if id(fn) in self.seen:
            return
        self.seen.add(id(fn))
        code = fn.__code__
        if (_mathema_module(fn.__globals__.get("__name__"))
                and not self.mathema_is_project) or \
                _library_code(code.co_filename):
            return
        self.functions += 1
        if self.budget is not None and self.functions > self.budget:
            raise _Unread("the walk spent its budget")
        if time.monotonic() > self.deadline:
            raise _Unread("the walk ran past its wall-clock backstop")
        names: set = set()
        for c in _codes(code):
            names.update(c.co_names)
        env = fn.__globals__
        module = env.get("__name__", "")
        outer, self.home = self.home, env.get("__file__")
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
        self.home = outer

    def record(self, label: str, snapshot: str) -> None:
        self.found.setdefault(label, _short(snapshot))

    def value(self, v, label: str, names: set) -> None:
        if isinstance(v, _SCALARS):
            self.record(label, self.snapshot(v))
            return
        if isinstance(v, types.FunctionType):
            self.function(v)
            return
        if isinstance(v, types.ModuleType):
            self.module(v, names)
            return
        if isinstance(v, types.MethodType):
            self.value(v.__func__, label, names)
            self.value(v.__self__, f"{label}.<self>", names)
            return
        if isinstance(v, (staticmethod, classmethod)):
            self.value(v.__func__, label, names)
            return
        if isinstance(v, property):
            for part in (v.fget, v.fset, v.fdel):
                if part is not None:
                    self.value(part, label, names)
            return
        if isinstance(v, functools.partial):
            self.value(v.func, f"{label}.<func>", names)
            self.value(v.args, f"{label}.<args>", names)
            self.value(v.keywords, f"{label}.<keywords>", names)
            return
        if isinstance(v, type):
            self.cls(v, label, names)
            return
        if isinstance(v, (types.BuiltinFunctionType, types.BuiltinMethodType,
                          types.MethodDescriptorType,
                          types.WrapperDescriptorType)):
            return
        if id(v) in self.seen:
            return
        self.seen.add(id(v))
        wrapped = inspect.getattr_static(v, "__wrapped__", None)
        if wrapped is not None and callable(v):
            # a cache or another wrapper with no code of its own calls the
            # function it wraps
            self.value(wrapped, f"{label}.<wrapped>", names)
            return
        if isinstance(v, (list, set, dict)):
            # a mutable holding may change while the process runs (a cache
            # the code fills), so it stands as the source that defines
            # it; the code it holds is read
            items = list(v.values()) if isinstance(v, dict) else list(v)
            for item in items:
                if callable(item) and not isinstance(item, _SCALARS):
                    self.value(item, f"{label}.<held code>", names)
            self.record(label, _home_source(label, self.home))
            return
        if isinstance(v, (tuple, frozenset)):
            items = sorted(v, key=repr) if isinstance(v, frozenset) else v
            for i, item in enumerate(items):
                if not isinstance(item, _SCALARS):
                    self.value(item, f"{label}[{i}]", names)
            self.record(label, self.snapshot(v))
            return
        cls = type(v)
        if self.project_class(cls):
            self.cls(cls, f"{label}.<class>", names)
        self.record(label, self.snapshot(v))

    def snapshot(self, v, depth: int = 0) -> str:
        """A text standing for the value, the same while the value is: a
        number or text by its exact form, a container by its items, a
        function, class or module by its name (the walk reads its code),
        an object whose class keeps the default `repr` by its class and
        its attributes, any other object by its `repr`, which must not
        show an address."""
        if depth > 50:
            raise _Unread("a value is nested too deeply to read")
        if isinstance(v, int) and not isinstance(v, bool) and \
                v.bit_length() > 4000:
            return "int:" + hashlib.sha256(
                v.to_bytes((v.bit_length() + 8) // 8, "big", signed=True)).hexdigest()
        if isinstance(v, _SCALARS):
            return repr(v)
        if isinstance(v, (types.FunctionType, type, types.ModuleType,
                          types.BuiltinFunctionType)):
            module = v.__name__ if isinstance(v, types.ModuleType) else \
                getattr(v, "__module__", "?")
            return f"<{module}.{getattr(v, '__qualname__', '')}>"
        if isinstance(v, (list, tuple)):
            inner = ", ".join(self.snapshot(i, depth + 1) for i in v)
            return f"{type(v).__name__}[{inner}]"
        if isinstance(v, (set, frozenset)):
            inner = ", ".join(sorted(self.snapshot(i, depth + 1) for i in v))
            return f"{type(v).__name__}{{{inner}}}"
        if isinstance(v, dict):
            inner = ", ".join(f"{self.snapshot(k, depth + 1)}: "
                              f"{self.snapshot(i, depth + 1)}"
                              for k, i in v.items())
            return f"{type(v).__name__}{{{inner}}}"
        if type(v).__module__.split(".", 1)[0] == "numpy" and hasattr(v, "tobytes"):
            return (f"{type(v).__name__} {getattr(v, 'dtype', '')} "
                    f"{getattr(v, 'shape', '')} "
                    f"{hashlib.sha256(v.tobytes()).hexdigest()}")
        cls = type(v)
        if inspect.getattr_static(cls, "__repr__", None) is object.__repr__:
            try:
                held = object.__getattribute__(v, "__dict__")
            except AttributeError:
                held = None
            if isinstance(held, dict):
                return (f"<{cls.__module__}.{cls.__qualname__} "
                        f"{self.snapshot(dict(held), depth + 1)}>")
        try:
            text = repr(v)
        except Exception as e:
            raise _Unread(f"a value of type {type(v).__name__} has no "
                          f"readable form ({type(e).__name__})") from e
        if _ADDRESS.search(text):
            raise _Unread(f"a value of type {type(v).__name__} is shown by "
                          f"its address, not its contents")
        return text

    def project_class(self, cls) -> bool:
        from ._examine import _project_class
        try:
            return _project_class(cls)
        except Exception as e:
            raise _Unread(f"the class {getattr(cls, '__name__', '?')} could "
                          f"not be placed") from e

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
        if (_mathema_module(name) and not self.mathema_is_project) or \
                not isinstance(path, str) or _library_code(path):
            return
        if (id(module), frozenset(names)) in self.seen:
            return
        self.seen.add((id(module), frozenset(names)))
        held = module.__dict__
        outer, self.home = self.home, path
        for attr in sorted(names):
            if attr in held and not (attr.startswith("__") and attr.endswith("__")):
                self.value(held[attr], f"{name}.{attr}", names)
        self.home = outer


def _module_of(v):
    """The name of the module an object was defined in, or None."""
    import sys
    if isinstance(v, types.ModuleType):
        return v.__dict__.get("__name__")
    if isinstance(v, types.FunctionType):
        return v.__globals__.get("__name__")
    if isinstance(v, (staticmethod, classmethod)):
        return _module_of(v.__func__)
    cls = v if isinstance(v, type) else type(v)
    name = type.__dict__["__module__"].__get__(cls)
    return name if isinstance(name, str) and name in sys.modules else None


def _project_module(module, mathema_is_project: bool = False) -> bool:
    name = module.__dict__.get("__name__")
    path = module.__dict__.get("__file__")
    return (mathema_is_project or not _mathema_module(name)) and \
        isinstance(path, str) and \
        path.endswith(".py") and not _library_code(path)


def source_digest(fn) -> "tuple[str, int]":
    """Intent:
        The digest of the source files of every project module reachable
        from `fn` through module-level names (its own module, the module
        of each object its closure, defaults and globals hold, and so on
        from each such module), with how many modules it covers.
    """
    import sys
    starts = [inspect.unwrap(fn), fn]
    own = _mathema_module(getattr(starts[0], "__module__", None))
    names: set = set()
    for start in starts:
        code = getattr(start, "__code__", None)
        if code is not None:
            names.add(start.__globals__.get("__name__"))
            for cell in start.__closure__ or ():
                try:
                    names.add(_module_of(cell.cell_contents))
                except ValueError:
                    pass
            for held in (*(start.__defaults__ or ()),
                         *(start.__kwdefaults__ or {}).values()):
                names.add(_module_of(held))
    todo = [n for n in names if n in sys.modules]
    covered: dict = {}
    while todo:
        name = todo.pop()
        module = sys.modules.get(name)
        if name in covered or module is None or not _project_module(
                module, own):
            continue
        covered[name] = module.__dict__["__file__"]
        for held in list(module.__dict__.values()):
            try:
                found = _module_of(held)
            except Exception:
                continue
            if found and found not in covered:
                todo.append(found)
    digest = hashlib.sha256()
    for name in sorted(covered):
        digest.update(name.encode() + b"\0")
        try:
            with open(covered[name], "rb") as f:
                digest.update(hashlib.sha256(f.read()).digest())
        except OSError:
            digest.update(b"<unreadable>")
    return "sha256:" + digest.hexdigest(), len(covered)


def reached_values(fn, budget: "int | None" = None) -> list:
    """Intent:
        The `{"kind": "reached", ...}` entries for every module-level
        value the project code `fn` can run reads, sorted by where each
        is held; or, where the walk cannot read them value by value, one
        `SOURCES` entry holding `source_digest(fn)` and why.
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
            walk.value(start, "<function>", set())
    except (_Unread, RecursionError) as e:
        why = str(e) if isinstance(e, _Unread) else \
            "the reach is nested too deeply to read"
    except Exception as e:
        why = f"the walk failed ({type(e).__name__})"
    else:
        return [{"kind": "reached", "name": n, "value": walk.found[n]}
                for n in sorted(walk.found)], walk.functions
    digest, _count = source_digest(fn)
    return [{"kind": "reached", "name": SOURCES, "value": digest,
             "why": why}], walk.functions
