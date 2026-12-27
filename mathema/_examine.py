# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The strict examination of a function's effects, read from its source
without running it: what it writes outside the call, what hidden inputs
it reads, and what it does that cannot be read.

`examine(fn)` walks the body and every project function it reaches
(parsed once and cached; a call cycle is read to its least fixed point,
so what it finds does not depend on which member comes first), and
returns an `Effects`:

- a **write** is a store, a mutating method or a library call that
  changes something outside the call: an argument, a module-level value,
  a module attribute (`os.environ`, `sys.path`), the process (`os.chdir`,
  `print`), or the shared random generators (a draw from `random` or
  `numpy.random` at module level advances them);
- a **hidden read** is an input the arguments do not carry: the
  environment, the clock, the file system, a module-level value the
  module itself changes, a draw from a shared random generator;
- an **order-sensitive** call is a threaded reduction (a BLAS-backed
  `numpy.dot`, `@`, `numpy.linalg`), whose last bit is not known to be
  the same on every run: determinism cannot be decided past it;
- an **unknown** is anything the examination cannot read: a callee with
  no source and no purity entry, `getattr`, `setattr`, `exec`, `eval`,
  `globals()`, `__dict__`, a call of a function passed in, a method it
  has no entry for on an object from outside the call.

A local name bound to a parameter, a module-level value or a module
attribute (`ys = xs`, `e = os.environ`, `r = random`, an `import` inside
the body) is that same object, so a write through it is a write.
Arithmetic, comparisons and the other operators are read as pure: the
claim's domain fixes the argument types. Emitting a record on a standard
library logger is not a write; configuring logging is.

A generator passed in (`seed_parameter`) is the caller's: a draw from it
is neither a write nor a hidden read here.
"""
from __future__ import annotations

import ast
import builtins
import functools
import importlib
import importlib.util
import inspect
import os
import re
import sys
import sysconfig
import textwrap
import threading
import types
from dataclasses import dataclass, field, replace

from . import _effect_table as _tables


@dataclass(frozen=True)
class Site:
    """One thing the examination found: its kind ("write",
    "hidden_read", "unknown") and the sentence a witness or a note
    shows. `effect` names what kind of effect it is, where one is
    named, as an id of the effect vocabulary (:draft names, see
    `_effect_table.KINDS`): "files.write", "files.read", "net.connect",
    "proc.start", "state.set_env", "state.chdir", "state.write" (state
    the whole process keeps between calls), "state.args" (an argument),
    or "unknown". `path` is the path a file effect touches, as the body
    writes it, when the body shows it. `param` names the argument a
    method of unknown type is called on, whose type at the call would
    say which method it is. `per_call` marks state each call is given
    afresh and that ends with it: the decimal context (`_exits.user_call`).
    """
    kind: str
    text: str
    effect: str = ""
    path: str = ""
    param: str = ""
    per_call: bool = False


#: marks a label for an object that may come from outside the call
_MAYBE = "\u2063"


@dataclass
class Effects:
    """What a function's body, with the project functions it reaches,
    writes, reads from outside its arguments, and does that cannot be
    read."""
    writes: list = field(default_factory=list)
    hidden_reads: list = field(default_factory=list)
    order_sensitive: list = field(default_factory=list)
    unknowns: list = field(default_factory=list)
    #: writes that may reach an object from outside the call: they keep
    #: state safety from proven, and say nothing about what is read
    unknown_writes: list = field(default_factory=list)
    #: module-level names written, as (module, name)
    module_writes: set = field(default_factory=set)
    #: module-level names read whose value other code can change
    module_reads: set = field(default_factory=set)
    #: per site, the branch conditions that enclose it in the examined
    #: function, as (condition source, True for its body, False for its
    #: else), outermost first; a site in a project function it calls
    #: carries the conditions around that call
    guards: dict = field(default_factory=dict)
    #: the branch conditions around the statement being examined
    branch: tuple = ()
    #: the source of each `if` test in the function's own body, and of
    #: each inside a function defined in it
    own_tests: set = field(default_factory=set)
    nested_tests: set = field(default_factory=set)
    #: the parameters whose name holds the argument throughout the
    #: call: nothing in the function, at any depth, binds it again
    fixed_params: set = field(default_factory=set)
    #: writes the function makes to one of its own parameters, as
    #: (parameter, site): a caller decides whether what it passes there
    #: is its own object or one from outside the call
    arg_writes: list = field(default_factory=list)
    #: what the function's result may be: origins in the function's own
    #: terms, ("param", p) for a parameter it hands back, an outside
    #: value, or ("fresh",); `returns_exact` when every return hands
    #: back the same one
    returns: list = field(default_factory=list)
    returns_exact: bool = False
    #: assumptions a proof from this examination rests on
    assumes: set = field(default_factory=set)

    def add(self, site: Site) -> None:
        if _MAYBE in site.text:
            # a write through an object that may or may not come from
            # outside the call cannot be attributed: it is unknown
            site = replace(site, kind="unknown_write" if site.kind == "write"
                           else site.kind, text=site.text.replace(_MAYBE, ""))
        if site.kind in ("unknown", "unknown_write") and not site.effect:
            site = replace(site, effect="unknown")
        bucket = {"write": self.writes, "hidden_read": self.hidden_reads,
                  "order": self.order_sensitive,
                  "unknown": self.unknowns,
                  "unknown_write": self.unknown_writes}[site.kind]
        if site not in bucket:
            bucket.append(site)
            self.guards[site] = self.branch
        else:
            # reached under other conditions as well: the conditions
            # every way to it shares still enclose it
            seen = self.guards.get(site, ())
            shared = 0
            while (shared < min(len(seen), len(self.branch))
                   and seen[shared] == self.branch[shared]):
                shared += 1
            self.guards[site] = seen[:shared]

    def merge(self, other: "Effects") -> None:
        for site in (*other.writes, *other.hidden_reads,
                     *other.order_sensitive, *other.unknowns,
                     *other.unknown_writes):
            self.add(site)
        self.module_writes |= other.module_writes
        self.module_reads |= other.module_reads
        self.assumes |= other.assumes

    def settle(self) -> None:
        """A module-level value both read and written in the call is a
        hidden read: the next call sees what this one left there."""
        for module, name, text in sorted(self.module_reads):
            if (module, name) in self.module_writes:
                read = [u for u in self.unknowns if u.text == text]
                self.unknowns = [u for u in self.unknowns if u.text != text]
                # the hidden read sits where the value is read
                around, self.branch = self.branch, (
                    self.guards.get(read[0], ()) if read else ())
                self.add(Site("hidden_read", text.replace(
                    ", a value other code can change",
                    ", which the call also changes"), "state.write"))
                self.branch = around


# --- the purity table --------------------------------------------------------

_PURE_BUILTINS = frozenset(n for n in _tables.names(entry="pure")
                           if "." not in n)
_UNREADABLE_BUILTINS = {n: _tables.definition(n).said
                        for n in _tables.names(entry="unreadable")
                        if "." not in n}
_WRITING_BUILTINS = {n: _tables.definition(n).said for n in ("print", "input")}
#: library functions that return an object other code shares
_SHARED_RESULTS = _tables.names(flag="shared_result")
#: what a library function returns, as a type's qualified name
_RETURNS = _tables.callables("returns")
#: numpy's pure callables
_NUMPY_PURE = frozenset(n for n in _tables.names(entry="pure")
                        if n.startswith("numpy."))
#: the type of the shared object each of `_SHARED_RESULTS` returns
_SHARED_TYPES = {n: _tables.definition(n).returns for n in _SHARED_RESULTS
                 if _tables.definition(n).returns}

#: every callable examine reads, by qualified name, with its entry
_ENTRIES = _tables.entries()

#: how each effect entry is said: the site's kind, its effect, and the
#: words after "which"
_SAID = {
    "read": ("hidden_read", "state.read",
             "reads an input its arguments do not carry"),
    "write": ("write", "state.write", "changes process-wide state"),
    "env_write": ("write", "state.set_env",
                  "changes the environment or the working folder"),
    "file_write": ("write", "files.write", "writes to the file system"),
    "file_read": ("hidden_read", "files.read", "reads the file system"),
    "network": ("write", "net.connect", "connects to another computer"),
    "subprocess": ("write", "proc.start", "starts or signals another program"),
    "native": ("unknown", "code.native",
               "loads native code mathema cannot read"),
    "print": ("write", "msg.print", "writes to standard output"),
    "wait": ("unknown", "env.wait", "waits, and no cap stops a wait"),
    "input": ("hidden_read", "msg.read_input", "reads standard input"),
}
#: keywords that name a file
_PATH_KEYWORDS = frozenset({"file", "fname", "filename", "path",
                            "path_or_buf", "path_or_buffer", "buf", "fp",
                            "src", "dst"})
#: the argument a callback-taking call calls, where it is not the first
_CALLABLE_AT = {n: a for n, a in _tables.callables("at").items()
                if n not in _tables.names(flag="calls_argument")}
#: keywords that pass a callable
_CALLABLE_KEYWORDS = frozenset({"func", "function", "key", "repl", "stop",
                                "pyfunc", "func1d", "funclist", "arg",
                                "predicate"})
#: builtins that call the callable they are given, by its position
_BUILTIN_CALLBACKS = {n: _tables.definition(n).at
                      for n in _tables.names(flag="calls_argument")}


def _is_ufunc(obj) -> bool:
    """Whether `obj` is a numpy ufunc (scipy.special's functions are
    too): it computes elementwise from its arguments and changes nothing
    but an `out=` it is given."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(obj, numpy.ufunc)


def _entry_of(obj, qualified: str, written: "str | None" = None):
    """The entry of a library callable (`_effect_table`), by its
    qualified name or the name the body calls it by, or None."""
    for name in (qualified, written):
        if name and name in _ENTRIES:
            return _ENTRIES[name]
    if _is_ufunc(obj):
        return "pure"
    if isinstance(obj, type) and issubclass(obj, ast.AST):
        # building a syntax node stores its fields and does nothing else
        return "pure"
    return None


def _instances_callable(cls) -> bool:
    """Whether an instance of `cls` can be called: its class defines
    `__call__`."""
    return any("__call__" in vars(k) for k in (_mro(cls) if isinstance(cls, type) else ())
               if k is not object)


#: method names that change the object they are called on
_MUTATING_METHODS = _tables.names(space="method", entry="mutates")
#: methods of an array, a frame or a series that return a new object and
#: leave the receiver as it was
_ARRAY_RETURNING_METHODS = _tables.names(space="method",
                                         flag="array_returns_new")
#: method names that read and do not change the object, on a receiver
#: made in the call by an operator or a literal
_READING_METHODS = _tables.names(space="method", entry="pure")
#: draws, on a generator object: reading methods that advance it
_DRAW_METHODS = _tables.names(space="method", flag="draw")
_EMIT_METHODS = _tables.names(space="method", flag="emit")


def _draws_shared_generator(obj) -> bool:
    """Whether `obj` is a method of the process-wide generator of
    `random` or of `numpy.random`'s legacy global state."""
    owner = _static_value(obj, "__self__")
    if owner is None:
        return False
    stdlib = sys.modules.get("random")
    if stdlib is not None and owner is getattr(stdlib, "_inst", None):
        return True
    mtrand = getattr(sys.modules.get("numpy.random"), "mtrand", None)
    return mtrand is not None and owner is getattr(mtrand, "_rand", None)


def _module_named(name: str):
    """The module `name` names when the process has loaded it, else
    None. The examination loads no module except one on the list whose
    import runs nothing observable (`_effect_table.IMPORT_PURE_MODULES`),
    which it reads as a top-level import of it would."""
    if not name:
        return None
    held = sys.modules.get(name)
    if held is None and name in _tables.IMPORT_PURE_MODULES:
        try:
            held = importlib.import_module(name)
        except Exception:
            return None
    return held


#: a module's own namespace, read without its type's attribute lookup
_MODULE_DICT = types.ModuleType.__dict__["__dict__"]
#: a class's method resolution order, module and qualified name, read by
#: `type`'s own descriptors rather than through its metaclass
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_MODULE = type.__dict__["__module__"]
_TYPE_QUALNAME = type.__dict__["__qualname__"]
_TYPE_DICT = type.__dict__["__dict__"]


def _mro(cls) -> tuple:
    """`cls`'s method resolution order, read by `type`'s descriptor."""
    return _TYPE_MRO.__get__(cls)
_ABSENT = object()


def _module_attribute(module, name: str):
    """The value `module` holds under `name`, read from its namespace
    without running its `__getattr__` or a property of its class: the
    entry in its `__dict__`, else the loaded submodule `module.name`,
    else `_ABSENT`."""
    try:
        held = _MODULE_DICT.__get__(module)
    except Exception:
        return _ABSENT
    if not isinstance(held, dict):
        return _ABSENT
    if type(module) is not types.ModuleType and any(
            name in vars(k) or _own_hook(k, "__getattribute__")
            for k in _mro(type(module))
            if k not in (types.ModuleType, object)):
        # a module whose own class defines the name, or hooks lookup,
        # may answer with code of its own
        return _ABSENT
    if name in held:
        return held[name]
    own = held.get("__name__")
    if isinstance(own, str):
        sub = sys.modules.get(f"{own}.{name}")
        if sub is not None:
            return sub
    return _ABSENT


#: descriptors implemented in C, whose `__get__` runs no Python code
_C_DESCRIPTORS = (types.MethodDescriptorType, types.GetSetDescriptorType,
                  types.MemberDescriptorType, types.WrapperDescriptorType,
                  types.ClassMethodDescriptorType)
#: a member whose read would run code examine does not run
_UNREAD = object()


class _Unreadable:
    """Stands for a module-level value whose type defines its own
    `__getattribute__`: even a type test on it (`isinstance`) runs that
    code, so examine holds this instead and reads every use of it as
    unknown."""

    def __init__(self, name: str) -> None:
        self.name = name


def _logger_types() -> tuple:
    """`logging`'s logger types when the process has loaded `logging`,
    else no type: an object cannot be a logger before then."""
    logging = sys.modules.get("logging")
    return (logging.Logger, logging.LoggerAdapter) if logging else ()


def _hooks_attributes(cls) -> bool:
    """Whether attribute lookup on an instance of `cls` may run Python
    code of its own: a class on its method resolution order defines
    `__getattr__`, or a `__getattribute__` other than `object`'s or
    `type`'s."""
    return any(_own_hook(k, "__getattr__") or _own_hook(k, "__getattribute__")
               for k in _mro(cls))


def _own_hook(cls, name: str) -> bool:
    """Whether `cls` itself defines the attribute hook `name` in Python
    (or by any object other than a slot implemented in C)."""
    held = vars(cls).get(name)
    return held is not None and not isinstance(
        held, (types.WrapperDescriptorType, types.MethodDescriptorType))


def _type_tests_run_code(value) -> bool:
    """Whether a type test on `value` (`isinstance`) may run Python code
    of its own: its class defines `__getattribute__` or `__class__`,
    which the test reads when the type does not match."""
    return any(_own_hook(k, "__getattribute__") or (
        k is not object and "__class__" in vars(k))
        for k in _mro(type(value)))


def _annotation_text(fn, param: str) -> str:
    """The text of `fn`'s annotation of `param`: the text as written, or
    the rendering of a plain class or a typing form, whose rendering
    runs no code of the program's; "" for anything else."""
    try:
        note = inspect.signature(fn).parameters[param].annotation
    except (TypeError, ValueError, KeyError):
        return ""
    if type(note) is str:
        return note
    if type(note) is type or _TYPE_MODULE.__get__(type(note)) in (
            "typing", "types"):
        return str(note)
    return ""


def _reads_run_code(obj) -> bool:
    """Whether reading attributes of `obj` may run Python code of its
    own: its type (a class's metaclass) hooks attribute lookup
    (`_hooks_attributes`), or, for a class, its metaclass defines a
    property or another descriptor that is not a plain function or a
    descriptor implemented in C."""
    meta = type(obj)
    if _hooks_attributes(meta):
        return True
    if not isinstance(obj, type):
        return False
    for k in _mro(meta):
        if k in (type, object):
            continue
        for value in vars(k).values():
            if isinstance(value, (types.FunctionType, staticmethod,
                                  classmethod, *_C_DESCRIPTORS)):
                continue
            if hasattr(type(value), "__get__"):
                return True
    return False


def _static_value(obj, name: str, default=None):
    """`_static_member` with `default` in place of `_ABSENT` and
    `_UNREAD`."""
    found = _static_member(obj, name)
    return default if found is _ABSENT or found is _UNREAD else found


def _enum_member(obj, name: str):
    """Intent:
        Without running code, a member of an enum class read by its name
        (`Side.BUY`, from the class's own `_member_map_`), or the `value`
        or `name` of an enum member where the enum module's own property
        answers it; `_ABSENT` for anything else.
    """
    import enum
    if issubclass(type(obj), enum.EnumMeta):
        members = _TYPE_DICT.__get__(obj).get("_member_map_")
        if isinstance(members, dict) and name in members:
            return members[name]
        return _ABSENT
    if name in ("value", "name") and issubclass(type(type(obj)),
                                                 enum.EnumMeta):
        found = next((vars(k)[name] for k in _mro(type(obj))
                      if name in vars(k)), None)
        if found is not None and found is vars(enum.Enum).get(name):
            own = object.__getattribute__(obj, "__dict__")
            return own.get(f"_{name}_", _ABSENT)
    return _ABSENT


def _static_member(obj, name: str):
    """The value `obj.name` has, read without running any code: from
    the namespaces `inspect.getattr_static` reads, a plain function
    bound to its instance, a staticmethod or classmethod unwrapped, and
    a descriptor implemented in C read through its `__get__`. A module
    is read by `_module_attribute`. `_ABSENT` when no namespace holds
    the name; `_UNREAD` when reading it would run code: the object's
    type (a class's metaclass) hooks attribute lookup
    (`_hooks_attributes`), or the value is any other descriptor (a
    property, a Python `__get__`)."""
    if type(obj) is _Unreadable:
        return _UNREAD
    exits = sys.modules.get("mathema._exits")
    if exits is not None and type(obj) is exits._ExitsAsRaise:
        # core's own exit wrapper: its function, read from the wrapper's
        # own namespace, answers for it
        own = object.__getattribute__(obj, "__dict__")
        if name in own:
            return own[name]
        if name in vars(exits._ExitsAsRaise):
            found = inspect.getattr_static(obj, name)
            return types.MethodType(found, obj) if isinstance(
                found, types.FunctionType) else found
        inner = own.get("__wrapped__", _ABSENT)
        found = _static_member(inner, name) if inner is not _ABSENT \
            else _ABSENT
        # what neither the wrapper nor its function holds is unknown
        return _UNREAD if found is _ABSENT else found
    realising = sys.modules.get("mathema.runtime_types")
    if realising is not None and type(obj) is realising._Realising:
        # core's wrapper that realises drawn arguments: its own namespace,
        # then its class, then, as its `__getattr__` does, the function
        own = object.__getattribute__(obj, "__dict__")
        if name in own:
            return own[name]
        if any(name in vars(k) for k in _mro(realising._Realising)):
            found = inspect.getattr_static(obj, name)
            return types.MethodType(found, obj) if isinstance(
                found, types.FunctionType) else found
        return _static_member(own["_fn"], name) if "_fn" in own \
            else _UNREAD
    if type(obj) is types.ModuleType or isinstance(obj, types.ModuleType):
        return _module_attribute(obj, name)
    member = _enum_member(obj, name)
    if member is not _ABSENT:
        return member
    if _hooks_attributes(type(obj)) or (
            isinstance(obj, type) and _reads_run_code(obj)):
        return _UNREAD
    try:
        value = inspect.getattr_static(obj, name)
    except AttributeError:
        if type(obj) is types.MethodType:
            # a bound method answers for its function what it does not
            # hold itself
            return _static_member(obj.__func__, name)
        return _ABSENT
    is_class = isinstance(obj, type)
    owner = obj if is_class else type(obj)
    if is_class and not any(vars(k).get(name, _ABSENT) is value
                            for k in _mro(obj)):
        # found on the metaclass: it binds to the class as an instance
        is_class, owner = False, type(obj)
    if isinstance(value, staticmethod):
        return value.__func__
    if isinstance(value, classmethod):
        return types.MethodType(value.__func__, owner)
    if isinstance(value, types.FunctionType):
        on_class = any(vars(k).get(name) is value for k in _mro(owner))
        return types.MethodType(value, obj) if on_class and not is_class \
            else value
    if isinstance(value, _C_DESCRIPTORS):
        try:
            return value.__get__(None if is_class else obj, owner)
        except Exception:
            return _ABSENT
    if hasattr(type(value), "__get__"):
        return _UNREAD
    return value


def _static_hint(fn, param: str):
    """The type `fn`'s annotation of `param` names, read without
    evaluating annotation text: an annotation already evaluated is taken
    as it is; one written as text is parsed, and only names (from the
    function's globals or the builtins), dotted attributes and
    subscripts are resolved (`_hint_node`). Anything else, or a name
    that does not resolve, gives None."""
    fn = _static_value(fn, "__func__", fn)
    annotations = _static_value(fn, "__annotations__")
    if type(annotations) is not dict:
        return None
    raw = annotations.get(param)
    if raw is None or _type_tests_run_code(raw):
        return None
    if type(raw) is not str:
        return raw
    names = _static_value(fn, "__globals__")
    if type(names) is not dict:
        return None
    return _hint_node(raw, names, 0)


#: modules whose generic types and special forms build a hint by
#: subscription without running project code
_HINT_MODULES = frozenset({"builtins", "typing", "collections.abc",
                           "types", "collections"})


def _hint_node(node, names: dict, depth: int):
    """The value an annotation's syntax names (`_static_hint`), or None:
    a text is parsed and read again, a name is looked up in `names` then
    the builtins, an attribute is read by `_static_member`, and a
    subscript is applied only to a type or special form of the standard
    library's typing modules (`_HINT_MODULES`)."""
    if depth > 8:
        return None
    if isinstance(node, str):
        try:
            node = ast.parse(node.strip(), mode="eval").body
        except SyntaxError:
            return None
    if isinstance(node, ast.Constant):
        if node.value is None:
            return type(None)
        if node.value is Ellipsis:
            return Ellipsis
        if isinstance(node.value, str):
            return _hint_node(node.value, names, depth + 1)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        import typing
        sides = [_hint_node(node.left, names, depth + 1),
                 _hint_node(node.right, names, depth + 1)]
        # built only from plain types and typing's own forms, so no
        # metaclass `__or__` runs
        if any(side is None or not (
                type(side) is type or _TYPE_MODULE.__get__(type(side))
                in ("typing", "types")) for side in sides):
            return None
        try:
            return typing.Union[sides[0], sides[1]]
        except Exception:
            return None
    if isinstance(node, ast.Name):
        found = names[node.id] if node.id in names \
            else vars(builtins).get(node.id)
        return None if _type_tests_run_code(found) else found
    if isinstance(node, ast.Attribute):
        base = _hint_node(node.value, names, depth + 1)
        if base is None:
            return None
        found = _static_member(base, node.attr)
        return None if found is _ABSENT or found is _UNREAD else found
    if isinstance(node, ast.Subscript):
        base = _hint_node(node.value, names, depth + 1)
        parts = node.slice.elts if isinstance(node.slice, ast.Tuple) \
            else [node.slice]
        args = [_hint_node(p, names, depth + 1) for p in parts]
        if base is None or any(a is None for a in args):
            return None
        # the module a type names for itself, read by `type`'s own
        # descriptor rather than through the type's attribute lookup
        module = _TYPE_MODULE.__get__(
            base if isinstance(base, type) else type(base))
        if module not in _HINT_MODULES:
            return None
        try:
            return base[tuple(args) if len(args) > 1 else args[0]]
        except Exception:
            return None
    return None


def _import_pure(name: str, module) -> bool:
    """Whether a body import of `name`, bound to `module`, is read
    through that module: it is on the list of modules whose import runs
    nothing observable (`_effect_table.IMPORT_PURE_MODULES`), the
    process has loaded it under that name, and it is a module of the
    standard library or an installed package with a file, or one built
    into the interpreter."""
    if name not in _tables.IMPORT_PURE_MODULES or \
            type(module) is not types.ModuleType:
        return False
    try:
        held = _MODULE_DICT.__get__(module)
    except Exception:
        return False
    if held.get("__name__") != name and not (
            name in ("os.path",) and held.get("__name__") in (
                "posixpath", "ntpath")):
        return False
    if _project_module(module):
        return False
    return bool(held.get("__file__")) or name in sys.builtin_module_names


def _clock_word(node, words=("now", "today")) -> bool:
    """Whether a node is a text or bytes literal that is one of `words`
    in any case and with any surrounding space."""
    if not isinstance(node, ast.Constant):
        return False
    value = node.value
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    return isinstance(value, str) and value.strip().lower() in words


def _datetime_spelling(text: str) -> bool:
    """Whether a dtype's spelling names datetime64: "datetime64" or
    "M8" with any unit and byte order, or the bare "M"."""
    text = text.strip().lstrip("<>=|")
    return text == "M" or text.startswith(("M8", "datetime64"))


def _value_dtype_kind(value) -> str:
    """Whether a module-level value given as a dtype is datetime64, by
    its kind for a numpy dtype, its name for a type, and its spelling
    for a text: "datetime", "other" or "unknown"."""
    if isinstance(value, str):
        return "datetime" if _datetime_spelling(value) else "other"
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.dtype):
        fields = value.fields or {}
        kinds = {value.kind, *(f[0].kind for f in fields.values())}
        return "datetime" if "M" in kinds else "other"
    if isinstance(value, type):
        if "datetime64" in value.__name__.lower():
            return "datetime"
        if value.__module__ == "builtins" or (
                numpy is not None and issubclass(value, numpy.generic)):
            return "other"
    return "unknown"


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return _MISSING_LITERAL


_MISSING_LITERAL = object()


def _project_module(module) -> bool:
    """Whether a loaded module is project source: a Python file outside
    the standard library and the installed packages."""
    path = getattr(module, "__file__", None) if module is not None else None
    if not path:
        return False
    return not _library_file(path, _INSTALLED)


def _library_roots(directories) -> tuple:
    """The library directories `directories`, each both as written
    (made absolute) and with its symbolic links resolved."""
    roots: set[str] = set()
    for found in directories:
        roots.update((os.path.abspath(found), os.path.realpath(found)))
    return tuple(sorted(roots))


def _library_file(path: str, roots: tuple) -> bool:
    """Whether the file `path`, read as written (made absolute), lies
    under one of the library directories `roots` (`_library_roots`,
    each as written and resolved): an interpreter may name its standard
    library through a link while its modules' files carry the resolved
    path. The file's own path is not resolved, so a project file reached
    through a link into a library directory stays project source."""
    path = os.path.abspath(path)
    return any(path.startswith(root + os.sep) for root in roots)


def _installed_paths() -> tuple:
    return _library_roots(
        found for key in ("stdlib", "platstdlib", "purelib", "platlib")
        if (found := sysconfig.get_paths().get(key)))


_INSTALLED = _installed_paths()


def _project_source(fn, python_body: bool = False) -> "ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None":
    """The parsed definition of a project function (Python source outside
    the standard library and the installed packages), or None, as for a
    callable standing for a function another frontend read
    (`analysis.foreign_body`) unless `python_body` asks for its own
    Python body."""
    from .analysis import foreign_body
    if not python_body and foreign_body(fn):
        return None
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    path = os.path.abspath(code.co_filename)
    if _library_file(path, _INSTALLED):
        return None
    try:
        # the code object's own source: the function's would follow
        # __wrapped__ past a decorator's wrapper
        source = textwrap.dedent(inspect.getsource(code))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Lambda)):
            return node
    return None


def _generated_init(cls) -> bool:
    """Whether `cls` is a dataclass whose `__init__` the dataclasses
    module generated (it has no source file of its own)."""
    import dataclasses
    init = cls.__dict__.get("__init__")
    code = getattr(init, "__code__", None)
    return dataclasses.is_dataclass(cls) and code is not None and \
        code.co_filename.startswith("<")


def _construction_unread(cls) -> "str | None":
    """What building `cls` runs besides its `__init__`, as text, or None
    when calling it runs only `type.__call__`, `object.__new__` and the
    `__init__`: a metaclass `__call__`, a `__new__` other than
    `object.__new__`, or a `__del__` that runs when the object is
    dropped."""
    if type(cls).__call__ is not type.__call__:
        return "whose metaclass defines __call__"
    if getattr(cls, "__new__", None) is not object.__new__:
        return "whose __new__ runs when it is built"
    if any("__del__" in vars(k) for k in _mro(cls) if k is not object):
        return "whose __del__ runs when the object is dropped"
    return None


def _store_hooks(cls) -> "str | None":
    """What storing or reading an attribute on an instance of `cls`
    runs besides the plain store, as text, or None: a `__setattr__`
    other than `object`'s, a `__getattr__` or `__getattribute__`
    (`_hooks_attributes`), or a class-level descriptor with `__set__`
    or `__delete__` other than a property with neither setter nor
    deleter."""
    if cls.__setattr__ is not object.__setattr__:
        return "whose __setattr__ runs at each store"
    if _hooks_attributes(cls):
        return "whose attribute lookup runs its own code"
    for k in _mro(cls):
        if k is object:
            continue
        for value in vars(k).values():
            if isinstance(value, property) and value.fset is None and \
                    value.fdel is None:
                continue
            if hasattr(type(value), "__set__") or hasattr(
                    type(value), "__delete__"):
                if isinstance(value, _C_DESCRIPTORS):
                    continue
                return "whose class holds a descriptor that runs code " \
                       "when an attribute is stored"
    return None


def _dataclass_unread(cls) -> "str | None":
    """What building the dataclass `cls` by its generated `__init__`
    runs besides storing its fields, as text, or None: the class is
    made by a metaclass, adds `__new__` or `__del__`
    (`_construction_unread`), adds `__setattr__` and is not frozen, or a
    field's class-level default is a descriptor whose `__set__` the
    store runs."""
    import dataclasses
    if type(cls) is not type:
        return "whose class is made by a metaclass"
    unread = _construction_unread(cls)
    if unread is not None:
        return unread
    if _hooks_attributes(cls):
        return "whose attribute lookup runs its own code"
    params = getattr(cls, "__dataclass_params__", None)
    if cls.__setattr__ is not object.__setattr__ and not getattr(
            params, "frozen", False):
        return "whose __setattr__ runs at each field it stores"
    for f in dataclasses.fields(cls):
        for k in _mro(cls):
            if f.name in vars(k):
                if hasattr(type(vars(k)[f.name]), "__set__"):
                    return (f"whose field {f.name} is a descriptor that "
                            f"runs __set__ when it is stored")
                break
    return None


def _project_class(cls) -> bool:
    """Whether a class is defined in project source, outside the
    standard library and the installed packages."""
    named = _static_value(cls, "__module__")
    module = sys.modules.get(named) if isinstance(named, str) else None
    path = _module_attribute(module, "__file__") if module is not None \
        else None
    if not isinstance(path, str) or not path:
        return False
    return not _library_file(path, _INSTALLED)


def _dotted(node) -> "str | None":
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _qualified(obj) -> "str | None":
    """`module.name` for a function, class or module reached by name."""
    if isinstance(obj, types.ModuleType):
        return obj.__name__
    if _draws_shared_generator(obj):
        owner = obj.__self__
        stdlib = sys.modules.get("random")
        base = ("random" if stdlib is not None
                and owner is getattr(stdlib, "_inst", None) else "numpy.random")
        return f"{base}.{_static_value(obj, '__name__', '')}"
    module = _static_value(obj, "__module__") or ""
    name = _static_value(obj, "__qualname__") or _static_value(
        obj, "__name__", "")
    if issubclass(type(obj), type) and not (module and name):
        # a class whose metaclass hooks lookup: the names type itself keeps
        module, name = _TYPE_MODULE.__get__(obj), _TYPE_QUALNAME.__get__(obj)
    if not isinstance(module, str) or not isinstance(name, str):
        return None
    if module in ("posix", "nt"):
        module = "os"
    if module in ("_operator", "_bisect", "_heapq") and \
            sys.modules.get(module[1:]) is not None and _module_attribute(
                sys.modules[module[1:]], name) is obj:
        # the C module behind operator, bisect and heapq, read under the
        # public name that holds the same callable
        module = module[1:]
    if module in ("posixpath", "ntpath", "genericpath"):
        module = "os.path"
    if module in ("_py_warnings", "_warnings"):
        # the warnings module's implementation (`_py_warnings` from
        # Python 3.14), read under its public name
        module = "warnings"
    if module in ("_decimal", "_pydecimal") and getattr(
            sys.modules.get("decimal"), name, None) is obj:
        # decimal's implementation (`_decimal.getcontext` from Python
        # 3.14), read under its public name
        module = "decimal"
    if module == "builtins":
        return name
    if module.startswith("numpy.random"):
        module = "numpy.random"
    elif module.startswith("numpy.linalg"):
        module = "numpy.linalg"
    elif module.startswith("numpy.ma"):
        module = "numpy.ma"
    elif module.startswith("numpy"):
        module = "numpy"
    if obj is os.environ:
        return "os.environ"
    if module and name and module.count(".") and not module.startswith(
            "os."):
        module = _public_module(obj, module, name)
    return f"{module}.{name}" if module and name else None


def _public_module(obj, module: str, name: str) -> str:
    """The shortest module on `module`'s path that has `obj` under
    `name` (`pandas` for `pandas.core.frame.DataFrame`, `scipy.special`
    for `scipy.special._basic.comb`), else `module`."""
    parts = module.split(".")
    for end in range(1, len(parts)):
        prefix = ".".join(parts[:end])
        held = sys.modules.get(prefix)
        try:
            if held is not None and _module_attribute(held, name) is obj:
                return prefix
        except Exception:
            return module
    return module


def _immutable(value) -> bool:
    if isinstance(value, (int, float, complex, str, bytes, bool,
                          type(None), range, frozenset)):
        return True
    if isinstance(value, tuple):
        return all(_immutable(v) for v in value)
    return False


_CACHE: dict = {}

#: how many times a call cycle is examined before it is reported as not
#: settling
_ROUNDS_TO_SETTLE = 32


class _UnderWay(threading.local):
    """The examinations under way in this thread: `depth`, each open
    function by its key and its place on the stack; `low`, per open
    function, the lowest place on the stack its examination has read;
    `reading`, what the last round of a cycle gave for each member;
    `finished`, the results of this round that rest on a member still
    open, with the lowest place each read."""

    def __init__(self) -> None:
        self.depth: dict = {}
        self.low: list = []
        self.reading: dict = {}
        self.finished: dict = {}


_UNDER_WAY = _UnderWay()


#: library functions that hand back their first argument itself when
#: it is already what they would make (an array of the asked type)
_ALIASING = _tables.names(flag="aliasing")


def _SHALLOW_COPIES() -> tuple:
    """The calls that make a new container holding the elements of the
    one they are given (the elements themselves are not copied)."""
    import copy
    return (list, tuple, sorted, dict, set, frozenset, reversed, copy.copy)


_TYPE_SUBCLASSES = type.__dict__["__subclasses__"]


def _subclasses(cls) -> "list | None":
    """Every class defined so far that inherits from `cls`, read by
    `type`'s own `__subclasses__`, or None when they cannot be listed."""
    found, todo = [], [cls]
    try:
        while todo:
            for sub in _TYPE_SUBCLASSES(todo.pop()):
                if sub not in found:
                    found.append(sub)
                    todo.append(sub)
    except TypeError:
        return None
    return found


#: the dunder a comparison calls on its left operand, and the one it
#: calls on its right operand when that is reflected
_COMPARE_DUNDERS = {
    ast.Eq: ("__eq__", "__eq__"), ast.NotEq: ("__ne__", "__ne__"),
    ast.Lt: ("__lt__", "__gt__"), ast.LtE: ("__le__", "__ge__"),
    ast.Gt: ("__gt__", "__lt__"), ast.GtE: ("__ge__", "__le__")}
#: builtins that iterate their first argument
_ITERATING_BUILTINS = frozenset({
    "iter", "list", "tuple", "set", "frozenset", "sorted", "sum", "min",
    "max", "any", "all", "enumerate", "zip", "dict", "map", "filter"})

#: the name of the dunder each binary operator calls, without its
#: underscores
_BINARY_DUNDERS = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.MatMult: "matmul",
    ast.Div: "truediv", ast.FloorDiv: "floordiv", ast.Mod: "mod",
    ast.Pow: "pow", ast.LShift: "lshift", ast.RShift: "rshift",
    ast.BitOr: "or", ast.BitXor: "xor", ast.BitAnd: "and"}

#: constructors that wrap the data they are given when asked not to copy
_WRAP_UNLESS_COPIED = ("numpy.array", "numpy.meshgrid", "pandas.array",
                       "pandas.DataFrame", "pandas.Series", "pandas.Index")


def _tabled_object(name: str):
    """The object a name in `_effect_table.SIGNATURES` names, read from
    its loaded module's and type's own dicts, else None."""
    owner, _, member = name.partition("#")
    module, _, attr = owner.rpartition(".")
    held = sys.modules.get(module)
    found = vars(held).get(attr) if held is not None else None
    if member:
        found = vars(found).get(member) if isinstance(found, type) else None
    return found


def _layout_signature(layout: tuple) -> inspect.Signature:
    """The signature a layout in `_effect_table.SIGNATURES` writes."""
    P = inspect.Parameter
    params: list[inspect.Parameter] = []
    kind = P.POSITIONAL_OR_KEYWORD
    for word in layout:
        if word == "/":
            params = [p.replace(kind=P.POSITIONAL_ONLY) for p in params]
        elif word == "*":
            kind = P.KEYWORD_ONLY
        elif word.startswith("**"):
            params.append(P(word[2:], P.VAR_KEYWORD))
        elif word.startswith("*"):
            params.append(P(word[1:], P.VAR_POSITIONAL))
            kind = P.KEYWORD_ONLY
        else:
            params.append(P(word, kind))
    return inspect.Signature(params)


def _tabled_entry(obj) -> "tuple | None":
    """The `(layout, marks)` `_effect_table.SIGNATURES` lists for `obj`
    itself, when the installed library's `major.minor` version is one
    its layout was checked against, else None."""
    for name, (layout, marks, (library, versions)) in \
            _tables.SIGNATURES.items():
        if _tabled_object(name) is not obj:
            continue
        held = sys.modules.get(library)
        version = vars(held).get("__version__") if held is not None else None
        if not isinstance(version, str) or \
                ".".join(version.split(".")[:2]) not in versions:
            return None
        return layout, marks
    return None


def _tabled_signature(obj) -> "inspect.Signature | None":
    """The signature `_effect_table.SIGNATURES` lists for `obj`
    (`_tabled_entry`), else None."""
    entry = _tabled_entry(obj)
    return _layout_signature(entry[0]) if entry is not None else None


def _unmarked_arguments(obj, node: ast.Call, receiver: bool) -> list:
    """The parameters of `obj`, a callable python reads no signature
    from, that `node` gives an argument for and its layout in
    `_effect_table.SIGNATURES` does not mark: each such argument is
    unknown. A starred argument, a `**` mapping, or an argument the
    layout has no place for is "*". `receiver` when `node` calls a
    method, whose receiver is not among its arguments."""
    try:
        inspect.signature(obj)
        return []
    except (TypeError, ValueError):
        entry = _tabled_entry(obj)
    if entry is None:
        return []
    P = inspect.Parameter
    params = list(_layout_signature(entry[0]).parameters.values())
    params = params[1:] if receiver else params
    by_position = [p.name for p in params
                   if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    by_keyword = {p.name for p in params
                  if p.kind in (P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY)}
    given = [by_position[at] if at < len(by_position)
             and not isinstance(a, ast.Starred) else "*"
             for at, a in enumerate(node.args)]
    given += [k.arg if k.arg in by_keyword else "*" for k in node.keywords]
    return [name for name in dict.fromkeys(given)
            if entry[1].get(name) not in ("pure", "aliasing", "write")]


def _signature_of(obj) -> "inspect.Signature | None":
    """`inspect.signature(obj)`, else the signature the effect table
    lists for it (`_tabled_signature`), else None: unknown."""
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return _tabled_signature(obj)


def _param_position(obj, name: str) -> "int | None":
    """The position of a callable's parameter `name`, when it can be
    passed by position, else None, also for a callable whose attribute
    reads may run code (`_reads_run_code`)."""
    if _reads_run_code(obj):
        return None
    sig = _signature_of(obj)
    if sig is None:
        return None
    params = list(sig.parameters.values())
    for at, param in enumerate(params):
        if param.name == name:
            return at if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD) else None
    return None


def _first_parameter(obj) -> "str | None":
    """The name of a callable's first parameter, or None, also for one
    whose attribute reads may run code (`_reads_run_code`)."""
    if _reads_run_code(obj):
        return None
    try:
        params = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return None
    return params[0].name if params else None


def _returns_its_argument(qualified: str, node: ast.Call,
                          obj=None) -> bool:
    """Whether a call of `qualified` may return its first argument
    itself, or an object over its data: an aliasing numpy function, or a
    constructor (`_WRAP_UNLESS_COPIED`) given `copy` other than the
    literal True, by keyword or by position."""
    if qualified in _ALIASING:
        return True
    if qualified in _WRAP_UNLESS_COPIED:
        given = [k.value for k in node.keywords if k.arg == "copy"]
        at = _param_position(obj, "copy") if obj is not None else None
        if at is not None and len(node.args) > at:
            given.append(node.args[at])
        return any(not (isinstance(v, ast.Constant) and v.value is True)
                   for v in given)
    return False


#: origins of objects the call made itself (a part of one may still
#: come from outside, which its own origin records)
_MADE_HERE = frozenset({"fresh", "copy", "dict", "seq", "holds", "instance",
                        "local_fn"})


def _origin_key(origin):
    """A key two origins share exactly when they name the same source: a
    tuple compared part by part, a str, number, bool or None by its type
    and value, and anything else (a module's dict, list or array, a
    function) by identity, since an origin read from module state is
    that object itself and its contents may be unhashable or compare
    elementwise."""
    if isinstance(origin, tuple):
        return tuple(_origin_key(part) for part in origin)
    if origin is None or isinstance(origin, (str, int, float, complex, bool)):
        return (type(origin).__name__, origin)
    return ("object", id(origin))


def _same_origin(a, b) -> bool:
    """Whether origins `a` and `b` name the same source (`_origin_key`)."""
    return _origin_key(a) == _origin_key(b)


def _distinct(origins) -> tuple:
    """`origins` in order, each source once (`_origin_key`)."""
    out: dict = {}
    for origin in origins:
        out.setdefault(_origin_key(origin), origin)
    return tuple(out.values())


def _type_key(cls) -> str:
    """The qualified name a type is listed under in `_effect_table`:
    `builtins.str`, `pathlib.Path`, `pandas.DataFrame`."""
    if isinstance(cls, type) and _TYPE_MODULE.__get__(cls) == "builtins":
        return f"builtins.{_TYPE_QUALNAME.__get__(cls)}"
    return _qualified(cls) or ""


def _type_named(qualified: str):
    """The type a qualified name in `_effect_table` names, when its
    module is loaded, else None."""
    module, _, name = qualified.rpartition(".")
    held = builtins if module == "builtins" else sys.modules.get(module)
    found = _static_member(held, name) if held is not None else None
    return found if isinstance(found, type) else None


def _class_entry(cls, method: str) -> "str | None":
    """The entry of `method` on objects of `cls`: from the first type
    on its method resolution order that lists the method, provided a
    subclass from another package does not override it there."""
    import inspect as _inspect
    top = (_TYPE_MODULE.__get__(cls) or "").split(".")[0]
    for base in _mro(cls):
        table = _tables.TYPE_METHODS.get(_type_key(base))
        if table is None or method not in table:
            continue
        if base is not cls and (_TYPE_MODULE.__get__(base) or "").split(
                ".")[0] != top and _inspect.getattr_static(
                cls, method, None) is not _inspect.getattr_static(
                base, method, None):
            return None
        return table[method]
    return None


def _pure_class(obj) -> "str | None":
    """Intent:
        The qualified name of `obj` when it is a class the effect table
        lists as pure, read through the slots `type` keeps, so that
        nothing its metaclass defines runs; None otherwise.
    """
    if not issubclass(type(obj), type):
        return None
    module, name = _TYPE_MODULE.__get__(obj), _TYPE_QUALNAME.__get__(obj)
    if type(module) is not str or type(name) is not str:
        return None
    qualified = f"{_public_module(obj, module, name)}.{name}"
    return qualified if _ENTRIES.get(qualified) == "pure" else None


def _held_pure(obj, dotted: str) -> bool:
    """Whether `obj` is the object the loaded module named before the
    last dot of `dotted` holds under the last part, and the effect table
    lists `dotted` as pure."""
    prefix, _, last = dotted.rpartition(".")
    held = sys.modules.get(prefix) if prefix else None
    return type(held) is types.ModuleType and _ENTRIES.get(dotted) == \
        "pure" and _module_attribute(held, last) is obj


def _signature_params(fn) -> list:
    """The names of `fn`'s parameters as its code lists them."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return []
    count = code.co_argcount + code.co_kwonlyargcount
    return list(code.co_varnames[:count])


def _project_methods(classes: tuple, method: str) -> "list | None":
    """Intent:
        The plain functions `method` names on each of `classes`, read
        without running code, when every class is a project class whose
        lookup runs no code of its own, defines no property or other
        descriptor whose reading may run code, and every such function
        has project source; None otherwise.
    """
    found: list = []
    for cls in classes:
        if not issubclass(type(cls), type) or _reads_run_code(cls) or \
                not _project_class(cls) or any(
                    hasattr(type(v), "__get__") and not isinstance(
                        v, (types.FunctionType, staticmethod, classmethod,
                            *_C_DESCRIPTORS))
                    for k in _mro(cls) if k is not object
                    for v in _TYPE_DICT.__get__(k).values()):
            return None
        value = next((_TYPE_DICT.__get__(k)[method] for k in _mro(cls)
                      if method in _TYPE_DICT.__get__(k)), None)
        if not isinstance(value, types.FunctionType) or \
                _project_source(value) is None:
            return None
        if value not in found:
            found.append(value)
    return found


def _method_entry(classes: tuple, method: str) -> "str | None":
    """The entry of `method` on an object that is one of `classes`:
    the entry they all give, else None."""
    entries = {_class_entry(cls, method) for cls in classes}
    if len(entries) != 1:
        return None
    return entries.pop()


def _member_kinds(classes: tuple, method: str) -> "tuple | None":
    """The vocabulary ids `TABLE` gives `method` on the first of
    `classes` whose resolution order lists it, or None."""
    for cls in classes:
        for base in _mro(cls):
            found = _tables.TABLE.get(f"{_type_key(base)}#{method}")
            if found is not None and found.entry:
                return found.effect_kinds()
    return None


def _method_result(classes: tuple, method: str) -> "tuple | None":
    """The types a pure `method` of `classes` returns, where known: its
    entry in `_effect_table.METHOD_RETURNS`, or the receiver's own type
    for a type whose pure methods keep it."""
    out = []
    for cls in classes:
        found = None
        for base in _mro(cls):
            key = _type_key(base)
            named = _tables.METHOD_RETURNS.get(key, {}).get(method)
            if named is not None:
                found = _type_named(named)
                break
            if key in _tables.CLOSED_TYPES and method in \
                    _tables.TYPE_METHODS.get(key, {}):
                found = cls
                break
        if found is None:
            return None
        out.append(found)
    return tuple(dict.fromkeys(out))


def _attribute_classes(classes: tuple, attr: str) -> "tuple | None":
    """The types of attribute `attr` of an object of `classes`, where
    `_effect_table.ATTRIBUTES` lists it."""
    out = []
    for cls in classes:
        found = None
        for base in _mro(cls):
            named = _tables.ATTRIBUTES.get(_type_key(base), {}).get(attr)
            if named is not None:
                found = cls if named == _type_key(base) else _type_named(named)
                break
        if found is None:
            return None
        out.append(found)
    return tuple(dict.fromkeys(out))


def _hint_classes(hint) -> "tuple | None":
    """The types an annotation admits (`Optional[X]` and `X | None` as
    X, `list[int]` as list, `NDArray` as `numpy.ndarray`), or None when
    one of them is not a type."""
    import typing
    if hint is None or hint is typing.Any:
        return None
    if isinstance(hint, type) and _reads_run_code(hint):
        # a class whose metaclass answers attribute reads with its own
        # code is not read
        return None
    origin = typing.get_origin(hint)
    if origin is typing.Annotated:
        return _hint_classes(typing.get_args(hint)[0])
    if origin is typing.Union or origin is types.UnionType:
        out: list = []
        for arg in typing.get_args(hint):
            if arg is type(None):
                continue
            found = _hint_classes(arg)
            if found is None:
                return None
            out.extend(found)
        return tuple(dict.fromkeys(out)) or None
    if origin is typing.Literal:
        return tuple(dict.fromkeys(type(v) for v in typing.get_args(hint)))
    if isinstance(origin, type):
        return (origin,)
    if isinstance(hint, type):
        return (hint,)
    supertype = getattr(hint, "__supertype__", None)
    if supertype is not None:
        return _hint_classes(supertype)
    return None


def _element_hint(hint, mapping_values: bool = False):
    """The annotation of what a container annotated `hint` holds: the
    element of `list[T]`, `Sequence[T]`, `set[T]`, `tuple[T, ...]`, and
    with `mapping_values` the value of `dict[K, V]`; else None."""
    import collections.abc as abc
    import typing
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (list, set, frozenset, abc.Sequence, abc.MutableSequence,
                  abc.Set, abc.MutableSet, abc.Iterable, abc.Collection,
                  abc.Iterator) and len(args) == 1:
        return args[0]
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return args[0]
    if mapping_values and origin in (dict, abc.Mapping, abc.MutableMapping) \
            and len(args) == 2:
        return args[1]
    return None


#: a type by the last word of an annotation that does not resolve
_ANNOTATION_WORDS = {"ndarray": "numpy.ndarray", "NDArray": "numpy.ndarray",
                     "DataFrame": "pandas.DataFrame", "Series": "pandas.Series",
                     "Path": "pathlib.Path", "PurePath": "pathlib.PurePath",
                     "str": "builtins.str", "bytes": "builtins.bytes",
                     "int": "builtins.int", "float": "builtins.float",
                     "complex": "builtins.complex", "bool": "builtins.bool",
                     "list": "builtins.list", "dict": "builtins.dict",
                     "tuple": "builtins.tuple", "set": "builtins.set",
                     "frozenset": "builtins.frozenset"}


#: the types an element of a module-level container may be read as
_HELD_TYPES = (str, bytes, int, float, complex, bool, type(None), tuple,
               frozenset)


_HELD_CACHE: dict = {}


def _held_types(value) -> "tuple | None":
    """The types of what a module-level container holds, as an element
    read from it may be any of them: its items, or a dict's keys and
    values, with what each tuple among them holds; None unless every one
    is a value of `_HELD_TYPES` (a tuple taken whole from `items()` has
    only pure methods)."""
    key = (id(value), len(value) if isinstance(
        value, (dict, list, tuple, set, frozenset)) else -1)
    if key in _HELD_CACHE and _HELD_CACHE[key][0] is value:
        return _HELD_CACHE[key][1]
    found = _held_types_now(value)
    _HELD_CACHE[key] = (value, found)
    return found


def _held_types_now(value) -> "tuple | None":
    if isinstance(value, dict):
        held = [*value.keys(), *value.values()]
    elif isinstance(value, (list, tuple, set, frozenset)):
        held = list(value)
    else:
        return None
    seen: list = []
    while held:
        item = held.pop()
        seen.append(item)
        if isinstance(item, (tuple, frozenset)):
            # unpacking reaches what a tuple holds
            held.extend(item)
        if len(seen) > 10000:
            return None
    found = tuple(dict.fromkeys(type(v) for v in seen))
    if not found or not all(t in _HELD_TYPES for t in found):
        return None
    return found


def _fresh_classes(origins: list) -> tuple:
    """The origin of a name made in the call on every path, with the
    types each path made it as: their union when every path made it as
    a known type (None among them aside), the plain made origin when
    every path made it by an operator or a value type of the language
    itself, else a made object of unknown type."""
    if all(_same_origin(o, origins[0]) for o in origins):
        return origins[0]
    if any(len(o) >= 3 for o in origins):
        return next(o for o in origins if len(o) >= 3)
    typed: list = []
    plain = False
    for o in origins:
        if len(o) == 1:
            plain = True
            continue
        typed.extend(o[1] if isinstance(o[1], tuple) else (o[1],))
    typed = [t for t in dict.fromkeys(typed) if t is not type(None)]
    if not plain:
        return ("fresh", tuple(typed)) if typed else ("fresh", type(None))
    if all(getattr(t, "__module__", "") == "builtins" for t in typed):
        return ("fresh",)
    return ("fresh", None, "a value made in more than one way")


def _joined(*origins: dict) -> dict:
    """The origins of names after paths that may each have run: a name
    fresh on one path and from outside on another is from outside; two
    different outside origins leave it one that may be either."""
    out: dict = {}
    for name in set().union(*origins):
        seen = [o[name] for o in origins if name in o]
        outside = [o for o in seen if o[0] not in _MADE_HERE]
        if not outside:
            # a made object whose parts may come from outside wins over
            # a plainly fresh one, so those parts stay tracked
            fresh = [o for o in seen if o[0] == "fresh"]
            out[name] = next((o for o in seen if o[0] != "fresh"),
                             _fresh_classes(fresh) if fresh else seen[0])
        elif all(_same_origin(o, outside[0]) for o in outside):
            out[name] = outside[0]
        else:
            out[name] = ("may", _distinct(outside))
    return out


def _argument_for(fn, node: ast.Call, param: str, bound=None,
                  constructing: bool = False):
    """The expression a call passes for `param` of `fn`, `bound` for a
    method's first parameter, or None when the call's arguments cannot
    be matched (a starred argument or a `**` mapping)."""
    if any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords):
        return None
    try:
        names = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return None
    if bound is not None or constructing:
        if names and names[0] == param:
            return bound
        names = names[1:]
    for keyword in node.keywords:
        if keyword.arg == param:
            return keyword.value
    if param in names and names.index(param) < len(node.args):
        return node.args[names.index(param)]
    try:
        default = inspect.signature(fn).parameters[param].default
    except (TypeError, ValueError, KeyError):
        return None
    if default is inspect.Parameter.empty or _immutable(default):
        return ast.Constant(None)
    # a mutable default is one object every call shares
    return "default"


def _closure_ids(fn) -> tuple:
    """The identities of the values a function closes over: one wrapper
    code shared by many decorated functions is a different function
    for each."""
    out = []
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            out.append(id(cell.cell_contents))
        except ValueError:
            out.append(None)
    return tuple(out)


_MATHEMA_DIR = os.path.dirname(os.path.abspath(__file__))


def _unwrapped(fn):
    """`fn`, or the function a mathema guard decorator wraps: those
    wrappers only check arguments and results, and every other
    decorator's wrapper is examined as the function it is."""
    while True:
        code = _static_value(fn, "__code__")
        inner = _static_value(fn, "__wrapped__")
        if inner is not None and code is None:
            # a wrapper with no Python code of its own (functools.cache,
            # lru_cache): the function it calls is what runs
            fn = inner
            continue
        if inner is None or code is None or not os.path.abspath(
                code.co_filename).startswith(_MATHEMA_DIR + os.sep):
            return fn
        fn = inner


def examine(fn, generator: "str | None" = None,
            constructing: bool = False) -> Effects:
    """Intent:
        The effects of calling `fn`, read from its source and the source
        of every project function it reaches, cached per function.
        `generator` names a parameter that passes in a random generator
        the caller owns, whose draws are neither writes nor hidden reads.
        `constructing` reads `fn` as a class's `__init__`, whose first
        parameter is the object being made.
    """
    # two code objects with the same text at the same line are equal
    # whatever file each is in, so the file is part of the key
    code = getattr(fn, "__code__", fn)
    key = (code, getattr(code, "co_filename", None), _closure_ids(fn),
           generator, constructing)
    if key in _CACHE:
        return _CACHE[key]
    under_way = _UNDER_WAY
    if key in under_way.depth:
        # back round a cycle: this member's reading so far
        under_way.low[-1] = min(under_way.low[-1], under_way.depth[key])
        return under_way.reading.get(key, Effects())
    if key in under_way.finished:
        found, low = under_way.finished[key]
        under_way.low[-1] = min(under_way.low[-1], low)
        return found
    depth = len(under_way.depth)
    under_way.depth[key] = depth
    under_way.low.append(depth + 1)
    try:
        return _solved(key, fn, generator, constructing, depth, under_way)
    finally:
        del under_way.depth[key]
        low = under_way.low.pop()
        if under_way.low:
            under_way.low[-1] = min(under_way.low[-1], low)
        else:
            under_way.reading.clear()
            under_way.finished.clear()


def _in_a_cycle() -> bool:
    """Whether the examination in hand has read a member still open."""
    under_way = _UNDER_WAY
    return bool(under_way.low) and under_way.low[-1] < len(under_way.depth)


def _solved(key, fn, generator, constructing, depth: int, under_way) -> Effects:
    """Intent:
        The examination of the function `key` names, with the depth it
        sits at on the stack of examinations under way. A result that
        read a member still open below it is provisional: it is kept for
        this round only, and the member its cycle opens with decides.
        That member re-examines the whole cycle, each reading the last
        round's result for the others, until a round changes nothing,
        and only that result, the least fixed point, is cached.

    Notes:
        Past `_ROUNDS_TO_SETTLE` the examination says it did not settle.
    """
    for _round in range(_ROUNDS_TO_SETTLE):
        before = set(under_way.finished)
        under_way.low[-1] = depth + 1
        found = _Examiner(fn, generator, constructing).run()
        low = under_way.low[-1]
        if low < depth:
            under_way.finished[key] = (found, low)
            return found
        members = {k: under_way.finished.pop(k)[0]
                   for k in set(under_way.finished) - before}
        members[key] = found
        if low > depth or all(under_way.reading.get(k, Effects()) == v
                              for k, v in members.items()):
            for k in members:
                under_way.reading.pop(k, None)
            _CACHE.update(members)
            return found
        under_way.reading.update(members)
    name = getattr(_unwrapped(fn), "__name__", "f")
    found.add(Site("unknown", f"the examination of {name} in its call cycle "
                   f"did not settle"))
    _CACHE[key] = found
    return found


def _keep_shortest_chains(effects: Effects, name: str) -> None:
    """Intent:
        Of the writes in which `name` passes one object to one callee
        and that end at the same write, keep the one with fewest
        clauses (then the first in text order). Inside a call cycle a
        longer one goes round the cycle again to the same write through
        the same object, so it says nothing the shortest does not, and
        the sentences a cycle can make stay finite. When the branch
        conditions around them differ, the kept one counts as reached
        outside every branch.
    """
    opening = f"{name} passes "
    chains: dict = {}
    for site in effects.writes:
        if site.text.startswith(opening) and ", and " in site.text:
            pair = (site.text.split(", and ", 1)[0],
                    site.text.rsplit(", and ", 1)[-1])
            chains.setdefault(pair, []).append(site)
    dropped = set()
    for sites in chains.values():
        kept = min(sites, key=lambda s: (s.text.count(", and "), s.text))
        if len({effects.guards.get(s, ()) for s in sites}) > 1:
            effects.guards[kept] = ()
        for site in sites:
            if site is not kept:
                dropped.add(site)
                effects.guards.pop(site, None)
    if dropped:
        effects.writes = [s for s in effects.writes if s not in dropped]


def _own_statements(tree):
    """Every node of a function's body outside the functions and
    classes defined in it."""
    stack = list(tree.body) if isinstance(tree.body, list) else []
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _names_bound_in(tree) -> set:
    """Intent:
        Every name a statement or expression inside the function `tree`
        binds, at any depth: assignment, augmented assignment, `:=`,
        `for`, `with`, `except ... as`, `del`, `global` and `nonlocal`,
        import, a pattern capture, a function or class defined in it and
        the parameters of each such function or lambda. The function's
        own parameters are not among them unless bound again.
    """
    bound: set = set()
    own = tree.args
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0]
                         for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)) and node is not tree:
            bound.add(node.name)
        elif isinstance(node, ast.arguments) and node is not own:
            bound.update(a.arg for a in (
                *node.posonlyargs, *node.args, *node.kwonlyargs,
                *([node.vararg] if node.vararg else []),
                *([node.kwarg] if node.kwarg else [])))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
    return bound


def _own_returns(tree) -> list:
    return [n for n in _own_statements(tree) if isinstance(n, ast.Return)]


#: method names whose result is part of the object they are called on
_PART_METHODS = _tables.names(space="method", flag="part")


#: the method an augmented assignment calls on an object
_IN_PLACE = {ast.Add: "__iadd__", ast.Sub: "__isub__", ast.Mult: "__imul__",
             ast.Div: "__itruediv__", ast.FloorDiv: "__ifloordiv__",
             ast.Mod: "__imod__", ast.Pow: "__ipow__", ast.BitOr: "__ior__",
             ast.BitAnd: "__iand__", ast.BitXor: "__ixor__",
             ast.MatMult: "__imatmul__", ast.LShift: "__ilshift__",
             ast.RShift: "__irshift__"}

#: calls whose result depends on the order their argument iterates in
_ORDERED_CONSUMERS = frozenset({"iter", "list", "tuple", "enumerate",
                                "next", "zip", "map", "filter", "reversed"})


#: builtins that compute on, or compare, the numbers they are given
_DECIMAL_BUILTINS = frozenset({"round", "abs", "sum", "divmod", "max", "min",
                               "sorted", "format", "pow"})
#: a literal a `Decimal` is made from without touching the context
_DECIMAL_TEXT = re.compile(r"\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*\Z")


#: the keywords of `json`'s functions that pass a callable or a class it
#: runs
_JSON_HOOKS = frozenset({"cls", "default", "object_hook",
                         "object_pairs_hook", "parse_float", "parse_int",
                         "parse_constant"})


def _out_position(obj) -> "int | None":
    """The position of a library callable's `out` parameter, when it
    can be passed by position, else None."""
    return _param_position(obj, "out")


def _literal_text(node) -> bool:
    """Whether an argument is a text literal, or a display of literals."""
    return _literal(node) is not _MISSING_LITERAL


def _is_sympy(classes) -> bool:
    """Whether every one of `classes` is a sympy expression or matrix."""
    sympy = sys.modules.get("sympy")
    return bool(classes) and sympy is not None and all(
        isinstance(c, type) and issubclass(c, (sympy.Basic,
                                               sympy.MatrixBase))
        for c in classes)


def _not_text(cls) -> bool:
    """Whether a value of `cls` is not and holds no text: a number, a
    bool, None, or a sympy expression."""
    if not isinstance(cls, type):
        return False
    if issubclass(cls, (bool, int, float, complex, type(None))):
        return True
    import decimal
    import fractions
    if issubclass(cls, (decimal.Decimal, fractions.Fraction)):
        return True
    numpy = sys.modules.get("numpy")
    if numpy is not None and issubclass(cls, numpy.number):
        return True
    sympy = sys.modules.get("sympy")
    return sympy is not None and issubclass(cls, sympy.Basic)


#: the types of the language's own values, which an `isinstance` test
#: fixes as an annotation of them does
_VALUE_TYPES = frozenset({str, bytes, int, float, complex, bool, list, tuple,
                          dict, set, frozenset, type(None)})
#: what a proof resting on an `isinstance` test of a value type assumes
_VALUE_TYPE_ASSUMPTION = ("a value an isinstance test reads as one of the "
                          "language's own types has that type's methods, "
                          "as the claim's domain fixes it")


def _bound_names(node) -> set:
    """Every name a statement (or expression) binds anywhere inside it:
    assignment and loop targets, `with ... as`, `except ... as`, a
    walrus, an import, a definition, and a `del`."""
    out = set()
    for part in ast.walk(node):
        if isinstance(part, ast.Name) and isinstance(part.ctx,
                                                     (ast.Store, ast.Del)):
            out.add(part.id)
        elif isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            out.add(part.name)
        elif isinstance(part, ast.ExceptHandler) and part.name:
            out.add(part.name)
        elif isinstance(part, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in part.names)
        elif isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name:
            out.add(part.name)
        elif isinstance(part, ast.MatchMapping) and part.rest:
            out.add(part.rest)
    return out

#: the type flag of a class that can be subclassed (Py_TPFLAGS_BASETYPE)
_SUBCLASSABLE = 1 << 10

#: sympy's constructors of names, which take a text as a name and never
#: read it as code (sympy documentation, "Symbol")
_SYMPY_NAMES = frozenset({"sympy.Symbol", "sympy.symbols", "sympy.Dummy",
                          "sympy.Wild", "sympy.Function"})

#: the type a literal or a display makes
_LITERAL_TYPES = {ast.List: list, ast.Tuple: tuple, ast.Set: set,
                  ast.Dict: dict, ast.ListComp: list, ast.SetComp: set,
                  ast.DictComp: dict, ast.JoinedStr: str}


class _Examiner:
    """One function's examination (see `examine`)."""

    def __init__(self, fn, generator, constructing: bool = False,
                 python_body: bool = False):
        self.constructing = constructing
        #: read the Python body of a function another frontend read
        self.python_body = python_body
        self.fn = _unwrapped(fn)
        self.name = getattr(self.fn, "__name__", "f")
        self.generator = generator
        self.effects = Effects()
        self.scope = dict(getattr(self.fn, "__globals__", {}) or {})
        try:
            # the values a nested function closes over read like globals
            self.scope.update(inspect.getclosurevars(self.fn).nonlocals)
        except (TypeError, ValueError):
            pass
        for key, value in list(self.scope.items()):
            if _type_tests_run_code(value) and _pure_class(value) is None:
                self.scope[key] = _Unreadable(key)
        self.module = self.scope.get("__name__", "")
        self.origin: dict = {}      # local name -> ("param", p) | ("global", n)
                                    # | ("value", obj, dotted) | ("fresh",)
        #: per parameter, the types its annotation admits
        self.param_types: dict = {}
        #: per name, the types an enclosing `isinstance` test fixes
        self.narrowed: dict = {}

    # entry

    def run(self) -> Effects:
        tree = (_project_source(self.fn, python_body=True)
                if self.python_body else _project_source(self.fn))
        if tree is None:
            self.effects.add(Site("unknown", f"{self.name} has no Python "
                                  f"source mathema can read"))
            return self.effects
        args = tree.args
        params = [a.arg for a in (*args.posonlyargs, *args.args,
                                  *args.kwonlyargs)]
        if args.vararg:
            params.append(args.vararg.arg)
        if args.kwarg:
            params.append(args.kwarg.arg)
        for p in params:
            self.origin[p] = ("param", p)
        if self.constructing and params:
            self.origin[params[0]] = ("fresh",)
        self.declared_global = {n for node in ast.walk(tree)
                                if isinstance(node, ast.Global)
                                for n in node.names}
        self.declared_nonlocal = {n for node in _own_statements(tree)
                                  if isinstance(node, ast.Nonlocal)
                                  for n in node.names}
        self.params = params
        self.effects.fixed_params = set(params) - _names_bound_in(tree)
        #: how many functions defined in the body enclose the statement
        self.nesting = 0
        self._lambda_returns: dict = {}
        self._decimal_names: set = set()
        #: names the body assigns to, anywhere
        self.rebound = {t.id for node in ast.walk(tree)
                        if isinstance(node, (ast.Assign, ast.AugAssign,
                                             ast.AnnAssign))
                        for target in (node.targets if isinstance(
                            node, ast.Assign) else [node.target])
                        for t in ast.walk(target) if isinstance(t, ast.Name)}
        #: every name the body binds anywhere, nested scopes included
        self.bound_anywhere = _bound_names(tree)
        #: every name a scope inside the body declares nonlocal: a call
        #: of that scope can rebind it
        self.nonlocal_anywhere = {n for node in ast.walk(tree)
                                  if isinstance(node, ast.Nonlocal)
                                  for n in node.names}
        self.text_sets: set = set()
        self.numeric_params: set = set()
        for p in params:
            note = _annotation_text(self.fn, p)
            inner = re.search(r"\[([^\]]*)\]", note)
            numeric = bool(inner) and all(
                word.strip().split(".")[-1] in ("int", "float", "bool",
                                                "complex")
                for word in inner.group(1).split(","))
            if numeric:
                self.numeric_params.add(p)
            if re.match(r"(?:<class ')?(?:typing\.)?(?:set|Set|frozenset|"
                        r"FrozenSet|AbstractSet)\b", note) and not numeric:
                self.text_sets.add(p)
        body = tree.body if isinstance(tree.body, list) else [tree.body]
        for stmt in body:
            self.visit(stmt)
        self.effects.settle()
        returned = [self._origin_of(r.value) if r.value is not None
                    else ("fresh",) for r in _own_returns(tree)] if \
            isinstance(tree.body, list) else [self._origin_of(tree.body)]
        self.effects.returns = [o for o in returned if o[0] != "fresh"]
        self.effects.returns_exact = bool(returned) and all(
            _same_origin(o, returned[0]) for o in returned) and returned[0][0] != "fresh"
        if _in_a_cycle():
            _keep_shortest_chains(self.effects, self.name)
        own = f"{self.name} "
        for site in self.effects.writes:
            if not site.text.startswith(own):
                continue
            # the first clause names what this function changes or passes
            # on; the clauses after it speak of the callees' parameters
            head = site.text.split(", and ", 1)[0]
            for p in params:
                if re.search(rf"its argument {re.escape(p)}\b", head):
                    self.effects.arg_writes.append((p, site))
                    break
        return self.effects

    # what a name or expression is

    def _origin_of(self, node):
        """Where the value of `node` comes from: a parameter, a
        module-level value, a library object, or fresh (made in the call)."""
        if isinstance(node, ast.Name):
            if node.id in self.origin:
                return self.origin[node.id]
            if node.id in self.scope:
                value = self.scope[node.id]
                return ("value", value, node.id)
            if hasattr(builtins, node.id):
                return ("value", getattr(builtins, node.id), node.id)
            return ("unresolved", node.id)
        if isinstance(node, ast.Subscript):
            return self._indexed(node)
        if isinstance(node, ast.Attribute):
            base = self._origin_of(node.value)
            if base[0] == "value" and isinstance(
                    base[1], types.ModuleType):
                obj = _module_attribute(base[1], node.attr)
                if obj is _ABSENT:
                    # a submodule the list says loads with no observable
                    # effect (numpy.random) reads as its own import
                    held = _module_named(f"{_MODULE_DICT.__get__(base[1]).get('__name__')}.{node.attr}")
                    if held is not None and _module_attribute(
                            base[1], node.attr) is held:
                        obj = held
                if obj is _ABSENT:
                    self.effects.add(Site("unknown", f"{self.name} reads "
                                          f"{base[2]}.{node.attr}, which "
                                          f"the module does not hold "
                                          f"until it loads it"))
                    return ("unloaded", f"{base[2]}.{node.attr}")
                return ("value", obj, f"{base[2]}.{node.attr}")
            if base[0] == "value" and isinstance(node, ast.Attribute):
                obj = _static_member(base[1], node.attr)
                if obj is _UNREAD and _held_pure(base[1], base[2]):
                    # an attribute of an object the table lists as pure
                    # (sympy.S.Reals): a value, read by its name alone
                    return ("value", None, f"{base[2]}.{node.attr}")
                if obj is _UNREAD:
                    self.effects.add(Site("unknown", f"{self.name} reads "
                                          f"{base[2]}.{node.attr}, which "
                                          f"runs code mathema does not run"))
                    return ("opaque", f"{base[2]}.{node.attr}")
                if obj is _ABSENT:
                    return ("value", None, f"{base[2]}.{node.attr}")
                return ("value", obj, f"{base[2]}.{node.attr}")
            if base[0] == "value" and isinstance(node, ast.Subscript):
                return ("value", None, f"{base[2]}[...]")
            if base[0] == "holds":
                return ("may", base[1])
            if base[0] == "unloaded":
                return ("unloaded", f"{base[1]}.{node.attr}", *base[2:])
            return base
        if isinstance(node, ast.Call):
            return self._call_origin(node)
        if isinstance(node, ast.NamedExpr):
            return self._origin_of(node.value)
        if isinstance(node, ast.Lambda):
            returned = self._lambda_returns.get(id(node))
            return ("local_fn", returned) if returned else ("local_fn",)
        if isinstance(node, ast.IfExp):
            return _joined({"v": self._origin_of(node.body)},
                           {"v": self._origin_of(node.orelse)})["v"]
        if isinstance(node, ast.BoolOp):
            return _joined(*({"v": self._origin_of(v)}
                             for v in node.values))["v"]
        if isinstance(node, ast.Dict) and node.keys and all(
                isinstance(k, ast.Constant) for k in node.keys):
            entries = tuple((k.value, self._origin_of(v))
                            for k, v in zip(node.keys, node.values))
            if any(self._outside(o) is not None for _k, o in entries):
                return ("dict", entries)
            return ("fresh", dict)
        if isinstance(node, (ast.List, ast.Tuple)) and not any(
                isinstance(e, ast.Starred) for e in node.elts):
            items = tuple(self._origin_of(e) for e in node.elts)
            made = list if isinstance(node, ast.List) else tuple
            if any(self._outside(o) is not None for o in items):
                return ("seq", items, made)
            return ("fresh", made)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            parts = node.values if isinstance(node, ast.Dict) else node.elts
            held = _distinct(
                o for o in (self._origin_of(e) for e in parts if e is not None)
                if self._outside(o) is not None)
            return ("holds", held) if held else ("fresh", _LITERAL_TYPES[
                type(node)])
        if isinstance(node, ast.Constant):
            return ("fresh", type(node.value))
        if type(node) in _LITERAL_TYPES:
            return ("fresh", _LITERAL_TYPES[type(node)])
        return ("fresh",)

    def _indexed(self, node: ast.Subscript):
        """The origin of `base[index]`: a value of a literal container
        by its constant key, a slice of a list as a copy and of an array
        as a view, an element of anything else."""
        base = self._origin_of(node.value)
        index = node.slice
        if base[0] == "fresh" and len(base) == 2:
            # an item of a made value: a text's or an array's is of its
            # type, as is any slice; another's is a plain made value
            keys = {_type_key(c) for c in (base[1] if isinstance(
                base[1], tuple) else (base[1],))}
            if isinstance(index, ast.Slice) or keys <= {
                    "builtins.str", "builtins.bytes", "numpy.ndarray"}:
                return base
            return ("fresh",)
        if base[0] == "value":
            return ("value", None, f"{base[2]}[...]")
        if base[0] == "holds":
            return ("may", base[1])
        if base[0] in ("dict", "seq"):
            if isinstance(index, ast.Constant):
                found = [o for k, o in (base[1] if base[0] == "dict" else
                                        enumerate(base[1]))
                         if k == index.value]
                return found[0] if found else ("fresh",)
            return self._part_of(base)
        if base[0] == "copy":
            if isinstance(index, ast.Slice):
                return base
            return self._part_of(base[1])
        if isinstance(index, ast.Slice) and self._outside(base) is not None:
            kind = self._kind_of(base)
            if kind == "list":
                return ("copy", base)
            if kind != "array":
                return ("may", (base,))
        return base

    def _kind_of(self, origin) -> "str | None":
        """What kind of container an object of `origin` is, when known:
        "array" (an ndarray, a frame or a series, whose rows and slices
        are views), "list" (a Python list, tuple or dict), "numbers"
        (an element of a container declared to hold numbers), else None."""
        if origin[0] == "element":
            inner = self._kind_of(origin[1])
            if inner == "array":
                return "array"
            root = origin[1]
            if root[0] == "param" and root[1] in self.numeric_params:
                return "numbers"
            return None
        if origin[0] == "param":
            note = _annotation_text(self.fn, origin[1])
            if any(word in note for word in ("ndarray", "numpy", "np.",
                                             "DataFrame", "Series",
                                             "Tensor", "Array")):
                return "array"
            if any(note.replace("typing.", "").replace("<class '", "")
                   .startswith(word) for word in (
                       "list", "List", "tuple", "Tuple", "dict", "Dict",
                       "Sequence", "MutableSequence", "Mapping")):
                return "list"
            return None
        if origin[0] == "value":
            value = origin[1]
            if isinstance(value, (list, tuple, dict)):
                return "list"
            if type(value).__name__ in ("ndarray", "DataFrame", "Series"):
                return "array"
        return None

    def _part_of(self, origin):
        """The origin of an element or a part of an object of `origin`:
        a part of an object from outside the call is outside it too, a
        part of a fresh container holding outside objects may be one,
        and a part of a copy is a part of what was copied."""
        if origin[0] == "holds":
            return ("may", origin[1])
        if origin[0] == "copy":
            return self._part_of(origin[1])
        if origin[0] in ("dict", "seq"):
            items = [o for _k, o in origin[1]] if origin[0] == "dict" \
                else list(origin[1])
            return _joined(*({"v": o} for o in items))["v"] if items \
                else ("fresh",)
        if origin[0] in ("param", "global", "element"):
            return ("element", origin) if origin[0] != "element" else origin
        if origin[0] == "value" and self._outside(origin) is not None:
            return ("element", origin)
        if origin[0] == "may":
            return origin
        return ("fresh",)

    def _call_origin(self, node: ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            owner = self._origin_of(func.value)
            if func.attr == "copy" and not node.args and not (
                    owner[0] == "value" and isinstance(
                        owner[1], (types.ModuleType, type))):
                if self._kind_of(owner) == "array" or (
                        self._outside(owner) is None
                        and owner[0] not in ("copy", "dict", "seq", "holds")):
                    return ("fresh",)
                return ("copy", owner)
            if not (owner[0] == "value" and isinstance(
                    owner[1], (types.ModuleType, type))):
                if func.attr in ("reshape", "ravel", "view", "T", "transpose",
                                 "squeeze", "__getitem__", "__iter__",
                                 "swapaxes") or func.attr == "astype" and \
                        self._astype_may_alias(node):
                    return owner
                if func.attr in _PART_METHODS:
                    return self._part_of(owner)
        callee = self._origin_of(func)
        if callee[0] == "local_fn" and len(callee) > 1:
            # a local function returns what one of its returns gives
            return _joined(*({"v": o} for o in callee[1]))["v"]
        if callee[0] == "value" and callee[1] is iter and node.args:
            # an iterator yields the elements of what it is given
            return self._origin_of(node.args[0])
        if callee[0] == "value" and callee[1] is next and node.args:
            source = node.args[0]
            known = isinstance(source, ast.Call) and \
                self._origin_of(source.func)[:2] == ("value", iter) and \
                len(source.args) == 1 and not source.keywords and (
                    isinstance(source.args[0], (ast.List, ast.Tuple, ast.Set,
                                                ast.Dict))
                    or all(isinstance(c, type) and c in (
                        list, tuple, set, frozenset, dict, str, bytes)
                        for c in (self._receiver_classes(source.args[0])
                                  or (None,))))
            if not known:
                return ("opaque", f"what {self._shown(node)} returns")
            element = self._part_of(self._origin_of(source.args[0]))
            if len(node.args) > 1:
                return _joined({"v": element},
                               {"v": self._origin_of(node.args[1])})["v"]
            return element
        if callee[0] == "value" and isinstance(callee[1], types.FunctionType) \
                and _project_source(callee[1]) is not None:
            return self._returned(callee[1], node)
        if callee[0] == "value" and isinstance(callee[1], type) and \
                _project_class(callee[1]):
            return ("instance", callee[1])
        if callee[0] == "value" and node.args and any(
                callee[1] is maker for maker in _SHALLOW_COPIES()):
            inner = self._origin_of(node.args[0])
            if self._outside(inner) is not None or inner[0] in (
                    "copy", "dict", "seq", "holds"):
                return ("copy", inner)
            return ("fresh",)
        if callee[0] == "value" and _qualified(callee[1]) in _SHARED_RESULTS:
            # the call returns an object other code holds too
            held = _SHARED_TYPES.get(_qualified(callee[1]) or "")
            found = _type_named(held) if held else None
            return ("value", None, self._shown(node), *(
                (found,) if found else ()))
        data = node.args[0] if node.args else None
        if data is None and callee[0] == "value":
            first = _first_parameter(callee[1])
            data = next((k.value for k in node.keywords
                         if first is not None and k.arg == first), None)
        if callee[0] == "value" and data is not None and \
                _returns_its_argument(_qualified(callee[1]) or "", node,
                                      callee[1]):
            # an array already of the asked type comes back as itself; a
            # table over a display holds the display's values
            if isinstance(data, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                parts = data.values if isinstance(data, ast.Dict) \
                    else data.elts
                held = _distinct(o for o in (self._origin_of(v)
                                             for v in parts if v is not None)
                                 if self._outside(o) is not None)
                return ("may", held) if held else ("fresh",)
            return self._origin_of(data)
        if callee[0] == "value" and _qualified(callee[1]) == "numpy.einsum":
            # an einsum may hand back a view of an operand
            held = _distinct(o for o in (self._origin_of(a)
                                         for a in node.args[1:])
                             if self._outside(o) is not None)
            if held:
                return ("may", held)
        if callee[0] == "value" and _qualified(callee[1]) == "numpy.ndarray":
            buffer = node.args[2] if len(node.args) > 2 else next(
                (k.value for k in node.keywords if k.arg == "buffer"), None)
            if buffer is not None:
                # an array over a buffer is a view of it
                return self._origin_of(buffer)
        return self._made(node, callee)

    def _astype_may_alias(self, node: ast.Call) -> bool:
        """Whether `x.astype(...)` may hand back `x` itself: `copy` is
        given, by keyword or at its place in the signature of the
        receiver's `astype` (`_param_position`), as anything but the
        literal True. Positional arguments past the dtype, on a receiver
        whose `astype` has no readable signature, or handed through `*`
        or `**`, may give `copy` too."""
        given = [k.value for k in node.keywords if k.arg in ("copy", None)]
        given += [a for a in node.args if isinstance(a, ast.Starred)]
        if len(node.args) > 1:
            for cls in self._receiver_classes(node.func.value) or (None,):
                method = inspect.getattr_static(cls, "astype", None) \
                    if isinstance(cls, type) else None
                # a plain function or a C method lists its receiver first
                at = _param_position(method, "copy") if isinstance(
                    method, (types.FunctionType,
                             types.MethodDescriptorType)) else None
                if at is None:
                    given.extend(node.args[1:])
                elif len(node.args) > at - 1:
                    given.append(node.args[at - 1])
        return any(not (isinstance(v, ast.Constant) and v.value is True)
                   for v in given)

    def _made(self, node: ast.Call, callee):
        """The origin of what a library call or a method call makes: a
        made object of the type it is known to return (a class's
        constructor its class, `_effect_table.RETURNS`, a pure method
        of a known type by `_method_result`), a made value of a type the
        language's operators deal in for a pure function with no listed
        type, else a made object of unknown type."""
        func = node.func
        shown = self._shown(node)
        if isinstance(func, ast.Name) and func.id == "getattr" and \
                func.id not in self.scope and func.id not in self.origin:
            attr = self._constant_attribute(node)
            if attr is not None:
                return self._origin_of(ast.Attribute(
                    value=node.args[0], attr=attr, ctx=ast.Load()))
        owner = self._origin_of(func.value) if isinstance(
            func, ast.Attribute) else None
        if owner is not None and owner[0] != "unloaded" and not (
                owner[0] == "value" and isinstance(
                    owner[1], (types.ModuleType, type))):
            classes = self._receiver_classes(func.value)
            if classes is None:
                if self._outside(owner) is None and owner[0] != "unloaded" \
                        and not (owner[0] == "fresh" and len(owner) >= 3):
                    return ("fresh",)
                return ("fresh", None, shown)
            entry = _method_entry(classes, func.attr)
            if entry == "pure":
                result = _method_result(classes, func.attr)
                return ("fresh", result) if result else ("fresh",)
            if entry in ("draw", "threaded") or self._seeded_sample(node):
                return ("fresh",)
            return ("fresh", None, shown)
        if callee[0] == "value" and callee[1] is not None:
            obj = callee[1]
            if isinstance(obj, type):
                return ("fresh", obj)
            qualified = _qualified(obj) or callee[2]
            named = (_RETURNS.get(qualified)
                     or _RETURNS.get(callee[2]))
            if named is not None:
                found = _type_named(named)
                return ("fresh", found) if found else ("fresh", None, shown)
            if qualified in _NUMPY_PURE or _is_ufunc(obj):
                found = _type_named("numpy.ndarray")
                return ("fresh", found) if found else ("fresh", None, shown)
            if qualified in _PURE_BUILTINS or _entry_of(
                    obj, qualified, callee[2]) in ("pure", "callback"):
                # the callable a callback call is given is read at the
                # call; what it returns is a made value
                return ("fresh",)
            return ("fresh", None, shown)
        if callee[0] in ("local_fn", "unresolved"):
            return ("fresh",)
        return ("fresh", None, shown)

    def _seeded_sample(self, node: ast.Call) -> bool:
        """Whether a call is `sample` or `shuffle` given a seed."""
        return isinstance(node.func, ast.Attribute) and node.func.attr in (
            "sample", "shuffle") and any(
            k.arg in ("random_state", "seed") for k in node.keywords)

    def _constant_attribute(self, node: ast.Call) -> "str | None":
        """The attribute name a `getattr`, `setattr` or `delattr` call
        names as a literal (not a dunder), else None."""
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                and isinstance(node.args[1].value, str) \
                and node.args[1].value.isidentifier() \
                and not node.args[1].value.startswith("__") and not any(
                    isinstance(a, ast.Starred) for a in node.args):
            return node.args[1].value
        return None

    def _param_classes(self, name: str) -> "tuple | None":
        """The types parameter `name`'s annotation admits, or None."""
        if name not in self.param_types:
            found = _hint_classes(_static_hint(self.fn, name))
            if found is None:
                try:
                    note = inspect.signature(self.fn).parameters[
                        name].annotation
                except (TypeError, ValueError, KeyError):
                    note = inspect.Parameter.empty
                if type(note) is str:
                    word = re.split(r"[\[|]", note.strip("'\" "))[0].strip()
                    named = _ANNOTATION_WORDS.get(word.rsplit(".", 1)[-1])
                    cls = _type_named(named) if named else None
                    found = (cls,) if cls is not None else None
            self.param_types[name] = found
        return self.param_types[name]

    def _own_class(self, name: str) -> "tuple | None":
        """The classes the first parameter of a plain method of a project
        class defined at module level holds: that class and every class
        defined so far that inherits from it; None for any other
        parameter."""
        parts = (getattr(self.fn, "__qualname__", "") or "").split(".")
        params = list(_signature_params(self.fn))
        if len(parts) != 2 or not params or params[0] != name or \
                name not in self.effects.fixed_params:
            return None
        cls = self.scope.get(parts[0])
        if not issubclass(type(cls), type) or _reads_run_code(cls) or \
                not _project_class(cls) or _TYPE_DICT.__get__(cls).get(
                    parts[1]) is not self.fn:
            return None
        subclasses = _subclasses(cls)
        return None if subclasses is None else (cls, *subclasses)

    def _param_hint(self, name: str):
        return _static_hint(self.fn, name)

    def _classes_of(self, origin) -> "tuple | None":
        """The types an object of `origin` is known to be, or None."""
        kind = origin[0]
        if kind == "fresh":
            if len(origin) >= 2 and origin[1] is not None:
                found = origin[1] if isinstance(origin[1], tuple) \
                    else (origin[1],)
                found = tuple(c for c in found if c is not type(None))
                return found or None
            return None
        if kind == "param":
            return self._param_classes(origin[1])
        if kind == "value":
            if origin[1] is None:
                return (origin[3],) if len(origin) > 3 else None
            return (type(origin[1]),)
        if kind == "copy":
            return self._classes_of(origin[1])
        if kind == "dict":
            return (dict,)
        if kind == "seq":
            return (origin[2],) if len(origin) > 2 else None
        if kind == "instance":
            return (origin[1],)
        if kind == "element" and origin[1][0] == "param":
            inner = _element_hint(self._param_hint(origin[1][1]))
            return _hint_classes(inner) if inner is not None else None
        if kind == "element" and origin[1][0] == "value":
            return _held_types(origin[1][1])
        return None

    def _narrowing(self, test, taken: bool) -> dict:
        """`{name: types}` that branch `taken` of an `if` on `test` fixes
        (`_narrowed_by`), leaving out any name the test itself binds
        (`if isinstance(x, str) and (x := other)`)."""
        bound = {n.target.id for n in ast.walk(test)
                 if isinstance(n, ast.NamedExpr)
                 and isinstance(n.target, ast.Name)}
        return {k: v for k, v in self._narrowed_by(test, taken).items()
                if k not in bound}

    def _narrowed_by(self, test, taken: bool) -> dict:
        """`{name: types}` a test fixes in its body (`taken`): `type(x)
        is T` fixes x to exactly T, and `isinstance(x, T)` fixes it to T
        for a T no class can extend, or for one of the language's value
        types (`_VALUE_TYPES`), read as an annotation of it is, under
        `_VALUE_TYPE_ASSUMPTION`; tests joined by `and` each fix theirs. Only a name the
        function binds itself (a parameter or a local, never a global or
        a free name) is fixed; anything else fixes nothing."""
        if not taken:
            return {}
        if isinstance(test, ast.BoolOp):
            if isinstance(test.op, ast.And):
                out: dict = {}
                for value in test.values:
                    out.update(self._narrowed_by(value, taken))
                return out
            return {}
        if isinstance(test, ast.Compare) and len(test.ops) == 1 \
                and isinstance(test.ops[0], ast.Is) and isinstance(
                    test.left, ast.Call) and isinstance(test.left.func,
                                                        ast.Name) \
                and test.left.func.id == "type" and "type" not in self.scope \
                and "type" not in self.origin and len(test.left.args) == 1 \
                and self._local(test.left.args[0]):
            classes = self._class_values(test.comparators[0])
            return {test.left.args[0].id: classes} \
                if classes and len(classes) == 1 else {}
        if not (isinstance(test, ast.Call) and isinstance(test.func, ast.Name)
                and test.func.id == "isinstance"
                and "isinstance" not in self.scope
                and "isinstance" not in self.origin and len(test.args) == 2
                and self._local(test.args[0])):
            return {}
        classes = self._class_values(test.args[1])
        if not classes or any(c.__flags__ & _SUBCLASSABLE
                              and c not in _VALUE_TYPES for c in classes):
            return {}
        if any(c.__flags__ & _SUBCLASSABLE for c in classes):
            # a subclass could change the type's methods; the claim's
            # domain is read as fixing the type, as an annotation is
            self.effects.assumes.add(_VALUE_TYPE_ASSUMPTION)
        return {test.args[0].id: classes}

    def _local(self, node) -> bool:
        """Whether `node` is a name the function binds itself."""
        return isinstance(node, ast.Name) and node.id in self.origin and \
            node.id not in self.declared_global and \
            node.id not in self.declared_nonlocal and \
            node.id not in self.nonlocal_anywhere

    def _class_values(self, node) -> "tuple | None":
        """The classes an expression names (a class, or a tuple of
        them), or None."""
        if isinstance(node, ast.Tuple):
            parts = [self._class_values(e) for e in node.elts]
            if any(p is None for p in parts):
                return None
            return tuple(c for p in parts for c in p)
        origin = self._origin_of(node)
        if origin[0] != "value":
            return None
        value = origin[1]
        if isinstance(value, type):
            return (value,)
        if isinstance(value, tuple) and value and all(
                isinstance(v, type) for v in value):
            return value
        return None

    def _receiver_classes(self, node) -> "tuple | None":
        """The types the object `node` evaluates to is known to be: by
        an enclosing `isinstance` test, by its origin, and for an
        attribute or an item of a typed object by the type
        `_effect_table` lists for it."""
        if isinstance(node, ast.Name) and node.id in self.narrowed:
            return self.narrowed[node.id]
        if isinstance(node, ast.Attribute):
            origin = self._origin_of(node)
            if origin[0] == "value":
                return self._classes_of(origin)
            base = self._receiver_classes(node.value)
            return _attribute_classes(base, node.attr) if base else None
        if isinstance(node, ast.Subscript):
            origin = self._origin_of(node)
            if origin[0] == "value":
                return self._classes_of(origin)
            if isinstance(node.value, ast.Name) and self.origin.get(
                    node.value.id, ("",))[0] == "param":
                inner = _element_hint(self._param_hint(
                    self.origin[node.value.id][1]), mapping_values=True)
                if inner is not None:
                    return _hint_classes(inner)
            base = self._receiver_classes(node.value)
            if not base:
                return None
            keys = {_type_key(c) for c in base}
            if keys <= {"builtins.str", "builtins.bytes", "numpy.ndarray"}:
                return base
            return None
        return self._classes_of(self._origin_of(node))

    def _returned(self, fn, node: ast.Call):
        """The origin of what a call of project function `fn` returns:
        the argument passed for a parameter it hands back, an outside
        value it hands back, else fresh."""
        found = examine(fn)
        mapped = []
        for origin in found.returns:
            if origin[0] == "param":
                arg = _argument_for(fn, node, origin[1])
                if arg is None or arg == "default":
                    mapped.append(("opaque", f"what {fn.__name__} returns"))
                else:
                    mapped.append(self._origin_of(arg))
            elif origin[0] in ("value", "global"):
                mapped.append(origin)
            else:
                mapped.append(("opaque", f"what {fn.__name__} returns"))
        outside = [o for o in mapped if self._outside(o) is not None]
        if not outside:
            return ("fresh",)
        if found.returns_exact and len(outside) == 1:
            return outside[0]
        return ("may", _distinct(outside))

    def _shown(self, node) -> str:
        try:
            return ast.unparse(node)
        except Exception:
            return "an expression"

    def _outside(self, origin) -> "str | None":
        """What a write through an object of this origin changes, or None
        for an object made in the call."""
        kind = origin[0]
        if kind == "element":
            inner = self._outside(origin[1])
            if inner is None:
                return None
            if inner.startswith(_MAYBE):
                return inner
            return f"an element of {inner}"
        if kind == "may":
            labels = [lab for lab in (self._outside(o) for o in origin[1])
                      if lab is not None]
            if not labels:
                return None
            # a label may itself name several sources; each is named once
            sources = [source for lab in labels for source in
                       lab.replace(_MAYBE, "").replace(
                           "an object that may be ", "").split(" or ")]
            return (_MAYBE + "an object that may be "
                    + " or ".join(dict.fromkeys(sources)))
        if kind == "opaque":
            return _MAYBE + origin[1]
        if kind == "param":
            if origin[1] == self.generator:
                return None
            if self._shared_default(origin[1]):
                return (f"its argument {origin[1]}, whose default every "
                        f"call that leaves it out shares")
            return f"its argument {origin[1]}"
        if kind == "global":
            return f"the module-level {origin[1]}"
        if kind == "value":
            value, shown = origin[1], origin[2]
            if isinstance(value, type) and not shown.endswith("]") and \
                    _project_class(value):
                return f"the class {shown}"
            if isinstance(value, (types.FunctionType, types.BuiltinFunctionType,
                                  type)) and not shown.endswith("]"):
                return None
            if shown.startswith("os.environ"):
                return "os.environ"
            if isinstance(value, types.ModuleType):
                return f"the module {shown}"
            if "." not in shown and "[" not in shown:
                return f"the module-level {shown}"
            return shown
        return None

    # statements

    def visit(self, node) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._bind_import(node)
            return
        if isinstance(node, ast.Assign):
            if not (isinstance(node.value, (ast.Name, ast.Attribute))
                    and _dotted(node.value) is not None):
                # binding a name to an object is not a read of it
                self.expr(node.value)
            for target in node.targets:
                self._store(target, node.value)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.expr(node.value)
                self._store(node.target, node.value)
            return
        if isinstance(node, ast.AugAssign):
            self.expr(node.value)
            self._augmented(node)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # decorators, defaults and annotations run here, before the
            # name is bound
            for decorator in node.decorator_list:
                self.expr(decorator)
            self._signature(node.args, node.returns)
            # bound first: the body may call itself by its name
            self.origin[node.name] = ("local_fn",)
            returned = self._nested(node.name, node.args, node.body, node)
            if node.decorator_list:
                # what a decorated function returns is its decorator's
                returned = (("opaque", f"what {node.name} returns"),)
            if returned is not None and isinstance(node, ast.FunctionDef):
                self.origin[node.name] = ("local_fn", returned)
            return
        if isinstance(node, ast.ClassDef):
            self._class_made(node)
            return
        if isinstance(node, ast.Assert):
            self.expr(node.test)
            self._truth(node.test)
            if node.msg is not None:
                self.expr(node.msg)
            return
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    self._write_through(target, f"del {self._shown(target)}")
            return
        if isinstance(node, ast.If):
            self.expr(node.test)
            self._truth(node.test)
            test = ast.unparse(node.test)
            (self.effects.nested_tests if self.nesting
             else self.effects.own_tests).add(test)
            outer = self.effects.branch
            before = dict(self.origin)
            narrowed = dict(self.narrowed)
            after = []
            for taken, stmts in ((True, node.body), (False, node.orelse)):
                self.origin = dict(before)
                self.narrowed = {**narrowed, **self._narrowing(
                    node.test, taken)}
                self.effects.branch = (*outer, (test, taken))
                for stmt in stmts:
                    self.visit(stmt)
                after.append(self.origin)
            self.effects.branch = outer
            self.origin = _joined(*after)
            self.narrowed = {k: v for k, v in narrowed.items()
                             if not any(k in _bound_names(stmt) for stmt in (
                                 *node.body, *node.orelse))}
            return
        if isinstance(node, ast.Match):
            self.expr(node.subject)
            before = dict(self.origin)
            after = [dict(before)]
            for case in node.cases:
                self.origin = dict(before)
                for part in ast.walk(case.pattern):
                    bound = getattr(part, "name", None) if isinstance(
                        part, (ast.MatchAs, ast.MatchStar)) else getattr(
                        part, "rest", None) if isinstance(
                        part, ast.MatchMapping) else None
                    if bound:
                        # a part of the subject, of a type the pattern
                        # does not fix for a subclass
                        self.origin[bound] = ("opaque",
                                              "a value a match pattern binds")
                        self.narrowed.pop(bound, None)
                    if isinstance(part, ast.MatchClass):
                        self.expr(part.cls)
                    if isinstance(part, ast.MatchValue):
                        self.expr(part.value)
                if case.guard is not None:
                    self.expr(case.guard)
                for stmt in case.body:
                    self.visit(stmt)
                after.append(self.origin)
            self.origin = _joined(*after)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.expr(node.iter)
            self._iterated(node.iter)
            self._dunder(node.iter, "__iter__", [], node)
            before = dict(self.origin)
            self._bind(node.target, self._part_of(self._origin_of(node.iter)))
            self._decimal_elements(node.target, node.iter)
            for stmt in (*node.body, *node.body, *node.orelse):
                # twice: a name the body rebinds late is what an early
                # statement sees on the next pass
                self.visit(stmt)
            self.origin = _joined(before, self.origin)
            return
        if isinstance(node, ast.While):
            self.expr(node.test)
            self._truth(node.test)
            before = dict(self.origin)
            for stmt in (*node.body, *node.body, *node.orelse):
                self.visit(stmt)
            self.origin = _joined(before, self.origin)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr)
                for dunder in ("__enter__", "__exit__"):
                    self._dunder(item.context_expr, dunder, [], node)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars,
                               self._entered(item.context_expr))
            for stmt in node.body:
                self.visit(stmt)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                self.visit(child)
            elif isinstance(child, ast.expr):
                self.expr(child)
            elif isinstance(child, ast.excepthandler):
                if getattr(child, "name", None):
                    # the exception caught, raised in the call
                    self.origin[child.name] = ("fresh",)
                for stmt in child.body:
                    self.visit(stmt)
            else:
                for sub in ast.iter_child_nodes(child):
                    if isinstance(sub, ast.stmt):
                        self.visit(sub)
                    elif isinstance(sub, ast.expr):
                        self.expr(sub)

    def _class_made(self, node: ast.ClassDef) -> None:
        """A class the body defines: its decorators, bases and keywords
        are read, its body runs now, and each project base's
        `__init_subclass__` runs on it."""
        for part in (*node.decorator_list, *node.bases,
                     *(k.value for k in node.keywords)):
            self.expr(part)
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.visit(stmt)
        for base in node.bases:
            origin = self._origin_of(base)
            cls = origin[1] if origin[0] == "value" else None
            if not isinstance(cls, type) or not _project_class(cls):
                continue
            owner = next((k for k in _mro(cls)
                          if "__init_subclass__" in vars(k)), None)
            if owner is None or owner is object:
                continue
            hook = vars(owner)["__init_subclass__"]
            self._member_code(getattr(hook, "__func__", hook), base,
                              "__init_subclass__", [],
                              f"{cls.__name__}.__init_subclass__")
        self.origin[node.name] = ("opaque", f"the class {node.name}")

    def _bind_import(self, node) -> None:
        """Bind the names an `import` in the body binds. The examination
        never loads a module and reads nothing from one it may not have
        loaded: a body import is read through the loaded module only
        when that module is import-pure (`_import_pure`), and any other
        is unknown, its names bound as unloaded, whatever this process
        has loaded. A name read from a module is read from its
        namespace (`_module_attribute`); a name bound where the body
        declares it `global` rebinds the module-level name."""
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = _module_named(alias.name)
                top = alias.name.split(".")[0]
                bound = alias.asname or top
                readable = _import_pure(alias.name, module) and (
                    alias.asname is not None
                    or _import_pure(top, sys.modules.get(top)))
                if not readable:
                    self._unread_import(alias.name)
                    origin = ("unloaded", alias.name if alias.asname
                              else top)
                else:
                    origin = ("value", module, alias.name) \
                        if alias.asname else ("value", sys.modules[top], top)
                self._bind(ast.Name(id=bound, ctx=ast.Store()), origin)
            return
        try:
            full = importlib.util.resolve_name(
                "." * node.level + (node.module or ""),
                self.scope.get("__package__") or self.module.rpartition(
                    ".")[0]) if node.level else (node.module or "")
        except (ImportError, ValueError):
            full = node.module or ""
        module = _module_named(full)
        unread = not _import_pure(full, module)
        if unread:
            self._unread_import(full)
        for alias in node.names:
            bound = alias.asname or alias.name
            value = _ABSENT if unread else _module_attribute(
                module, alias.name)
            if not unread and (value is _ABSENT or isinstance(
                    value, types.ModuleType) and not _import_pure(
                    getattr(value, "__name__", ""), value)):
                self._unread_import(f"{full}.{alias.name}")
                value = _ABSENT
            origin = ("value", value, f"{full}.{alias.name}") \
                if value is not _ABSENT \
                else ("unloaded", f"{full}.{alias.name}")
            self._bind(ast.Name(id=bound, ctx=ast.Store()), origin)

    def _unread_import(self, name: str) -> None:
        """An import in the body that the examination does not read."""
        self.effects.add(Site("unknown", f"{self.name} imports {name}, a "
                              f"module the examination does not load or "
                              f"read"))

    def _signature(self, args, returns=None) -> None:
        """Read the parts of a nested function's signature that run
        where it is defined, in the enclosing scope: its defaults,
        keyword defaults and annotations."""
        for default in (*args.defaults, *args.kw_defaults):
            if default is not None:
                self.expr(default)
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                  *([args.vararg] if args.vararg else []),
                  *([args.kwarg] if args.kwarg else [])):
            if a.annotation is not None:
                self.expr(a.annotation)
        if returns is not None:
            self.expr(returns)

    def _nested(self, name: str, args, body,
                tree=None) -> "tuple | None":
        """Examine a function or lambda defined in the body where it
        stands: its parameters receive whatever a caller passes, and
        the names it binds are its own. Returns the origins of what it
        returns (each `return` of the function `tree`, or the lambda's
        body), or None for a generator function."""
        before = dict(self.origin)
        narrowed = self.narrowed
        # a free name the enclosing body rebinds may hold anything by the
        # time the nested function runs
        self.narrowed = {k: v for k, v in narrowed.items()
                         if k not in getattr(self, "bound_anywhere", ())}
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                  *([args.vararg] if args.vararg else []),
                  *([args.kwarg] if args.kwarg else [])):
            self.origin[a.arg] = ("opaque", f"an argument passed to {name}")
            self.narrowed.pop(a.arg, None)
        self.nesting += 1
        returned: "tuple | None"
        unread = (("opaque", f"what {name} returns"),)
        params = {a.arg for a in (*args.posonlyargs, *args.args,
                                  *args.kwonlyargs,
                                  *([args.vararg] if args.vararg else []),
                                  *([args.kwarg] if args.kwarg else []))}
        if isinstance(body, list):
            for stmt in body:
                self.visit(stmt)
            own = list(_own_statements(tree)) if tree is not None else []
            local = params | {n.id for n in own if isinstance(n, ast.Name)
                              and not isinstance(n.ctx, ast.Load)}
            values = [n.value for n in own
                      if isinstance(n, ast.Return) and n.value is not None]
            if tree is None or any(isinstance(n, (ast.Yield, ast.YieldFrom))
                                   for n in own):
                returned = unread
            elif self._late_bound(values, local):
                returned = unread
            else:
                returned = tuple(
                    self._origin_of(n.value) if n.value is not None
                    else ("fresh",) for n in own
                    if isinstance(n, ast.Return)) or (("fresh",),)
        else:
            self.expr(body)
            returned = unread if self._late_bound([body], params) \
                else (self._origin_of(body),)
        self.nesting -= 1
        self.origin = before
        self.narrowed = narrowed
        return returned

    def _late_bound(self, values: list, local: set) -> bool:
        """Whether a nested function's returned expressions read a free
        name (one not in `local`) that the enclosing body binds, so the
        value it returns is whatever that name holds when it is
        called."""
        bound: set = getattr(self, "bound_anywhere", set())
        return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                   and n.id not in local and n.id in bound
                   for value in values for n in ast.walk(value))

    def _entered(self, node):
        """The origin of what `with node as name` binds: the object
        itself for one from outside the call, what a project context
        manager yields (which mathema does not follow), else fresh."""
        if isinstance(node, ast.Call):
            callee = self._origin_of(node.func)
            if callee[0] == "value" and (
                    isinstance(callee[1], types.FunctionType)
                    and _project_source(callee[1]) is not None
                    or isinstance(callee[1], type)
                    and _project_class(callee[1])):
                return ("opaque", f"what {self._shown(node)} yields")
            return ("fresh",)
        origin = self._origin_of(node)
        return origin if self._outside(origin) is not None else ("fresh",)

    def _numeric_items(self, node) -> bool:
        """Whether what `node` iterates over is known to hold numbers
        only, whose set order is the same in every process."""
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return all(isinstance(e, ast.Constant) and isinstance(
                e.value, (int, float, complex)) for e in node.elts)
        if isinstance(node, ast.Name):
            return node.id in self.numeric_params
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "range":
            return True
        return False

    def _order_varies(self, node) -> bool:
        """Whether `node` is a set whose iteration order may change from
        one process to the next: one that may hold strings, bytes or
        objects hashed by identity. A set of numbers keeps one order."""
        if isinstance(node, ast.Set):
            return not self._numeric_items(node)
        if isinstance(node, ast.SetComp):
            return True
        if isinstance(node, ast.Name):
            return node.id in self.text_sets
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)):
            return self._order_varies(node.left) or \
                self._order_varies(node.right)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in ("set", "frozenset"):
                return bool(node.args) and not self._numeric_items(
                    node.args[0])
            if isinstance(func, ast.Attribute) and func.attr in (
                    "union", "intersection", "difference",
                    "symmetric_difference", "copy"):
                return self._order_varies(func.value)
        return False

    def _iterated(self, node) -> None:
        """An iteration of `node` whose order reaches the result: a set
        of strings iterates in an order that changes from one process
        to the next."""
        if self._order_varies(node):
            self.effects.add(Site("order", f"{self.name} iterates "
                                  f"{self._shown(node)}: the iteration order "
                                  f"of a set of strings varies across "
                                  f"processes"))

    def _bind(self, target, origin) -> None:
        if isinstance(target, ast.Name) and target.id in \
                self.declared_nonlocal:
            self.effects.add(Site("write", f"{self.name} rebinds "
                                  f"{target.id}, a variable of the function "
                                  f"that encloses it"))
            return
        if isinstance(target, ast.Name):
            if target.id in self.declared_global:
                self.effects.module_writes.add((self.module, target.id))
                self.effects.add(Site("write", f"{self.name} rebinds the "
                                      f"module-level {target.id}",
                                      "state.write"))
                return
            self.origin[target.id] = origin
            self.narrowed.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._bind(element.value if isinstance(element, ast.Starred)
                           else element, self._part_of(origin))

    def _target_parts(self, target) -> None:
        """Read the expressions inside an assignment target (an index, a
        call in the chain), never the stored-to object itself."""
        node = target
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            if isinstance(node, ast.Subscript):
                self.expr(node.slice)
            node = node.value
        if not isinstance(node, ast.Name):
            self.expr(node)

    def _store(self, target, value) -> None:
        if isinstance(target, ast.Name):
            # a name bound to what holds a Decimal it can see
            if self._decimal(value):
                self._decimal_names.add(target.id)
            else:
                self._decimal_names.discard(target.id)
        if isinstance(target, ast.Attribute):
            owner = self._origin_of(target.value)
            if owner[0] == "instance":
                found = inspect.getattr_static(owner[1], target.attr, None)
                setter = getattr(found, "fset", None)
                if isinstance(setter, types.FunctionType) and \
                        _project_source(setter) is not None:
                    self._reach(setter, ast.Call(
                        func=target, args=[value], keywords=[]),
                        bound=target.value)
                return
        if self._function_attribute(target):
            return
        if isinstance(target, (ast.Subscript, ast.Attribute)):
            self._target_parts(target)
            self._write_through(target, f"{self._shown(target)} = ...")
            return
        if isinstance(target, ast.Name):
            if self._order_varies(value):
                self.text_sets.add(target.id)
            else:
                self.text_sets.discard(target.id)
            self._bind(target, self._origin_of(value))
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(
                    value.elts) == len(target.elts) and not any(
                    isinstance(e, ast.Starred)
                    for e in (*value.elts, *target.elts)):
                for element, part in zip(target.elts, value.elts):
                    self._store(element, part)
                return
            for element in target.elts:
                inner = element.value if isinstance(
                    element, ast.Starred) else element
                if isinstance(inner, ast.Name):
                    self._bind(inner, self._part_of(self._origin_of(value)))
                else:
                    self._store(inner, ast.Constant(None))

    def _function_attribute(self, target) -> bool:
        """An attribute set on a function the body reaches by name
        (`f.calls = ...`): state the function object keeps between
        calls."""
        if not isinstance(target, ast.Attribute):
            return False
        owner = self._origin_of(target.value)
        if owner[0] != "value" or not isinstance(
                owner[1], (types.FunctionType, types.MethodType)):
            return False
        self.effects.add(Site("write", f"{self.name} sets "
                              f"{self._shown(target)}, an attribute the "
                              f"function {owner[2]} keeps between calls",
                              "state.write"))
        return True

    def _augmented(self, node: ast.AugAssign) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            self.narrowed.pop(target.id, None)
        if self._decimal(target) or self._decimal(node.value):
            self._decimal_flags(node)
        if self._function_attribute(target):
            return
        if isinstance(target, (ast.Subscript, ast.Attribute)):
            self._target_parts(target)
            root = target
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name):
                self._load(root)          # x[i] += 1 reads x[i] first
            self._write_through(target, self._shown(node))
            return
        if isinstance(target, ast.Name):
            if target.id in self.declared_global:
                self.effects.add(Site("write", f"{self.name} rebinds the "
                                      f"module-level {target.id}",
                                      "state.write"))
                return
            if target.id in self.declared_nonlocal:
                self._bind(target, ("fresh",))
                return
            origin = self.origin.get(target.id)
            if origin and origin[0] == "instance":
                dunder = _IN_PLACE.get(type(node.op))
                found = (inspect.getattr_static(origin[1], dunder, None)
                         if dunder else None)
                if isinstance(found, types.FunctionType) and \
                        _project_source(found) is not None:
                    self._reach(found, ast.Call(func=target,
                                                args=[node.value],
                                                keywords=[]), bound=target)
                return
            if origin and origin[0] in ("element", "may"):
                kind = self._kind_of(origin)
                if kind != "numbers":
                    label = self._outside(origin)
                    if label is not None and kind != "array" and \
                            not label.startswith(_MAYBE):
                        label = _MAYBE + "an object that may be " + label
                    if label is not None:
                        self.effects.add(Site("write", f"{self.name} "
                                              f"changes {label} in place "
                                              f"({self._shown(node)})"))
                        return
                self.origin[target.id] = ("fresh",)
                return
            if origin and origin[0] == "param" and isinstance(
                    node.op, (ast.Add, ast.Mult, ast.BitOr)) and \
                    self._mutable_param(origin[1]):
                self.effects.add(Site("write", f"{self.name} changes its "
                                      f"argument {origin[1]} in place "
                                      f"({self._shown(node)})"))
            else:
                self.origin[target.id] = ("fresh",)

    def _never_none(self, node) -> bool:
        """Whether an expression used as a seed is a parameter whose
        default is not None (the caller's value is its seed)."""
        origin = self._origin_of(node)
        if origin[0] != "param":
            return False
        try:
            default = inspect.signature(self.fn).parameters[
                origin[1]].default
        except (TypeError, ValueError, KeyError):
            return False
        return default is not None

    def _shared_default(self, name: str) -> bool:
        """Whether parameter `name` defaults to one mutable object."""
        try:
            default = inspect.signature(self.fn).parameters[name].default
        except (TypeError, ValueError, KeyError):
            return False
        return default is not inspect.Parameter.empty and \
            not _immutable(default)

    def _mutable_param(self, name: str) -> bool:
        annotation = None
        try:
            annotation = inspect.signature(self.fn).parameters[name].annotation
        except (TypeError, ValueError, KeyError):
            pass
        if annotation in (int, float, complex, str, bool, bytes, tuple):
            return False
        text = str(annotation)
        return not any(word in text for word in ("float", "int", "str",
                                                 "complex", "tuple"))

    def _note_module_write(self, origin) -> None:
        if origin[0] == "value" and "." not in origin[2] \
                and "[" not in origin[2]:
            self.effects.module_writes.add((self.module, origin[2]))

    def _write_through(self, target, shown: str) -> None:
        origin = self._origin_of(target.value if isinstance(
            target, (ast.Subscript, ast.Attribute)) else target)
        self._note_module_write(origin)
        changed = self._outside(origin)
        if origin[0] == "unresolved":
            self.effects.add(Site("unknown", f"{self.name} writes through "
                                  f"{origin[1]}, a name mathema cannot "
                                  f"resolve"))
        elif changed is not None:
            self.effects.add(Site("write", f"{self.name} changes {changed} "
                                  f"({shown})",
                                  self._changed_effect(origin, changed)))

    # expressions

    def expr(self, node) -> None:
        if isinstance(node, ast.Lambda):
            self._signature(node.args)
            self._lambda_returns[id(node)] = self._nested(
                "a lambda", node.args, node.body)
            return
        if isinstance(node, ast.Call):
            self.call(node)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            self._load(node)
            return
        if isinstance(node, ast.Attribute):
            if node.attr == "__dict__":
                self.effects.add(Site("unknown", f"{self.name} reads "
                                      f"{self._shown(node)}"))
            origin = self._origin_of(node)
            if origin[0] == "value" and origin[2] == "os.environ":
                self.effects.add(Site("hidden_read", f"{self.name} reads "
                                      f"os.environ"))
                return
            if isinstance(node.ctx, ast.Load):
                self._enum_member_read(node)
                self._attribute_code(node)
            self.expr(node.value)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                             ast.DictComp)):
            before = dict(self.origin)
            narrowed = self.narrowed
            if isinstance(node, ast.GeneratorExp):
                # a generator runs later, after any name the body binds
                # may have been rebound
                self.narrowed = {k: v for k, v in narrowed.items()
                                 if k not in self.bound_anywhere}
            for gen in node.generators:
                self.expr(gen.iter)
                if not isinstance(node, ast.SetComp):
                    self._iterated(gen.iter)
                self._bind(gen.target, self._part_of(
                    self._origin_of(gen.iter)))
                self._decimal_elements(gen.target, gen.iter)
                for cond in gen.ifs:
                    self.expr(cond)
            if isinstance(node, ast.DictComp):
                self.expr(node.key)
                self.expr(node.value)
            else:
                self.expr(node.elt)
            self.origin = before
            if isinstance(node, ast.GeneratorExp):
                self.narrowed = {k: v for k, v in narrowed.items()
                                 if k in self.narrowed}
            return
        if isinstance(node, ast.FormattedValue):
            # formatting a set writes its members in iteration order
            self._iterated(node.value)
        if isinstance(node, ast.NamedExpr):
            self.expr(node.value)
            self._bind(node.target, self._origin_of(node.value))
            return
        sides = [node.left, node.right] if isinstance(node, ast.BinOp) else \
            [node.left, *node.comparators] if isinstance(
                node, ast.Compare) else []
        if any(_is_sympy(self._receiver_classes(side)) for side in sides) \
                and any(self._may_be_text(side) for side in sides):
            self.effects.add(Site("unknown", f"{self.name} computes "
                                  f"{self._shown(node)} with what may be "
                                  f"text, which sympy reads as code",
                                  "code.dynamic"))
        if isinstance(node, ast.BinOp) and any(
                self._decimal(side) for side in (node.left, node.right)) \
                or isinstance(node, ast.UnaryOp) and not isinstance(
                    node.op, ast.Not) and self._decimal(node.operand) \
                or isinstance(node, ast.Compare) and any(
                    self._decimal(side) for side in (
                        node.left, *node.comparators)) and any(
                    self._may_be_float(side) for side in (
                        node.left, *node.comparators)) \
                or isinstance(node, ast.FormattedValue) and \
                self._decimal(node.value) \
                or isinstance(node, ast.Subscript) and \
                self._decimal(node.slice):
            # a Decimal key is compared with the keys of equal hash, a
            # float among them
            self._decimal_flags(node)
        if isinstance(node, (ast.Subscript, ast.FormattedValue)) and \
                isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
            dunder = "__getitem__" if isinstance(node, ast.Subscript) \
                else "__format__"
            classes = self._receiver_classes(node.value)
            if classes and _method_entry(classes, dunder) == "unread":
                self.effects.add(Site("unknown", f"{self.name} reads "
                                      f"{self._shown(node)}, which "
                                      f"{dunder} of {classes[0].__name__} "
                                      f"mathema cannot read"))
        if isinstance(node, ast.BinOp):
            self._operator_dunders(node)
        self._protocol_uses(node)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            self.effects.add(Site("order", f"{self.name} computes "
                                  f"{self._shown(node)}, a threaded reduction "
                                  f"whose last bit is not known to be the "
                                  f"same on every run"))
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child)
            elif isinstance(child, ast.comprehension):
                self.expr(child.iter)

    def _protocol_uses(self, node) -> None:
        """The special methods an expression runs on its operands: a
        comparison's, a truth test's, an item read's, a format's and a
        starred iteration's."""
        if isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)):
                    self._dunder(right, "__contains__", [left], node)
                elif type(op) in _COMPARE_DUNDERS:
                    mine, theirs = _COMPARE_DUNDERS[type(op)]
                    self._dunder(left, mine, [right], node)
                    self._dunder(right, theirs, [left], node)
                left = right
        elif isinstance(node, ast.BoolOp):
            for value in node.values:
                self._truth(value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self._truth(node.operand)
        elif isinstance(node, ast.IfExp):
            self._truth(node.test)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            self._dunder(node.value, "__getitem__", [node.slice], node)
        elif isinstance(node, ast.FormattedValue):
            self._text_of(node.value)
        elif isinstance(node, ast.Starred):
            self._dunder(node.value, "__iter__", [], node)

    def _operator_dunders(self, node: ast.BinOp) -> None:
        """A binary operator on an instance of a project class runs the
        dunder its class has (`__mul__` for the left operand, `__rmul__`
        for the right): a project function is read, the operand as its
        self; one a type `_effect_table` lists that dunder for changes
        nothing; any other is unknown. When the operand's class is only
        declared (an annotation, a declared return), not made in the
        body, a subclass may override the dunder: one that does, or
        subclasses that cannot be listed, make the operator unknown."""
        name = _BINARY_DUNDERS[type(node.op)]
        for operand, other, dunder in (
                (node.left, node.right, f"__{name}__"),
                (node.right, node.left, f"__r{name}__")):
            self._dunder(operand, dunder, [other], node)

    def _dunder(self, operand, dunder: str, args: list, node) -> None:
        """The special method `dunder` a use of `operand` runs (`node`
        shows the use): for each project class the operand is known to
        be, the method its class has is read, `operand` as its self;
        one a type `_effect_table` lists that method for changes
        nothing; any other is unknown. When the class is only declared
        (an annotation, a declared return), not made in the body, a
        subclass may override the method: one that does, or subclasses
        that cannot be listed, make the use unknown."""
        for cls in self._project_classes(operand, dunder, node):
            shown = f"{cls.__name__}.{dunder}"
            owner = next((k for k in _mro(cls) if dunder in vars(k)), None)
            if owner is None or not _project_class(owner) and \
                    dunder in _tables.TYPE_METHODS.get(_type_key(owner), ()):
                continue
            if owner is object:
                # object's own methods compare, format and look up by
                # identity and run no code of the class's
                continue
            self._member_code(vars(owner)[dunder], operand, dunder, args,
                              shown)

    def _project_classes(self, operand, name: str, node) -> list:
        """The project classes `operand` is known to be, whose `name` a
        use of it (`node`) runs: each class made in the body, and each
        declared one no subclass overrides `name` in; a declared class
        whose subclasses override it, or cannot be listed, makes the use
        unknown."""
        made = self._origin_of(operand)[0] in ("instance", "value")
        found = []
        for cls in self._receiver_classes(operand) or \
                self._declared_return(operand) or ():
            if not (isinstance(cls, type) and any(
                    _project_class(k) for k in _mro(cls))):
                continue
            below = None if made else _subclasses(cls)
            if not made and (below is None or any(
                    name in vars(k) for k in below)):
                self.effects.add(Site(
                    "unknown", f"{self.name} uses {self._shown(node)}, "
                    f"where a subclass of {cls.__name__} may run its own "
                    f"{name}"))
                continue
            found.append(cls)
        return found

    def _truth(self, node) -> None:
        """A truth test of `node`: its class's `__bool__`, else `__len__`."""
        self._dunder(node, "__bool__", [], node)
        self._dunder(node, "__len__", [], node)

    def _text_of(self, node, conversion: int = -1) -> None:
        """Making text of `node` (`str`, `print`, a format, an f-string):
        its class's `__format__`, `__str__` and `__repr__`."""
        for dunder in ("__format__", "__str__", "__repr__"):
            self._dunder(node, dunder, [], node)

    def _attribute_code(self, node: ast.Attribute) -> None:
        """An attribute read on an instance of a project class: a
        property's getter or a descriptor's `__get__` the class holds is
        read, and `__getattr__` where the class holds no such name."""
        for cls in self._project_classes(node.value, node.attr, node):
            held = next((vars(k)[node.attr] for k in _mro(cls)
                         if node.attr in vars(k)), _ABSENT)
            shown = f"{cls.__name__}.{node.attr}"
            if isinstance(held, property):
                if held.fget is not None:
                    self._member_code(held.fget, node.value, node.attr, [],
                                      shown)
            elif held is _ABSENT:
                self._dunder(node.value, "__getattr__",
                             [ast.Constant(node.attr)], node)
            elif not isinstance(held, (types.FunctionType, staticmethod,
                                       classmethod, *_C_DESCRIPTORS)) and \
                    hasattr(type(held), "__get__"):
                getter = getattr(type(held), "__get__")
                self._member_code(getter, node.value, "__get__", [], shown)

    def _declared_return(self, node) -> "tuple | None":
        """The types the return annotation of the project function `node`
        calls admits, or None."""
        callee = self._origin_of(node.func) if isinstance(
            node, ast.Call) else ("",)
        if callee[0] != "value" or not isinstance(
                callee[1], types.FunctionType) or \
                _project_source(callee[1]) is None:
            return None
        return _hint_classes(_static_hint(callee[1], "return"))

    def _enum_member_read(self, node: ast.Attribute) -> None:
        """An attribute read on a member of an enum, the class known from
        the receiver or a parameter's annotation: a class other than
        `enum`'s own that hooks attribute lookup is unknown; one that
        defines the attribute as a property has its getter read, the
        member as its self; any other descriptor is unknown."""
        import enum
        classes = self._receiver_classes(node.value)
        if classes is None and isinstance(node.value, ast.Name) and \
                self.origin.get(node.value.id, ("",))[0] == "param":
            hint = _static_hint(self.fn, self.origin[node.value.id][1])
            classes = (hint,) if isinstance(hint, type) else None
        for cls in classes or ():
            if not (isinstance(cls, type) and enum.Enum in _mro(cls)):
                continue
            stdlib = {v for v in vars(enum).values() if isinstance(v, type)}
            own = [k for k in (*_mro(cls), *_mro(type(cls)))
                   if k not in stdlib and k not in (object, type)]
            owner = next((k for k in _mro(cls) if node.attr in vars(k)), None)
            if any("__getattr__" in vars(k) or "__getattribute__" in vars(k)
                   for k in own):
                value = None
            elif owner not in own:
                continue
            else:
                value = vars(owner)[node.attr]
                if isinstance(value, (types.FunctionType, staticmethod,
                                      classmethod)) or \
                        not hasattr(type(value), "__get__"):
                    continue
                value = value.fget if type(value) is property else value
            self._member_code(value, node.value, node.attr, [],
                              f"{cls.__name__}.{node.attr}")

    def _member_code(self, fn, bound, attr: str, args: list,
                     shown: str) -> None:
        """Code a class runs on `bound` (a dunder, a property's getter):
        a project function is read, `bound` as its first parameter, and
        anything else is unknown."""
        if isinstance(fn, types.FunctionType) and \
                _project_source(fn) is not None:
            call = ast.Call(func=ast.Attribute(value=bound, attr=attr,
                                               ctx=ast.Load()),
                            args=args, keywords=[])
            self._reach(fn, ast.fix_missing_locations(
                ast.copy_location(call, bound)), bound=bound)
            return
        self.effects.add(Site("unknown", f"{self.name} runs {shown}, which "
                              f"mathema cannot read"))

    def _load(self, node: ast.Name) -> None:
        if node.id in self.origin:
            origin = self.origin[node.id]
            if origin[0] == "value":
                self._read_value(origin[1], origin[2])
            return
        if node.id in self.scope:
            self._read_value(self.scope[node.id], node.id)
            return
        if hasattr(builtins, node.id):
            return
        self.effects.add(Site("unknown", f"{self.name} uses {node.id}, a "
                              f"name mathema cannot resolve"))

    def _read_value(self, value, shown: str) -> None:
        """A read of a value from outside the call: the environment is a
        hidden read, a module, function, class, constant or logger is
        not, and any other module-level value is one other code can
        change."""
        if type(value) is _Unreadable:
            self.effects.add(Site("unknown", f"{self.name} reads {shown}, "
                                  f"whose attribute lookup runs code "
                                  f"mathema does not run"))
            return
        if value is os.environ or shown.startswith("os.environ"):
            self.effects.add(Site("hidden_read", f"{self.name} reads "
                                  f"os.environ"))
            return
        if shown in self.declared_global and shown in self.rebound:
            self.effects.add(Site("hidden_read", f"{self.name} reads the "
                                  f"module-level {shown}, which the call "
                                  f"also changes"))
            return
        if shown in self.declared_nonlocal and shown in self.rebound:
            self.effects.add(Site("hidden_read", f"{self.name} reads "
                                  f"{shown}, a variable of the function that "
                                  f"encloses it, which the call also "
                                  f"changes"))
            return
        if isinstance(value, (types.ModuleType, type)) or callable(value):
            if isinstance(value, types.FunctionType):
                self._reach(value)
            return
        if _immutable(value) or isinstance(
                value, _logger_types()):
            return
        if "." in shown or "[" in shown:
            return          # an attribute of a module, judged where called
        if shown in self.declared_global:
            self.effects.add(Site("hidden_read", f"{self.name} reads the "
                                  f"module-level {shown}, which it also "
                                  f"changes"))
            return
        text = (f"{self.name} reads the module-level {shown}, a value "
                f"other code can change")
        self.effects.module_reads.add((self.module, shown, text))
        self.effects.add(Site("unknown", text))

    def _reach(self, fn, node: "ast.Call | None" = None,
               bound=None, constructing: bool = False,
               written: "str | None" = None) -> None:
        """Examine a project function this body reaches, and merge it.
        At a call (`node`), a write the callee makes to one of its own
        parameters is a write here only when the argument passed there
        is not an object this call made; `bound` is the expression a
        method is called on, the first parameter of the callee; `written`
        is the call as the body writes it, for a library function."""
        if _project_source(fn) is None:
            self._library(fn, _qualified(fn) or getattr(fn, "__name__", "?"),
                          node, written=written)
            return
        found = examine(fn, constructing=constructing)
        if node is None:
            self.effects.merge(found)
            return
        passed = {site for _p, site in found.arg_writes}
        for site in (*found.writes, *found.hidden_reads,
                     *found.order_sensitive, *found.unknowns,
                     *found.unknown_writes):
            if site not in passed:
                self.effects.add(site)
        self.effects.module_writes |= found.module_writes
        self.effects.assumes |= found.assumes
        self.effects.module_reads |= found.module_reads
        callee = getattr(fn, "__name__", "f")
        for p, site in found.arg_writes:
            arg = _argument_for(fn, node, p, bound, constructing)
            if arg is None:
                self.effects.add(Site("unknown_write", f"{self.name} calls "
                                      f"{callee} with arguments mathema "
                                      f"cannot match to its parameters, "
                                      f"and {site.text}"))
                continue
            if arg == "default":
                self.effects.add(Site("write", f"{self.name} calls {callee} "
                                      f"without {p}, and {site.text}, the "
                                      f"default every call shares"))
                continue
            changed = self._outside(self._origin_of(arg))
            if changed is not None:
                self._note_module_write(self._origin_of(arg))
                self.effects.add(Site("write", f"{self.name} passes "
                                      f"{changed} to {callee}, and "
                                      f"{site.text}"))

    def call(self, node: ast.Call) -> None:
        for arg in node.args:
            self.expr(arg)
        for keyword in node.keywords:
            self.expr(keyword.value)
        func = node.func
        self._decimal_callable(node)
        self._builtin_protocols(node)
        if isinstance(func, ast.Name) and func.id in (
                *_ORDERED_CONSUMERS, "str", "repr", "format") \
                and node.args and func.id not in self.origin:
            self._iterated(node.args[0])
        if isinstance(func, ast.Attribute) and func.attr in ("join", "pop") \
                and (node.args or func.attr == "pop"):
            self._iterated(node.args[0] if func.attr == "join"
                           else func.value)
        if isinstance(func, ast.Name):
            name = func.id
            if name in self.origin:
                origin = self.origin[name]
                if origin[0] == "param":
                    if origin[1] != self.generator:
                        self.effects.add(Site("unknown", f"{self.name} calls "
                                              f"its argument {name}"))
                    return
                if origin[0] == "value":
                    self._callee(origin[1], origin[2], node)
                    return
                if origin[0] == "unloaded":
                    self._unloaded(origin, node)
                    return
                if origin[0] != "local_fn":
                    self.effects.add(Site("unknown", f"{self.name} calls "
                                          f"{name}, an object mathema cannot "
                                          f"follow"))
                return
            if name in ("hash", "id") and name not in self.scope:
                self.effects.add(Site("order", f"{self.name} calls {name}(), "
                                      f"whose value for a string, bytes or an "
                                      f"object varies across processes"))
                return
            if name in ("getattr", "setattr", "delattr") and \
                    name not in self.scope and \
                    self._constant_attribute(node) is not None:
                self._attribute_call(name, node)
                return
            if name in _UNREADABLE_BUILTINS and name not in self.scope:
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{_UNREADABLE_BUILTINS[name]}, which "
                                      f"mathema cannot read"))
                return
            if name in _WRITING_BUILTINS and name not in self.scope:
                kind = "write" if name == "print" else "hidden_read"
                self.effects.add(Site(kind, f"{self.name} calls {name}(), "
                                      f"which {_WRITING_BUILTINS[name]}"))
                return
            if name == "open" and name not in self.scope:
                self._open(node)
                return
            if name in self.scope:
                self._callee(self.scope[name], name, node)
                return
            if name == "type" and (len(node.args) != 1 or node.keywords):
                self.effects.add(Site("unknown", f"{self.name} makes a "
                                      f"class with type(...), which runs "
                                      f"its bases' __init_subclass__ and "
                                      f"metaclass"))
                return
            if name in _DECIMAL_BUILTINS and name not in self.scope and any(
                    self._decimal(a) for a in self._arguments(node)):
                self._decimal_flags(node)
            if name in _PURE_BUILTINS:
                if name in _BUILTIN_CALLBACKS and node.args:
                    self._called(node.args[_BUILTIN_CALLBACKS[name]], name)
                for keyword in node.keywords:
                    if keyword.arg == "key":
                        self._called(keyword.value, name)
                return
            if hasattr(builtins, name):
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{name}, which mathema has no entry "
                                      f"for"))
                return
            self.effects.add(Site("unknown", f"{self.name} calls {name}, a "
                                  f"name mathema cannot resolve"))
            return
        if isinstance(func, ast.Attribute):
            self.expr(func.value)
            owner = self._origin_of(func.value)
            if owner[0] == "unloaded":
                self._unloaded(("unloaded", f"{owner[1]}.{func.attr}",
                                *owner[2:]), node)
                return
            if owner[0] == "value" and isinstance(
                    owner[1], (types.ModuleType, type)):
                if isinstance(owner[1], types.ModuleType):
                    callee = _module_attribute(owner[1], func.attr)
                    if callee is _ABSENT:
                        self._unloaded(("unloaded",
                                        f"{owner[2]}.{func.attr}"), node)
                        return
                else:
                    callee = _static_member(owner[1], func.attr)
                    if callee is _UNREAD:
                        self.effects.add(Site("unknown", f"{self.name} calls "
                                              f"{owner[2]}.{func.attr}, whose "
                                              f"lookup runs code mathema "
                                              f"does not run"))
                        return
                    if callee is _ABSENT:
                        callee = None
                if callee is not None:
                    self._callee(callee, f"{owner[2]}.{func.attr}", node,
                                 owner=owner, written=(
                                     f"{owner[1].__name__}.{func.attr}"
                                     if isinstance(owner[1], types.ModuleType)
                                     else None))
                    return
            self._method(owner, func.attr, node)
            return
        self.expr(func)
        self.effects.add(Site("unknown", f"{self.name} calls "
                              f"{self._shown(func)}, which mathema cannot "
                              f"read"))

    def _decimal_callable(self, node: ast.Call) -> None:
        """A call given both a function written in the body (a lambda,
        or a local function) and what holds `Decimal` values: the
        function may receive them, and what it computes with them may
        set the context flags, which is unknown."""
        given = [*node.args, *(k.value for k in node.keywords)]
        local = any(isinstance(n, ast.Lambda) or isinstance(n, ast.Name)
                    and self.origin.get(n.id, ("",))[0] == "local_fn"
                    for g in given for n in ast.walk(g))
        if local and any(self._decimal(g) for g in given):
            self.effects.add(Site("unknown", f"{self.name} gives Decimal "
                                  f"values to a function it defines "
                                  f"({self._shown(node)}), which may set "
                                  f"decimal's context flags"))

    def _attribute_call(self, name: str, node: ast.Call) -> None:
        """`getattr`, `setattr` or `delattr` with a literal name, read as
        the attribute read, store or deletion it spells."""
        attr = self._constant_attribute(node)
        target = ast.Attribute(value=node.args[0], attr=attr,
                               ctx=ast.Load() if name == "getattr"
                               else ast.Store())
        if name == "setattr" and len(node.args) >= 3:
            self._store(target, node.args[2])
        elif name == "delattr":
            self._write_through(target, f"del {self._shown(target)}")

    def _unloaded(self, origin, node: ast.Call) -> None:
        """A call through a module the examination does not read
        (`_bind_import`): unknown."""
        self.effects.add(Site("unknown", f"{self.name} calls {origin[1]}, "
                              f"from a module the examination does not "
                              f"read"))

    def _seedless_draw(self, owner, method: str, node: ast.Call) -> None:
        """A table or series method that draws at random when no seed is
        given: pandas `sample` (`random_state`), polars `sample` and
        `shuffle` (`seed`), and a rank that breaks ties at random."""
        seeded = any(k.arg in ("random_state", "seed") and not (
            isinstance(k.value, ast.Constant) and k.value.value is None)
            for k in node.keywords)
        if seeded or owner[0] == "param" and owner[1] == self.generator:
            return
        if method == "rank" and any(
                k.arg == "method" and isinstance(k.value, ast.Constant)
                and k.value.value == "random" for k in node.keywords):
            self.effects.add(Site("hidden_read", f"{self.name} ranks ties "
                                  f"at random with no seed "
                                  f"({self._shown(node)})"))
            return
        if method == "sample" and owner[0] != "value":
            self.effects.add(Site("unknown", f"{self.name} calls "
                                  f"{self._shown(node.func)} with no seed, "
                                  f"which draws from a shared random "
                                  f"generator when {self._shown(node.func.value)}"
                                  f" is a table or a series"))

    def _open(self, node: ast.Call) -> None:
        mode = node.args[1] if len(node.args) > 1 else next(
            (k.value for k in node.keywords if k.arg == "mode"), None)
        text = mode.value if isinstance(mode, ast.Constant) else "r"
        path = self._path_argument(node)
        if not isinstance(text, str) or any(c in text for c in "wax+"):
            self.effects.add(Site("write", f"{self.name} opens a file for "
                                  f"writing", "files.write", path))
        else:
            self.effects.add(Site("hidden_read", f"{self.name} reads a "
                                  f"file", "files.read", path))

    def _callee(self, obj, shown: str, node: ast.Call, owner=None,
                written: "str | None" = None) -> None:
        exits = sys.modules.get("mathema._exits")
        pure = _pure_class(obj) if type(obj) is not _Unreadable and \
            _reads_run_code(obj) else None
        if pure is not None:
            # a library class the table lists as pure, read by its name
            # alone: nothing its metaclass defines is looked up
            self._sympy_text(pure, written, node)
            return
        if type(obj) is _Unreadable or (
                not (exits is not None and type(obj) is exits._ExitsAsRaise)
                and _reads_run_code(obj)):
            self.effects.add(Site("unknown", f"{self.name} calls {shown}, "
                                  f"whose attribute lookup runs code "
                                  f"mathema does not run"))
            return
        inner = _static_value(obj, "__wrapped__")
        if not isinstance(obj, types.FunctionType) and isinstance(
                inner, types.FunctionType) and _static_value(
                obj, "__code__") is None and \
                _project_source(inner) is not None:
            # a cache wrapper with no Python code of its own
            # (functools.cache, lru_cache): the function it calls runs
            obj = inner
        if isinstance(obj, types.FunctionType):
            self._reach(obj, node, written=written)
            self._out_keyword(node)
            return
        if isinstance(obj, type) and not issubclass(obj, BaseException) and \
                _project_source(getattr(obj, "__init__", None)) is not None:
            # a project class: constructing it runs its __init__
            if self._construction_read(obj, _construction_unread(obj)
                                       or _store_hooks(obj)):
                self._reach(obj.__init__, node, constructing=True)
            return
        if isinstance(obj, type) and _project_class(obj) and \
                _generated_init(obj):
            if self._construction_read(obj, _dataclass_unread(obj)):
                self._dataclass_made(obj, node)
            return
        if isinstance(obj, type) and getattr(obj, "__init__", None) is \
                object.__init__ and getattr(obj, "__new__", None) is \
                object.__new__ and obj.__module__ not in ("builtins",) \
                and _entry_of(obj, _qualified(obj) or shown, written) is None:
            # a class that adds neither __init__ nor __new__ stores
            # nothing and runs nothing when it is built
            self._construction_read(obj, _construction_unread(obj))
            return
        if isinstance(obj, types.MethodType) and isinstance(
                getattr(obj, "__func__", None), types.FunctionType) and \
                _project_source(obj.__func__) is not None:
            self._reach(obj.__func__, node,
                        bound=node.func.value if isinstance(
                            node.func, ast.Attribute) else None)
            return
        self._library(obj, _qualified(obj) or shown, node, shown=shown,
                      owner=owner, written=written)

    def _sympy_text(self, qualified: str, written, node) -> None:
        """A sympy callable given what may be text reads it as code."""
        if node is None or not (qualified.startswith("sympy.") or (
                written or "").startswith("sympy.")) or \
                qualified in _SYMPY_NAMES:
            return
        text = next((a for a in self._arguments(node)
                     if self._may_be_text(a)), None)
        if text is not None:
            self.effects.add(Site(
                "unknown", f"{self.name} passes {self._shown(text)} to "
                f"{qualified}, which reads text as code (sympify)",
                "code.dynamic"))

    def _builtin_protocols(self, node: ast.Call) -> None:
        """The special methods a builtin runs on what it is given: `len`'s
        `__len__`, an iterating builtin's `__iter__`, `bool`'s truth
        test, and the text `str`, `repr`, `format`, `print` and a
        string's `format` make."""
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "format" and \
                isinstance(func.value, ast.Constant) and \
                isinstance(func.value.value, str):
            for arg in (*node.args, *(k.value for k in node.keywords)):
                self._text_of(arg)
            return
        if not isinstance(func, ast.Name) or func.id in self.origin or \
                func.id in self.scope or not node.args:
            return
        first = node.args[0]
        if func.id == "len":
            self._dunder(first, "__len__", [], node)
        elif func.id in _ITERATING_BUILTINS:
            for arg in node.args:
                self._dunder(arg, "__iter__", [], node)
        elif func.id == "bool":
            self._truth(first)
        elif func.id in ("str", "repr", "format"):
            self._text_of(first)
        elif func.id == "print":
            for arg in node.args:
                self._text_of(arg)

    def _construction_read(self, cls, unread: "str | None") -> bool:
        """Whether building `cls` is read by its `__init__`; when not,
        `unread` says what else it runs and the call is unknown."""
        if unread is None:
            return True
        self.effects.add(Site("unknown", f"{self.name} constructs "
                              f"{cls.__name__}, {unread}"))
        return False

    def _dataclass_made(self, cls, node: ast.Call) -> None:
        """Constructing a project dataclass: its generated `__init__`
        stores each field on the new object, calls each field's
        `default_factory` the call leaves out, and runs `__post_init__`
        when the class defines one."""
        import dataclasses
        for f in dataclasses.fields(cls):
            factory = f.default_factory
            if factory is not dataclasses.MISSING:
                if isinstance(factory, types.FunctionType) and \
                        _project_source(factory) is not None:
                    self._reach(factory)
                elif factory not in (list, dict, set, tuple, frozenset):
                    self._library(factory, _qualified(factory) or "a field "
                                  "default", None)
        post = getattr(cls, "__post_init__", None)
        if isinstance(post, types.FunctionType):
            if _project_source(post) is not None:
                self._reach(post, None, constructing=True)
            else:
                self.effects.add(Site("unknown", f"{self.name} constructs "
                                      f"{cls.__name__}, whose __post_init__ "
                                      f"mathema cannot read"))

    def _out_keyword(self, node) -> None:
        if node is None:
            return
        for keyword in node.keywords:
            if keyword.arg == "out":
                outs = keyword.value.elts if isinstance(
                    keyword.value, (ast.Tuple, ast.List)) \
                    else [keyword.value]
                for out in outs:
                    self._written_into(out, node, "out=")
            if keyword.arg == "overwrite_input" and node.args and not (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False):
                changed = self._outside(self._origin_of(node.args[0]))
                if changed is not None:
                    self.effects.add(Site("write", f"{self.name} lets "
                                          f"{self._shown(node.func)} reorder "
                                          f"{changed} (overwrite_input=True)"))
            if keyword.arg in ("inplace", "in_place") and not (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False):
                origin = self._origin_of(node.func.value) if isinstance(
                    node.func, ast.Attribute) else ("fresh",)
                changed = self._outside(origin)
                if changed is not None:
                    self.effects.add(Site("write", f"{self.name} changes "
                                          f"{changed} in place "
                                          f"({keyword.arg}=True)"))

    def _copied(self, qualified: str, node) -> bool:
        """`copy.copy` or `copy.deepcopy` of an object whose copy may run
        code of its own: its class (or one it inherits from, other than
        a builtin) defines `__copy__`, `__deepcopy__`, `__reduce__` or
        `__reduce_ex__`, or its type is unknown. Reported unknown."""
        if qualified not in ("copy.copy", "copy.deepcopy") or \
                node is None or not node.args:
            return False
        classes = self._receiver_classes(node.args[0])
        hooks = ("__copy__", "__deepcopy__", "__reduce__", "__reduce_ex__")
        if classes is not None and not any(
                any(h in vars(k) for h in hooks)
                for c in classes if isinstance(c, type)
                for k in _mro(c) if _TYPE_MODULE.__get__(k) != "builtins"):
            return False
        self.effects.add(Site("unknown", f"{self.name} copies "
                              f"{self._shown(node.args[0])}, whose copy may "
                              f"run code of its own ({qualified})"))
        return True

    def _written_into(self, out, node, said: "str | None" = None) -> None:
        """An argument a call writes its result into: a write to it when
        it comes from outside the call, and unknown when it is handed
        through `*` or is a name holding a display, whose members are
        what is written."""
        said = said or self._shown(node)
        origin = self._origin_of(out)
        if isinstance(out, ast.Starred) or origin[0] in (
                "seq", "holds", "dict"):
            self.effects.add(Site("unknown_write", f"{self.name} writes "
                                  f"its result into what "
                                  f"{self._shown(out)} holds "
                                  f"({said})", "state.args"))
            return
        changed = self._outside(origin)
        if changed is not None:
            self.effects.add(Site("write", f"{self.name} writes its "
                                  f"result into {changed} "
                                  f"({said})", "state.args"))

    def _library(self, obj, qualified: str, node, shown: "str | None" = None,
                 owner=None, written: "str | None" = None) -> None:
        if node is not None and (
                qualified.split(".")[0] in ("numpy", "pandas")
                or qualified in _ALIASING or qualified in _WRAP_UNLESS_COPIED
                or _is_ufunc(obj)) and (
                any(isinstance(a, ast.Starred) for a in node.args)
                or any(k.arg is None for k in node.keywords)):
            self.effects.add(Site("unknown_write", f"{self.name} hands "
                                  f"{self._shown(node.func)} arguments "
                                  f"through * or **, which mathema cannot "
                                  f"match to what it writes or wraps"))
            return
        self._out_keyword(node)
        self._unmarked(obj, node, receiver=False)
        if self._copied(qualified, node):
            return
        entry = _entry_of(obj, qualified, written)
        if node is not None and (qualified.split(".")[0].lstrip("_") in (
                "statistics", "numpy", "math", "fractions", "operator",
                "heapq", "bisect") or qualified == "collections.Counter") \
                and any(self._decimal(a) for a in self._arguments(node)):
            self._decimal_flags(node)
        if node is not None and qualified == "decimal.Decimal" and node.args:
            made = node.args[0]
            exact = isinstance(made, ast.Constant) and (
                type(made.value) is int or isinstance(made.value, str)
                and bool(_DECIMAL_TEXT.match(made.value)))
            if not exact:
                self._decimal_flags(node)
        if node is not None:
            self._conditions(qualified, written, node)
            dtype = next((k.value for k in node.keywords if k.arg == "dtype"),
                         None)
            at = _param_position(obj, "dtype")
            if dtype is None and at is not None and len(node.args) > at:
                dtype = node.args[at]
            if dtype is None and qualified.startswith("numpy.") and \
                    qualified.endswith("_like"):
                # a fill takes its template's dtype, which may be datetime64
                dtype = ast.Name(id="_template_dtype_", ctx=ast.Load())
            if dtype is not None:
                self._datetime_cast(dtype, list(node.args), qualified)
            self._sympy_text(qualified, written, node)
        module = qualified.rsplit(".", 1)[0] if "." in qualified else ""
        if entry is None and isinstance(obj, type) and issubclass(
                obj, BaseException):
            return
        if entry is None and owner is not None and isinstance(
                owner[1], _logger_types()):
            method = qualified.rsplit(".", 1)[-1]
            if method in _EMIT_METHODS:
                self._emission(owner[1], method)
                return
            entry = "write" if method in _MUTATING_METHODS else None
        if entry is None and _draws_shared_generator(obj):
            entry = "draw"
        if entry is None and qualified in _PURE_BUILTINS:
            entry = "pure"
        if module.split(".")[0] in ("numpy", "scipy", "pandas"):
            # numpy's ufuncs, which scipy.special and pandas arithmetic
            # run, read the floating-point error state np.seterr sets:
            # under all="raise", np.log(0) raises
            self.effects.assumes.add("numpy's default error state")
        if node is not None and qualified.startswith("json."):
            for keyword in node.keywords:
                if keyword.arg in _JSON_HOOKS:
                    self._called(keyword.value, qualified)
        out_at = _out_position(obj) if node is not None and not _is_ufunc(
            obj) else None
        if out_at is not None and len(node.args) > out_at:
            self._written_into(node.args[out_at], node)
        if node is not None and _is_ufunc(obj) and len(node.args) > obj.nin:
            # positional arguments past a ufunc's inputs are its outputs
            for out in node.args[obj.nin:]:
                self._written_into(out, node)
        if module == "decimal":
            # Decimal arithmetic rounds by the thread's current context
            self.effects.assumes.add("decimal's default context")
        # the call as the body writes it (a module's alias read as the
        # module's name), else where the object is defined
        name = written or (qualified if "." in qualified else
                           (shown or qualified))
        if qualified.rsplit(".", 1)[-1] in ("shuffle",) and node is not None \
                and node.args:
            changed = self._outside(self._origin_of(node.args[0]))
            if changed is not None:
                self.effects.add(Site("write", f"{self.name} changes "
                                      f"{changed} ({self._shown(node)})"))
        if qualified == "numpy.memmap":
            entry = self._memmap_mode(node)
        if qualified == "numpy.nan_to_num" and node is not None and any(
                k.arg == "copy" and isinstance(k.value, ast.Constant)
                and k.value.value is False for k in node.keywords):
            entry = "writes_first"
        if entry in ("writes_first", "writes_second"):
            at = 0 if entry == "writes_first" else 1
            written = None
            if node is not None:
                written = node.args[at] if len(node.args) > at else next(
                    (k.value for k in node.keywords
                     if k.arg in ("fp", "file")), None)
            changed = (self._outside(self._origin_of(written))
                       if written is not None else None)
            if changed is not None:
                self.effects.add(Site("write", f"{self.name} changes "
                                      f"{changed} ({self._shown(node)})"))
            return
        if entry == "callback":
            self._callbacks(node, qualified, name)
            return
        if entry == "open":
            if node is not None:
                self._open(node)
            return
        if entry == "pure":
            return
        if entry == "seeded":
            seed = None
            if node is not None:
                seed = node.args[0] if node.args else next(
                    (k.value for k in node.keywords
                     if k.arg in ("seed", "x", "a")), None)
            if node is not None and (seed is None or isinstance(
                    seed, ast.Constant) and seed.value is None):
                self.effects.add(Site("hidden_read", f"{self.name} calls "
                                      f"{name}() with no seed, which reads "
                                      f"fresh entropy"))
            elif seed is not None and not isinstance(seed, ast.Constant) \
                    and not self._never_none(seed):
                self.effects.add(Site("unknown", f"{self.name} seeds "
                                      f"{name} with {self._shown(seed)}, "
                                      f"which may be None"))
            return
        if entry == "threaded":
            self.effects.add(Site("order", f"{self.name} calls {name}, a "
                                  f"threaded reduction whose last bit is not "
                                  f"known to be the same on every run"))
            return
        if entry == "draw":
            self.effects.add(Site("hidden_read", f"{self.name} draws from the "
                                  f"shared random generator ({name})"))
            self.effects.add(Site("write", f"{self.name} advances the shared "
                                  f"random generator ({name})"))
            return
        if entry in _SAID:
            path = self._path_argument(node) if entry in (
                "file_read", "file_write") else ""
            found = _tables.definition(qualified) or (
                _tables.definition(written) if written else None)
            self._effect(entry, f"{self.name} calls {name}", path,
                         found.effect_kinds() if found else None,
                         per_call=qualified in _PER_CALL_STATE)
            return
        self.effects.add(Site("unknown", f"{self.name} calls {name}, which "
                              f"mathema has no purity entry for"))

    def _arguments(self, node: ast.Call) -> list:
        """The argument expressions of a call, positional and keyword, a
        starred one as itself."""
        return [*node.args, *(k.value for k in node.keywords)]

    def _may_be_text(self, node) -> bool:
        """Whether an argument may be or hold a text: anything but a
        literal number, an operator over values that cannot be text, or
        an object of a type known to hold no text (`_not_text`). A
        display, a starred argument or a container is text when what it
        holds may be, and a container whose element type is not known
        may hold text."""
        if isinstance(node, ast.Constant):
            return not isinstance(node.value, (int, float, complex, bool,
                                               type(None)))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return any(self._may_be_text(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return any(self._may_be_text(e) for e in (*node.keys,
                                                       *node.values)
                       if e is not None)
        if isinstance(node, ast.Starred):
            return self._may_hold_text(node.value)
        if isinstance(node, ast.BinOp):
            return self._may_be_text(node.left) or self._may_be_text(
                node.right)
        if isinstance(node, ast.UnaryOp):
            return self._may_be_text(node.operand)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                             ast.DictComp, ast.JoinedStr)):
            return True
        classes = self._receiver_classes(node)
        if classes is None:
            return True
        if all(_not_text(c) for c in classes):
            return False
        return self._may_hold_text(node)

    def _may_hold_text(self, node) -> bool:
        """Whether a container may hold a text: unless its annotation
        names an element type that holds none."""
        if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            return self._may_be_text(node)
        if isinstance(node, ast.Name) and self.origin.get(
                node.id, ("",))[0] == "param":
            hint = self._param_hint(self.origin[node.id][1])
            inner = _element_hint(hint, mapping_values=True)
            classes = _hint_classes(inner) if inner is not None else None
            if classes and all(_not_text(c) for c in classes):
                return False
        return True

    def _decimal(self, node, depth: int = 0) -> bool:
        """Whether an expression is, or may hold, a `Decimal` it can see:
        a Decimal, a display or a generator over one, a name bound to
        such a display, or what a call given one returns (a numpy array
        of objects holds them)."""
        if depth > 8:
            return False
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return any(self._decimal(e, depth + 1) for e in node.elts)
        if isinstance(node, ast.Dict):
            return any(self._decimal(e, depth + 1)
                       for e in (*node.keys, *node.values) if e is not None)
        if isinstance(node, ast.Starred):
            return self._decimal(node.value, depth + 1)
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            return self._decimal(node.elt, depth + 1) or any(
                self._decimal(g.iter, depth + 1) for g in node.generators)
        if isinstance(node, ast.Call) and _dotted(node.func) in (
                "Decimal", "decimal.Decimal"):
            return True
        if isinstance(node, ast.Call) and any(
                self._decimal(a, depth + 1) for a in self._arguments(node)):
            return True
        if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute) and self._decimal(
                node.func.value, depth + 1):
            # a method of what holds Decimal values (`m.values()`)
            return True
        if isinstance(node, ast.Name) and node.id in self._decimal_names:
            return True
        if isinstance(node, ast.Name):
            origin = self.origin.get(node.id, ("",))
            if origin[0] in ("seq", "dict", "holds") and any(
                    self._origin_decimal(o) for o in self._held(origin)):
                return True
        if isinstance(node, ast.Name) and self.origin.get(
                node.id, ("",))[0] == "param":
            hint = self._param_hint(self.origin[node.id][1])
            for inner in (_element_hint(hint),
                          _element_hint(hint, mapping_values=True)):
                if inner is not None and any(
                        _type_key(c) == "decimal.Decimal"
                        for c in (_hint_classes(inner) or ())):
                    return True
        return any(isinstance(c, type) and _type_key(c) == "decimal.Decimal"
                   for c in (self._receiver_classes(node) or ()))

    def _decimal_elements(self, target, iterated) -> None:
        """Names a loop or comprehension binds from what holds `Decimal`
        values (`_decimal`) are read as holding one too."""
        if self._decimal(iterated):
            for n in ast.walk(target):
                if isinstance(n, ast.Name):
                    self._decimal_names.add(n.id)

    def _held(self, origin) -> list:
        """The origins a made container holds, where it records them."""
        if origin[0] == "seq":
            return list(origin[1])
        if origin[0] == "dict":
            return [o for _k, o in origin[1]]
        if origin[0] == "holds":
            return list(origin[1])
        return []

    def _origin_decimal(self, origin) -> bool:
        """Whether an object of `origin` is a `Decimal` by its type."""
        return any(isinstance(c, type) and _type_key(c) == "decimal.Decimal"
                   for c in (self._classes_of(origin) or ()))

    def _may_be_float(self, node) -> bool:
        """Whether an expression may be or hold a float: a float literal,
        a display holding one, a float by its type, or an object whose
        type is not known."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return any(self._may_be_float(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return any(k is None or self._may_be_float(k) for k in node.keys)
        if isinstance(node, ast.Starred):
            return self._may_be_float(node.value)
        classes = self._receiver_classes(node)
        # a container or a numpy array or scalar may hold a float
        return classes is None or any(
            isinstance(c, type) and (issubclass(c, (
                float, list, tuple, set, frozenset, dict)) or getattr(
                c, "__module__", "").split(".")[0] == "numpy")
            for c in classes)

    def _decimal_flags(self, node) -> None:
        """A computation on `Decimal` values: it rounds by the thread's
        current context and sets that context's flags."""
        self.effects.assumes.add("decimal's default context")
        self.effects.add(Site("write", f"{self.name} computes "
                              f"{self._shown(node)}, which sets decimal's "
                              f"context flags", "state.write", per_call=True))

    def _dtype_kind(self, dtype, depth: int = 0) -> str:
        """Whether a dtype the body gives is datetime64 ("datetime"),
        another type ("other"), or one examine cannot tell ("unknown"):
        a text or bytes literal by its spelling ("datetime64[ms]",
        "M8[ms]", "M"), `numpy.dtype(...)` by its argument, a structured
        dtype by its fields, and a module-level type or dtype by its
        kind. A dtype held in a local name or reached any other way is
        unknown."""
        if depth > 8:
            return "unknown"
        if isinstance(dtype, ast.Constant):
            value = dtype.value
            if isinstance(value, bytes):
                value = value.decode("latin-1")
            if not isinstance(value, str):
                return "other" if value is None else "unknown"
            return "datetime" if _datetime_spelling(value) else "other"
        if isinstance(dtype, ast.Call) and _dotted(dtype.func) and \
                _dotted(dtype.func).split(".")[-1] == "dtype" and dtype.args:
            return self._dtype_kind(dtype.args[0], depth + 1)
        if isinstance(dtype, (ast.List, ast.Tuple, ast.Dict)):
            parts = [p for p in (dtype.values if isinstance(dtype, ast.Dict)
                                 else dtype.elts) if p is not None]
            kinds = {self._dtype_kind(p, depth + 1) for p in parts}
            return "datetime" if "datetime" in kinds else (
                "unknown" if "unknown" in kinds else "other")
        if isinstance(dtype, (ast.Name, ast.Attribute)) and not (
                isinstance(dtype, ast.Name) and dtype.id in self.origin):
            origin = self._origin_of(dtype)
            if origin[0] != "value":
                return "unknown"
            return _value_dtype_kind(origin[1])
        return "unknown"

    def _datetime_cast(self, dtype, sources: list, said: str) -> None:
        """A cast to datetime64 (`dtype`) of what `sources` hold: text
        "now" or "today" among them reads the clock, and text that is
        not a literal may say so, which is unknown. A cast by a dtype
        examine cannot tell (`_dtype_kind`) of such text, or of what may
        be text, is unknown."""
        kind = self._dtype_kind(dtype)
        if kind == "other":
            return
        says_now = any(_clock_word(part) for src in sources
                       for part in ast.walk(src))
        if kind == "unknown":
            if says_now or any(self._may_be_text(src)
                               and not _literal_text(src) for src in sources):
                self.effects.add(Site("unknown", f"{self.name} casts what "
                                      f"may be text by a dtype mathema "
                                      f"cannot read ({said}), which reads "
                                      f"the clock when it is datetime64 "
                                      f"and the text says now",
                                      "env.clock"))
            return
        if says_now:
            self.effects.add(Site("hidden_read", f"{self.name} casts \"now\" "
                                  f"or \"today\" to datetime64 ({said}), "
                                  f"which reads the clock", "env.clock"))
        elif any(self._may_be_text(src) and not _literal_text(src)
                 for src in sources):
            self.effects.add(Site("unknown", f"{self.name} casts what may "
                                  f"be text to datetime64 ({said}), which "
                                  f"reads the clock when it says now",
                                  "env.clock"))

    def _holds(self, condition: str, node: ast.Call) -> bool:
        """Whether a call meets a definition's condition: `*` always;
        `text=w|v`, a text literal among its arguments is one of the
        words (any case); `text=*`, an argument that may be text is not
        a literal; `<keyword>=*`, the keyword is given and is not the
        literal False."""
        name, _, value = condition.partition("=")
        if condition == "*":
            return True
        if name == "text" and value == "*":
            return any(self._may_be_text(a) and not _literal_text(a)
                       for a in self._arguments(node))
        if name == "text":
            words = value.split("|")
            return any(_clock_word(part, words)
                       for a in self._arguments(node) for part in ast.walk(a))
        if value == "*":
            return any(k.arg == name and not (
                isinstance(k.value, ast.Constant) and k.value.value is False)
                for k in node.keywords)
        return False

    def _conditions(self, qualified: str, written: "str | None",
                    node: ast.Call) -> None:
        """The effect of each conditioned definition of a call that the
        call meets (`_effect_table.variants`), added to its plain one."""
        for name in dict.fromkeys(n for n in (qualified, written) if n):
            for condition, found in _tables.variants(name).items():
                if not condition or not self._holds(condition, node):
                    continue
                if found.entry in _SAID:
                    self._effect(found.entry, f"{self.name} calls {name} "
                                 f"({condition})", "",
                                 found.effect_kinds())
                else:
                    self.effects.add(Site(
                        "unknown", f"{self.name} calls {name} where "
                        f"{condition}, which mathema cannot read",
                        found.effect_kinds()[0]))

    def _effect(self, entry: str, said: str, path: str = "",
                kinds: "tuple | None" = None, per_call: bool = False) -> None:
        """Add the site of an effect `entry` (`_SAID`), `said` opening
        its sentence; `kinds`, the definition's vocabulary ids, name the
        site's effect where they are more precise than the entry's;
        `per_call` as `Site` has it."""
        kind, effect, words = _SAID[entry]
        if kinds:
            effect = kinds[0]
        self.effects.add(Site(kind, f"{said}, which {words}", effect, path,
                              per_call=per_call))
        if entry == "network":
            self.effects.add(Site("hidden_read", f"{said}, which reads what "
                                  f"another computer sends", effect))

    def _path_argument(self, node, at: int = 0) -> str:
        """The path a file call names, as the body writes it: its
        argument `at`, or a keyword naming a file, else ""."""
        if node is None:
            return ""
        found = node.args[at] if len(node.args) > at and not isinstance(
            node.args[at], ast.Starred) else next(
            (k.value for k in node.keywords if k.arg in _PATH_KEYWORDS), None)
        return self._shown(found) if found is not None else ""

    def _memmap_mode(self, node) -> str:
        """A `numpy.memmap` opened read-only (`mode="r"`, or `"c"`, whose
        changes stay in memory) reads its file; any other mode, the
        default `"r+"` included, writes it."""
        if node is None:
            return "file_write"
        mode = node.args[2] if len(node.args) > 2 else next(
            (k.value for k in node.keywords if k.arg == "mode"), None)
        if mode is None:
            return "file_write"
        if isinstance(mode, ast.Constant) and mode.value in (
                "r", "c", "readonly", "copyonwrite"):
            return "file_read"
        return "file_write"

    def _callbacks(self, node, qualified: str, where: str) -> None:
        """The callables a call that calls what it is given receives:
        its first argument (the second for `re.sub`, the third for
        `numpy.piecewise`), and the keywords that name one."""
        if node is None:
            return
        at = _CALLABLE_AT.get(qualified, 0)
        given = [node.args[at]] if len(node.args) > at else []
        given += [k.value for k in node.keywords
                  if k.arg in _CALLABLE_KEYWORDS]
        for arg in given:
            self._called(arg, where)

    def _called(self, node, where: str) -> None:
        """A callable `node` that the call `where` calls: a project
        function is examined, a library function is read by its entry,
        a lambda or a function defined in the body is read where it
        stands, a name or a value that is not callable (`agg("sum")`)
        calls nothing, and anything else is unknown."""
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for element in node.elts:
                self._called(element, where)
            return
        if isinstance(node, ast.Dict):
            for value in node.values:
                self._called(value, where)
            return
        if isinstance(node, (ast.Lambda, ast.Constant, ast.JoinedStr)):
            return
        origin = self._origin_of(node)
        if origin[0] == "local_fn":
            return
        if origin[0] == "value" and origin[1] is not None:
            obj = origin[1]
            if not callable(obj):
                return
            if isinstance(obj, types.MethodType) and isinstance(
                    obj.__func__, types.FunctionType):
                obj = obj.__func__
            if isinstance(obj, types.FunctionType) and \
                    _project_source(obj) is not None:
                self._reach(obj)
                return
            self._library(obj, _qualified(obj) or origin[2], None,
                          shown=origin[2])
            return
        if origin[0] == "fresh" and (len(origin) == 1 or isinstance(
                origin[1], type) and not _instances_callable(origin[1])):
            return
        if origin[0] == "param" and origin[1] == self.generator:
            return
        self.effects.add(Site("unknown", f"{self.name} passes "
                              f"{self._shown(node)} to {where}, which calls "
                              f"it, and mathema cannot read it"))

    def _emission(self, logger, method: str) -> None:
        """A log record emitted on `logger`: the standard library's own
        logging code changes nothing; an override of the emission path
        on the logger's class, or a handler, filter or formatter it
        reaches, is examined when it is project code and unknown
        otherwise."""
        logging = sys.modules["logging"]
        base = (logging.LoggerAdapter if isinstance(logger, logging.LoggerAdapter)
                else logging.Logger)
        path = ((method, "process", "log", "isEnabledFor")
                if base is logging.LoggerAdapter else
                (method, "_log", "handle", "callHandlers", "makeRecord",
                 "isEnabledFor", "filter"))
        for name in path:
            attr = getattr(type(logger), name, None)
            if attr is not None and attr is not getattr(base, name, None):
                self._user_logging_code(attr, f"{type(logger).__name__}.{name}")
        if base is logging.LoggerAdapter:
            self._emission(logger.logger, "log")
            return
        current = logger
        while current is not None:
            for item in (*getattr(current, "filters", ()),
                         *getattr(current, "handlers", ())):
                self._logging_part(item)
                for nested in (*getattr(item, "filters", ()),
                               getattr(item, "formatter", None)):
                    if nested is not None:
                        self._logging_part(nested)
            if not getattr(current, "propagate", False):
                break
            current = current.parent

    def _logging_part(self, part) -> None:
        if type(part).__module__.split(".")[0] == "logging":
            return
        for name in ("emit", "handle", "filter", "format"):
            attr = getattr(type(part), name, None)
            if attr is not None and getattr(attr, "__module__", "").split(
                    ".")[0] != "logging":
                self._user_logging_code(attr, f"{type(part).__name__}.{name}")

    def _user_logging_code(self, attr, shown: str) -> None:
        if isinstance(attr, types.FunctionType) and \
                _project_source(attr) is not None:
            self.effects.merge(examine(attr))
            return
        self.effects.add(Site("unknown", f"{self.name} emits a log record "
                              f"that reaches {shown}, which mathema cannot "
                              f"read"))

    def _method(self, owner, method: str, node: ast.Call) -> None:
        """A method call on an object: read by the type the object is
        known to be (`_effect_table.TYPE_METHODS`), else, on an object
        of unknown type, a method that would change it is a write to it
        and any other is unknown."""
        self._out_keyword(node)
        self._seedless_draw(owner, method, node)
        shown = self._shown(node.func)
        for keyword in node.keywords:
            if keyword.arg == "key":
                self._called(keyword.value, shown)
        if owner[0] == "instance":
            found = inspect.getattr_static(owner[1], method, None)
            if isinstance(found, (staticmethod, classmethod)):
                found = found.__func__
            if isinstance(found, types.FunctionType) and \
                    _project_source(found) is not None:
                self._reach(found, node, bound=node.func.value)
                return
            entry = _method_entry((owner[1],), method)
            if entry is None:
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{shown}, a method mathema "
                                      f"cannot read"))
                return
            self._apply(entry, owner, None, method, node)
            return
        if owner[0] == "value" and isinstance(
                owner[1], _logger_types()):
            if method in _EMIT_METHODS:
                self._emission(owner[1], method)
            elif method in _MUTATING_METHODS:
                self.effects.add(Site("write", f"{self.name} changes "
                                      f"{owner[2]} ({self._shown(node)})",
                                      "state.write"))
            elif method not in _READING_METHODS:
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{shown}, a method mathema has no "
                                      f"entry for"))
            return
        found = _static_member(owner[1], method) if owner[0] == "value" \
            else None
        if found is _UNREAD:
            self.effects.add(Site("unknown", f"{self.name} calls {shown}, "
                                  f"whose lookup runs code mathema does "
                                  f"not run"))
            return
        if owner[0] == "value" and found is not _ABSENT and \
                _draws_shared_generator(found):
            self._library(found, f"{owner[2]}.{method}",
                          node, shown=f"{owner[2]}.{method}")
            return
        if owner[0] == "param" and owner[1] == self.generator:
            return
        if owner[0] == "unresolved":
            self.effects.add(Site("unknown", f"{self.name} calls "
                                  f"{owner[1]}.{method}, a name mathema "
                                  f"cannot resolve"))
            return
        if self._seeded_sample(node):
            return
        if method in ("sort", "index", "count", "remove", "__contains__") \
                and self._decimal(node.func.value):
            # comparing the Decimal values it holds sets the flags
            self._decimal_flags(node)
        elif method in ("index", "count", "remove", "__contains__", "get",
                        "pop", "setdefault", "__getitem__") and any(
                self._decimal(a) for a in self._arguments(node)) and \
                self._may_be_float(node.func.value):
            # a Decimal compared with the floats it may hold sets the flags
            self._decimal_flags(node)
        elif self._decimal(node.func.value) and not all(
                isinstance(c, type) and _type_key(c) == "decimal.Decimal"
                for c in (self._receiver_classes(node.func.value)
                          or (None,))):
            self.effects.add(Site("unknown", f"{self.name} calls {shown} on "
                                  f"what holds Decimal values, which may "
                                  f"set decimal's context flags"))
        if method in ("astype", "to_numpy"):
            dtype = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "dtype"), None)
            if dtype is not None:
                self._datetime_cast(dtype, [node.func.value], shown)
        changed = self._outside(owner)
        classes = self._receiver_classes(node.func.value)
        own = self._own_class(node.func.value.id) if classes is None and \
            isinstance(node.func.value, ast.Name) else None
        methods = _project_methods(classes or own, method) \
            if classes or own else None
        if methods is not None:
            # a project class's own method: its source is read, for every
            # class the object may be
            for found in methods:
                self._reach(found, node, bound=node.func.value)
            return
        if classes is not None:
            entry = _method_entry(classes, method)
            if entry is None:
                on = f" on {changed}" if changed is not None and \
                    not changed.startswith(_MAYBE) else ""
                names = " or ".join(dict.fromkeys(
                    c.__name__ for c in classes))
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{shown}{on}, a method mathema has "
                                      f"no entry for on {names}"))
                return
            self._apply(entry, owner, changed, method, node,
                        _member_kinds(classes, method))
            return
        if changed is None:
            if owner[0] == "fresh" and len(owner) >= 3:
                self.effects.add(Site("unknown", f"{self.name} calls "
                                      f"{shown} on what {owner[2]} "
                                      f"returns, an object of unknown "
                                      f"type"))
                return
            if method in _MUTATING_METHODS or method in _READING_METHODS:
                return
            self.effects.add(Site("unknown", f"{self.name} calls {shown}, "
                                  f"a method mathema has no entry for"))
            return
        if method in _ARRAY_RETURNING_METHODS and \
                self._kind_of(owner) == "array":
            return
        if method in _MUTATING_METHODS:
            self._note_module_write(owner)
            self.effects.add(Site("write", f"{self.name} changes {changed} "
                                  f"({self._shown(node)})",
                                  self._changed_effect(owner, changed)))
            return
        if method in ("sample", "shuffle") and any(
                k.arg in ("random_state", "seed") for k in node.keywords):
            return
        if method in _DRAW_METHODS and owner[0] == "param":
            self.effects.add(Site("write", f"{self.name} advances "
                                  f"{changed}, a generator it does not own "
                                  f"({self._shown(node)})"))
            return
        if method == "dot":
            self.effects.add(Site("order", f"{self.name} calls "
                                  f"{shown}, a threaded "
                                  f"reduction whose last bit is not known to "
                                  f"be the same on every run"))
            return
        self.effects.add(Site("unknown", f"{self.name} calls {shown} on "
                              f"{changed}, an object of unknown type",
                              param=owner[1] if owner[0] == "param" else ""))

    def _method_out(self, classes: tuple, method: str,
                    node: ast.Call) -> None:
        """A positional `out` of a numpy method (`ndarray.take`,
        `ndarray.clip`, `ufunc.reduce`, ...), read from the method's
        signature (`_signature_of`) past its receiver, as a write to that
        argument; an argument past the receiver of a numpy method whose
        signature cannot be read is unknown."""
        for cls in classes:
            if getattr(cls, "__module__", "").split(".")[0] != "numpy":
                continue
            found = getattr(cls, method, None)
            if found is None:
                continue
            if _signature_of(found) is None:
                if node.args:
                    self.effects.add(Site("unknown", f"{self.name} calls "
                                          f"{self._shown(node.func)}, whose "
                                          f"parameters mathema cannot "
                                          f"read"))
                return
            self._unmarked(found, node, receiver=True)
            at = _out_position(found)
            if at is None or len(node.args) <= at - 1:
                continue
            changed = self._outside(self._origin_of(node.args[at - 1]))
            if changed is not None:
                self.effects.add(Site("write", f"{self.name} writes its "
                                      f"result into {changed} "
                                      f"({self._shown(node)})",
                                      "state.args"))
            return

    def _unmarked(self, obj, node, receiver: bool) -> None:
        """Each argument of a call of `obj` that its layout in
        `_effect_table.SIGNATURES` does not mark is unknown
        (`_unmarked_arguments`)."""
        if node is None:
            return
        for name in _unmarked_arguments(obj, node, receiver):
            given = "an argument mathema cannot match to a parameter" \
                if name == "*" else f"{name}, a parameter mathema has no " \
                f"reading of"
            self.effects.add(Site("unknown", f"{self.name} gives "
                                  f"{self._shown(node.func)} {given}"))

    def _changed_effect(self, owner, changed: str) -> str:
        """The effect of a change to an object from outside the call:
        the environment, state the process keeps (a module-level value,
        a module attribute), or "" for an argument."""
        if changed == "os.environ":
            return "state.set_env"
        if owner[0] in ("value", "global") or (
                owner[0] == "param" and self._shared_default(owner[1])):
            # a default every call that leaves it out shares outlives
            # the call
            return "state.write"
        return "state.args"

    def _apply(self, entry: str, owner, changed, method: str,
               node: ast.Call, kinds: "tuple | None" = None) -> None:
        """The effect of a method call whose entry on the receiver's
        type is `entry` (`_effect_table`), `changed` naming the
        receiver when it comes from outside the call."""
        shown = self._shown(node.func)
        receiver = self._shown(node.func.value)
        classes = self._receiver_classes(node.func.value) or ()
        if any(_type_key(c) == "decimal.Decimal" or (
                isinstance(c, type) and c.__module__ == "decimal")
               for c in classes):
            # Decimal arithmetic rounds by the thread's current context
            self.effects.assumes.add("decimal's default context")
        if _is_sympy(classes) and any(self._may_be_text(a)
                                      for a in self._arguments(node)):
            self.effects.add(Site("unknown", f"{self.name} calls {shown} "
                                  f"with what may be text, which sympy "
                                  f"reads as code (sympify)",
                                  "code.dynamic"))
        self._method_out(classes, method, node)
        if entry == "pure":
            return
        if entry == "mutates":
            if changed is not None:
                self._note_module_write(owner)
                self.effects.add(Site("write", f"{self.name} changes "
                                      f"{changed} ({self._shown(node)})",
                                      self._changed_effect(owner, changed)))
            return
        if any(getattr(c, "__module__", "").split(".")[0] in ("numpy",
                                                            "pandas")
               for c in classes):
            self.effects.assumes.add("numpy's default error state")
        if entry == "draw" and method in ("shuffle", "permutation_inplace") \
                and node.args:
            moved = self._outside(self._origin_of(node.args[0]))
            if moved is not None:
                self.effects.add(Site("write", f"{self.name} changes "
                                      f"{moved} ({self._shown(node)})",
                                      "state.args"))
        if entry == "draw":
            if changed is None:
                return
            if owner[0] == "param":
                self.effects.add(Site("write", f"{self.name} advances "
                                      f"{changed}, a generator it does not "
                                      f"own ({self._shown(node)})"))
                return
            self.effects.add(Site("hidden_read", f"{self.name} draws from "
                                  f"{changed} ({self._shown(node)})",
                                  "state.write"))
            self.effects.add(Site("write", f"{self.name} advances {changed} "
                                  f"({self._shown(node)})", "state.write"))
            return
        if entry == "threaded":
            self.effects.add(Site("order", f"{self.name} calls {shown}, a "
                                  f"threaded reduction whose last bit is "
                                  f"not known to be the same on every run"))
            return
        if entry == "callback":
            self._callbacks(node, "", shown)
            if method == "assign":
                for keyword in node.keywords:
                    self._called(keyword.value, shown)
            return
        if entry == "writes_first":
            if node.args:
                target = self._outside(self._origin_of(node.args[0]))
                if target is not None:
                    self.effects.add(Site("write", f"{self.name} changes "
                                          f"{target} ({self._shown(node)})"))
            return
        if entry == "file_write_arg":
            path = self._path_argument(node)
            if path:
                self._effect("file_write", f"{self.name} calls {shown}", path)
            return
        if entry == "open":
            mode = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "mode"), None)
            text = mode.value if isinstance(mode, ast.Constant) else "r"
            written = not isinstance(text, str) or any(c in text
                                                       for c in "wax+")
            self._effect("file_write" if written else "file_read",
                         f"{self.name} calls {shown}", receiver)
            return
        if entry in ("file_write", "file_read"):
            self._effect(entry, f"{self.name} calls {shown}", receiver,
                         kinds)
            return
        if entry in _SAID:
            self._effect(entry, f"{self.name} calls {shown}", "", kinds)
            return
        self.effects.add(Site("unknown", f"{self.name} calls {shown}, a "
                              f"method mathema has no entry for"))


def _defaults(fn) -> dict:
    """`{parameter: default value}` for every parameter with one."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    return {name: p.default for name, p in sig.parameters.items()
            if p.default is not inspect.Parameter.empty}


def _plain_literal(value) -> bool:
    """Whether a default is a value of the language's own literal types
    exactly (not a subclass), or a tuple of them: reading it runs no
    code of the program's."""
    if type(value) is tuple:
        return all(_plain_literal(v) for v in value)
    return type(value) in (int, float, complex, str, bytes, bool,
                           type(None))


def reachable_at_defaults(fn, effects: Effects, site: Site) -> bool:
    """Intent:
        Whether a site can happen in a call that leaves every defaulted
        parameter at its default: False only when one of the branch
        conditions around it, read with those defaults, is decided the
        other way (`if out is not None:` with `out=None`). A condition
        reading anything else is undecided, and the site counts.
    """
    defaults = _defaults(fn)
    if not defaults:
        return True
    for condition, wanted in effects.guards.get(site, ()):
        try:
            tree = ast.parse(condition, mode="eval")
        except SyntaxError:
            continue
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if not names or not names <= set(defaults) or not all(
                _plain_literal(defaults[n]) for n in names):
            # a default that is not a plain literal may run code of its
            # own when the condition reads it
            continue
        try:
            value = bool(eval(compile(tree, "<guard>", "eval"),
                              {"__builtins__": {}}, dict(defaults)))
        except Exception:
            continue
        if value != wanted:
            return False
    return True


def effects_line(fn) -> "dict | None":
    """Intent:
        The record's statement of a function's effects: `line`, one
        sentence (`opens a file for writing, reads os.environ`, `no side
        effects`, or `no side effects with default values` when every
        effect needs an argument the caller passes), `sites`, each
        effect a default call can have, and `writes`, those of them that
        change something outside the call. None when the source cannot
        be examined.
    """
    try:
        found = examine(fn)
    except Exception:
        return None
    sites = [*found.writes, *found.unknown_writes, *found.hidden_reads]
    name = getattr(fn, "__name__", "f")
    at_defaults = [site for site in sites
                   if reachable_at_defaults(fn, found, site)]

    def said(site: Site) -> str:
        text = site.text
        return text[len(name) + 1:] if text.startswith(name + " ") else text
    texts = list(dict.fromkeys(said(site) for site in at_defaults))
    if texts:
        line = ", ".join(texts)
    elif sites:
        line = "no side effects with default values"
    else:
        line = "no side effects"
    writes = [said(site) for site in at_defaults
              if site.kind != "hidden_read"]
    return {"line": line, "sites": texts,
            "writes": list(dict.fromkeys(writes))}


def writes_at_defaults(fn, effects: Effects) -> list:
    """The writes a call with every defaulted parameter at its default
    can make."""
    return [site for site in effects.writes
            if reachable_at_defaults(fn, effects, site)]


#: the effects a check never calls a function for (:draft): the file
#: system changed (a file or folder written, created, deleted, moved or
#: its settings changed), another computer reached or looked up,
#: another program started or signalled, the process ended at once or
#: signalled, the environment or the working folder changed, state the
#: process keeps between calls changed, and a wait, which no cap stops
NOT_CALLED_EFFECTS = frozenset({
    "files.write", "files.create", "files.delete", "files.move",
    "files.settings", "net.connect", "net.lookup", "proc.start",
    "proc.terminate", "state.set_env", "state.chdir", "state.write",
    "env.wait"})
#: the effects a check calls a function with (:draft): reads of the file
#: system, the process, the environment, the clock, the system and the
#: input; printing and logging; draws of entropy; changes to its own
#: arguments; and an exit, which the call reads as a raise
ADMITTED_EFFECTS = frozenset({
    "files.read", "state.read", "env.read_env", "env.read_system",
    "env.clock", "msg.read_input", "msg.print", "msg.log", "env.random",
    "state.args", "proc.exit"})
#: the effects examine cannot read, which a check does not call either
UNREAD_EFFECTS = frozenset({"unknown", "code.dynamic", "code.native"})
#: the callables that change only the decimal context, which each call
#: of user code is given afresh (`_exits.user_call`)
_PER_CALL_STATE = frozenset({"decimal.localcontext", "decimal.setcontext"})
#: the effects a child witness process admits: state its process keeps,
#: which ends with the child (`_contained`)
CHILD_STATE_EFFECTS = frozenset({"state.write", "state.set_env"})


def call_refusal(fn) -> "dict | None":
    """Intent:
        Why a check does not call `fn`: `{"effect": <effect id>,
        "site": <what examine read>, "effects": <every such id>}` for
        the effects of `NOT_CALLED_EFFECTS` or `UNREAD_EFFECTS` its
        examination finds at any site, naming the first site whose
        effect a child process refuses too (`CHILD_STATE_EFFECTS`), else
        the first, sites that change something before those that cannot
        be read; None when it finds none. A module-level value
        the function only reads is no such effect. A library callable is
        read from its entry in the effect table. A function another
        frontend read is refused when its facts say it is not pure or
        name such an effect, and its own Python body is read as well,
        unless it is mathema's own. A callable instance is read through
        its class's `__call__`, a `functools.partial` through the
        function it calls; an argument either holds that the call
        changes is state kept between calls.
    """
    from .analysis import Facts, written_elsewhere
    refused = NOT_CALLED_EFFECTS | UNREAD_EFFECTS
    name = getattr(fn, "__name__", "f")
    stated = _static_value(fn, "__mathema_facts__")
    if isinstance(stated, Facts) and written_elsewhere(stated):
        ids = [e for e in (stated.effects or []) if e in refused]
        if ids or stated.is_pure is False:
            return {"effect": ids[0] if ids else "unknown",
                    "site": f"{name}'s frontend states it is not pure",
                    "effects": sorted(set(ids) or {"unknown"})}
        code = _static_value(fn, "__code__")
        if code is None or os.path.abspath(code.co_filename).startswith(
                _MATHEMA_DIR + os.sep):
            return None
        return _site_refusal(_Examiner(fn, None, python_body=True).run(),
                             refused)
    if type(fn) is functools.partial:
        return _bound_refusal(fn.func, [*fn.args, *fn.keywords.values()],
                              _signature_params(fn.func)[:len(fn.args)]
                              + list(fn.keywords))
    # an instance that names the function it runs (`__wrapped__`) is read
    # as that function, as `examine` reads it
    own_call = _instance_call(fn) if _static_value(fn, "__wrapped__") is None \
        else None
    if own_call is not None:
        params = _signature_params(own_call)
        return _bound_refusal(types.MethodType(own_call, fn), [fn],
                              params[:1], examined=own_call)
    qualified = _qualified(_unwrapped(fn))
    entry = _entry_of(fn, qualified or "")
    if entry is not None:
        found_def = _tables.definition(qualified or "")
        kinds = (found_def.effect_kinds() if found_def is not None
                 else _tables.KINDS.get(entry, ("unknown",)))
        hit = next((k for k in kinds if k in refused), None)
        if hit is None:
            return None
        return {"effect": hit, "site": f"{qualified} is listed as {hit}",
                "effects": sorted({k for k in kinds if k in refused})}
    try:
        found = examine(fn)
    except Exception:
        return {"effect": "unknown",
                "site": f"the effects of {name} could not be read",
                "effects": ["unknown"]}
    return _site_refusal(found, refused)


def _site_refusal(found: Effects, refused: frozenset) -> "dict | None":
    """The refusal `call_refusal` gives for the sites of an examination."""
    # a module-level value read, which other code can change, is a read
    reads = {text for _module, _name, text in found.module_reads}
    hits = [site for site in (*found.writes, *found.unknown_writes,
                              *found.unknowns)
            if site.effect in refused and site.text not in reads
            and not site.per_call]
    if not hits:
        return None
    # the site named is one a child process refuses too, where there is one
    named = next((site for site in hits
                  if site.effect not in CHILD_STATE_EFFECTS), hits[0])
    out = {"effect": named.effect, "site": named.text,
           "effects": sorted({site.effect for site in hits})}
    # what the types of the call's arguments may settle: a method on an
    # argument, and what such methods return
    if any(site.param for site in hits) and all(
            site.effect == "unknown" and site.kind == "unknown"
            for site in hits):
        out["typed"] = True
    return out


#: `typed_refusal`'s readings, by function and argument types
_TYPED: dict = {}


def typed_refusal(fn, args: tuple, kwargs: dict) -> "dict | None":
    """Intent:
        `call_refusal` of a call of `fn` with `args` and `kwargs`, each
        parameter read as having the type of the value the call gives
        it; cached by function and types.
    """
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return call_refusal(fn)
    spread = _var_params(fn)
    types_of = tuple(sorted(((name, type(value))
                             for name, value in bound.arguments.items()
                             if name not in spread), key=lambda pair: pair[0]))
    key = (getattr(fn, "__code__", fn), types_of)
    if key not in _TYPED:
        examiner = _Examiner(fn, None)
        examiner.param_types.update(
            {name: (cls,) for name, cls in types_of})
        try:
            found = examiner.run()
        except Exception:
            _TYPED[key] = call_refusal(fn)
        else:
            _TYPED[key] = _site_refusal(found, NOT_CALLED_EFFECTS
                                        | UNREAD_EFFECTS)
    return _TYPED[key]


def _var_params(fn) -> frozenset:
    """The names of `fn`'s `*args` and `**kwargs` parameters."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return frozenset()
    return frozenset(p.name for p in params
                     if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD))


def _instance_call(obj) -> "types.FunctionType | None":
    """The plain `__call__` a project class outside mathema defines for
    its instance `obj`, read without running code; None for anything
    else."""
    cls = type(obj)
    if isinstance(obj, (types.FunctionType, types.MethodType,
                        types.BuiltinFunctionType)) or issubclass(cls, type) \
            or _reads_run_code(cls) or not _project_class(cls):
        return None
    found = next((_TYPE_DICT.__get__(k)["__call__"] for k in _mro(cls)
                  if "__call__" in _TYPE_DICT.__get__(k)), None)
    if not isinstance(found, types.FunctionType) or os.path.abspath(
            found.__code__.co_filename).startswith(_MATHEMA_DIR + os.sep):
        # mathema's own call adapters are read as the function they run
        return None
    return found


def _bound_refusal(target, held: list, params: list,
                   examined=None) -> "dict | None":
    """Intent:
        The refusal of a call of `target` with `held` already bound to
        `params`: the call's own, else, where the call changes one of
        `params` and what it holds is not immutable, a write to state the
        binding keeps between calls.
    """
    found = call_refusal(target)
    if found is not None:
        return found
    held_mutable = {p for p, v in zip(params, held) if not _immutable(v)}
    if not held_mutable:
        return None
    try:
        effects = examine(examined if examined is not None else target)
    except Exception:
        return None
    for param, site in effects.arg_writes:
        if param in held_mutable:
            return {"effect": "state.write",
                    "site": f"{site.text}, which the binding keeps between "
                            f"calls", "effects": ["state.write"]}
    return None
