# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Whether a computation is in `Decimal`, read without running it.

A `Decimal` operation rounds its result to the decimal context's
precision, and a `Decimal` NaN or infinity has no real reading, so a
computation in `Decimal` is not exact real arithmetic. This module
decides whether a function's computation is one by reading what is
already there: the function's code and annotations, the values its
names hold, and the source of the module it was defined in. Nothing is
called, imported or evaluated: every attribute is read from an object's
own dictionary (`inspect.getattr_static`, a module's `__dict__`), so no
property, `__getattr__` or annotation expression of the program runs.
"""
from __future__ import annotations

import ast
import builtins
import decimal
import dis
import functools
import inspect
import linecache
import sys
import sysconfig
import types
import typing

from ._decimal_rounding import (_RETURNED, _WALK_CAP, _codes,
                                _from_mathema_module)

__all__ = ["computes_in_decimal", "decimal_domain_parameters",
           "parameter_types"]

#: the modules whose objects are decimal arithmetic
_DECIMAL_MODULES = frozenset({"decimal", "_decimal", "_pydecimal"})
#: the calls deep a walk enters
_DEPTH = 6
#: the attributes deep a chain of module, class or object reads goes
_CHAIN = 4


class _Unresolved(Exception):
    """An annotation names something that cannot be read statically."""


_MISSING = object()


def computes_in_decimal(*callees) -> bool:  # :draft
    """Intent:
        Whether the computation `callees` stand for is in `Decimal`. A
        callee, or a Python function of the program it reaches (through
        the names its code reads, its closure cells, its default
        arguments, a `functools.partial`'s function and arguments, and
        the attributes its code names of a module, class or object it
        reads, read along chains up to `_CHAIN` deep; up to `_DEPTH`
        calls deep and `_WALK_CAP` functions, past either of which the
        answer is True), is in `Decimal` when:

        - a parameter or its result is annotated `Decimal`
          (`_annotation_is_decimal`): the class, a subclass, an alias of
          either, a type built from one (`Optional[Decimal]`), a
          `NewType` of one, or a `TypeVar` bound or constrained to one.
          A text annotation is resolved in the function's module, with
          the imports its source makes under `if TYPE_CHECKING:`; an
          annotation naming anything that does not resolve that way is
          read as possibly `Decimal`;
        - a name or attribute its code reads is an object of the decimal
          module (the module, `Decimal`, `Context`, `getcontext`, a
          `Decimal` value, a container holding one), or its code imports
          the decimal module;
        - a bound method's receiver holds one.

        A run that returned a `Decimal` from a callee answers True. A
        name is judged by the object it resolves to, never by its
        spelling. A function of an installed package or of the standard
        library is not entered.
    """
    if "decimal" not in sys.modules and "_decimal" not in sys.modules:
        return False
    seen: set = set()
    todo: list = []
    for callee in callees:
        if _receiver_holds_decimal(callee):
            return True
        todo.extend((v, 0) for v in _callables_in(callee))
    while todo:
        fn, level = todo.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        if len(seen) > _WALK_CAP:
            return True
        if fn.__code__ in _RETURNED:
            return True
        if _from_mathema_module(fn) or _library_code(fn.__code__):
            continue
        if _imports_decimal(fn.__code__) or _annotated_decimal(fn):
            return True
        globals_read, attributes = _names_read(fn.__code__)
        env = fn.__globals__
        read = [env[n] for n in globals_read if n in env]
        read += _cells(fn)
        read += list(fn.__defaults__ or ())
        read += list((fn.__kwdefaults__ or {}).values())
        found: list = []
        for v in read:
            found.append(v)
            found.extend(_attribute_chains(v, attributes))
        for v in found:
            if _decimal_object(v):
                return True
            reached = [c for c in _callables_in(v)
                       if not _from_mathema_module(c)
                       and not _library_code(c.__code__)]
            if reached and level >= _DEPTH:
                return True
            todo.extend((c, level + 1) for c in reached)
    return False


def decimal_domain_parameters(domain: "dict | None") -> frozenset:  # :draft
    """The variables a claim's domain gives a `Decimal` value: a bound
    that is one, a container holding one, or a domain whose pieces or
    attributes hold one."""
    out = set()
    for name, bound in (domain or {}).items():
        pieces = _static(bound, "pieces")
        if _decimal_object(bound) or any(
                _decimal_object(v) for v in _own_values(bound)) or (
                isinstance(pieces, (tuple, list)) and any(
                    _decimal_object(p) or any(_decimal_object(v)
                                              for v in _own_values(p))
                    for p in pieces)):
            out.add(name)
    return frozenset(out)


def parameter_types(fn) -> tuple:  # :draft
    """`(admitting, typed_otherwise)`: the parameters of `fn` whose
    annotation may admit a `Decimal` (`_annotation_is_decimal`), and those
    annotated with a type that admits none (`float`, `int`, `Fraction`,
    ...). Each annotation is read as `_annotated_decimal` reads it: as
    stored, or from the source where the function holds none."""
    if not isinstance(fn, types.FunctionType):
        fn = next(iter(_callables_in(fn)), None)
        if fn is None:
            return frozenset(), frozenset()
    env = _annotation_env(fn)
    written = {**_source_annotations(fn), **_stored_annotations(fn)}
    admitting: set = set()
    otherwise: set = set()
    for name, a in written.items():
        if name == "return" or a is None:
            continue
        (admitting if _annotation_is_decimal(a, env) else otherwise).add(name)
    return frozenset(admitting), frozenset(otherwise)


# reading objects without running them

def _static(value, name: str, default=None):
    """`value`'s attribute `name` as stored, no descriptor or
    `__getattr__` run; a module's from its `__dict__`."""
    if isinstance(value, types.ModuleType):
        return _module_dict(value).get(name, default)
    try:
        found = inspect.getattr_static(value, name, default)
    except Exception:  # an object whose layout cannot be read statically
        return default
    if isinstance(found, (staticmethod, classmethod)):
        return found.__func__
    return found


def _module_dict(module) -> dict:
    try:
        held = object.__getattribute__(module, "__dict__")
    except Exception:  # a module object with no dictionary
        return {}
    return held if type(held) is dict else {}


def _own_values(value) -> list:
    """The values in `value`'s own instance dictionary, read without
    running anything; none for a module, class or builtin value."""
    if isinstance(value, (type, types.ModuleType, types.FunctionType)) \
            or type(value).__module__ == "builtins":
        return []
    try:
        held = object.__getattribute__(value, "__dict__")
    except Exception:  # an object with no instance dictionary
        return []
    return list(dict.values(held)) if isinstance(held, dict) else []


def _items(value) -> "list | None":
    """The members of a list, tuple, set or dict (its values), read
    through the builtin type's own methods; None for anything else."""
    kind = type(value)
    if issubclass(kind, dict):
        return list(dict.values(value))
    for base in (list, tuple, set, frozenset):
        if issubclass(kind, base):
            return list(base.__iter__(value))
    return None


def _cells(fn) -> list:
    out = []
    for cell in fn.__closure__ or ():
        try:
            out.append(cell.cell_contents)
        except ValueError:
            pass
    return out


def _decimal_object(value, depth: int = 0) -> bool:
    """Whether `value` is the decimal module, a class or function of it
    (`Decimal`, `Context`, `getcontext`), a `Decimal` or `Context`, a
    subclass of either, a `functools.partial` over one, or a list,
    tuple, set or dict holding one at any depth."""
    if depth > 8 or value is None:
        return False
    kind = type(value)
    if kind in (bool, int, float, str, bytes, complex):
        return False
    if issubclass(kind, types.ModuleType):
        return _static(value, "__name__") in _DECIMAL_MODULES
    if issubclass(kind, type):
        return issubclass(value, (decimal.Decimal, decimal.Context)) \
            or type.__dict__["__module__"].__get__(value) in _DECIMAL_MODULES
    if issubclass(kind, (decimal.Decimal, decimal.Context)):
        return True
    if issubclass(kind, (types.BuiltinFunctionType, types.FunctionType)):
        return value.__module__ in _DECIMAL_MODULES
    if issubclass(kind, functools.partial):
        return any(_decimal_object(v, depth + 1) for v in
                   (value.func, *value.args, *(value.keywords or {}).values()))
    members = _items(value)
    if members is not None:
        return any(_decimal_object(v, depth + 1) for v in members)
    return False


def _receiver_holds_decimal(callee) -> bool:
    """Whether `callee` is a method bound to a decimal object, or to an
    object whose own attributes hold one."""
    if not isinstance(callee, (types.MethodType, types.BuiltinMethodType)):
        return False
    receiver = callee.__self__
    return _decimal_object(receiver) or any(
        _decimal_object(v) for v in _own_values(receiver))


def _callables_in(value, depth: int = 0) -> list:
    """The Python functions `value` stands for, read statically: itself
    and the functions its closure holds, a method's function, a
    `functools.partial`'s function and arguments, a class's own
    functions, an object's `__call__`, and what each wraps
    (`__wrapped__`)."""
    if depth > 8 or value is None:
        return []
    kind = type(value)
    if kind in (bool, int, float, str, bytes, complex) \
            or issubclass(kind, types.ModuleType):
        return []
    if issubclass(kind, types.MethodType):
        return _callables_in(value.__func__, depth + 1)
    if issubclass(kind, (staticmethod, classmethod)):
        return _callables_in(value.__func__, depth + 1)
    if issubclass(kind, functools.partial):
        out = []
        for v in (value.func, *value.args, *(value.keywords or {}).values()):
            out += _callables_in(v, depth + 1)
        return out
    if issubclass(kind, types.FunctionType):
        out = [value]
        for v in _cells(value):
            if isinstance(v, (types.FunctionType, functools.partial)):
                out += _callables_in(v, depth + 1)
        wrapped = _static(value, "__wrapped__")
        if wrapped is not None:
            out += _callables_in(wrapped, depth + 1)
        return out
    if issubclass(kind, type):
        if type.__dict__["__module__"].__get__(value) == "builtins":
            return []
        out = []
        for v in dict(type.__dict__["__dict__"].__get__(value)).values():
            if isinstance(v, (types.FunctionType, staticmethod, classmethod)):
                out += _callables_in(v, depth + 1)
        return out
    call = _static(kind, "__call__")
    if isinstance(call, types.FunctionType):
        return _callables_in(call, depth + 1)
    return []


def _attribute_chains(value, names: set) -> list:
    """The values read along attribute chains from `value` whose links
    are among `names` (the names a code object reads), up to `_CHAIN`
    links: the attributes of a module of the program, a class or an
    object, each read without running anything."""
    out: list = []
    frontier = [value]
    for _ in range(_CHAIN):
        following = []
        for v in frontier:
            if v is None or type(v) in (bool, int, float, str, bytes) \
                    or isinstance(v, types.FunctionType):
                continue
            if isinstance(v, types.ModuleType):
                if _static(v, "__name__") in _DECIMAL_MODULES \
                        or _library_module(v):
                    continue
                held = _module_dict(v)
                following += [held[n] for n in names if n in held]
                continue
            for n in names:
                found = _static(v, n, _MISSING)
                if found is not _MISSING:
                    following.append(found)
        out += following
        frontier = following
    return out


@functools.lru_cache(maxsize=None)
def _library_roots() -> tuple:
    """The directories of the standard library and installed packages."""
    paths = sysconfig.get_paths()
    return tuple(sorted({p for k in ("stdlib", "platstdlib", "purelib",
                                     "platlib")
                         if (p := paths.get(k))}))


def _library_path(path: "str | None") -> bool:
    if not isinstance(path, str) or not path:
        return True
    return any(path.startswith(root) for root in _library_roots())


def _library_code(code) -> bool:
    """Whether a code object belongs to the standard library or an
    installed package."""
    return _library_path(code.co_filename)


def _library_module(module) -> bool:
    """Whether a module is part of the standard library or an installed
    package (a built-in module has no file)."""
    return _library_path(_static(module, "__file__"))


#: the instructions that read a name from the module's globals
_GLOBAL_READS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})
#: the instructions that read an attribute of a value
_ATTRIBUTE_READS = frozenset({"LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"})


def _names_read(code) -> tuple:
    """The global names `code` (or code nested in it) reads, and the
    attribute names it reads of any value: a name read only as an
    attribute (`Cfg.scale`) is no read of a global of that name."""
    globals_read: set = set()
    attributes: set = set()
    for nested in _codes(code):
        for ins in dis.get_instructions(nested):
            if ins.opname in _GLOBAL_READS and isinstance(ins.argval, str):
                globals_read.add(ins.argval)
            elif ins.opname in _ATTRIBUTE_READS \
                    and isinstance(ins.argval, str):
                attributes.add(ins.argval)
    return globals_read, attributes


def _imports_decimal(code) -> bool:
    """Whether `code`, or code nested in it, imports the decimal module
    (`import decimal`, `from decimal import Decimal`)."""
    for nested in _codes(code):
        if not _DECIMAL_MODULES & set(nested.co_names):
            continue
        for ins in dis.get_instructions(nested):
            if ins.opname == "IMPORT_NAME" and str(ins.argval).split(".")[0] \
                    in _DECIMAL_MODULES:
                return True
    return False


# annotations

def _annotated_decimal(fn) -> bool:
    """Whether a parameter or the result of `fn` is annotated `Decimal`
    (`_annotation_is_decimal`). Each annotation is read as stored where
    the function holds it already evaluated, as text where it holds text
    (resolved in `_annotation_env`), and from the function's source
    where it holds none for a name its source annotates."""
    env = _annotation_env(fn)
    stored = _stored_annotations(fn)
    for value in stored.values():
        if _annotation_is_decimal(value, env):
            return True
    for name, text in _source_annotations(fn).items():
        if name not in stored and _annotation_is_decimal(text, env):
            return True
    return False


def _stored_annotations(fn) -> dict:
    """`fn`'s annotations without evaluating any: the stored dictionary
    where the function has no lazy annotations, and their text where it
    does (a function whose annotations are evaluated on first read)."""
    annotate = _lazy_annotations(fn)
    if annotate is None:
        try:
            held = fn.__annotations__
        except Exception:  # an annotations dictionary that cannot be read
            return {}
        return dict(held) if isinstance(held, dict) else {}
    try:
        import annotationlib  # type: ignore[import-not-found]
        return dict(annotationlib.get_annotations(
            fn, format=annotationlib.Format.STRING))
    except Exception:  # annotations whose text cannot be recovered
        return {}


def _lazy_annotations(fn):
    """The function that evaluates `fn`'s annotations on first read
    (`__annotate__`), None where they are stored already."""
    if sys.version_info < (3, 14):
        return None
    try:
        return fn.__annotate__
    except Exception:  # a function object with no such slot
        return None


def _source_annotations(fn) -> dict:
    """The annotation text `fn`'s own `def` writes for each parameter and
    for `return`, read from its module's source; empty where the source
    cannot be found."""
    node = _def_node(fn)
    if node is None:
        return {}
    args = node.args
    out = {a.arg: ast.unparse(a.annotation)
           for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                     *(x for x in (args.vararg, args.kwarg) if x))
           if a.annotation is not None}
    if getattr(node, "returns", None) is not None:
        out["return"] = ast.unparse(node.returns)
    return out


def _module_tree(filename: str) -> "ast.Module | None":
    lines = linecache.getlines(filename)
    if not lines:
        return None
    return _parsed("".join(lines))


@functools.lru_cache(maxsize=64)
def _parsed(source: str) -> "ast.Module | None":
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError):
        return None


def _def_node(fn):
    """The `def` of `fn` in its module's source: the function of that name
    whose first line (its first decorator's, if it has any) is the code
    object's."""
    code = fn.__code__
    tree = _module_tree(code.co_filename)
    if tree is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == code.co_name:
            first = min([node.lineno]
                        + [d.lineno for d in node.decorator_list])
            if first == code.co_firstlineno or node.lineno \
                    == code.co_firstlineno:
                return node
    return None


def _annotation_env(fn) -> dict:
    """The names an annotation of `fn` is read with: the module's
    globals, the cells its lazy annotations close over, the imports the
    module's source makes under `if TYPE_CHECKING:`, then builtins."""
    env = dict(vars(builtins))
    env.update(_type_checking_imports(fn))
    env.update(fn.__globals__)
    annotate = _lazy_annotations(fn)
    if isinstance(annotate, types.FunctionType):
        for name, cell in zip(annotate.__code__.co_freevars,
                              annotate.__closure__ or ()):
            try:
                env[name] = cell.cell_contents
            except ValueError:
                pass
    return env


def _type_checking_imports(fn) -> dict:
    """The names the module source of `fn` binds by an import under `if
    TYPE_CHECKING:` (or `if typing.TYPE_CHECKING:`), each the module or
    attribute it names where that module is already loaded, and an
    unresolved marker where it is not."""
    tree = _module_tree(fn.__code__.co_filename)
    if tree is None:
        return {}
    package = fn.__globals__.get("__package__") or ""
    out: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and _is_type_checking(node.test)):
            continue
        for stmt in node.body:
            for inner in ast.walk(stmt):
                if isinstance(inner, ast.Import):
                    for alias in inner.names:
                        if alias.asname:
                            out[alias.asname] = _loaded(alias.name)
                        else:
                            top = alias.name.split(".")[0]
                            out[top] = _loaded(top)
                elif isinstance(inner, ast.ImportFrom):
                    base = _absolute(inner.module or "", inner.level, package)
                    for alias in inner.names:
                        out[alias.asname or alias.name] = _imported(
                            base, alias.name)
    return out


def _is_type_checking(test) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _absolute(module: str, level: int, package: str) -> str:
    if not level:
        return module
    parts = package.split(".") if package else []
    if level > 1:
        parts = parts[:len(parts) - (level - 1)]
    return ".".join([*parts, module] if module else parts)


#: the stand-in for an import whose module is not loaded
_NOT_LOADED = object()


def _loaded(name: str):
    return sys.modules.get(name, _NOT_LOADED)


def _imported(module: str, name: str):
    found = sys.modules.get(module)
    if found is None:
        return _NOT_LOADED
    held = _module_dict(found)
    if name in held:
        return held[name]
    return sys.modules.get(f"{module}.{name}", _NOT_LOADED)


def _annotation_is_decimal(a, env: dict) -> bool:
    """Intent:
        Whether the annotation `a` may admit a `Decimal`: `Decimal` or a
        subclass of it; the type argument of `Annotated` (never its
        metadata); a union or a generic with such an argument (never the
        values of a `Literal`); a `NewType` whose supertype is one; a
        `TypeVar` bound or constrained to one; or text that resolves to
        one in `env`. Text naming anything that does not resolve there
        (a name nothing binds, an import not loaded, a call, an
        attribute an object does not hold) may admit one.
    """
    try:
        return _admits_decimal(a, env, 0)
    except _Unresolved:
        return True


def _admits_decimal(a, env: dict, depth: int) -> bool:
    if depth > 16 or a is None or a is _MISSING:
        return False
    if a is _NOT_LOADED:
        raise _Unresolved
    kind = type(a)
    if kind is str:
        return any(_admits_decimal(r, env, depth + 1)
                   for r in _resolve_text(a, env))
    if issubclass(kind, typing.ForwardRef):
        return _admits_decimal(a.__forward_arg__, env, depth + 1)
    if issubclass(kind, type):
        return issubclass(a, decimal.Decimal)
    if kind is typing.TypeVar:
        return any(_admits_decimal(x, env, depth + 1)
                   for x in _typevar_types(a))
    if kind is getattr(typing, "NewType", None) and isinstance(kind, type):
        return _admits_decimal(a.__supertype__, env, depth + 1)
    module = type.__dict__["__module__"].__get__(kind)
    if module not in ("typing", "types", "typing_extensions"):
        return False
    origin = typing.get_origin(a)
    args = typing.get_args(a)
    if origin is typing.Annotated:
        return _admits_decimal(args[0], env, depth + 1) if args else False
    if origin is typing.Literal:
        return False
    if origin is not None and _admits_decimal(origin, env, depth + 1):
        return True
    return any(_admits_decimal(x, env, depth + 1) for x in args)


def _typevar_types(tv) -> list:
    """A `TypeVar`'s bound and constraints, as text where they are
    evaluated lazily."""
    if sys.version_info >= (3, 14):
        try:
            import annotationlib  # type: ignore[import-not-found]
            out = []
            for which in ("evaluate_bound", "evaluate_constraints"):
                fn = getattr(tv, which)
                if fn is not None:
                    value = annotationlib.call_evaluate_function(
                        fn, annotationlib.Format.STRING)
                    out += list(value) if isinstance(value, tuple) else [value]
            return out
        except Exception:  # a bound whose text cannot be recovered
            raise _Unresolved from None
    return [tv.__bound__, *tv.__constraints__]


def _resolve_text(text: str, env: dict) -> list:
    """The objects an annotation's text names, read without evaluating
    it: each name from `env`, each dotted attribute from a module's
    dictionary or statically from a class or object, the type argument
    of `Annotated[...]`, nothing of a `Literal[...]`, and each part of a
    subscript, tuple, list or `|`. Raises `_Unresolved` for anything
    else."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        raise _Unresolved from None
    return _resolve_node(tree.body, env, 0)


def _resolve_node(node, env: dict, depth: int) -> list:
    if depth > 16:
        raise _Unresolved
    if isinstance(node, ast.Name):
        if node.id not in env or env[node.id] is _NOT_LOADED:
            raise _Unresolved
        return [env[node.id]]
    if isinstance(node, ast.Attribute):
        (base,) = _resolve_node(node.value, env, depth + 1) or [None]
        found = _static(base, node.attr, _MISSING)
        if found is _MISSING and isinstance(base, types.ModuleType):
            found = sys.modules.get(f"{_static(base, '__name__')}.{node.attr}",
                                    _MISSING)
        if found is _MISSING:
            raise _Unresolved
        return [found]
    if isinstance(node, ast.Subscript):
        (head,) = _resolve_node(node.value, env, depth + 1) or [None]
        parts = (node.slice.elts if isinstance(node.slice, ast.Tuple)
                 else [node.slice])
        if head is typing.Literal or _static(head, "_name") == "Literal":
            return [head]
        if head is typing.Annotated or _static(head, "_name") == "Annotated":
            return _resolve_node(parts[0], env, depth + 1)
        out = [head]
        for part in parts:
            out += _resolve_node(part, env, depth + 1)
        return out
    if isinstance(node, (ast.Tuple, ast.List)):
        out = []
        for e in node.elts:
            out += _resolve_node(e, env, depth + 1)
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (_resolve_node(node.left, env, depth + 1)
                + _resolve_node(node.right, env, depth + 1))
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return _resolve_text(node.value, env)
        if node.value is None or node.value is Ellipsis:
            return []
    raise _Unresolved
