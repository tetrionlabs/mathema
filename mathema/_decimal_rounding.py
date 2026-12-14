# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Whether a `Decimal` operation rounded while a point was computed.

A `Decimal` operation rounds its result to the decimal context's
precision when the exact result has more digits than the context keeps
(a division such as `Decimal(1) / 3`, a square root, a product past the
precision). The rounded value is another number than the mathematics,
and it is no float64 value either, so neither the exact reading nor
float64's precision bound speaks for it: a point where one rounded is
not counted (`ROUNDED`), unless the relation fails there by more than
the context's rounding can account for (`beyond_rounding`).

The rounding is read from the contexts a point's computation runs in
(`watched`): the current context, and every context the computation
installs through `localcontext` or `setcontext`. A computation can
round in a context none of these is (one built earlier and used through
its own methods, `ctx.divide(a, b)`), so a side holding a `Decimal`
that has no exact reading is read as a rounded one, though no watched
context rounded (`UNSEEN`): not counted, unless it misses by more than
rounding to the smallest precision watched can account for, which the
executed values witness. A context's own method read during the run
(`ctx.divide(a, b)`) adds its precision; a `Decimal` method given a
context at its call site (`d.sqrt(context=ctx)`) computes in it, and the
point's rounding is then unbounded (`UNBOUND`).
"""
from __future__ import annotations

import contextlib
import decimal
import functools
import math
import re
import sys
import types
from fractions import Fraction

__all__ = ["REASONS", "ROUNDED", "RoundingWatch", "UNBOUND", "UNSEEN",
           "beyond_rounding", "computes_in_decimal", "domain_holds_decimal",
           "holds_decimal", "may_touch_decimal", "touched_decimal",
           "watched"]

#: why a point where a `Decimal` operation rounded is not counted
ROUNDED = "a Decimal operation rounded; the exact reading declined"
#: why a point whose side holds a `Decimal` with no exact reading, where
#: no watched context rounded, is not counted unless it misses past the
#: rounding bound
UNSEEN = ("a Decimal operation may have rounded in a context the reading "
          "did not see; the exact reading declined")
#: why a point where a Decimal method was given a decimal context is not
#: counted, its rounding unbounded
UNBOUND = ("a Decimal operation may have rounded in a context the reading "
           "could not bound; the exact reading declined")
#: every reason a point is not counted for its Decimal arithmetic
REASONS = (ROUNDED, UNSEEN, UNBOUND)


class RoundingWatch:
    """The outcome of one `watched` block: `rounded` is True once a
    `Decimal` operation inside it raised the `Inexact` or `Rounded` flag
    of a watched context, or once a `Decimal` method was given a
    context at its call site (`UNBOUND`); `precision` is the
    smallest precision any watched context, or any context whose own
    method the block called, held, 1 when unbounded: the one the
    rounding bound reads; `reason` is why the point is not counted,
    None while it is."""

    def __init__(self) -> None:
        self.rounded = False
        self.precision: "int | None" = decimal.getcontext().prec
        self.reason: "str | None" = None
        #: the precisions of the contexts whose own methods ran
        self.called: list = []
        self.unbound = False
        #: whether the profiler read the block's calls
        self.hooked = False

    def unread(self, *sides) -> bool:
        """Read a point whose sides hold a Decimal from a block the
        profiler did not read as unbounded: its contexts are unknown.
        True when it was such a point."""
        if not self.hooked and any(holds_decimal(s) for s in sides):
            self.rounded, self.reason, self.precision = True, UNBOUND, 1
            return True
        return False


class _Watched(decimal.Context):
    """The current context of a `watched` block: a decimal context that
    keeps the smallest precision it is given (`lowest`), so a body that
    lowers the precision and restores it is read at the lower one.
    `lowest` is stored in the instance's own dictionary: the
    pure-Python `decimal.Context` refuses any attribute it does not
    define."""

    def __setattr__(self, name, value):
        if name == "prec" and isinstance(value, int):
            self.__dict__["lowest"] = min(getattr(self, "lowest", value),
                                          value)
        super().__setattr__(name, value)


#: the contexts the computations being watched installed, one list per
#: open `watched` block
_INSTALLED: list = []


def _from_mathema() -> bool:
    """Whether the call two frames up is mathema's own (its exact
    reading installs contexts of its own), the lexicon's examples
    aside, or the pure-Python decimal module's own (its `localcontext`
    manager installs the context it enters through `setcontext`, as the
    C module's does unseen)."""
    caller = sys._getframe(2)
    if _in_implementation(caller):
        return True
    name = caller.f_globals.get("__name__", "")
    return name.startswith("mathema.") and not name.startswith(
        "mathema.lexicon")


def _record(context) -> None:
    for installed in _INSTALLED:
        installed.append(context)


class _Entered:
    """A `localcontext` manager whose entered context is recorded."""

    def __init__(self, manager) -> None:
        self.manager = manager

    def __enter__(self):
        context = self.manager.__enter__()
        _record(context)
        return context

    def __exit__(self, *exc):
        return self.manager.__exit__(*exc)


_LOCALCONTEXT, _SETCONTEXT = decimal.localcontext, decimal.setcontext


def _localcontext(ctx=None, **kwargs):
    manager = _LOCALCONTEXT(ctx, **kwargs)
    return manager if _from_mathema() else _Entered(manager)


def _setcontext(context):
    _SETCONTEXT(context)
    if not _from_mathema():
        _record(context)


@contextlib.contextmanager
def watched(hooked: bool = True):
    """Intent:
        Run the block in a copy of the current decimal context with its
        flags cleared (the same precision, rounding mode and traps), and
        yield a `RoundingWatch` set when the block ends (by a return or
        a raise): `rounded` if a `Decimal` operation in it raised the
        `Inexact` or `Rounded` flag of that context or of a context the
        block installed through `decimal.localcontext` or
        `decimal.setcontext`, and `precision` the smallest precision
        any of them held.

    Notes:
        With `hooked` (`may_touch_decimal`), a profiler reads the block's
        calls for the decimal contexts' own methods (`_called`); it is
        set for the block only and the previous profiler is restored
        when the block ends. A function of the block that hands a value
        to a C callable which may carry a context into a `Decimal`
        method (a `functools.partial`, `map`, a callable argument) and
        reaches a context the block does not watch leaves the point
        unbounded (`_returned`). A context reached otherwise is not
        watched: a `Decimal` it rounded reads as unrounded here
        (`UNSEEN`).
    """
    watch = RoundingWatch()

    def profile(frame, event, arg):
        # the reading never raises into the computation: a failure of
        # its own leaves the point unbounded
        try:
            if event == "c_call":
                _called(watch, installed, frame, arg)
            elif event == "call":
                _entered(watch, installed, frame)
            elif event == "return":
                _returned(watch, installed, frame)
        except Exception:
            watch.unbound = True
    outer = decimal.getcontext()
    context = _Watched(prec=outer.prec, rounding=outer.rounding,
                       Emin=outer.Emin, Emax=outer.Emax,
                       capitals=outer.capitals, clamp=outer.clamp, flags=[],
                       traps=[s for s, on in outer.traps.items() if on])
    installed: list = [context]
    _INSTALLED.append(installed)
    saved = (decimal.localcontext, decimal.setcontext)
    decimal.localcontext, decimal.setcontext = (  # type: ignore[assignment]
        _localcontext, _setcontext)
    _SETCONTEXT(context)
    previous = sys.getprofile()
    watch.hooked = hooked
    if hooked:
        sys.setprofile(profile)
    try:
        yield watch
    finally:
        if hooked:
            sys.setprofile(previous)
        _SETCONTEXT(outer)
        decimal.localcontext, decimal.setcontext = saved  # type: ignore[assignment]
        _INSTALLED.pop()
        watch.precision = min([getattr(c, "lowest", c.prec) if c is context
                               else c.prec for c in installed]
                              + watch.called)
        if watch.unbound:
            watch.rounded, watch.reason, watch.precision = True, UNBOUND, 1
        elif any(c.flags[decimal.Inexact] or c.flags[decimal.Rounded]
                 for c in installed):
            watch.rounded, watch.reason = True, ROUNDED


def _called(watch: RoundingWatch, installed: list, frame,
            function) -> None:
    """Intent:
        Read one call of a C function in a watched block: a method of a
        decimal context the block does not watch adds that context's
        precision to `watch.called`; a `Decimal` method given a context
        at its call site (`d.sqrt(context=ctx)`, `d.sqrt(ctx)`,
        `Decimal.sqrt(d, ctx)`, or arguments the site spreads with `*`
        or `**`) sets `watch.unbound`, since it computes in a context
        the block may not watch (`_given_context`). Calls made from
        mathema's own code are not read.
    """
    owner = getattr(function, "__self__", None)
    if isinstance(owner, decimal.Context):
        if not any(owner is c for c in installed):
            watch.called.append(owner.prec)
        return
    if isinstance(owner, decimal.Decimal):
        receivers = 0
    elif getattr(function, "__objclass__", None) is decimal.Decimal:
        # the class's own method, its Decimal passed first
        receivers = 1
    else:
        return
    if frame is None:
        return
    module = frame.f_globals.get("__name__", "") or ""
    if module.startswith("mathema.") and not module.startswith(
            "mathema.lexicon"):
        return
    if _given_context(frame, getattr(function, "__name__", ""), receivers):
        watch.unbound = True


def _implementation_globals() -> "dict | None":
    """The globals of the pure-Python decimal module when `Decimal` is
    the pure-Python one (the interpreter was built without its C
    decimal module), else None."""
    import types
    add = vars(decimal.Decimal).get("__add__")
    return add.__globals__ if isinstance(add, types.FunctionType) else None


#: the pure-Python decimal module's globals, None with the C module
_IMPLEMENTATION = _implementation_globals()


def _in_implementation(frame) -> bool:
    """Whether the frame runs code of the pure-Python decimal module."""
    return frame is not None and _IMPLEMENTATION is not None \
        and frame.f_globals is _IMPLEMENTATION


def _entered(watch: RoundingWatch, installed: list, frame) -> None:
    """Intent:
        Read one call into the pure-Python decimal module from outside
        it, as `_called` reads a call of the C module: a method of a
        decimal context the block does not watch adds that context's
        precision to `watch.called`; a `Decimal` method given a context
        (its `context` argument not None) sets `watch.unbound`. A
        context's method is read whoever calls it, mathema's own code
        included (a claim's function may be one); a `Decimal` method
        called from mathema's own code is not read, nor are the
        module's calls of its own, nor the constructors, which do not
        round.
    """
    if not _in_implementation(frame):
        return
    caller = frame.f_back
    if caller is None or _in_implementation(caller):
        return
    code = frame.f_code
    if not code.co_argcount or code.co_name in ("__new__", "__init__"):
        return
    owner = frame.f_locals.get(code.co_varnames[0])
    if not any(getattr(vars(k).get(code.co_name), "__code__", None) is code
               for k in type(owner).__mro__):
        # a function of the module, not a method of its first argument
        return
    if isinstance(owner, decimal.Context):
        # a context's special methods (`__setattr__` when its precision
        # is set, `__repr__`) compute nothing in it
        if not code.co_name.startswith("__") \
                and not any(owner is c for c in installed):
            watch.called.append(owner.prec)
        return
    module = caller.f_globals.get("__name__", "") or ""
    if module.startswith("mathema.") and not module.startswith(
            "mathema.lexicon"):
        return
    if isinstance(owner, decimal.Decimal) \
            and frame.f_locals.get("context") is not None:
        watch.unbound = True


#: `_given_context`'s answer per call site, `(code, instruction)`
_CALL_SITES: dict = {}


def _context_position(name: str) -> "int | None":
    """The position of the `context` parameter of the `Decimal` method
    `name`, its receiver not counted, as the module's pure-Python
    reading declares it; None for a method that takes none."""
    import inspect
    try:
        import _pydecimal
        method = getattr(_pydecimal.Decimal, name)
        params = list(inspect.signature(method).parameters)
    except (ImportError, AttributeError, TypeError, ValueError):
        return 0
    if "context" not in params:
        return None
    return params.index("context") - 1


def _site_text(frame) -> "tuple[str, bool]":
    """Intent:
        The source text of the call the frame is making: the call's own
        span where the code records instruction positions
        (`co_positions`, Python 3.11 on), else the frame's whole current
        line, with whether it is the whole line.

    Raises:
        LookupError, ValueError: the source cannot be read.
    """
    import linecache
    code = frame.f_code
    positions = getattr(code, "co_positions", None)
    if positions is None:
        line = linecache.getline(code.co_filename, frame.f_lineno)
        if not line:
            raise LookupError("no source line")
        return line, True
    line, end, col, end_col = list(positions())[frame.f_lasti // 2]
    lines = linecache.getlines(code.co_filename)[line - 1:end]
    if not lines or col is None or end_col is None:
        raise LookupError("no call position")
    text = (lines[0][col:end_col] if line == end else
            lines[0][col:] + "".join(lines[1:-1]) + lines[-1][:end_col])
    return text, False


def _given_context(frame, name: str, receivers: int) -> bool:
    """Intent:
        Whether the call the frame is making to the `Decimal` method
        `name` is given a context, read from the call's own source text
        (`_site_text`): a `context=` keyword, a positional argument at
        or past the context's position (`receivers` the arguments
        standing before the method's own), or a `*` or `**` spread.
        Where only the whole line is known, the one call on it naming
        `name` is read. True where the call site cannot be read, or the
        line holds no such call or more than one. Answered once per call
        site.
    """
    import ast
    key = (frame.f_code, frame.f_lasti)
    if key in _CALL_SITES:
        return _CALL_SITES[key]
    position = _context_position(name)
    given = True
    if position is None:
        given = False
    else:
        call = None
        try:
            text, whole_line = _site_text(frame)
            node = ast.parse(text.strip(), mode="exec" if whole_line
                             else "eval")
            if whole_line:
                named = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                         and (isinstance(n.func, ast.Attribute)
                              and n.func.attr == name)]
                call = named[0] if len(named) == 1 else None
            else:
                call = getattr(node, "body", None)
        except (LookupError, SyntaxError, ValueError, TypeError,
                IndexError, AttributeError):
            call = None
        if isinstance(call, ast.Call):
            given = (any(k.arg in (None, "context") for k in call.keywords)
                     or any(isinstance(a, ast.Starred) for a in call.args)
                     or len(call.args) > position + receivers)
    _CALL_SITES[key] = given
    return given


#: `_hands_over`'s answer per code object
_HANDS_OVER: dict = {}
#: C callables that call a function they are given
_HIGHER_ORDER_NAMES = frozenset({"map", "filter", "reduce", "starmap",
                                 "methodcaller", "partial", "sorted", "min",
                                 "max", "accumulate"})


def _returned(watch: RoundingWatch, installed: list, frame) -> None:
    """Intent:
        Read one function of a watched block as it returns: one whose
        code may hand a context to a `Decimal` method through a C
        callable (`_hands_over`) sets `watch.unbound` when its locals
        (one level into a list, tuple, set or dict) or its module's
        globals hold a decimal context the block does not watch. Code of
        mathema's own is not read.
    """
    module = frame.f_globals.get("__name__", "") or ""
    if module.startswith("mathema.") and not module.startswith(
            "mathema.lexicon") or _in_implementation(frame):
        return
    if not _hands_over(frame):
        return

    def unwatched(values) -> bool:
        for v in values:
            items = (list(v.values()) if isinstance(v, dict) else list(v)
                     if isinstance(v, (list, tuple, set, frozenset)) else [v])
            for item in items:
                if isinstance(item, functools.partial):
                    item = [*item.args, *item.keywords.values()]
                    if unwatched(item):
                        return True
                    continue
                if isinstance(item, decimal.Context) and not any(
                        item is c for c in installed):
                    return True
        return False
    if unwatched(list(frame.f_locals.values())) or unwatched(
            list(frame.f_globals.values())):
        watch.unbound = True


def _hands_over(frame) -> bool:
    """Intent:
        Whether the frame's code holds a call through which a context
        could reach a `Decimal` method unseen by the profiler: a call of
        a `functools.partial`, of a C callable that calls what it is
        given (`map`, `functools.reduce`, `operator.methodcaller`, ...),
        of a C callable given a callable or a spread, or of a callable
        the code names in a way the reading cannot resolve (a local, a
        subscript, a call's result) other than a `Decimal` method by
        name. True where the source cannot be read. Answered once per
        code object.
    """
    import ast
    import inspect
    import textwrap
    import types
    code = frame.f_code
    if code in _HANDS_OVER:
        return _HANDS_OVER[code]
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(code)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        _HANDS_OVER[code] = True
        return True
    env = frame.f_globals
    builtins = env.get("__builtins__")
    builtins = (builtins if isinstance(builtins, dict)
                else getattr(builtins, "__dict__", {}))

    def resolve(node):
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            return builtins.get(node.id, _UNRESOLVED)
        if isinstance(node, ast.Attribute):
            base = resolve(node.value)
            if base is _UNRESOLVED:
                return _UNRESOLVED
            return getattr(base, node.attr, _UNRESOLVED)
        return _UNRESOLVED

    def python_code(value) -> bool:
        return isinstance(value, (types.FunctionType, types.MethodType)) \
            or (isinstance(value, type) and getattr(
                value, "__module__", "") not in ("builtins", "decimal",
                                                 "_decimal"))
    decimal_methods = set(dir(decimal.Decimal))
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        target = resolve(func)
        if target is _UNRESOLVED:
            if isinstance(func, ast.Attribute) \
                    and func.attr in decimal_methods:
                continue
            if isinstance(func, ast.Name) and func.id in (
                    "Decimal", "str", "float", "int", "len", "abs", "round",
                    "repr", "isinstance", "list", "tuple", "dict", "set"):
                continue
            found = True
            break
        if target is decimal.Decimal or isinstance(target, decimal.Context) \
                or python_code(target):
            continue
        if isinstance(target, functools.partial) or getattr(
                target, "__name__", "") in _HIGHER_ORDER_NAMES:
            found = True
            break
        given = [*node.args, *(k.value for k in node.keywords)]
        if any(isinstance(a, (ast.Starred, ast.Lambda)) for a in node.args) \
                or any(k.arg is None for k in node.keywords) \
                or any(callable(resolve(a)) and not isinstance(
                    resolve(a), type) for a in given):
            found = True
            break
    _HANDS_OVER[code] = found
    return found


_UNRESOLVED = object()


#: the names through which code reaches decimal arithmetic
_DECIMAL_NAMES = frozenset({"decimal", "Decimal", "Context", "localcontext",
                            "setcontext", "getcontext"})
#: `may_touch_decimal`'s answer per code object
_TOUCHES: dict = {}


def may_touch_decimal(*callees) -> bool:
    """Intent:
        Whether running `callees` can reach decimal arithmetic, which
        decides only whether a point's calls are read through the
        profiler (`watched`): the decimal module is loaded, and a
        callee, or a Python function it reaches through its globals,
        closure cells and default arguments (six calls deep, at most
        `_WALK_CAP` functions, past which the answer is True), lives in a
        module whose globals hold the decimal module or an object of it,
        or names one of `_DECIMAL_NAMES` in its code. A callee with no
        Python code is read as reaching none; mathema's own wrappers are
        read through their closures only. Answered once per function's
        code.

    Notes:
        A Decimal reached otherwise (through a module the walk does not
        enter, an object's method) comes from a run the profiler did not
        read, and a point whose side holds one is not counted
        (`RoundingWatch.unread`).
    """
    if "decimal" not in sys.modules and "_decimal" not in sys.modules:
        return False
    return any(_reaches_decimal(f) for c in callees
               for f in _functions_in(c) if not _from_mathema_module(f))


def touched_decimal(*callees) -> None:
    """Intent:
        Remember that running `callees` reached decimal arithmetic (a
        Decimal came back from a run the profiler did not read), so
        `may_touch_decimal` answers True for them from then on.
    """
    for callee in callees:
        for fn in _functions_in(callee):
            if not _from_mathema_module(fn):
                _TOUCHES[fn.__code__] = True
                _RETURNED.add(fn.__code__)


#: the code of each callee a run saw return a `Decimal`
_RETURNED: set = set()


#: the most functions one `may_touch_decimal` walk reads
_WALK_CAP = 2000


def _from_mathema_module(fn) -> bool:
    module = getattr(fn, "__module__", None) or ""
    return module.startswith("mathema.") and not module.startswith(
        "mathema.lexicon")


def _reaches_decimal(root) -> bool:
    """`may_touch_decimal` for one Python function, remembered per code
    object."""
    known = _TOUCHES.get(root.__code__)
    if known is not None:
        return known
    seen: set = set()
    todo = [(root, 0)]
    answer = False
    while todo:
        fn, level = todo.pop()
        code = fn.__code__
        if id(code) in seen:
            continue
        seen.add(id(code))
        if len(seen) > _WALK_CAP or _TOUCHES.get(code) is True:
            answer = True
            break
        if _from_mathema_module(fn):
            continue
        names: set = set()
        for nested in _codes(code):
            names.update(nested.co_names)
        if names & _DECIMAL_NAMES or _globals_hold_decimal(fn.__globals__):
            answer = True
            break
        if level >= 6:
            continue
        reached = [fn.__globals__.get(n) for n in names]
        reached += list(fn.__defaults__ or ())
        reached += list((fn.__kwdefaults__ or {}).values())
        for value in reached:
            if value is not None and not isinstance(value, type(sys)):
                todo.extend((f, level + 1) for f in _functions_in(value))
    _TOUCHES[root.__code__] = answer
    return answer


#: `_globals_hold_decimal`'s answer per module, `(globals, answer)`
_GLOBALS: dict = {}


def _globals_hold_decimal(env: dict) -> bool:
    """Whether a module's globals hold the decimal module or an object
    of it (`Decimal`, a context), remembered per module."""
    key = id(env)
    known = _GLOBALS.get(key)
    if known is not None and known[0] is env:
        return known[1]
    held = any(v is decimal or getattr(type(v), "__module__", None)
               in ("decimal", "_decimal")
               or getattr(v, "__module__", None) in ("decimal", "_decimal")
               for v in list(env.values()))
    _GLOBALS[key] = (env, held)
    return held


def _codes(code):
    """`code` and every code object nested in it."""
    yield code
    for const in code.co_consts:
        if hasattr(const, "co_consts"):
            yield from _codes(const)


def _functions_in(value) -> list:
    """The Python functions `value` stands for: itself, what it wraps
    (`__wrapped__`, a bound method's function, an object's `__call__`,
    a class's own methods), and the functions its closure holds."""
    import types
    found: list = []
    visited: set = set()
    stack = [value]
    while stack:
        v = stack.pop()
        if id(v) in visited:
            continue
        visited.add(id(v))
        if isinstance(v, types.MethodType):
            stack.append(v.__func__)
            continue
        if isinstance(v, types.FunctionType):
            found.append(v)
            for cell in v.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass
        elif isinstance(v, type):
            if getattr(v, "__module__", "") not in ("builtins",):
                stack.extend(f for f in vars(v).values()
                             if isinstance(f, (types.FunctionType,
                                               staticmethod, classmethod)))
            continue
        elif isinstance(v, (staticmethod, classmethod)):
            stack.append(v.__func__)
            continue
        elif callable(v):
            call = getattr(type(v), "__call__", None)
            if isinstance(call, types.FunctionType):
                stack.append(call)
        wrapped = getattr(v, "__wrapped__", None)
        if wrapped is not None:
            stack.append(wrapped)
    return found


def computes_in_decimal(*callees) -> bool:  # :draft
    """Intent:
        Whether the computation `callees` stand for reads values of the
        decimal module, whose operations round to the context's
        precision and whose NaN and infinities have no real reading. A
        callee, or a Python function of the program it reaches (through
        the names its code reads, its closure cells, its default
        arguments, a `functools.partial`'s function and arguments, and
        the attributes it names of a module, class or object it reads;
        six calls deep, at most `_WALK_CAP` functions, past which the
        answer is True), does when:

        - a parameter or its result is annotated `Decimal`
          (`_annotation_is_decimal`): the class, a subclass, an alias of
          either, or a type built from one (`Optional[Decimal]`, a
          `NewType` of it, a `TypeVar` bound or constrained to it);
        - a name or attribute its code reads is an object of the decimal
          module (the module, `Decimal`, `Context`, `getcontext`, a
          `Decimal` value, a container holding one), or it imports the
          decimal module;
        - a bound method's receiver holds one.

        A run that returned a `Decimal` from a callee
        (`touched_decimal`) answers True. A name is judged by the object
        it resolves to, never by its spelling. A function of an installed
        library or of the standard library is not entered: what its
        arguments carry is judged at the call.
    """
    if "decimal" not in sys.modules and "_decimal" not in sys.modules:
        return False
    seen: set = set()
    todo: list = []
    for callee in callees:
        if _decimal_object(getattr(callee, "__self__", None), receiver=True):
            return True
        todo.extend((v, 0) for v in _callables_in(callee))
    while todo:
        value, level = todo.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if len(seen) > _WALK_CAP:
            return True
        if not isinstance(value, types.FunctionType):
            continue
        fn = value
        if fn.__code__ in _RETURNED:
            return True
        if _from_mathema_module(fn) or _library_code(fn.__code__):
            continue
        if _imports_decimal(fn.__code__) or _annotated_decimal(fn):
            return True
        names: set = set()
        for nested in _codes(fn.__code__):
            names.update(nested.co_names)
        read = [fn.__globals__[n] for n in names if n in fn.__globals__]
        for cell in fn.__closure__ or ():
            try:
                read.append(cell.cell_contents)
            except ValueError:
                pass
        read += list(fn.__defaults__ or ())
        read += list((fn.__kwdefaults__ or {}).values())
        found: list = []
        for v in read:
            found.append(v)
            found.extend(_attributes_named(v, names))
        for v in found:
            if _decimal_object(v):
                return True
            if level < 6:
                todo.extend((c, level + 1) for c in _callables_in(v))
    return False


def domain_holds_decimal(domain: "dict | None") -> bool:  # :draft
    """Whether a claim's domain gives some variable a `Decimal` value: a
    bound that is one, a container holding one, or a domain whose pieces
    or attributes hold one."""
    for bound in (domain or {}).values():
        if _decimal_object(bound, receiver=True) or any(
                _decimal_object(p, receiver=True)
                for p in getattr(bound, "pieces", None) or ()):
            return True
    return False


#: the modules whose objects are decimal arithmetic
_DECIMAL_MODULES = frozenset({"decimal", "_decimal", "_pydecimal"})


def _decimal_object(value, receiver: bool = False) -> bool:
    """Whether `value` is the decimal module, a class, function or object
    of it (`Decimal`, `Context`, `getcontext`, a `Decimal` value), a
    subclass of `Decimal` or `Context`, a `functools.partial` over one,
    or a list, tuple, set or dict holding one at any depth; with
    `receiver`, also an object whose own attributes hold one."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return False
    if isinstance(value, types.ModuleType):
        return value.__name__ in _DECIMAL_MODULES
    if isinstance(value, type):
        return issubclass(value, (decimal.Decimal, decimal.Context)) \
            or value.__module__ in _DECIMAL_MODULES
    if isinstance(value, (decimal.Decimal, decimal.Context)):
        return True
    if isinstance(value, functools.partial):
        return _decimal_object(value.func) or any(
            _decimal_object(v) for v in
            (*value.args, *(value.keywords or {}).values()))
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_decimal_object(v) for v in value)
    if isinstance(value, dict):
        return any(_decimal_object(v) for v in list(value.values()))
    if callable(value) and getattr(value, "__module__", None) \
            in _DECIMAL_MODULES:
        return True
    if receiver:
        try:
            held = vars(value)
        except TypeError:
            return False
        return any(_decimal_object(v) for v in list(held.values()))
    return False


def _callables_in(value) -> list:
    """The Python functions `value` stands for (`_functions_in`), with a
    `functools.partial`'s function and the functions its arguments
    hold."""
    if isinstance(value, functools.partial):
        out = _callables_in(value.func)
        for v in (*value.args, *(value.keywords or {}).values()):
            out += _callables_in(v)
        return out
    if isinstance(value, (bool, int, float, str, bytes, types.ModuleType)):
        return []
    return _functions_in(value)


def _attributes_named(value, names: set) -> list:
    """The attributes `value` holds, read without running a property or
    descriptor, under the names in `names`: of a module of the program,
    of a class or its bases, or of an object and its class."""
    import inspect
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return []
    if isinstance(value, types.ModuleType):
        if value.__name__ in _DECIMAL_MODULES or _library_module(value):
            return []
        held = vars(value)
        return [held[n] for n in names if n in held]
    if isinstance(value, types.FunctionType):
        return []
    out = []
    for n in names:
        try:
            out.append(inspect.getattr_static(value, n))
        except (AttributeError, TypeError):
            pass
    return out


@functools.lru_cache(maxsize=None)
def _library_roots() -> tuple:
    """The directories of the standard library and installed packages."""
    import sysconfig
    paths = sysconfig.get_paths()
    return tuple(sorted({p for k in ("stdlib", "platstdlib", "purelib",
                                     "platlib")
                         if (p := paths.get(k))}))


def _library_path(path: "str | None") -> bool:
    if not path:
        return True
    return any(path.startswith(root) for root in _library_roots())


def _library_code(code) -> bool:
    """Whether a code object belongs to the standard library or an
    installed package."""
    return _library_path(code.co_filename)


def _library_module(module) -> bool:
    """Whether a module is part of the standard library or an installed
    package (a built-in module has no file)."""
    return _library_path(getattr(module, "__file__", None))


def _imports_decimal(code) -> bool:
    """Whether `code`, or code nested in it, imports the decimal module
    (`import decimal`, `from decimal import Decimal`)."""
    import dis
    for nested in _codes(code):
        if not _DECIMAL_MODULES & set(nested.co_names):
            continue
        for ins in dis.get_instructions(nested):
            if ins.opname == "IMPORT_NAME" and str(ins.argval).split(".")[0] \
                    in _DECIMAL_MODULES:
                return True
    return False


def _annotated_decimal(fn) -> bool:
    """Whether a parameter or the result of `fn` is annotated `Decimal`
    (`_annotation_is_decimal`), each annotation resolved in the module
    `fn` was defined in."""
    import typing
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:  # a hint that does not resolve as a whole
        hints = None
    if hints is not None:
        return any(_annotation_is_decimal(a, fn.__globals__)
                   for a in hints.values())
    return any(_annotation_is_decimal(a, fn.__globals__)
               for a in _raw_annotations(fn).values())


def _raw_annotations(fn) -> dict:
    """`fn`'s annotations as written, a string where one does not
    evaluate."""
    try:
        return dict(getattr(fn, "__annotations__", None) or {})
    except Exception:  # an annotation naming what does not resolve
        try:
            import annotationlib  # type: ignore[import-not-found]
            return dict(annotationlib.get_annotations(
                fn, format=annotationlib.Format.STRING))
        except Exception:
            return {}


def _annotation_is_decimal(a, env: dict, depth: int = 0) -> bool:
    """Intent:
        Whether the annotation `a` admits a `Decimal`: `Decimal` or a
        subclass of it; `Annotated`, a union or a generic with such an
        argument; a `NewType` whose supertype is one; a `TypeVar` bound
        or constrained to one; or text that resolves to one in `env`
        (names and dotted attributes looked up, nothing evaluated). Text
        that does not resolve admits one where it names `Decimal` or the
        decimal module.
    """
    import typing
    if depth > 12 or a is None:
        return False
    if isinstance(a, str):
        resolved = _resolve_annotation_text(a, env)
        if resolved is _UNRESOLVED:
            return bool(_DECIMAL_WORD.search(a))
        return any(_annotation_is_decimal(r, env, depth + 1)
                   for r in resolved)
    if isinstance(a, typing.ForwardRef):
        return _annotation_is_decimal(a.__forward_arg__, env, depth + 1)
    if isinstance(a, type) and issubclass(a, decimal.Decimal):
        return True
    if isinstance(a, typing.TypeVar):
        return _annotation_is_decimal(a.__bound__, env, depth + 1) or any(
            _annotation_is_decimal(c, env, depth + 1)
            for c in a.__constraints__)
    supertype = getattr(a, "__supertype__", None)
    if supertype is not None:
        return _annotation_is_decimal(supertype, env, depth + 1)
    origin = typing.get_origin(a)
    args = typing.get_args(a)
    if origin is not None and origin is not a \
            and _annotation_is_decimal(origin, env, depth + 1):
        return True
    return any(_annotation_is_decimal(x, env, depth + 1) for x in args
               if not isinstance(x, (int, bool)) or isinstance(x, type))


def _resolve_annotation_text(text: str, env: dict):
    """The objects an annotation's text names, each name looked up in
    `env` (then builtins) and each dotted attribute read with
    `getattr`, a subscript or `|` giving the objects of each part, a
    quoted part read the same way; `_UNRESOLVED` when a name does not
    resolve or the text is anything else. Nothing is evaluated."""
    import ast
    import builtins
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return _UNRESOLVED
    out: list = []

    def read(node) -> bool:
        if isinstance(node, ast.Name):
            if node.id in env:
                out.append(env[node.id])
            elif hasattr(builtins, node.id):
                out.append(getattr(builtins, node.id))
            else:
                return False
            return True
        if isinstance(node, ast.Attribute):
            chain = []
            while isinstance(node, ast.Attribute):
                chain.append(node.attr)
                node = node.value
            if not isinstance(node, ast.Name) or node.id not in env:
                return False
            value = env[node.id]
            for attr in reversed(chain):
                if not hasattr(value, attr):
                    return False
                value = getattr(value, attr)
            out.append(value)
            return True
        if isinstance(node, ast.Subscript):
            return read(node.value) and read(node.slice)
        if isinstance(node, ast.Tuple | ast.List):
            return all(read(e) for e in node.elts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return read(node.left) and read(node.right)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                inner = _resolve_annotation_text(node.value, env)
                if inner is _UNRESOLVED:
                    return False
                out.extend(inner)
            return True
        return False

    return out if read(tree.body) else _UNRESOLVED


#: `Decimal` as a whole word of an annotation's text, or the decimal
#: module named in it
_DECIMAL_WORD = re.compile(r"\bDecimal\b|\b_?(py)?decimal\.")


def holds_decimal(value) -> bool:
    """Whether `value` is a finite `Decimal`, or a list, tuple or dict
    holding one at any depth. A NaN or an infinity is no value, read as
    such whatever its type."""
    if isinstance(value, decimal.Decimal):
        return value.is_finite()
    if isinstance(value, (list, tuple)):
        return any(holds_decimal(v) for v in value)
    if isinstance(value, dict):
        return any(holds_decimal(v) for v in value.values())
    return False


def _exact(value) -> "Fraction | None":
    """The exact rational a finite int, Fraction, float or `Decimal`
    stands for, else None (a non-finite value, anything else)."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(value)
    if isinstance(value, decimal.Decimal) and value.is_finite():
        return Fraction(value)
    return None


#: float64's unit roundoff, 2^-53
_FLOAT64_U = Fraction(1, 2 ** 53)


def rounding_bound(lv, rv, precision: int) -> "Fraction | None":
    """Intent:
        The largest miss rounding can put between two computed sides:
        8u|side| summed over the sides, u = 10^(1-p)/2 the decimal
        context's unit roundoff at `precision` digits for a side that is
        not a float, and float64's unit roundoff 2^-53 for a float side,
        the same shape as float64's allowance. None when a side is no
        finite number.
    """
    total = Fraction(0)
    decimal_u = Fraction(1, 2 * 10 ** (precision - 1))
    for side in (lv, rv):
        exact = _exact(side)
        if exact is None:
            return None
        u = _FLOAT64_U if isinstance(side, float) else decimal_u
        total += 8 * max(u, decimal_u) * abs(exact)
    return total


def beyond_rounding(lv, rv, relation: str, precision: "int | None",
                    holds) -> bool:
    """Intent:
        Whether the relation fails at the computed sides `lv` and `rv`
        however far within `rounding_bound` rounding moved them:
        `holds(a, b)` (the relation as the route judges it, True, False
        or None) is False with `lv` moved by the bound in the direction
        that favours the relation (toward `rv` for `==` and `~=`, but
        no further; away from it for `!=`; down for `<` and `<=`, up for
        `>` and `>=`). False for any other relation or side, and for a
        context of the function's own (`precision` None), whose
        precision is not known.
    """
    if precision is None:
        return False
    bound = rounding_bound(lv, rv, precision)
    if bound is None:
        return False
    a, b = _exact(lv), _exact(rv)
    assert a is not None and b is not None
    if relation in ("==", "~="):
        moved = b if abs(a - b) <= bound else a - bound if a > b else a + bound
    elif relation == "!=":
        moved = a + bound if a >= b else a - bound
    elif relation in ("<", "<="):
        moved = a - bound
    elif relation in (">", ">="):
        moved = a + bound
    else:
        return False
    return holds(moved, b) is False
