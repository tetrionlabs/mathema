# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The claim-family registry: a claim is adjudicated by whichever
registered family recognizes it first, on whichever route that family
offers for it. A family answers three questions, can I handle this
one (by the function's shape, the claim's own name, or both), which
routes do I offer for it (`"derive"`, `"probe:algorithmic"`, ...), and
what actually gets called for each; it never touches how a claim was
written (that's grammar.py's job, upstream of this).

Built-in families register themselves at import time via `register()`.
A third-party package (installed separately, e.g. one adding a new
proof strategy for a shape mathema's own families don't recognize, or a
new probe-side technique for a named property) registers by declaring
an `importlib.metadata` entry point under the group named by
`FAMILY_GROUP` below; `families()` merges both sets, external entries
never overriding a built-in name outright (a same-name external entry
is dropped with a warning, not silently preferred); a plugin adds new
claim families, it doesn't get to silently replace mathema's own.

The predicate a family owns is its registered name, so the grammar
reads the names of the entry points without loading them; a family is
loaded when a claim is adjudicated. An entry point whose load fails is
warned about once and tried again on the next call, never remembered
as absent.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import re
import sys
import warnings
from importlib.metadata import entry_points
from typing import Callable, Protocol, runtime_checkable

from ._signatures import callable_signature

FAMILY_GROUP = "mathema.claim_families"


@runtime_checkable
class ClaimFamily(Protocol):
    """One claim-adjudication strategy. `fn`/`facts` are the same
    function-under-test and its `analysis.Facts` every lift/prove entry
    point already takes; a route function's own `lhs_src`/`rhs_src`/
    `relation`/`domain`/`tolerance` are the same primitive pieces
    `try_prove()` itself receives (a claim is unpacked into these
    before it reaches this layer; there is no `Conjecture` object
    down here), extended with whatever a probe-tier route additionally
    needs (a seeded RNG, a trial budget) to actually sample `fn`.

    A family may also hold `supplied_names`, the names its claims call
    that the family gives their meaning (a quantity such as `steps` in
    `steps(f(x)) == Order(1)`, or the `Order` it is measured in). A
    claim the family takes may call those names unbound; every other
    name it calls must be bound. A family with no `supplied_names`
    supplies no name. A family should declare only names that are its
    own vocabulary, since a claim calling a declared name is never
    refused as calling an undefined function. It may also hold
    `relations`, the relations outside the comparisons its claims are
    stated with (`in` in `steps(f(x)) in Order(1)`); a claim named for
    the family and stated with one of them reaches it. Both are read
    once, when the family is registered or first asked, as sets of
    names (`supplied_names`, `declared_relations`), a dict declaring
    its keys; a declaration that is not one, or that raises when read,
    supplies nothing, with a warning."""  # :draft

    def can_handle(self, fn, facts, claim_name: str) -> bool:
        """Whether this family recognizes `fn`'s body shape, the
        claim's own name, or both, a shape-based family (`DotFamily`)
        checks `fn`/`facts` and ignores `claim_name`; a name-based
        family checks `claim_name` and ignores `fn`/`facts`. Nothing
        stops a family checking both for a narrower match."""
        ...

    def routes(self) -> dict[str, Callable]:
        """Which adjudication routes this family offers, and the
        function implementing each, e.g. `{"derive": try_prove_dot}`
        or `{"probe:algorithmic": pairwise_monotone_probe}`. A family
        can offer more than one route for what it recognizes. Each
        function returns `None` to decline this specific claim even
        though `can_handle` matched, leaving the caller to fall back
        further, the same way `try_adjudicate` used to."""
        ...


#: each family's declarations as read: id -> (family, names, relations)
_DECLARED: dict = {}


_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _caller_stacklevel() -> int:
    """Intent:
        The `stacklevel` that attributes a warning, issued by the
        function calling this one, to the first frame outside mathema;
        the immediate caller when every frame is inside it.
    """
    frame, level = sys._getframe(1), 1
    while frame is not None:
        if not os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR):
            return level
        frame, level = frame.f_back, level + 1
    return 2


def _set_of_names(family, field: str) -> frozenset:
    """Intent:
        `family`'s declaration `field` as a set of names: none for no
        declaration, one for a single name, its keys for a dict, and
        none, with a warning, for a value that is not names or that
        raises when read.
    """
    try:
        value = getattr(family, field, None)
        if value is None:
            return frozenset()
        if isinstance(value, str):
            return frozenset({value})
        try:
            items = list(value)
        except TypeError:
            items = None
    except Exception as e:
        warnings.warn(f"mathema: claim family {family!r} raised {e!r} when its {field} "  # :draft
                      "was read, so it supplies none", stacklevel=_caller_stacklevel())
        return frozenset()
    bad = [n for n in items if not isinstance(n, str)] if items is not None else None
    if bad is None or bad:
        shown = items if items is not None and iter(value) is value else value
        which = f" ({bad[0]!r} is not a name)" if bad else ""
        warnings.warn(f"mathema: claim family {family!r} declares {field} {shown!r}, "  # :draft
                      f"which is not a set of names{which}, so it supplies none",
                      stacklevel=_caller_stacklevel())
        return frozenset()
    return frozenset(items)


def _declarations(family) -> tuple:
    """Intent:
        `(supplied names, declared relations)` of `family`, read from its
        `supplied_names` and `relations` the first time and kept, so a
        declaration read from an iterator gives the same sets every time,
        however often the family is registered or asked.
    """
    if family is None:
        return frozenset(), frozenset()
    kept = _DECLARED.get(id(family))
    if kept is None or kept[0] is not family:
        kept = (family, _set_of_names(family, "supplied_names"), _set_of_names(family, "relations"))
        _DECLARED[id(family)] = kept
    return kept[1], kept[2]


def supplied_names(family) -> frozenset:  # :draft
    """Intent:
        The names `family`'s claims may call unbound because the family
        gives them their meaning: its `supplied_names`, as a set of
        names, and none for a family that holds none or for no family.
    """
    return _declarations(family)[0]


def declared_relations(family) -> frozenset:  # :draft
    """Intent:
        The relations outside the comparisons that `family`'s claims are
        stated with: its `relations`, as a set of names, and none for a
        family that holds none or for no family.
    """
    return _declarations(family)[1]


_REGISTRY: dict[str, ClaimFamily] = {}


class _PackageRaised(BaseException):
    """Intent:
        Raised in place of an exception that code a package contributed
        raised when mathema called it: `package` is the distribution (or
        top-level module) the code came from, `call` the call that
        raised (`can_handle`, `routes` or `route`, say) and `error`
        the exception itself. With `by_function`, the exception was
        raised by the function under check while the package's code ran
        it, not by the package's own code.

    Notes:
        A `BaseException`, as `_timeout._WallClockExpired` is, so that
        no `except Exception` between the package's code and the check
        that adjudicates the claim reads it as an ordinary failure and
        goes on to a verdict.
    """

    def __init__(self, package: str, call: str, error: BaseException,
                 by_function: bool = False):
        super().__init__(package, call, error)
        self.package, self.call, self.error = package, call, error
        self.by_function = by_function


@functools.lru_cache(maxsize=1)
def _distributions() -> dict:
    """The installed distributions providing each top-level module."""
    from importlib.metadata import packages_distributions
    try:
        return dict(packages_distributions())
    except Exception:
        return {}


#: the distribution of each loaded entry point's package, by the dotted
#: package its object's module is in: `tetrion_engine.cost` for
#: `tetrion_engine.cost._family:FAMILY`
_ENTRY_POINT_PACKAGES: dict = {}


def _owner(obj):
    """Intent:
        The function or object whose module says whose code `obj` is:
        a `functools.partial`'s function, a bound method's function and
        a decorated function's innermost `__wrapped__`, followed in turn.
    """
    import inspect
    import types
    for _ in range(16):
        if isinstance(obj, (functools.partial, functools.partialmethod)):
            obj = obj.func
        elif isinstance(obj, types.MethodType):
            obj = obj.__func__
        elif inspect.isfunction(obj) and hasattr(obj, "__wrapped__"):
            obj = inspect.unwrap(obj)
            if hasattr(obj, "__wrapped__"):
                break
        else:
            break
    return obj


def _module_of(obj) -> str:
    """The dotted module `obj`'s code (`_owner`) was defined in."""
    owner = _owner(obj)
    module = getattr(owner, "__module__", None)
    if not isinstance(module, str):
        module = type(owner).__module__ or ""
    return module


def _top_module(obj) -> str:
    """The top-level module `obj`'s code (`_owner`) was defined in."""
    return _module_of(obj).split(".", 1)[0]


def _is_core(obj) -> bool:
    """Whether `obj`'s code (`_owner`) is mathema's own."""
    return _top_module(obj) == "mathema"


def _package_of(obj) -> str:
    """Intent:
        The package `obj`'s code came from, named as its distribution:
        the distribution of the loaded entry point whose package holds
        the code's module, else the one installed distribution that
        provides its top-level module, else the distribution whose files
        hold the module, else the top-level module's name.

    Notes:
        An editable install provides no top-level module to the
        installed metadata, and a namespace package is provided by
        several distributions; the entry point's own distribution names
        both.
    """
    module = _module_of(obj)
    held = [pkg for pkg in _ENTRY_POINT_PACKAGES
            if module == pkg or module.startswith(pkg + ".")]
    if held:
        return _ENTRY_POINT_PACKAGES[max(held, key=len)]
    top = module.split(".", 1)[0]
    found = _distributions().get(top) or []
    if len(found) == 1:
        return found[0]
    if found:
        named = _distribution_with_file(module, found)
        if named:
            return named
    return top


def _distribution_with_file(module: str, names) -> "str | None":
    """Intent:
        Of the distributions `names`, the one whose installed files hold
        the source of `module`, or None.
    """
    from importlib.metadata import distribution
    loaded = sys.modules.get(module)
    path = getattr(loaded, "__file__", None)
    if not path:
        return None
    path = os.path.realpath(path)
    for name in names:
        try:
            dist = distribution(name)
            if any(os.path.realpath(str(dist.locate_file(f))) == path
                   for f in dist.files or ()):
                return name
        except Exception:
            continue
    return None


#: exceptions that may end the check as they would anywhere: the process
#: is out of memory or stack, which no row can report, or mathema's own
#: wall-clock cap expired (`_ends_the_check`)
_FATAL = (TimeoutError, MemoryError, RecursionError)


def _ends_the_check(error: BaseException, obj) -> bool:
    """Intent:
        Whether `error`, one of `_FATAL` escaping a call into `obj`,
        ends the check: always for running out of memory or stack; for
        a `TimeoutError`, only when it is mathema's own expiry (the
        `_timeout` cap's, converted from `_WallClockExpired`) or came
        from mathema's own code (`_raised_by`). A package's own
        timeout (a socket that did not answer, say) is the package's.
    """
    if not isinstance(error, TimeoutError):
        return True
    from . import _timeout
    if str(error) == _timeout._EXPIRED \
            or isinstance(error.__context__, _timeout._WallClockExpired):
        return True
    return _raised_by(error, obj) == "core"


def _guarded(obj, call: str, run: Callable, /, *args, **kwargs):
    """Intent:
        `run(*args, **kwargs)`, where `run` calls into `obj`. When `obj`
        is a package's code, not mathema's (`_is_core`), an exception it
        raises is raised again as `_PackageRaised` naming the package and
        `call`, unless it came from mathema's own code (`_raised_by`),
        when it is raised as it is: a fault in mathema even when a
        package's code called it. One the function under check raised
        while the package's code ran it is marked as the function's
        (`by_function`). `run` should consume whatever the package hands back (a
        generator, say) before it returns, so a raise while it is read
        is the package's too. Inside a check (`_checking`), a route's
        answer (`call` is `route`) comes back in plain form without the
        keys that say mathema ran its witness (`_without_run_claims`); a
        route called directly answers as it is.

    Raises:
        _PackageRaised: `obj` is a package's code and raised an
            `Exception` that mathema's own code did not.
        Exception: as mathema's own code raised it.
        MemoryError, RecursionError: as `run` does.
        TimeoutError: mathema's own expiry or mathema's own code's
            (`_ends_the_check`); the wall-clock expiry, a
            `BaseException`, passes through untouched too.
    """
    if _is_core(obj):
        return run(*args, **kwargs)
    try:
        result = run(*args, **kwargs)
        if call == "route" and _IN_CHECK.get():
            result = _without_run_claims(result)
    except Exception as error:
        if isinstance(error, _FATAL) and _ends_the_check(error, obj):
            raise
        culprit = _raised_by(error, obj)
        if culprit == "core":
            raise
        raise _PackageRaised(_package_of(obj), call, error,
                             by_function=culprit == "function") from error
    return result


#: the meta keys that say mathema ran a witness, which only mathema's
#: own code may set
_RUN_KEYS = ("mathema.witness_executed", "mathema.corroboration")


def _without_run_claims(result):
    """Intent:
        A package route's answer in plain form, without the meta keys
        that say mathema ran its witness (`_RUN_KEYS`). A derive answer
        (a `ProofResult`, a subclass included) is rebuilt as a plain
        `ProofResult` from its fields; a mapping (an equivalence answer)
        becomes a plain dict; any other iterable but a string (a probe
        answer) becomes a tuple. Every mapping read along the way, the
        answer's `meta` and a probe answer's trailing mapping, becomes a
        plain dict of its `items()` without those keys. A package's word
        is not a run. Anything else comes back as it is, for its
        contract check to read. Reading the answer runs the package's
        code, so `_guarded` calls this inside its guard.
    """
    import dataclasses
    from collections.abc import Iterable, Mapping

    from .symbolic import ProofResult

    def kept(value):
        if not isinstance(value, Mapping):
            return value
        return {k: v for k, v in value.items() if k not in _RUN_KEYS}

    if isinstance(result, ProofResult):
        fields = {f.name: getattr(result, f.name)
                  for f in dataclasses.fields(ProofResult) if f.init}
        fields["meta"] = kept(fields.get("meta"))
        return ProofResult(**fields)
    if isinstance(result, Mapping):
        plain = dict(result.items())
        if "meta" in plain:
            plain["meta"] = kept(plain["meta"])
        return plain
    if isinstance(result, Iterable) and not isinstance(result, (str, bytes)):
        items = tuple(result)
        if items and isinstance(items[-1], Mapping):
            items = (*items[:-1], kept(items[-1]))
        return items
    return result


#: the code object of the function the running check is about, which a
#: package's probe may call back into
_UNDER_CHECK: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_under_check", default=None)

#: set while a check runs, whose claims take the rows of a package's raise
_IN_CHECK: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_in_check", default=False)


@contextlib.contextmanager
def _checking(fn):
    """Intent:
        Inside, a check is running and `fn` is the function under check
        (`_raised_by`).
    """
    token = _UNDER_CHECK.set(_code_of(fn))
    running = _IN_CHECK.set(True)
    try:
        yield
    finally:
        _IN_CHECK.reset(running)
        _UNDER_CHECK.reset(token)


def _code_of(fn):
    """The code object `fn`'s calls run (`_owner`), or None."""
    owner = _owner(fn)
    code = getattr(owner, "__code__", None)
    if code is None:
        call = getattr(type(owner), "__call__", None)
        code = getattr(call, "__code__", None)
    return code


def _own_modules(obj) -> frozenset:
    """Intent:
        The top-level modules whose frames are `obj`'s package's own
        code: the one `obj`'s code names (`_top_module`) and the ones
        its functions run in, a class's or an instance's methods
        included.
    """
    import inspect
    owner = _owner(obj)
    functions = [owner]
    cls = owner if isinstance(owner, type) else (
        None if inspect.isfunction(owner) else type(owner))
    if cls is not None:
        for klass in cls.__mro__:
            if klass is not object:
                functions.extend(_owner(v) for v in vars(klass).values())
    names = {_top_module(obj)}
    for function in functions:
        scope = getattr(function, "__globals__", None)
        if isinstance(scope, dict):
            names.add(str(scope.get("__name__") or "").split(".", 1)[0])
    return frozenset(names - {""})


def _raised_by(error: BaseException, obj) -> str:
    """Intent:
        Whose code raised `error`, which escaped a call into `obj`,
        read off its traceback below the frame that caught it:
        `function` when a frame runs the function under check
        (`_UNDER_CHECK`), what it called included; otherwise the
        innermost frame that is mathema's (`core`) or `obj`'s package's
        own (`package`, `_own_modules`), a library's frames between
        them (sympy, json) saying nothing about whose fault it is;
        `package` when there is neither.
    """
    frames = []
    tb = error.__traceback__
    tb = tb.tb_next if tb is not None else None
    while tb is not None:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    code = _UNDER_CHECK.get()
    if code is not None and any(frame.f_code is code for frame in frames):
        return "function"
    own = _own_modules(obj)
    for frame in reversed(frames):
        top = str(frame.f_globals.get("__name__") or "").split(".", 1)[0]
        if top == "mathema":
            return "core"
        if top in own:
            return "package"
    return "package"


def _innermost_is_core(error: BaseException) -> bool:
    """Intent:
        Whether the innermost frame `error` was raised in is mathema's
        own code.
    """
    tb = error.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    module = tb.tb_frame.f_globals.get("__name__", "") or ""
    return module == "mathema" or module.startswith("mathema.")


class _ContractBroken(Exception):
    """Intent:
        Raised by a contract check (`_contract`) when the answer it reads
        breaks the contract of the call that produced it. Raised as one
        of `_BrokenType` and `_BrokenValue`, so a caller that catches
        the `TypeError` or `ValueError` a check documents still does.
    """

    def plain(self) -> Exception:
        """The same failure as the plain `TypeError` or `ValueError`."""
        kind = TypeError if isinstance(self, TypeError) else ValueError
        return kind(*self.args)


class _BrokenType(_ContractBroken, TypeError):
    """An answer of the wrong type for its call's contract."""


class _BrokenValue(_ContractBroken, ValueError):
    """An answer of the right type whose value breaks its call's contract."""


def _contract(obj, check: Callable, result, call: str = "contract"):
    """Intent:
        `check(result)`, `result` being what `obj` handed back from
        `call`. When `obj` is a package's code, an answer `check`
        refuses as breaking the contract (`_ContractBroken`) is raised
        as `_PackageRaised` with `call` (by default `contract`, a
        route's answer), and so is an exception that did not come from
        mathema's own code (`_raised_by`; a package object's own
        `__deepcopy__`, say). Any other exception is a fault in the
        check, mathema's own, and raises as it is. When `obj` is
        mathema's own code, every exception raises as it is. A route's
        answer (`call` is `contract`) that breaks the contract outside a
        check (`_checking`), a route called directly, raises the plain
        `TypeError` or `ValueError`: there is no claim to take the row.

    Raises:
        _PackageRaised: `obj` is a package's code and its answer broke
            the contract, or code that is not mathema's raised.
        TypeError, ValueError: a route's answer broke the contract with
            no check running.
        Exception: as `check` raises otherwise.
    """
    if _is_core(obj):
        return check(result)
    try:
        return check(result)
    except _ContractBroken as broken:
        if call == "contract" and not _IN_CHECK.get():
            raise broken.plain() from None
        raise _PackageRaised(_package_of(obj), call, broken.plain()) from broken
    except Exception as error:
        if isinstance(error, _FATAL) and _ends_the_check(error, obj):
            raise
        if _raised_by(error, obj) == "core":
            raise
        raise _PackageRaised(_package_of(obj), call, error) from error


def _proof_or_none(result):
    """Intent:
        `result`, a derive route's answer, when it is a `ProofResult` or
        None.

    Raises:
        TypeError: it is neither (`_BrokenType`).
    """
    from .symbolic import ProofResult
    if result is not None and not isinstance(result, ProofResult):
        raise _BrokenType(f"a derive route returned {type(result).__name__}, "  # :draft
                          f"not a ProofResult or None")
    return result


def _call_derive(route: Callable, /, *args, **kwargs):
    """Intent:
        `call_route(route, ...)` for a derive route, its answer held to
        the derive contract (`_proof_or_none`).
    """
    return _contract(route, _proof_or_none, call_route(route, *args, **kwargs))


def _attribute(family, field: str, default=None):
    """Intent:
        `getattr(family, field, default)`, read at the package boundary
        (`_guarded`), so a declaration that raises when read is the
        package's.
    """
    return _guarded(family, field, getattr, family, field, default)


def _handles(family, fn, facts, claim_name) -> bool:
    """Intent:
        `family.can_handle(fn, facts, claim_name)` as a bool, called at
        the package boundary (`_guarded`) and its answer held to the
        contract (`_truth`).
    """
    answer = _guarded(family, "can_handle",
                      lambda: family.can_handle(fn, facts, claim_name))
    return _contract(family, _truth, answer, "can_handle")


def _truth(answer) -> bool:
    """Intent:
        `bool(answer)`.

    Raises:
        TypeError: the answer has no truth value (`_BrokenType`).
    """
    try:
        return bool(answer)
    except _FATAL:
        raise
    except Exception as error:
        raise _BrokenType(f"an answer of type {type(answer).__name__} "  # :draft
                          f"has no truth value: {error}") from error


def _read_all(answer):
    """Intent:
        `answer` with an iterator (a generator, say) read in full into a
        list, so code it runs raises while it is read here; any other
        answer as it is.
    """
    from collections.abc import Iterator
    return list(answer) if isinstance(answer, Iterator) else answer


def _target_names(answer) -> list:
    """Intent:
        `answer`, what a suggestion gate handed back, as a list of the
        parameter names it holds.

    Raises:
        TypeError: the answer is not a collection of names
            (`_BrokenType`).
    """
    from collections.abc import Iterable
    if isinstance(answer, (str, bytes)) or not isinstance(answer, Iterable):
        raise _BrokenType(f"a suggestion gate returned {type(answer).__name__}, "  # :draft
                          f"not a collection of parameter names")
    names = list(answer)
    others = [n for n in names if not isinstance(n, str)]
    if others:
        raise _BrokenType(f"a suggestion gate returned {others[0]!r}, "  # :draft
                          f"not a parameter name")
    return names


def _routes_of(family) -> dict:
    """Intent:
        `family.routes()` as a dict, none for a family that offers none,
        called at the package boundary (`_guarded`) and its answer held
        to the contract (`_route_map`).
    """
    return _contract(family, _route_map,
                     _guarded(family, "routes", lambda: family.routes()), "routes")


def _route_map(answer) -> dict:
    """Intent:
        `answer`, what a family's `routes()` handed back, as a dict:
        none for None.

    Raises:
        TypeError: the answer is not a mapping (`_BrokenType`).
    """
    from collections.abc import Mapping
    if answer is None:
        return {}
    if not isinstance(answer, Mapping):
        raise _BrokenType(f"routes() returned {type(answer).__name__}, "  # :draft
                          f"not a mapping")
    return dict(answer)


def call_route(route: Callable, /, *args, **kwargs):
    """Call a family's route function, dropping any keyword argument its
    signature does not accept.

    Intent:
        `routes()` is a published extension seam, so a third-party
        family registered through the `mathema.claim_families` entry
        point was written against whatever the route signature was on
        the day it shipped. mathema passes newer optional keywords
        (`assumption=`, the claim's premises) through here so a family
        that predates one keeps working, receiving the arguments it
        does declare and nothing more.

    Notes:
        A route declaring `**kwargs` is handed everything. Positional
        arguments are never filtered: they are the part of the
        signature the protocol documents as fixed. A route a package
        contributed is called at the package boundary (`_guarded`).
    """
    import inspect
    try:
        sig = callable_signature(route)
    except (TypeError, ValueError):
        return _guarded(route, "route", route, *args, **kwargs)
    params = sig.parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return _guarded(route, "route", route, *args, **kwargs)
    accepted = {p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY)}
    return _guarded(route, "route", route, *args,
                    **{k: v for k, v in kwargs.items() if k in accepted})


def register(name: str, family: ClaimFamily) -> None:
    """Register a built-in family under `name`, internal to mathema
    itself. Re-registering the same name replaces the previous entry
    (used by tests to substitute a family for the duration of a test).
    The family's declarations are read here (`_declarations`)."""
    _declarations(family)
    _REGISTRY[name] = family


@functools.lru_cache(maxsize=1)
def _entry_points() -> tuple:
    """The entry points registered under `FAMILY_GROUP`, read once per
    process (installed metadata), none of them loaded."""
    return tuple(entry_points(group=FAMILY_GROUP))


#: the external families loaded so far, by entry-point name
_LOADED: dict[str, ClaimFamily] = {}
#: the entry points whose failed load has been warned about
_WARNED: set = set()
#: the external families whose last load raised, by entry-point name:
#: (package, entry point value, exception)
_LOAD_FAILED: dict = {}


#: set while a check loads every family up front, which reports a failed
#: load as one error instead of warning about it
_LOADING_FOR_CHECK = contextvars.ContextVar("_LOADING_FOR_CHECK", default=False)


def _discovered_external() -> dict[str, ClaimFamily]:
    """Intent:
        Every external family that loads, by entry-point name. An entry
        point is loaded on the first call that needs it and kept once it
        loads; one whose load fails is skipped for this call with a
        warning (once per entry point) and tried again on the next, so a
        family that could not import yet, because the module importing
        it was still being imported, is read as soon as it can be.
        While a check loads every family up front
        (`_LOADING_FOR_CHECK`), a failed load is recorded and not warned
        about.
    """
    warn = not _LOADING_FOR_CHECK.get()
    for ep in _entry_points():
        if ep.name in _LOADED:
            continue
        try:
            family = ep.load()
        except Exception as e:
            _LOAD_FAILED[ep.name] = (_entry_point_package(ep), ep.value, e)
            if warn and (ep.name, ep.value) not in _WARNED:
                _WARNED.add((ep.name, ep.value))
                warnings.warn(f"mathema: claim family {ep.value!r} registered "
                              f"under {ep.name!r} failed to load ({e!r}), "
                              "skipping it until it loads", stacklevel=2)
            continue
        _declarations(family)
        _LOADED[ep.name] = family
        _LOAD_FAILED.pop(ep.name, None)
        module = str(getattr(ep, "value", "")).split(":", 1)[0]
        if module:
            _ENTRY_POINT_PACKAGES[module.rsplit(".", 1)[0] if "." in module
                                  else module] = _entry_point_package(ep)
    return dict(_LOADED)


def _entry_point_package(ep) -> str:
    """The distribution that registers the entry point `ep`, else the
    top-level module its object is in."""
    dist = getattr(ep, "dist", None)
    name = getattr(dist, "name", None)
    if not isinstance(name, str) or not name:
        try:
            name = dist.metadata["Name"]
        except Exception:
            name = None
    if isinstance(name, str) and name:
        return name
    return str(getattr(ep, "value", "")).split(":", 1)[0].split(".", 1)[0]


class _FamilyLoadError(ImportError):
    """Intent:
        Raised before a check runs any claim when a registered claim
        family's package failed to load (`_require_every_family`): a
        fault in the environment the check runs in, not in a claim.
    """


def _require_every_family() -> None:
    """Intent:
        Nothing, once every registered claim family has loaded: each
        entry point not loaded yet is loaded now, once
        (`_discovered_external`). A name a built-in family uses never
        fails, since the built-in answers to it.

    Raises:
        ImportError: a family's package failed to load
            (`_FamilyLoadError`); the message names, for each, the
            package, the entry point, the exception and its message,
            and how to resolve it.
    """
    token = _LOADING_FOR_CHECK.set(True)
    try:
        _discovered_external()
    finally:
        _LOADING_FOR_CHECK.reset(token)
    failed = sorted((name, held) for name, held in _LOAD_FAILED.items()
                    if name not in _REGISTRY)
    if not failed:
        return
    said = "; ".join(
        f"the claim family {value!r} that {package} registers under the "  # :draft
        f"entry point {name!r} failed to load: {type(error).__name__}: {error}"
        for name, (package, value, error) in failed)
    raise _FamilyLoadError(
        f"{said}. Fix that package's environment (its dependencies, its "  # :draft
        f"install, the Python version it supports) or uninstall it, then "
        f"run again; no claim was checked")


def _registered_names() -> frozenset:
    """Every family name, built-in or registered: the entry points'
    names read without loading them."""
    return frozenset(_REGISTRY) | frozenset(ep.name for ep in _entry_points())


def _reset_discovery() -> None:
    """Forget the entry points read, the families loaded and the loads
    warned about, so the next call discovers afresh (for a test that
    substitutes `entry_points`)."""
    _entry_points.cache_clear()
    _LOADED.clear()
    _WARNED.clear()
    _LOAD_FAILED.clear()
    _ENTRY_POINT_PACKAGES.clear()


def families() -> dict[str, ClaimFamily]:
    """Every available family: mathema's own built-ins, plus any
    externally-registered ones under names the built-ins don't already
    use. Built-in names always win; an external package can add new
    families, not override mathema's own under their own name."""
    merged = dict(_discovered_external())
    for name in _REGISTRY:
        if name in merged and merged[name] is not _REGISTRY[name]:
            warnings.warn(f"mathema: external claim family {name!r} ignored "
                          "because a built-in family already uses that name",
                          stacklevel=2)
    merged.update(_REGISTRY)
    return merged


# --- claim keyword groups: the battery vocabulary --------------------
#
# A user opts into hazard claims by keyword instead of naming every
# member: check(fn, claims=["defined", "excluding", ...]). Each
# keyword names a group of registered family names; expansion applies
# the members' own structural gates, so a group asks for every
# RELEVANT claim, never an irrelevant one. This dict is the one
# statement of the vocabulary; suggest/check/cli all read it here.
GROUPS: dict[str, tuple[str, ...]] = {
    # all applicable hazard checks, enforced, inside the domain
    "defined_within_domain": ("is_missing_safe", "is_pole_safe",
                              "is_number_set_safe", "is_overflow_safe",
                              "is_representation_safe", "is_empty_safe",
                              "is_defined"),
    # any point outside the declared domain causes a raise
    "excluded_outside_domain": ("excluded_outside_domain",),
    # numerical stability across the declared domain
    "stable": ("is_numerically_stable",),
    # the execution-purity cluster: no external state written, read,
    # or varied on (is_deterministic is one member inside it)
    "stateless": ("is_state_safe", "is_deterministic",
                  "is_reproducible"),
    # the children of is_computation_safe: the facts about one
    # implementation that answer "does it run" and "is it right in
    # float64" (is_computation_safe itself is the roll-up, declared by
    # name; repeatability is is_repeatable's, over the stateless
    # cluster)
    "computation_safe": ("is_overflow_safe", "is_numerically_stable",
                         "is_representation_safe",
                         "is_pole_safe", "is_number_set_safe",
                         "is_missing_safe", "is_empty_safe",
                         "is_recursion_safe", "is_language_defined",
                         "is_library_safe"),
}

# terse spellings (and the spaced forms a claim-text reader would
# naturally type) for the group names above
KEYWORD_ALIASES: dict[str, str] = {
    "defined": "defined_within_domain",
    "defined within domain": "defined_within_domain",
    "excluding": "excluded_outside_domain",
    "excluded outside domain": "excluded_outside_domain",
    "numerically stable": "stable",
    "computation safe": "computation_safe",
}

# one-line meanings, rendered whole in the did-you-mean error so a
# near-miss teaches the entire vocabulary
KEYWORD_MEANINGS: dict[str, str] = {
    "defined": "all in-domain hazard checks (missing/pole/builtin/"
               "extremity/representation/empty + the definedness "
               "region), each gated on structural relevance",
    "excluding": "out-of-domain inputs must raise (the declared "
                 "exclusion, enforced)",
    "stable": "numerical stability across the declared domain",
    "stateless": "no external state written, read, or varied on "
                 "(state safety, determinism, seeded reproducibility)",
    "computation_safe": "every computation-safety check that applies "
                        "(overflow, stability, representation, missing, "
                        "recursion, determinism, state, arbitrary input, "
                        "covered library calls), each gated on relevance",
}


# the shape a family name must have to contribute a safety predicate;
# anything else registered is an ordinary (shape- or name-based) family
_PREDICATE_SHAPE = re.compile(r"is_[a-z0-9][a-z0-9_]*_safe")


# the shape a family name must have to contribute an output-contract
# predicate (`is_sorted_output`, `output_never_none`, `output_in_language`)
_OUTPUT_SHAPE = re.compile(r"output_[a-z0-9][a-z0-9_]*|is_[a-z0-9][a-z0-9_]*_output")


def registered_output_predicates() -> frozenset:
    """Output-contract predicate names contributed by registered claim
    families: every family name shaped like `output_<slug>` or
    `is_<slug>_output`. The registered NAME is the predicate, as for
    the safety predicates; `routes` unions this with its static table."""
    return frozenset(name for name in _registered_names()
                     if _OUTPUT_SHAPE.fullmatch(name))


#: families named in mathema's plan and not part of this release; a
#: claim naming one fails as an unknown predicate does, with this
#: sentence added to the error
PLANNED_FAMILIES: dict[str, str] = {
    "is_memory_safe": ("is_memory_safe is planned and is not part of "
                       "this release"),
}


def planned_family_note(text: str) -> str | None:
    """The sentence for the planned family `text` names as a whole
    word, or None when it names none."""
    for name, note in PLANNED_FAMILIES.items():
        if re.search(rf"\b{name}\b", text):
            return note
    return None


def registered_predicates() -> frozenset:
    """Safety-predicate names contributed by registered claim families:
    every family name shaped like `is_<slug>_safe`. The registered NAME
    is the predicate it owns (the same name-is-the-contract rule target
    resolvers use), so a family owning several predicates registers
    once per predicate, and the names are read from the entry points
    without loading a family. `routes` unions this with its static
    tables; with nothing registered beyond mathema's own members, the
    union adds nothing."""
    return frozenset(name for name in _registered_names()
                     if _PREDICATE_SHAPE.fullmatch(name))


def expand_keyword(word: str) -> tuple[str, ...] | None:
    """The registered family names a battery keyword expands to, or
    None when `word` is no keyword at all (the caller then reads it
    as a claim law)."""
    canonical = KEYWORD_ALIASES.get(word.strip(), word.strip())
    return GROUPS.get(canonical)


def keyword_help() -> str:
    """The whole keyword vocabulary with one-line meanings, the
    did-you-mean error body."""
    return "; ".join(f"{k} ({v})" for k, v in KEYWORD_MEANINGS.items())


def close_keyword(word: str) -> str | None:
    """A keyword or alias `word` is plausibly a misspelling of, or
    None; the did-you-mean trigger for a string that parses as
    neither a keyword nor a law."""
    import difflib
    vocabulary = list(GROUPS) + list(KEYWORD_ALIASES)
    matches = difflib.get_close_matches(word.strip(), vocabulary, n=1,
                                        cutoff=0.75)
    return matches[0] if matches else None


# families where at most ONE member states the intended policy;
# adopting a second is a contradiction, not a refinement. The other
# half of the group vocabulary: GROUPS above bundles claims a user
# opts into together, EXCLUSIVE_GROUPS names sets they must pick
# exactly one from.
# empty today: no registered claim family has a second member that
# answers the same question a contradictory way. A group needs two or
# more registered names to mean anything, since a one-member group can
# only ever clash with itself, which is already the "already declared"
# case.
EXCLUSIVE_GROUPS: dict[str, tuple[str, ...]] = {}

# claims that answer the SAME question about one target, so stating any
# member of the set addresses the question and the claim floor asks for
# one rather than all. Distinct from EXCLUSIVE_GROUPS: these are not
# contradictory (affine implies both convex and concave), they are
# alternative answers; "which way does this bend in x" is one
# question whether the answer is convex, concave, or affine. A claim
# absent from this table is its own aspect.
CLAIM_ASPECTS: dict[str, tuple[str, ...]] = {
    "monotonicity": ("monotonic_increasing", "monotonic_decreasing"),
    "shape": ("affine", "convex", "concave"),
    "symmetry": ("even", "odd"),
}

_ASPECT_OF: dict[str, str] = {member: aspect
                              for aspect, members in CLAIM_ASPECTS.items()
                              for member in members}


#: the family names decision A retired, each an accepted spelling of
#: the family that replaces it
RETIRED_FAMILY_NAMES: dict[str, str] = {
    "is_builtin_safe": "is_number_set_safe",
    "is_extremity_safe": "is_overflow_safe",
    "is_arbitrary_input_safe": "is_language_defined",
    "is_compendium_safe": "is_library_safe",
}


def current_family_name(name: str) -> str:
    """The family a name stands for: a retired spelling's replacement,
    any other name itself."""
    return RETIRED_FAMILY_NAMES.get(name, name)


def current_claim_name(claim_name: str) -> str:
    """A claim name with a retired family spelling in its family part
    replaced (`is_builtin_safe[x]` is `is_number_set_safe[x]`)."""
    base = claim_base_name(claim_name)
    current = current_family_name(base)
    if current == base:
        return claim_name
    return current + str(claim_name)[len(base):]


def claim_base_name(claim_name: str) -> str:
    """Intent:
        The family part of a claim name: what precedes a pin
        (`is_defined@axis=0`, a row pinned to a call's arguments) and a
        bracket (`convex[x]`, `is_defined[2]`, `f_x_ge_0[float]`).
    """
    return str(claim_name or "").split("@", 1)[0].split("[", 1)[0]


def claim_aspect(claim_name: str) -> tuple[str, str]:
    """Intent:
        The `(aspect, target)` a claim name occupies: the question it
        answers and what it answers it about. `convex[x]` and
        `concave[x]` share an aspect, `is_representation_safe[a]` and
        `is_representation_safe[b]` share an aspect but not a target.
        A name this table does not group is its own aspect.
    """
    base, _, target = claim_name.partition("[")
    return _ASPECT_OF.get(base, base), target.rstrip("]")


def aspect_label(claim_name: str) -> str:
    """Intent:
        The `aspect[target]` label a suggestion shares with its
        alternatives, or `""` when it answers a question no other
        suggestion competes on. Only the multi-member aspects
        (monotonicity, shape, symmetry) group: `convex[x]`,
        `concave[x]` and `affine[x]` all read `shape[x]`, so a caller
        sees one bending question with three candidate answers rather
        than three independent claims. A same-aspect name over a
        DIFFERENT target (`convex[x]` vs `convex[y]`) gets a distinct
        label, since bending in x is a separate question from bending
        in y. A name that is its own aspect returns `""`.
    Notes:
        This is the redundancy signal, weaker than EXCLUSIVE_GROUPS:
        aspect members are alternative answers (affine implies convex
        and concave), not contradictions, so a label here never blocks
        adoption, it only tells a reader the suggestions overlap.
    """
    base, _, rest = claim_name.partition("[")
    if base not in _ASPECT_OF:
        return ""
    target = rest.rstrip("]")
    aspect = _ASPECT_OF[base]
    return f"{aspect}[{target}]" if target else aspect
