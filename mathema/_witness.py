# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsifying witness as a record holds it, and back.

`mathema.counterexample_args` holds one entry per argument, in one of
three forms:

- plain yaml, where that replays the argument exactly: numbers, strings,
  booleans, null, lists and string-keyed dicts;
- `{mathema.encoded: "tagged", value: ...}`, which keeps the argument's
  own nesting and tags what plain yaml loses: `{tuple: [...]}`,
  `{complex: "1+2j"}`, and `{dict: [[key, value], ...]}` for a dict with
  a key that is not a string or that reads as a tag;
- `{mathema.encoded: "nodes", nodes: [...]}`, a table with one row per
  container, for an argument nested past `TAGGED_LEVELS` or holding a
  container twice (itself included). A row is `{list: [...]}`,
  `{tuple: [...]}` or `{dict: [[key, value], ...]}`, a leaf stands in its
  place and `{at: n}` refers to the row `n` rows on from this one; the
  last row is the argument, and `{repeat: k, row: ...}` stands for `k`
  rows alike.

A value py/1 has no word for stands in either form as a call,
`{construct: "decimal.Decimal", args: ["1.5"], kwargs: {...}}`: a dotted
path and arguments that are themselves entries. Replay resolves the path
and calls it on that data; no text is evaluated. Where the call does not
rebuild the value (same type, same repr), the whole argument is
`{mathema.encoded: "opaque", type: ..., repr: ...}`, kept and shown and
never replayed.

A record keeps these in `.mathema/witnesses/<key>.yaml`, one entry per
witness under an id taken from its content, `{types: "py/1", args: [...]}`,
and a claim's row lists its ids in `mathema.witnesses`. `types` names the
vocabulary the entries are read in. A row from before that file holds the
same entries in `mathema.counterexample_args`, and any
`mathema.counterexample_types` beside them, which reads as `py/1` when it
is absent.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import PurePath

from ._walk import Node, rebuild

__all__ = ["ARGS_FIELD", "DamagedWitnessFile", "ENCODED", "FOUND_FIELD",
           "READING_FIELD", "TAGGED_LEVELS",
           "TYPES_FIELD", "UnreadableWitness", "VOCABULARY",
           "WITNESSES_FIELD", "complex_from", "is_opaque", "recorded_args",
           "replayed_argument", "require_known_vocabulary", "unreplayed_note",
           "witness_fields", "witness_found", "witness_id", "witness_meta"]

ARGS_FIELD = "mathema.counterexample_args"
#: how a witness was found: seed, draw ordinal and mathema version
FOUND_FIELD = "mathema.counterexample_found"
#: the reading that established a witness: `executed`, the code failing
#: at the point, or `exact`, the body read exactly failing there
READING_FIELD = "mathema.counterexample_reading"
TYPES_FIELD = "mathema.counterexample_types"
#: a row's list of witness ids
WITNESSES_FIELD = "mathema.witnesses"
#: the key marking an argument's entry as encoded
ENCODED = "mathema.encoded"
#: the type vocabulary this version writes and reads
VOCABULARY = "py/1"
#: the deepest nesting written as plain or tagged
TAGGED_LEVELS = 16
#: the single keys a tagged mapping is read by
_TAGS = frozenset({"tuple", "complex", "dict"})
#: the key marking a mapping as a recorded call, and the fields it holds
_CONSTRUCT = "construct"
_CALL_FIELDS = frozenset({_CONSTRUCT, "args", "kwargs"})
#: the most recorded calls nested inside one another
_CALL_LEVELS = 16
#: the longest repr an opaque entry keeps
_REPR_LIMIT = 2000
#: the most rows a node table stands for
ROW_LIMIT = 1_000_000
#: the containers and leaves py/1 states itself, by exact type
_CONTAINERS = (list, tuple, dict)
_LEAVES = (type(None), bool, int, float, str, complex)


class UnreadableWitness(ValueError):
    """A recorded witness in a form or vocabulary this version cannot
    read."""


class DamagedWitnessFile(UnreadableWitness):
    """A witness file that does not read as one: not yaml, or not a
    mapping of ids to entries under its key."""


class _NotStated(Exception):
    """A value no recorded call rebuilds."""


def witness_meta(args) -> dict:
    """Intent:
        The `meta` a falsified claim carries until the record files it:
        each argument's entry.
    """
    return {ARGS_FIELD: recorded_args(args)}


def witness_found(seed: "int | None" = None,
                  draw: "int | None" = None) -> dict:
    """Intent:
        How a witness was found: this mathema's version and, for one a
        draw found, the sampler's seed and the draw's ordinal among the
        draws after the replayed witnesses.
    """
    from . import __version__
    found: dict = {}
    if seed is not None:
        found["seed"] = seed
        found["draw"] = draw
    found["mathema"] = __version__
    return found


def witness_fields(meta: dict) -> dict:
    """Intent:
        The witness fields a record's `meta` holds, to carry them to
        another row together; nothing when it holds no witness.
    """
    return {k: meta[k] for k in (ARGS_FIELD, TYPES_FIELD, FOUND_FIELD,
                                 READING_FIELD, WITNESSES_FIELD)
            if meta.get(k)}


def witness_id(args: list, types: "str | None" = None) -> str:
    """Intent:
        A witness's id: `w` and the first 16 hex digits of the SHA-256 of
        its vocabulary and entries as JSON, so the same witness has the
        same id on every run and an edited entry no longer matches it.
    """
    text = json.dumps([types or VOCABULARY, args], ensure_ascii=True,
                      default=repr)
    return "w" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def unreplayed_note(pins, args) -> "str | None":
    """Intent:
        The sentence a verdict carries when a witness is not replayable
        (its entry is of the kind `opaque`): each one's type and repr,
        kept and not replayed. None when none is.
    """
    entries = [e for pin in pins or () for e in pin.get("args") or ()
               if isinstance(pin, dict)]
    entries += list(args or ())
    shown = list(dict.fromkeys(f"{e.get('type')}: {e.get('repr')}"
                               for e in entries if is_opaque(e)))
    if not shown:
        return None
    return ("a recorded witness is not replayable, since no call rebuilds it ("
            + "; ".join(shown) + ")")


def recorded_args(args) -> list:
    """Intent:
        Each argument of a falsifying call as its record entry.
    """
    return [_recorded(v) for v in args]


def _recorded(value, calls: int = 0):
    """Intent:
        An argument's entry. A value no recorded call rebuilds makes the
        whole argument opaque.
    """
    try:
        return _stated(value, calls)
    except _NotStated:
        if calls:
            raise
        return _opaque(value)


def _stated(value, calls: int):
    form = _form_of(value)
    if form == "plain":
        return _copied(value)
    if form == "tagged":
        return {ENCODED: "tagged", "value": _tagged(value, calls)}
    return {ENCODED: "nodes", "nodes": _node_rows(value, calls)}


def _type_name(value) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _opaque(value) -> dict:
    """Intent:
        An argument's entry when it cannot be replayed: its type and its
        repr, in text the record writer can hold.
    """
    try:
        shown = repr(value)
    except Exception:
        shown = f"<{_type_name(value)}>"
    shown = shown.encode("utf-8", "backslashreplace").decode("utf-8")
    return {ENCODED: "opaque", "type": _type_name(value),
            "repr": shown[:_REPR_LIMIT]}


def is_opaque(entry) -> bool:
    return isinstance(entry, dict) and entry.get(ENCODED) == "opaque"


def _dotted_path(target) -> str:
    """Intent:
        The path a callable resolves back from.

    Raises:
        _NotStated: it does not resolve to that same object.
    """
    path = f"{getattr(target, '__module__', None)}." \
           f"{getattr(target, '__qualname__', None)}"
    try:
        if _resolved(path) is target:
            return path
    except UnreadableWitness:
        pass
    raise _NotStated(path)


#: the classes that only build a value from data, named by a recorded call
#: although their module is one a claim may not name
_VALUE_BUILDERS = frozenset(
    [f"builtins.{name}" for name in (
        "bool", "int", "float", "complex", "str", "bytes", "bytearray",
        "list", "tuple", "dict", "set", "frozenset", "range", "slice")]
    + [f"pathlib{inner}.{name}" for inner in ("", "._local")
       for name in ("PurePath", "PurePosixPath", "PureWindowsPath", "Path",
                    "PosixPath", "WindowsPath")])
#: the deepest a rebuilt value's state is compared
_STATE_LEVELS = 16
#: a dotted path: names joined by dots
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+")


def _resolved(path):
    """Intent:
        The object a dotted path names: the longest importable module,
        then attributes. The path passes the gate a name in a claim's
        text passes before anything is imported, and every object on the
        way is judged as a claim's would be; the classes in
        `_VALUE_BUILDERS` are named directly.

    Raises:
        UnreadableWitness: it is no dotted path, names nothing, reaches
            the system, or importing it raises.
    """
    from ._claim_reach import object_refusal, path_refusal
    if not isinstance(path, str) or not _DOTTED.fullmatch(path):
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, which is no dotted path")
    builder = path in _VALUE_BUILDERS
    refused = None if builder else path_refusal(path)
    if refused:
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, and is refused: {refused}")
    parts = path.split(".")
    found = None
    for end in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:end])
        try:
            found = _escaping(importlib.import_module, module)
        except ImportError:
            continue
        except UnreadableWitness as exc:
            raise UnreadableWitness(
                f"a recorded witness calls {path!r}, and importing "
                f"{module!r} raises {exc}") from None
        rest = parts[end:]
        break
    if found is None:
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, and no module of it imports")
    trail = [found]
    for name in rest:
        try:
            found = _escaping(getattr, found, name)
        except (AttributeError, UnreadableWitness):
            raise UnreadableWitness(
                f"a recorded witness calls {path!r}, which names "
                f"nothing") from None
        trail.append(found)
    if builder:
        return found
    for obj in trail:
        refused = object_refusal(obj, path)
        if refused:
            raise UnreadableWitness(
                f"a recorded witness calls {path!r}, and is refused: "
                f"{refused}")
    return found


def _escaping(call, *args):
    """Intent:
        What `call(*args)` returns. Anything it raises other than an
        `ImportError` or an `AttributeError`, an exit or another
        `BaseException` included, comes back as `UnreadableWitness`
        naming it; an interrupt and the wall clock's alarm pass through.

    Raises:
        UnreadableWitness: the call raised.
    """
    from ._timeout import _WallClockExpired
    try:
        return call(*args)
    except (ImportError, AttributeError, KeyboardInterrupt,
            _WallClockExpired):
        raise
    except BaseException as exc:
        raise UnreadableWitness(f"{type(exc).__name__}: {exc}") from None


def _recipe(value) -> tuple:
    """Intent:
        `(callable, args, kwargs)` that should rebuild a value py/1 cannot
        state: what numpy, pandas and polars values are built from, and
        for anything else what the value's own pickling says, a set's
        elements in the order of their reprs.

    Raises:
        _NotStated: the value offers no such call.
    """
    kind = type(value)
    root = kind.__module__.split(".", 1)[0]
    if isinstance(value, (bytes, bytearray)):
        return kind, [list(value)], {}
    if isinstance(value, (set, frozenset)):
        return kind, [sorted(value, key=_canonical_text)], {}
    if isinstance(value, PurePath):
        return kind, [str(value)], {}
    if isinstance(value, re.Pattern):
        return _resolved("re.compile"), [value.pattern, value.flags], {}
    if root == "numpy":
        if hasattr(value, "tolist") and getattr(value, "ndim", 0):
            return _resolved("numpy.array"), [value.tolist()], {
                "dtype": str(value.dtype)}
        if hasattr(value, "item"):
            return kind, [value.item()], {}
    if root == "pandas":
        recipe = _pandas_recipe(value)
        if recipe is not None:
            return recipe
    if root == "polars":
        if kind.__name__ == "Series":
            return kind, [value.name, value.to_list()], {}
        if kind.__name__ == "DataFrame":
            return kind, [value.to_dict(as_series=False)], {}
    try:
        reduced = value.__reduce_ex__(2)
    except Exception as exc:
        raise _NotStated(str(exc)) from None
    if not isinstance(reduced, tuple) or len(reduced) < 2:
        raise _NotStated(repr(reduced))
    target, args = reduced[0], list(reduced[1])
    state = reduced[2] if len(reduced) > 2 else None
    items = list(reduced[3]) if len(reduced) > 3 and reduced[3] is not None \
        else None
    pairs = list(reduced[4]) if len(reduced) > 4 and reduced[4] is not None \
        else None
    if getattr(target, "__name__", "") == "__newobj__" and args:
        target, args = args[0], args[1:]
    if state is not None and not isinstance(state, dict):
        raise _NotStated(repr(state))
    if items is not None:
        args = args + [items]
    if pairs is not None:
        args = args + [[list(pair) for pair in pairs]]
    return target, args, dict(state or {})


def _pandas_recipe(value) -> "tuple | None":
    """Intent:
        The call that builds a pandas Series, DataFrame or index with its
        index, None for any other pandas value.
    """
    kind = type(value).__name__
    if kind == "RangeIndex":
        return type(value), [value.start, value.stop, value.step], {
            "name": value.name}
    if kind == "DatetimeIndex":
        return type(value), [[stamp.isoformat() for stamp in value]], {
            "freq": value.freqstr, "name": value.name}
    if kind == "Index":
        return type(value), [value.tolist()], {"dtype": str(value.dtype),
                                               "name": value.name}
    if kind == "Series":
        return type(value), [value.tolist()], {
            "index": value.index, "dtype": str(value.dtype),
            "name": value.name}
    if kind == "DataFrame":
        return type(value), [{c: value[c].tolist() for c in value.columns}], {
            "index": value.index}
    return None


def _call_of(value, calls: int) -> dict:
    """Intent:
        The recorded call of a value py/1 cannot state, its arguments
        entries in turn.

    Raises:
        _NotStated: no call rebuilds it: the same type and the same repr.
    """
    if calls >= _CALL_LEVELS:
        raise _NotStated("nested too deep")
    target, args, kwargs = _recipe(value)
    entry: dict = {_CONSTRUCT: _dotted_path(target)}
    if args:
        entry["args"] = [_recorded(a, calls + 1) for a in args]
    if kwargs:
        entry["kwargs"] = {k: _recorded(v, calls + 1)
                           for k, v in kwargs.items()}
    try:
        rebuilt = _called(entry)
        same = _same_value(rebuilt, value)
    except Exception as exc:
        raise _NotStated(str(exc)) from None
    if not same:
        raise _NotStated(repr(value))
    return entry


def _canonical_text(value) -> str:
    """Intent:
        A text that is the same for equal elements of a set however the
        set was built: a set's or frozenset's elements in order of their
        own texts, anything else its repr.
    """
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__name__}(" + ", ".join(
            sorted(_canonical_text(v) for v in value)) + ")"
    return repr(value)


def _own_repr(value) -> bool:
    """Whether a value's class, or a class it derives from other than
    `object`, defines its repr."""
    return type(value).__repr__ is not object.__repr__


def _same_value(rebuilt, value, level: int = 0) -> bool:
    """Intent:
        Whether a rebuilt value is the value it was built from: the same
        type, and then a set's same elements, a list's, tuple's or
        dict's same items in turn, the same repr where the class defines
        one, and otherwise the same state from what pickling gives
        (`__reduce_ex__`), compared the same way.
    """
    if type(rebuilt) is not type(value) or level > _STATE_LEVELS:
        return False
    if isinstance(value, (set, frozenset)):
        return _canonical_text(rebuilt) == _canonical_text(value)
    if type(value) in (list, tuple):
        return len(rebuilt) == len(value) and all(
            _same_value(a, b, level + 1) for a, b in zip(rebuilt, value))
    if type(value) is dict:
        return list(rebuilt) == list(value) and all(
            _same_value(rebuilt[k], value[k], level + 1) for k in value)
    if _own_repr(value):
        return repr(rebuilt) == repr(value)
    try:
        mine = value.__reduce_ex__(2)
        theirs = rebuilt.__reduce_ex__(2)
    except Exception:
        return False
    if not (isinstance(mine, tuple) and isinstance(theirs, tuple)):
        return False
    return _same_value(list(theirs[1:]), list(mine[1:]), level + 1)


def _called(entry: dict):
    """Intent:
        The value a recorded call builds: its path resolved, its
        arguments read, the callable called on them.

    Raises:
        UnreadableWitness: the path, the arguments or the call does not
            read; the message names the path.
    """
    path = entry.get(_CONSTRUCT)
    target = _resolved(path)
    args = entry.get("args", [])
    kwargs = entry.get("kwargs", {})
    if not isinstance(args, list):
        raise UnreadableWitness(
            f"a recorded witness calls {path!r} with args {args!r}, which "
            f"are no list")
    if not isinstance(kwargs, dict):
        raise UnreadableWitness(
            f"a recorded witness calls {path!r} with kwargs {kwargs!r}, "
            f"which are no mapping")
    if not callable(target):
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, which cannot be called")
    values = [_entry_value(a) for a in args]
    named = {k: _entry_value(v) for k, v in kwargs.items()}
    try:
        return _escaping(lambda: target(*values, **named))
    except (ImportError, AttributeError) as exc:
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, which raises "
            f"{type(exc).__name__}: {exc}") from None
    except UnreadableWitness as exc:
        raise UnreadableWitness(
            f"a recorded witness calls {path!r}, which raises {exc}") from None


def _entry_value(entry):
    """The value one entry of a recorded call stands for."""
    if isinstance(entry, dict) and ENCODED in entry:
        return replayed_argument(entry)
    return entry


def _complex_text(value) -> str:
    return repr(complex(value)).strip("()")


def _is_complex_text(value: str) -> bool:
    if "j" not in value and "J" not in value:
        return False
    try:
        complex(value)
    except ValueError:
        return False
    return True


def _plain_keys(value: dict) -> bool:
    """Intent:
        Whether a dict's keys are written as a plain mapping and are read
        back as that dict rather than as a tag: strings a reader takes
        as keys, not one tag alone, not the encoded mark.
    """
    from .spec import _key
    if ENCODED in value or _CONSTRUCT in value or (
            len(value) == 1 and next(iter(value)) in _TAGS):
        return False
    for k in value:
        if type(k) is not str:
            return False
        try:
            _key(k)
        except ValueError:
            return False
    return True


def _form_of(value) -> str:
    """Intent:
        Which form an argument takes: `nodes` past `TAGGED_LEVELS` levels
        or where a container is reached twice, otherwise `plain` when
        nothing in it needs a tag and `tagged` when something does. An
        empty tuple is one object however often it is written, and is not
        a container reached twice. A leaf of any other type is written as
        the writer writes it.
    """
    if isinstance(value, str) and type(value) is str:
        # a reader takes a whole argument that reads as complex for one
        if _is_complex_text(value):
            return "tagged"
    form = "plain"
    seen: set = set()
    stack = [(value, 1)]
    while stack:
        v, level = stack.pop()
        kind = type(v)
        if kind is str:
            _require_writable(v)
            continue
        if kind in (list, tuple):
            children = v
        elif kind is dict:
            children = [*v, *v.values()]
            if not _plain_keys(v):
                form = "tagged"
        else:
            if kind not in _LEAVES or kind is complex:
                form = "tagged"
            continue
        if kind is tuple:
            form = "tagged"
            if not v:
                continue
        if id(v) in seen or level > TAGGED_LEVELS:
            return "nodes"
        seen.add(id(v))
        stack.extend((c, level + 1) for c in children)
    return form


def _require_writable(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise _NotStated(text.encode("utf-8", "backslashreplace").decode(
            "utf-8")) from None


def _copied(value):
    """A plain argument, its lists and dicts copied. Bounded by
    `TAGGED_LEVELS`."""
    if type(value) is list:
        return [_copied(v) for v in value]
    if type(value) is dict:
        return {k: _copied(v) for k, v in value.items()}
    return value


def _tagged(value, calls: int):
    """An argument's tagged spelling. Bounded by `TAGGED_LEVELS`."""
    kind = type(value)
    if kind is list:
        return [_tagged(v, calls) for v in value]
    if kind is tuple:
        return {"tuple": [_tagged(v, calls) for v in value]}
    if kind is complex:
        return {"complex": _complex_text(value)}
    if kind is dict:
        if _plain_keys(value):
            return {k: _tagged(v, calls) for k, v in value.items()}
        return {"dict": [[_tagged(k, calls), _tagged(v, calls)]
                         for k, v in value.items()]}
    if kind in _LEAVES:
        return value
    return _call_of(value, calls)


def _children(value) -> list:
    return [*value, *value.values()] if type(value) is dict else list(value)


def _node_rows(value, calls: int = 0) -> list:
    """Intent:
        The node table of a container, each container before the ones
        holding it unless it holds them too, and the argument last.
    """
    order: list = []
    seen: set = set()
    stack: list = [(value, False)]
    while stack:
        v, done = stack.pop()
        if done:
            order.append(v)
        elif type(v) in _CONTAINERS and id(v) not in seen:
            seen.add(id(v))
            stack.append((v, True))
            stack.extend((c, False) for c in reversed(_children(v)))
    index = {id(v): at for at, v in enumerate(order)}

    def cell(child, at: int):
        kind = type(child)
        if kind in _CONTAINERS:
            return {"at": index[id(child)] - at}
        if kind is complex:
            return {"complex": _complex_text(child)}
        if kind in _LEAVES:
            return child
        return _call_of(child, calls)

    rows: list = []
    last_chain = None
    for at, v in enumerate(order):
        if type(v) is dict:
            row = {"dict": [[cell(k, at), cell(c, at)] for k, c in v.items()]}
        elif type(v) is tuple:
            row = {"tuple": [cell(c, at) for c in v]}
        else:
            row = {"list": [cell(c, at) for c in v]}
        chain = _chain_of(v, at, index)
        if chain is not None and chain == last_chain:
            held = rows[-1]
            if "repeat" in held:
                held["repeat"] += 1
            else:
                rows[-1] = {"repeat": 2, "row": held}
        else:
            rows.append(row)
        last_chain = chain
    return rows


def _chain_of(value, at: int, index: dict):
    """Intent:
        What makes a row repeat its neighbour, or None: a container whose
        one element is the row before, by its kind and, for a dict, its
        string key.
    """
    if len(value) != 1:
        return None
    if type(value) is dict:
        ((key, child),) = value.items()
        if type(key) is not str:
            return None
        kind = ("dict", key)
    else:
        (child,) = value
        kind = ("tuple",) if type(value) is tuple else ("list",)
    if type(child) not in _CONTAINERS or index[id(child)] != at - 1:
        return None
    return kind


def require_known_vocabulary(types) -> None:
    """Intent:
        Refuse a witness recorded in a vocabulary this version does not
        read; a record naming none is in `py/1`.

    Raises:
        UnreadableWitness: names the vocabulary and the one read here.
    """
    if types is not None and types != VOCABULARY:
        raise UnreadableWitness(
            f"the recorded witness is in the type vocabulary {types!r}, and "
            f"this version of mathema reads {VOCABULARY!r}")


def replayed_argument(entry):
    """Intent:
        The argument an encoded record entry stands for.

    Raises:
        UnreadableWitness: the entry's kind is not one this version
            reads, or the entry does not hold what its kind holds.
    """
    kind = entry[ENCODED]
    if kind == "tagged":
        if "value" not in entry:
            raise UnreadableWitness(
                "a recorded witness of kind 'tagged' holds no value")
        return _untagged(entry["value"])
    if kind == "nodes":
        return _from_rows(entry.get("nodes"))
    if kind == "opaque":
        raise UnreadableWitness(
            f"a recorded witness of the type {entry.get('type')!r} is not "
            f"replayable and has no value to read")
    raise UnreadableWitness(
        f"a recorded witness is of the kind {kind!r}, and this version of "
        f"mathema reads 'plain', 'tagged', 'nodes' and 'opaque'")


def complex_from(text):
    """Intent:
        The complex number a recorded text says.

    Raises:
        UnreadableWitness: it is no text, or reads as no complex number.
    """
    try:
        if not isinstance(text, str):
            raise ValueError(text)
        return complex(text)
    except ValueError:
        raise UnreadableWitness(
            f"a recorded witness holds the complex number {text!r}, which "
            f"does not read as one") from None


def _dict_from(pairs) -> dict:
    try:
        return dict(pairs)
    except (TypeError, ValueError):
        raise UnreadableWitness(
            f"a recorded witness holds a dict with the entries {pairs!r}, "
            f"which do not read as keys and values") from None


def _flat_pairs(body: list) -> list:
    """Intent:
        A dict tag's or row's keys and values in turn.

    Raises:
        UnreadableWitness: an entry is not one key and one value.
    """
    for pair in body:
        if not isinstance(pair, list) or len(pair) != 2:
            raise UnreadableWitness(
                f"a recorded witness holds the dict entry {pair!r}, which is "
                f"not a key and a value")
    return [x for pair in body for x in pair]


def _untagged(value):
    def step(v):
        if isinstance(v, list):
            return Node(v, list)
        if not isinstance(v, dict):
            return v
        if _CONSTRUCT in v and set(v) <= _CALL_FIELDS:
            return _called(v)
        if len(v) == 1:
            ((tag, body),) = v.items()
            if tag == "complex":
                return complex_from(body)
            if tag == "tuple":
                if not isinstance(body, list):
                    raise UnreadableWitness(
                        f"a recorded witness holds the tuple {body!r}, which "
                        f"is no list")
                return Node(body, tuple)
            if tag == "dict":
                if not isinstance(body, list):
                    raise UnreadableWitness(
                        f"a recorded witness holds the dict {body!r}, which "
                        f"is no list of entries")
                return Node(_flat_pairs(body),
                            lambda parts: _dict_from(
                                zip(parts[0::2], parts[1::2])))
        keys = list(v)
        return Node(list(v.values()), lambda parts: dict(zip(keys, parts)))
    return rebuild(value, step)


def _rows_of(table) -> list:
    """Intent:
        A node table's rows with each repeat written out.

    Raises:
        UnreadableWitness: a row is neither a container nor a repeat of
            one, or the table is empty.
    """
    if not isinstance(table, list) or not table:
        raise UnreadableWitness(
            f"a recorded witness of kind 'nodes' holds the table {table!r}, "
            f"which has no nodes")
    rows: list = []
    total = 0
    for held in table:
        count = 1
        if isinstance(held, dict) and "repeat" in held:
            count = held["repeat"]
            held = held.get("row")
            if type(count) is not int or count < 1:
                raise UnreadableWitness(
                    f"a recorded witness repeats a row {count!r} times")
        kind = next(iter(held)) if isinstance(held, dict) and held else held
        if not isinstance(held, dict) or len(held) != 1 \
                or kind not in _ROW_KINDS or not isinstance(held[kind], list):
            raise UnreadableWitness(
                f"a recorded witness holds the row {held!r}, and this version "
                f"of mathema reads list, tuple and dict rows")
        total += count
        if total > ROW_LIMIT:
            raise UnreadableWitness(
                f"a recorded witness stands for more than {ROW_LIMIT} rows")
        if kind == "dict":
            _flat_pairs(held[kind])
        rows.extend([(kind, held[kind])] * count)
    return rows


_ROW_KINDS = frozenset({"list", "tuple", "dict"})


def _from_rows(table):
    """Intent:
        The argument a node table stands for. Lists and dicts exist from
        the start and are filled last; tuples are built once the tuples
        they hold are, so a loop running through a list or a dict reads
        back whole.

    Raises:
        UnreadableWitness: a row does not read, a reference falls outside
            the table, or tuples hold only each other.
    """
    rows = _rows_of(table)
    built: list = [[] if kind == "list" else {} if kind == "dict" else None
                   for kind, _ in rows]

    def target(at: int, cell) -> "int | None":
        if not (isinstance(cell, dict) and set(cell) == {"at"}):
            return None
        offset = cell["at"]
        if type(offset) is not int or not 0 <= at + offset < len(rows):
            raise UnreadableWitness(
                f"a recorded witness refers {offset!r} rows from row {at}, "
                f"outside its table")
        return at + offset

    def read(at: int, cell):
        where = target(at, cell)
        if where is not None:
            return built[where]
        if isinstance(cell, dict):
            if set(cell) == {"complex"}:
                return complex_from(cell["complex"])
            if _CONSTRUCT in cell and set(cell) <= _CALL_FIELDS:
                return _called(cell)
            raise UnreadableWitness(
                f"a recorded witness holds the cell {cell!r}, and this "
                f"version of mathema reads a reference or a complex number")
        return cell

    waiting: dict = {}
    held_by: dict = {}
    for at, (kind, body) in enumerate(rows):
        if kind != "tuple":
            continue
        inner = {t for t in (target(at, c) for c in body)
                 if t is not None and rows[t][0] == "tuple"}
        waiting[at] = len(inner)
        for t in inner:
            held_by.setdefault(t, []).append(at)
    ready = [at for at, n in waiting.items() if n == 0]
    done = 0
    while ready:
        at = ready.pop()
        built[at] = tuple(read(at, c) for c in rows[at][1])
        done += 1
        for holder in held_by.get(at, ()):
            waiting[holder] -= 1
            if waiting[holder] == 0:
                ready.append(holder)
    if done != len(waiting):
        raise UnreadableWitness(
            "a recorded witness holds a tuple that holds only itself, which "
            "no value can be")
    for at, (kind, body) in enumerate(rows):
        if kind == "list":
            built[at].extend(read(at, c) for c in body)
        elif kind == "dict":
            try:
                built[at].update((read(at, k), read(at, c)) for k, c in body)
            except (TypeError, ValueError):
                raise UnreadableWitness(
                    f"a recorded witness holds the dict row {body!r}, whose "
                    f"entries do not read as keys and values") from None
    return built[-1]
