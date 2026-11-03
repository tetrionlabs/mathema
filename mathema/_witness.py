# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsifying witness as a record holds it, and back.

`mathema.counterexample_args` holds one entry per argument, in one of
these forms:

- plain yaml, where that replays the argument exactly: numbers, strings,
  booleans, null, lists and string-keyed dicts;
- `{mathema.encoded: "tagged", value: ...}`, which keeps the argument's
  own nesting and tags what plain yaml loses: `{tuple: [...]}`,
  `{set: [...]}`, `{frozenset: [...]}`, `{complex: "1+2j"}`, and
  `{dict: [[key, value], ...]}` for a dict with a key that is not a
  string or that reads as a tag;
- `{mathema.encoded: "nodes", nodes: [...]}`, a table with one row per
  container, for an argument nested past `TAGGED_LEVELS` or holding a
  container twice (itself included). A row is `{list: [...]}`,
  `{tuple: [...]}`, `{set: [...]}`, `{frozenset: [...]}` or
  `{dict: [[key, value], ...]}`, a leaf stands in its place and
  `{at: n}` refers to the row `n` rows on from this one; the last row is
  the argument, and `{repeat: k, row: ...}` stands for `k` rows alike;
- `{mathema.encoded: "adaptor", adaptor: <key>, value: ...}` for a value
  an adaptor built from a plain draw: `value` is the draw in the forms
  above and `adaptor` the key of what built it, resolved only through
  mathema's own registries: a runtime type adapter's registered name
  (`pandas.Series`), `language:<name>` for a member of a language, or
  `receiver` for an instance the claim's own class builds from the
  drawn fields. Replay runs the same adaptor over the same data. No key
  is ever imported or called as a path;
- `{mathema.encoded: "opaque", type: ..., repr: ...}` for a value no
  adaptor rebuilds (a value no draw produces, or one from outside the
  claim's arguments, which `note` says), kept and shown and never
  replayed.

A record keeps these in `.mathema/witnesses/<key>.yaml`, one entry per
witness under an id taken from its content, `{types: "py/1", args: [...]}`,
and a claim's row lists its ids in `mathema.witnesses`. `types` names the
vocabulary the entries are read in. A row from before that file holds the
same entries in `mathema.counterexample_args`, and any
`mathema.counterexample_types` is the vocabulary it was written in. A row
naming none is in `py/1`.

Reading refuses what it cannot replay honestly: a vocabulary or an
encoded kind this version does not know, an entry that does not hold
what its kind holds, a key no registry holds, and a table whose rows
refer outside it. A text witness replays as text only where the
parameter holds text; a text under a number, a sequence or a bool
parameter is an older record's rendering of a value, and that witness
is absent.
"""
from __future__ import annotations

import hashlib
import json

from ._walk import Node, rebuild

__all__ = ["ARGS_FIELD", "DamagedWitnessFile", "ENCODED", "FOUND_FIELD",
           "NotReplayable", "OUTSIDE_NOTE", "READING_FIELD", "TAGGED_LEVELS",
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
_TAGS = frozenset({"tuple", "complex", "dict", "set", "frozenset"})
#: the key of an adaptor entry naming what built the value
_ADAPTOR = "adaptor"
#: the prefix of an adaptor key naming a language
_LANGUAGE_KEY = "language:"
#: the adaptor key of an instance the claim's own class builds
_RECEIVER_KEY = "receiver"
#: the note an entry carries when its value came from outside the
#: claim's arguments
OUTSIDE_NOTE = ("the claim reads state outside its arguments; a depends "
                "on clause names it")
#: the longest repr an opaque entry keeps
_REPR_LIMIT = 2000
#: the most rows a node table stands for
ROW_LIMIT = 1_000_000
#: the containers and leaves py/1 states itself, by exact type
_CONTAINERS = (list, tuple, dict, set, frozenset)
_LEAVES = (type(None), bool, int, float, str, complex)
#: the containers built after what they hold, since they cannot be
#: filled later
_BUILT_LATE = {"tuple": tuple, "set": set, "frozenset": frozenset}


class UnreadableWitness(ValueError):
    """A recorded witness in a form or vocabulary this version cannot
    read."""


class NotReplayable(UnreadableWitness):
    """A recorded witness whose adaptor key resolves to nothing mathema
    holds, or whose adaptor refuses to rebuild it."""


class DamagedWitnessFile(UnreadableWitness):
    """A witness file that does not read as one: not yaml, or not a
    mapping of ids to entries under its key."""


class _NotStated(Exception):
    """A value no recorded call rebuilds."""


def witness_meta(args, origins: "list | None" = None) -> dict:
    """Intent:
        The `meta` a falsified claim carries until the record files it:
        each argument's entry (`recorded_args`).
    """
    return {ARGS_FIELD: recorded_args(args, origins)}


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
    shown = list(dict.fromkeys(
        f"{e.get('type')}: {e.get('repr')}"
        + (f" ({e['note']})" if e.get("note") else "")
        for e in entries if is_opaque(e)))
    if not shown:
        return None
    return ("a recorded witness is not replayable, since no adaptor of "
            "mathema's rebuilds it (" + "; ".join(shown) + ")")


def recorded_args(args, origins: "list | None" = None) -> list:
    """Intent:
        Each argument of a falsifying call as its record entry. `origins`
        says, per argument, where its value came from: `("adapter", name)`
        for a draw that runtime type adapter builds into the object the
        call receives, `("receiver",)` for an instance the claim's own
        class built, `("language", name)` for a member of that language,
        `("outside",)` for a value the claim did not draw.
    """
    origins = list(origins or ())
    origins += [None] * (len(args) - len(origins))
    return [_recorded(v, o) for v, o in zip(args, origins)]


def _recorded(value, origin=None):
    """Intent:
        An argument's entry: py/1 data where the value is that, the
        plain draw plus the key of the adaptor that built it where an
        adaptor of mathema's did, and otherwise the whole argument kept
        as its type and repr, never replayed.
    """
    if origin and origin[0] == "adapter":
        try:
            drawn = _draw_entry(value, origin[1])
        except _NotStated:
            drawn = None
        if drawn is not None:
            return drawn
    try:
        return _stated(value)
    except _NotStated:
        pass
    from .runtime_types import observe
    try:
        seen = observe(value)
        if seen is not value and type(seen) in _LEAVES:
            # a library's scalar is the number it equals
            return _stated(seen)
    except Exception:
        pass
    try:
        if origin and origin[0] == "receiver":
            return _receiver_entry(value)
        if origin and origin[0] == "language":
            return _language_entry(value, origin[1])
        if not origin or origin[0] != "outside":
            adapted = _adapted_entry(value)
            if adapted is not None:
                return adapted
    except _NotStated:
        pass
    return _opaque(value, OUTSIDE_NOTE
                   if origin and origin[0] == "outside" else None)


def _stated(value):
    form = _form_of(value)
    if form == "plain":
        return _copied(value)
    if form == "tagged":
        return {ENCODED: "tagged", "value": _tagged(value)}
    return {ENCODED: "nodes", "nodes": _node_rows(value)}


def _adaptor_entry(key: str, value) -> dict:
    return {ENCODED: "adaptor", _ADAPTOR: key, "value": _stated(value)}


def _draw_entry(value, key: str) -> "dict | None":
    """Intent:
        The entry of a draw the adapter `key` builds into what the call
        receives: the draw under that key, each hole yaml has no spelling
        for held as null with its word in `holes`, `[[position...], word]`.
        None for a value that is no vector, matrix or table draw.

    Raises:
        _NotStated: an element is not py/1 data.
    """
    from .runtime_types._abstract import abstract_of
    if abstract_of(value) is None:
        return None
    holes: list = []
    data = _without_holes(value, [], holes)
    entry = _adaptor_entry(key, data)
    if holes:
        entry["holes"] = holes
    return entry


def _without_holes(value, at: list, holes: list):
    """`value`, a vector, matrix or table draw, with each element that is
    a hole of a library's own (`pd.NA`, `pd.NaT`) as None, its position
    and word added to `holes`."""
    from .domain import member_of
    if isinstance(value, dict):
        return {k: _without_holes(v, [*at, k], holes)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_holes(v, [*at, i], holes)
                for i, v in enumerate(value)]
    if type(value) not in _LEAVES:
        word = member_of(value)
        if word is not None:
            holes.append([at, word])
            return None
    return value


def _with_holes(data, holes, spellings: dict):
    """`data` with the holes `holes` names put back, each by its adapter's
    spelling of the word.

    Raises:
        NotReplayable: the adapter has no such word, or no such position.
    """
    for at, word in holes or ():
        if word not in spellings or not at:
            raise NotReplayable(
                f"a recorded witness holds the hole {word!r}, which its "
                f"adaptor has no spelling for")
        try:
            place = data
            for step in at[:-1]:
                place = place[step]
            place[at[-1]] = spellings[word][0]()
        except (KeyError, IndexError, TypeError):
            raise NotReplayable(
                f"a recorded witness places a hole at {at!r}, outside its "
                f"value") from None
    return data


def _receiver_entry(value) -> dict:
    """Intent:
        The entry of an instance the claim's own class built: its drawn
        fields, each py/1 data, under the key `receiver`.

    Raises:
        _NotStated: a field is not py/1 data.
    """
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name)
                  for f in dataclasses.fields(value)}
    else:
        fields = dict(getattr(value, "__dict__", None) or {})
    if not fields:
        raise _NotStated(repr(value))
    return _adaptor_entry(_RECEIVER_KEY, fields)


def _language_entry(value, name: str) -> dict:
    """Intent:
        The entry of a member of the language `name`: its plain form,
        as the language's own `to_plain` gives it, under the key
        `language:<name>`.

    Raises:
        _NotStated: the language has no plain form for its members.
    """
    from .languages import resolve_language
    try:
        language = resolve_language(name)
    except Exception:
        raise _NotStated(name) from None
    to_plain = getattr(language, "to_plain", None)
    if not callable(to_plain):
        raise _NotStated(name)
    try:
        return _adaptor_entry(_LANGUAGE_KEY + name, to_plain(value))
    except _NotStated:
        raise
    except Exception as exc:
        raise _NotStated(str(exc)) from None


def _adapted_entry(value) -> "dict | None":
    """Intent:
        The entry of a value one of the runtime type adapters built: its
        plain value under the adapter's registered name, with the labels
        its positions carry and the element type it states. None for a
        value no adapter recognises.
    """
    from .runtime_types import adapted
    from .runtime_types._abstract import (AbstractMat, AbstractTable,
                                          AbstractVec, Labelled, plain)
    found = adapted(value)
    if found is None:
        return None
    key, abstract = found
    if not isinstance(abstract, (AbstractVec, AbstractMat, AbstractTable)):
        return None
    data = plain(abstract)
    entry = _adaptor_entry(key, list(data) if isinstance(data, Labelled)
                           else data)
    if isinstance(data, Labelled) and data.labels:
        entry["labels"] = list(data.labels)
    element = getattr(abstract, "element", None)
    if element is not None:
        entry["element"] = element
    return entry


def _type_name(value) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _opaque(value, note: "str | None" = None) -> dict:
    """Intent:
        An argument's entry when it cannot be replayed: its type and its
        repr, in text the record writer can hold, and the note on why
        when there is one.
    """
    try:
        shown = repr(value)
    except Exception:
        shown = f"<{_type_name(value)}>"
    shown = shown.encode("utf-8", "backslashreplace").decode("utf-8")
    entry = {ENCODED: "opaque", "type": _type_name(value),
             "repr": shown[:_REPR_LIMIT]}
    if note:
        entry["note"] = note
    return entry


def is_opaque(entry) -> bool:
    return isinstance(entry, dict) and entry.get(ENCODED) == "opaque"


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


def _ordered(value) -> list:
    """A set's or frozenset's elements in the order their texts sort."""
    return sorted(value, key=_canonical_text)


def _escaping(call, *args):
    """Intent:
        What `call(*args)` returns. Anything it raises, an exit or
        another `BaseException` included, comes back as
        `UnreadableWitness` naming it; an interrupt and the wall clock's
        alarm pass through.

    Raises:
        UnreadableWitness: the call raised.
    """
    from ._timeout import _WallClockExpired
    try:
        return call(*args)
    except (KeyboardInterrupt, _WallClockExpired):
        raise
    except BaseException as exc:
        raise UnreadableWitness(f"{type(exc).__name__}: {exc}") from None


def _from_adaptor(entry: dict, cls=None, adapter_name=None):
    """Intent:
        The value an adaptor entry stands for: its data replayed, then
        the adaptor its key names run over it. The key resolves through
        mathema's registries only: a runtime type adapter's registered
        name, `language:<name>`, or `receiver` with `cls`, the class the
        claim's parameter holds. Where the key is `adapter_name`, the
        adapter the parameter is already built by at each call, the
        value is the draw itself, which that call builds as it built the
        original.

    Raises:
        NotReplayable: the key names nothing a registry holds, or the
            adaptor refuses the data.
        UnreadableWitness: the data does not read.
    """
    key = entry.get(_ADAPTOR)
    if not isinstance(key, str) or not key:
        raise NotReplayable(
            f"a recorded witness names the adaptor {key!r}, which is no "
            f"adaptor key")
    if "value" not in entry:
        raise NotReplayable(
            f"a recorded witness of the adaptor {key!r} holds no value")
    data = _entry_value(entry["value"])
    if key == _RECEIVER_KEY:
        if cls is None:
            raise NotReplayable(
                "a recorded witness is an instance for the receiver, and "
                "this parameter holds no class to build one")
        if not isinstance(data, dict):
            raise NotReplayable(
                f"a recorded witness is an instance for the receiver, and "
                f"its value {data!r} is no mapping of fields")
        try:
            return _escaping(lambda: cls(**data))
        except UnreadableWitness as exc:
            raise NotReplayable(
                f"a recorded witness is an instance for the receiver, and "
                f"{cls.__name__} refuses its fields: {exc}") from None
    if key.startswith(_LANGUAGE_KEY):
        from .languages import resolve_language
        name = key[len(_LANGUAGE_KEY):]
        try:
            language = _escaping(resolve_language, name)
        except UnreadableWitness as exc:
            raise NotReplayable(
                f"a recorded witness is a member of the language {name!r}, "
                f"which does not resolve: {exc}") from None
        from_plain = getattr(language, "from_plain", None)
        if not callable(from_plain):
            raise NotReplayable(
                f"a recorded witness is a member of the language {name!r}, "
                f"which builds no member from a plain form")
        try:
            return _escaping(from_plain, data)
        except UnreadableWitness as exc:
            raise NotReplayable(
                f"a recorded witness is a member of the language {name!r}, "
                f"which refuses its plain form: {exc}") from None
    from .runtime_types import adapter, installed
    found = adapter(key)
    if found is None:
        raise NotReplayable(
            f"a recorded witness names the adaptor {key!r}, which no "
            f"registry of mathema holds")
    if not installed(found):
        raise NotReplayable(
            f"a recorded witness names the adaptor {key!r}, whose library "
            f"is not installed")
    from .runtime_types._abstract import AbstractVec, abstract_of
    from dataclasses import replace
    data = _with_holes(data, entry.get("holes"),
                       getattr(found, "SPELLINGS", {}))
    if key == adapter_name:
        return data
    abstract = abstract_of(data)
    if abstract is None:
        raise NotReplayable(
            f"a recorded witness names the adaptor {key!r}, and its value "
            f"{data!r} is no vector, matrix or table")
    labels = entry.get("labels")
    if labels and isinstance(abstract, AbstractVec):
        abstract = replace(abstract, labels=tuple(labels))
    element = entry.get("element")
    if element and isinstance(abstract, AbstractVec) \
            and abstract.element is None:
        abstract = replace(abstract, element=element)
    try:
        return _escaping(found.realise, abstract, {})
    except UnreadableWitness as exc:
        raise NotReplayable(
            f"a recorded witness names the adaptor {key!r}, which refuses "
            f"its value: {exc}") from None


def _entry_value(entry):
    """The value one entry of a recorded value stands for."""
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
    if ENCODED in value or (len(value) == 1 and next(iter(value)) in _TAGS):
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
        elif kind in (set, frozenset):
            children = list(v)
            form = "tagged"
        elif kind is dict:
            children = [*v, *v.values()]
            if not _plain_keys(v):
                form = "tagged"
        else:
            if kind not in _LEAVES:
                raise _NotStated(_type_name(v))
            if kind is complex:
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


def _tagged(value):
    """An argument's tagged spelling. Bounded by `TAGGED_LEVELS`."""
    kind = type(value)
    if kind is list:
        return [_tagged(v) for v in value]
    if kind is tuple:
        return {"tuple": [_tagged(v) for v in value]}
    if kind in (set, frozenset):
        return {kind.__name__: [_tagged(v) for v in _ordered(value)]}
    if kind is complex:
        return {"complex": _complex_text(value)}
    if kind is dict:
        if _plain_keys(value):
            return {k: _tagged(v) for k, v in value.items()}
        return {"dict": [[_tagged(k), _tagged(v)]
                         for k, v in value.items()]}
    return value


def _children(value) -> list:
    if type(value) is dict:
        return [*value, *value.values()]
    if type(value) in (set, frozenset):
        return _ordered(value)
    return list(value)


def _node_rows(value) -> list:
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
        return child

    rows: list = []
    last_chain = None
    for at, v in enumerate(order):
        if type(v) is dict:
            row = {"dict": [[cell(k, at), cell(c, at)] for k, c in v.items()]}
        elif type(v) in (tuple, set, frozenset):
            row = {type(v).__name__: [cell(c, at) for c in _children(v)]}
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


def replayed_argument(entry, cls=None, adapter_name=None):
    """Intent:
        The argument an encoded record entry stands for; `cls` is the
        class the claim's parameter holds, for an entry of the adaptor
        `receiver`, and `adapter_name` the adapter that builds the
        parameter at each call (`_from_adaptor`).

    Raises:
        UnreadableWitness: the entry's kind is not one this version
            reads, the entry does not hold what its kind holds, or its
            adaptor key names nothing a registry holds.
    """
    kind = entry[ENCODED]
    if kind == "tagged":
        if "value" not in entry:
            raise UnreadableWitness(
                "a recorded witness of kind 'tagged' holds no value")
        return _untagged(entry["value"])
    if kind == "nodes":
        return _from_rows(entry.get("nodes"))
    if kind == "adaptor":
        return _from_adaptor(entry, cls, adapter_name)
    if kind == "opaque":
        raise UnreadableWitness(
            f"a recorded witness of the type {entry.get('type')!r} is not "
            f"replayable and has no value to read")
    raise UnreadableWitness(
        f"a recorded witness is of the kind {kind!r}, and this version of "
        f"mathema reads 'plain', 'tagged', 'nodes', 'adaptor' and 'opaque'")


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
        if len(v) == 1:
            ((tag, body),) = v.items()
            if tag == "complex":
                return complex_from(body)
            if tag in _BUILT_LATE:
                if not isinstance(body, list):
                    raise UnreadableWitness(
                        f"a recorded witness holds the {tag} {body!r}, which "
                        f"is no list")
                return Node(body, _late(_BUILT_LATE[tag]))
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


def _late(build):
    """A builder of `build` (a tuple, a set or a frozenset) from its
    parts, refusing parts it cannot hold."""
    def made(parts):
        try:
            return build(parts)
        except TypeError:
            raise UnreadableWitness(
                f"a recorded witness holds a {build.__name__} whose "
                f"elements cannot be held in one") from None
    return made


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
                f"of mathema reads list, tuple, set, frozenset and dict rows")
        total += count
        if total > ROW_LIMIT:
            raise UnreadableWitness(
                f"a recorded witness stands for more than {ROW_LIMIT} rows")
        if kind == "dict":
            _flat_pairs(held[kind])
        rows.extend([(kind, held[kind])] * count)
    return rows


_ROW_KINDS = frozenset({"list", "tuple", "dict", "set", "frozenset"})


def _from_rows(table):
    """Intent:
        The argument a node table stands for. Lists and dicts exist from
        the start and are filled last; tuples, sets and frozensets are
        built once the ones they hold are, so a loop running through a
        list or a dict reads back whole.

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
            raise UnreadableWitness(
                f"a recorded witness holds the cell {cell!r}, and this "
                f"version of mathema reads a reference or a complex number")
        return cell

    waiting: dict = {}
    held_by: dict = {}
    for at, (kind, body) in enumerate(rows):
        if kind not in _BUILT_LATE:
            continue
        inner = {t for t in (target(at, c) for c in body)
                 if t is not None and rows[t][0] in _BUILT_LATE}
        waiting[at] = len(inner)
        for t in inner:
            held_by.setdefault(t, []).append(at)
    ready = [at for at, n in waiting.items() if n == 0]
    done = 0
    while ready:
        at = ready.pop()
        built[at] = _late(_BUILT_LATE[rows[at][0]])(
            [read(at, c) for c in rows[at][1]])
        done += 1
        for holder in held_by.get(at, ()):
            waiting[holder] -= 1
            if waiting[holder] == 0:
                ready.append(holder)
    if done != len(waiting):
        raise UnreadableWitness(
            "a recorded witness holds a tuple or a set that holds only "
            "itself, which no value can be")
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
