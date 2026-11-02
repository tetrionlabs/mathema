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

`mathema.counterexample_types` names the vocabulary the entries are read
in: `py/1`, also the reading of a record that names none.
"""
from __future__ import annotations

from ._walk import Node, rebuild

__all__ = ["ARGS_FIELD", "ENCODED", "TAGGED_LEVELS", "TYPES_FIELD",
           "UnreadableWitness", "VOCABULARY", "recorded_args",
           "replayed_argument", "require_known_vocabulary", "witness_fields",
           "witness_meta"]

ARGS_FIELD = "mathema.counterexample_args"
TYPES_FIELD = "mathema.counterexample_types"
#: the key marking an argument's entry as encoded
ENCODED = "mathema.encoded"
#: the type vocabulary this version writes and reads
VOCABULARY = "py/1"
#: the deepest nesting written as plain or tagged
TAGGED_LEVELS = 16
#: the single keys a tagged mapping is read by
_TAGS = frozenset({"tuple", "complex", "dict"})


class UnreadableWitness(ValueError):
    """A recorded witness in a form or vocabulary this version cannot
    read."""


def witness_meta(args) -> dict:
    """Intent:
        The record fields of a falsifying argument tuple: each argument's
        entry and the vocabulary they are read in.
    """
    return {ARGS_FIELD: recorded_args(args), TYPES_FIELD: VOCABULARY}


def witness_fields(meta: dict) -> dict:
    """Intent:
        The witness fields a record's `meta` holds, to carry them to
        another row together; nothing when it holds no witness.
    """
    if not meta.get(ARGS_FIELD):
        return {}
    return {k: meta[k] for k in (ARGS_FIELD, TYPES_FIELD) if k in meta}


def recorded_args(args) -> list:
    """Intent:
        Each argument of a falsifying call as its record entry.
    """
    return [_recorded(v) for v in args]


def _recorded(value):
    form = _form_of(value)
    if form == "plain":
        return _copied(value)
    if form == "tagged":
        return {ENCODED: "tagged", "value": _tagged(value)}
    return {ENCODED: "nodes", "nodes": _node_rows(value)}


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
    if isinstance(value, str):
        # a reader takes a whole argument that reads as complex for one
        return "tagged" if _is_complex_text(value) else "plain"
    form = "plain"
    seen: set = set()
    stack = [(value, 1)]
    while stack:
        v, level = stack.pop()
        if isinstance(v, (list, tuple)):
            children = v
        elif isinstance(v, dict):
            children = [*v, *v.values()]
            if not _plain_keys(v):
                form = "tagged"
        else:
            if isinstance(v, complex):
                form = "tagged"
            continue
        if isinstance(v, tuple):
            form = "tagged"
            if not v:
                continue
        if id(v) in seen or level > TAGGED_LEVELS:
            return "nodes"
        seen.add(id(v))
        stack.extend((c, level + 1) for c in children)
    return form


def _copied(value):
    """A plain argument, its lists and dicts copied. Bounded by
    `TAGGED_LEVELS`."""
    if isinstance(value, list):
        return [_copied(v) for v in value]
    if isinstance(value, dict):
        return {k: _copied(v) for k, v in value.items()}
    return value


def _tagged(value):
    """An argument's tagged spelling. Bounded by `TAGGED_LEVELS`."""
    if isinstance(value, list):
        return [_tagged(v) for v in value]
    if isinstance(value, tuple):
        return {"tuple": [_tagged(v) for v in value]}
    if isinstance(value, complex):
        return {"complex": _complex_text(value)}
    if isinstance(value, dict):
        if _plain_keys(value):
            return {k: _tagged(v) for k, v in value.items()}
        return {"dict": [[_tagged(k), _tagged(v)] for k, v in value.items()]}
    return value


def _children(value) -> list:
    return [*value, *value.values()] if isinstance(value, dict) else list(value)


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
        elif isinstance(v, (list, tuple, dict)) and id(v) not in seen:
            seen.add(id(v))
            stack.append((v, True))
            stack.extend((c, False) for c in reversed(_children(v)))
    index = {id(v): at for at, v in enumerate(order)}

    def cell(child, at: int):
        if isinstance(child, (list, tuple, dict)):
            return {"at": index[id(child)] - at}
        if isinstance(child, complex):
            return {"complex": _complex_text(child)}
        return child

    rows: list = []
    last_chain = None
    for at, v in enumerate(order):
        if isinstance(v, dict):
            row = {"dict": [[cell(k, at), cell(c, at)] for k, c in v.items()]}
        elif isinstance(v, tuple):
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
    if isinstance(value, dict):
        ((key, child),) = value.items()
        if type(key) is not str:
            return None
        kind = ("dict", key)
    else:
        (child,) = value
        kind = ("tuple",) if isinstance(value, tuple) else ("list",)
    if not isinstance(child, (list, tuple, dict)) \
            or index[id(child)] != at - 1:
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
    raise UnreadableWitness(
        f"a recorded witness is of the kind {kind!r}, and this version of "
        f"mathema reads 'tagged' and 'nodes'")


def _complex_from(text):
    try:
        return complex(text)
    except (TypeError, ValueError):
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


def _untagged(value):
    def step(v):
        if isinstance(v, list):
            return Node(v, list)
        if not isinstance(v, dict):
            return v
        if len(v) == 1:
            ((tag, body),) = v.items()
            if tag == "complex":
                return _complex_from(body)
            if tag == "tuple" and isinstance(body, list):
                return Node(body, tuple)
            if tag == "dict" and isinstance(body, list):
                return Node([x for pair in body for x in pair],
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
                return _complex_from(cell["complex"])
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
