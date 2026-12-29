# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The plain-data form a child process's answer travels in.

A child running a check (`_child_run`) answers in JSON: strings,
numbers, booleans, None, lists and objects with string keys only. A
value of another kind is written as an object tagged `"$"`: a tuple, a
set or frozenset, a dict whose keys are not all strings, a float that
is not finite, a `Decimal`, a `Fraction`, a complex number, a numpy
array or number, one of mathema's rows (`Probe`, `Concept`), a check's
`Record` (its rows, meta, dependencies, concepts and key; its facts and
symbolic form the checking process reads again itself), and any other
value as its type's name and the text its `repr` gave in the child
(`Shown`). The checking process reads the answer back (`built`) after
checking its shape and depth: it runs no code a project defines, and it
never unpickles.
"""
from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass

#: the longest text a value of a type the plain form does not hold keeps
SHOWN_CHARS = 2000


class Malformed(ValueError):
    """An answer not of the plain form, or nested deeper than it may be."""


@dataclass(frozen=True)
class Shown:
    """A value the child held, of a type the plain form does not hold:
    the name of its type and the text its `repr` gave in the child."""
    type_name: str
    text: str

    def __repr__(self) -> str:
        return self.text

    def __str__(self) -> str:
        return self.text


class ChildRaised(Exception):
    """An exception a check raised in a child process, of a class the
    checking process does not build: its class's name and its text."""


def _rows() -> dict:
    """mathema's row types the plain form holds, by tag."""
    from .concepts import Concept
    from .records import Probe
    return {"Probe": Probe, "Concept": Concept}


def plain(value, depth: int, limit: int):
    """Intent:
        `value` in the plain form, nested at most `limit` deep.

    Raises:
        Malformed: `value` is nested deeper than `limit`.
    """
    if depth > limit:
        raise Malformed(f"the result is nested more than {limit} deep")
    kind = type(value)
    inner = depth + 1
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        return value if math.isfinite(value) else {"$": "float",
                                                   "text": repr(value)}
    if kind is list:
        return [plain(v, inner, limit) for v in value]
    if kind is tuple:
        return {"$": "tuple", "items": [plain(v, inner, limit) for v in value]}
    if kind in (set, frozenset):
        return {"$": kind.__name__,
                "items": [plain(v, inner, limit) for v in value]}
    if kind is dict:
        if all(type(k) is str for k in value) and "$" not in value:
            return {k: plain(v, inner, limit) for k, v in value.items()}
        return {"$": "dict", "items": [[plain(k, inner, limit),
                                        plain(v, inner, limit)]
                                       for k, v in value.items()]}
    module = getattr(kind, "__module__", "")
    if module == "decimal" and kind.__name__ == "Decimal":
        return {"$": "decimal", "text": str(value)}
    if module == "fractions" and kind.__name__ == "Fraction":
        return {"$": "fraction", "text": str(value)}
    if kind is complex:
        return {"$": "complex", "real": plain(value.real, inner, limit),
                "imag": plain(value.imag, inner, limit)}
    if module == "numpy" and kind.__name__ == "ndarray" \
            and value.dtype.kind in "biuf":
        return {"$": "ndarray", "dtype": str(value.dtype),
                "items": plain(value.tolist(), inner, limit)}
    if module == "numpy" and getattr(value, "shape", None) == () \
            and getattr(getattr(value, "dtype", None), "kind", "") in "biuf":
        # a numpy number, read as the Python number it holds
        return plain(value.item(), depth, limit)
    rows = _rows()
    for tag, row in rows.items():
        if kind is row:
            return {"$": tag, "fields": {
                f.name: plain(getattr(value, f.name), inner, limit)
                for f in dataclasses.fields(row)}}
    from . import Record
    if kind is Record:
        return {"$": "record", "probes": plain(value.probes, inner, limit),
                "meta": plain(value.meta, inner, limit),
                "dependencies": plain(value.dependencies, inner, limit),
                "concepts": plain(value.concepts, inner, limit),
                "key": plain(value.key, inner, limit),
                "spec_path": plain(value.spec_path, inner, limit)}
    if kind is Shown:
        return {"$": "shown", "type": value.type_name, "text": value.text}
    return {"$": "shown", "type": _type_name(kind), "text": _repr_text(value)}


def _type_name(kind) -> str:
    return f"{getattr(kind, '__module__', '?')}." \
           f"{getattr(kind, '__qualname__', '?')}"


def _repr_text(value) -> str:
    try:
        text = repr(value)
    except Exception as exc:
        text = f"<a {_type_name(type(value))} whose repr raised " \
               f"{type(exc).__name__}>"
    if type(text) is not str:
        text = f"<a {_type_name(type(value))}>"
    return text[:SHOWN_CHARS]


def raised(exc: BaseException, limit: int) -> dict:
    """An exception in the plain form: its class's name, its arguments
    where they are plain, and its text."""
    try:
        args = plain(list(exc.args), 0, limit)
    except Exception:
        args = []
    try:
        text = str(exc)
    except Exception:
        text = ""
    return {"type": _type_name(type(exc)), "args": args,
            "text": text[:SHOWN_CHARS] if type(text) is str else ""}


def built(data, depth: int, limit: int):
    """Intent:
        The value the plain form `data` holds, read from it without
        running code a project defines.

    Raises:
        Malformed: `data` is not of the plain form, or is nested deeper
            than `limit`.
    """
    if depth > limit:
        raise Malformed(f"the result is nested more than {limit} deep")
    kind = type(data)
    inner = depth + 1
    if data is None or kind in (bool, int, float, str):
        return data
    if kind is list:
        return [built(v, inner, limit) for v in data]
    if kind is not dict:
        raise Malformed(f"a value of type {kind.__name__}")
    if "$" not in data:
        return {k: built(v, inner, limit) for k, v in data.items()}
    tag = data["$"]
    if tag == "float":
        text = _field(data, "text", str, {"text"})
        if text not in ("nan", "inf", "-inf"):
            raise Malformed("a float that is not one of nan, inf, -inf")
        return float(text)
    if tag in ("tuple", "set", "frozenset"):
        items = _field(data, "items", list, {"items"})
        made = [built(v, inner, limit) for v in items]
        try:
            return {"tuple": tuple, "set": set, "frozenset": frozenset}[tag](
                made)
        except TypeError as exc:
            raise Malformed(f"a {tag} that cannot hold its items") from exc
    if tag == "dict":
        out = {}
        for pair in _field(data, "items", list, {"items"}):
            if type(pair) is not list or len(pair) != 2:
                raise Malformed("a dict item that is not a pair")
            try:
                out[built(pair[0], inner, limit)] = built(pair[1], inner,
                                                          limit)
            except TypeError as exc:
                raise Malformed("a dict key that is not hashable") from exc
        return out
    if tag in ("decimal", "fraction"):
        text = _field(data, "text", str, {"text"})
        try:
            if tag == "decimal":
                from decimal import Decimal
                return Decimal(text)
            from fractions import Fraction
            return Fraction(text)
        except (ArithmeticError, ValueError) as exc:
            raise Malformed(f"a {tag} that does not read") from exc
    if tag == "complex":
        _keys(data, {"real", "imag"})
        real, imag = built(data["real"], inner, limit), built(
            data["imag"], inner, limit)
        if type(real) is not float or type(imag) is not float:
            raise Malformed("a complex number without float parts")
        return complex(real, imag)
    if tag == "ndarray":
        _keys(data, {"dtype", "items"})
        dtype = data["dtype"]
        if type(dtype) is not str or not dtype.isalnum():
            raise Malformed("an array with no readable dtype")
        items = built(data["items"], inner, limit)
        try:
            import numpy
            return numpy.array(items, dtype=dtype)
        except Exception as exc:
            raise Malformed("an array that does not read") from exc
    if tag == "shown":
        _keys(data, {"type", "text"})
        if type(data["type"]) is not str or type(data["text"]) is not str:
            raise Malformed("a shown value without its type and text")
        return Shown(data["type"], data["text"])
    rows = _rows()
    if tag in rows:
        fields = _field(data, "fields", dict, {"fields"})
        row = rows[tag]
        names = {f.name for f in dataclasses.fields(row)}
        if set(fields) != names:
            raise Malformed(f"a {tag} without its own fields")
        try:
            return row(**{k: built(v, inner, limit)
                          for k, v in fields.items()})
        except TypeError as exc:
            raise Malformed(f"a {tag} that does not build") from exc
    if tag == "record":
        _keys(data, {"probes", "meta", "dependencies", "concepts", "key",
                     "spec_path"})
        from . import Record
        parts = {k: built(v, inner, limit) for k, v in data.items()
                 if k != "$"}
        if type(parts["probes"]) is not list or type(parts["meta"]) is not dict:
            raise Malformed("a record without its rows and meta")
        return Record(facts=None, probes=parts["probes"],  # type: ignore[arg-type]
                      spec_path=parts["spec_path"],
                      dependencies=parts["dependencies"],
                      concepts=parts["concepts"], meta=parts["meta"],
                      key=parts["key"])
    raise Malformed(f"an unknown tag {str(tag)[:40]!r}")


def _keys(data: dict, names: set) -> None:
    if set(data) != names | {"$"}:
        raise Malformed(f"a {str(data.get('$'))[:40]} with other fields")


def _field(data: dict, name: str, kind, names: set):
    _keys(data, names)
    if type(data[name]) is not kind:
        raise Malformed(f"a {data['$']} whose {name} is not a {kind.__name__}")
    return data[name]


def built_exception(data, limit: int) -> BaseException:
    """Intent:
        The exception the plain form `data` (`raised`) names: an
        instance of its own class when that class is Python's or
        mathema's, else `ChildRaised` naming it.

    Raises:
        Malformed: `data` is not of the form `raised` gives.
    """
    if type(data) is not dict or set(data) != {"type", "args", "text"} \
            or type(data["type"]) is not str or type(data["text"]) is not str \
            or type(data["args"]) is not list:
        raise Malformed("an exception without its type, arguments and text")
    cls = _own_class(data["type"])
    if cls is not None and issubclass(cls, BaseException):
        try:
            return cls(*built(data["args"], 0, limit))
        except Exception:
            pass
    return ChildRaised(f"{data['type']}: {data['text']}")


def warning_class(name: str):
    """Intent:
        The warning class `name` names, when issuing it runs no code a
        project defines (Python's, mathema's, or a project class that
        defines none of how it is built or shown), else None.

    Raises:
        Malformed: `name` names a loaded class that is not a warning.
    """
    cls = _own_class(name) or _loaded_class(name)
    if cls is None:
        return None
    if not isinstance(cls, type) or not issubclass(cls, Warning):
        raise Malformed(f"a warning category {name[:60]} that is not a "
                        f"warning")
    for base in cls.__mro__:
        if _ours(getattr(base, "__module__", "")):
            continue
        if any(k in vars(base) for k in ("__init__", "__new__", "__str__",
                                         "__repr__", "__init_subclass__")):
            return None
    return cls


def _ours(module: str) -> bool:
    return module == "builtins" or module.split(".")[0] == "mathema"


def _own_class(name: str):
    """The class `name` names in Python's builtins or in mathema."""
    module, _, qualname = name.rpartition(".")
    if not _ours(module):
        return None
    return _loaded_class(name)


def _loaded_class(name: str):
    """The class `name` (`module.qualname`) names among loaded modules,
    read through their dictionaries, or None."""
    module, _, qualname = name.rpartition(".")
    found = sys.modules.get(module)
    if found is None or "<" in qualname:
        return None
    for part in qualname.split("."):
        space = vars(found) if not isinstance(found, type) else found.__dict__
        found = space.get(part)
        if found is None:
            return None
    return found if isinstance(found, type) else None
