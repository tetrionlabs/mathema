# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Shared text-scanning primitives used by both the claim grammar's
sugar expanders and the domain parser. Stdlib-only leaf.
"""
from __future__ import annotations

import ast
import contextlib
import contextvars
import re
from typing import Callable

_QUOTES = "'\""
# a quoted literal's placeholder: an identifier, so every rewrite that
# runs while it stands in for the literal treats it as one opaque name
_STRING_MARK = "_mathema_str_{}_"
_STRING_MARK_RE = re.compile(r"_mathema_str_(\d+)_")


def _string_end(s: str, start: int) -> int:
    """Intent:
        The index just past the quoted literal opening at `s[start]`: the
        matching unescaped quote of the same kind, or the end of `s` when
        the literal is never closed.
    """
    quote = s[start]
    i = start + 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == quote:
            return i + 1
        i += 1
    return len(s)


def _opens_string(s: str, i: int) -> bool:
    """Intent:
        Whether the quote at `s[i]` opens a string literal. A single
        quote straight after a name, a closing paren or another quote is
        the prime of derivative notation (`f'(x)`, `f''(x)`), not a
        string.
    """
    if s[i] == "'" and i > 0 and (s[i - 1].isalnum() or s[i - 1] in "_')"):
        return False
    return s[i] in _QUOTES


def _raw_string_end(s: str, i: int) -> "int | None":
    """Intent:
        The index just past a raw literal whose `r` prefix is `s[i]`
        (`r'[a-z]+'`, `r"[a-z]+"`), or None when `s[i]` does not start
        one. The prefix must stand alone as a name.

    Notes:
        After a name a single quote is otherwise a derivative prime, so
        `r'(x)` is the derivative of a function named `r`. A single
        quoted raw string is read only when the quote is closed and
        what follows the closing quote is not a name or an opening
        bracket (as it is in `r'(x) + r'(y)`).
    """
    if s[i] not in "rR" or i + 1 >= len(s) or s[i + 1] not in _QUOTES:
        return None
    if i > 0 and (s[i - 1].isalnum() or s[i - 1] in "_'.)"):
        return None
    end = _string_end(s, i + 1)
    if s[i + 1] == '"':
        return end
    if end < i + 3 or s[end - 1] != "'" or (end == i + 3 and s[i + 2] == "\\"):
        return None
    if end < len(s) and (s[end].isalnum() or s[end] in "_('"):
        return None
    return end


def _literal_end(s: str, i: int) -> "int | None":
    """The index just past the quoted literal starting at `s[i]`, its
    raw prefix included, or None when no literal starts there."""
    if _opens_string(s, i):
        return _string_end(s, i)
    return _raw_string_end(s, i)


def mask_strings(s: str) -> tuple[str, list[str]]:
    """Intent:
        `s` with every quoted literal replaced by a numbered placeholder
        identifier, and the literals in placeholder order. Rewriting the
        masked text and then calling `unmask_strings` leaves the
        literals exactly as written: text inside quotes is data, and no
        grammar rewrite reaches it.
    """
    out: list[str] = []
    literals: list[str] = []
    i = 0
    while i < len(s):
        end = _literal_end(s, i)
        if end is not None:
            out.append(_STRING_MARK.format(len(literals)))
            literals.append(s[i:end])
            i = end
            continue
        out.append(s[i])
        i += 1
    return "".join(out), literals


def unmask_strings(s: str, literals: list[str]) -> str:
    """Intent:
        The inverse of `mask_strings`: every placeholder back to the
        literal it stands for.
    """
    if not literals:
        return s
    return _STRING_MARK_RE.sub(
        lambda m: literals[int(m.group(1))]
        if int(m.group(1)) < len(literals) else m.group(0), s)


def blank_strings(s: str) -> str:
    """Intent:
        `s` with every quoted literal emptied to `""`, for scanning claim
        syntax (names, bars, comment marks) without reading string values.
    """
    masked, literals = mask_strings(s)
    return unmask_strings(masked, ['""'] * len(literals))


def dunder_name(s: str) -> "str | None":
    """Intent:
        The first name in `s` that begins with two underscores
        (`__class__` in `().__class__`), or None. Claim text never
        reaches such a name: it leads from any object to the
        interpreter's internals. The text is first normalised as Python
        normalises an identifier (NFKC), so an underscore spelled with
        a lookalike character is an underscore. Where the text reads as
        a Python expression, every name, attribute and keyword of its
        tree is checked; any other text is checked outside its quoted
        literals. The grammar's own `__at__` marker, a bare name in the
        stored form of `d(...) @ {x = 1}`, is no such reach.
    """
    import unicodedata

    from ._math_vocab import _D_AT_SENTINEL
    text = unicodedata.normalize("NFKC", s or "")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            name = (node.id if isinstance(node, ast.Name)
                    else node.attr if isinstance(node, ast.Attribute)
                    else node.arg if isinstance(node, (ast.keyword, ast.arg))
                    else None)
            if name and name.startswith("__") and name != _D_AT_SENTINEL:
                return name
    for found in re.finditer(r"(?<![A-Za-z0-9_])__[A-Za-z0-9_]*",
                             blank_strings(text)):
        if found.group(0) != _D_AT_SENTINEL:
            return found.group(0)
    return None


def outside_strings(transform: Callable[[str], str], s: str) -> str:
    """Intent:
        `transform` applied to `s` with its quoted literals held out of
        reach, so a rewrite of claim syntax never edits a string value.
    """
    masked, literals = mask_strings(s)
    return unmask_strings(transform(masked), literals)


def sub_outside_strings(pattern, repl, s: str, count: int = 0) -> str:
    """Intent:
        `re.sub(pattern, repl, s)` that leaves quoted literals untouched.
    """
    return outside_strings(lambda t: re.sub(pattern, repl, t, count=count), s)


#: whether stored claim text is written with the literal quoting of
#: releases up to 0.6.6.1, for reading a record those releases wrote
_LEGACY_QUOTING: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "legacy_quoting", default=False)


@contextlib.contextmanager
def legacy_quoting():
    """Intent:
        Within the block, claim text is rendered with the literal
        quoting releases up to 0.6.6.1 wrote (`grammar._legacy_double_quoted`
        and a domain set member always in double quotes), so a record
        those releases wrote can be compared with the claim it records.
    """
    token = _LEGACY_QUOTING.set(True)
    try:
        yield
    finally:
        _LEGACY_QUOTING.reset(token)


def uses_legacy_quoting() -> bool:
    """Intent:
        Whether `legacy_quoting` is in force.
    """
    return _LEGACY_QUOTING.get()


#: whether stored claim text writes a `not` over a relation without its
#: parentheses, as releases up to 0.6.6.1 did, for reading a record
#: those releases wrote
_LEGACY_NOT_PARENTHESES: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "legacy_not_parentheses", default=False)


@contextlib.contextmanager
def legacy_not_parentheses():
    """Intent:
        Within the block, a `not` over a comparison or a boolean
        connective is rendered without its own parentheses, as releases
        up to 0.6.6.1 wrote it (`f(x) = not (a < x and x < b)`, text that
        does not read back), so a record those releases wrote can be
        compared with the claim it records.
    """
    token = _LEGACY_NOT_PARENTHESES.set(True)
    try:
        yield
    finally:
        _LEGACY_NOT_PARENTHESES.reset(token)


def uses_legacy_not_parentheses() -> bool:
    """Intent:
        Whether `legacy_not_parentheses` is in force.
    """
    return _LEGACY_NOT_PARENTHESES.get()


#: whether stored claim text fills in the default missing values where
#: the claim names one beside an interval or a named type, as releases up
#: to 0.6.6.2 did, for reading a record those releases wrote
_LEGACY_NAMED_FILLED: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "legacy_named_filled", default=False)


@contextlib.contextmanager
def legacy_named_filled():
    """Intent:
        Within the block, a domain that names a missing value beside an
        interval or a named type is rendered as releases up to 0.6.6.2
        wrote it, with the type clause and the default missing values
        filled in (`[0, 1] | {None}` as `[0.0, 1.0] : float|absent|missing`,
        the text of the plain interval), so a record those releases
        wrote can be compared with the claim it records.
    """
    token = _LEGACY_NAMED_FILLED.set(True)
    try:
        yield
    finally:
        _LEGACY_NAMED_FILLED.reset(token)


def uses_legacy_named_filled() -> bool:
    """Intent:
        Whether `legacy_named_filled` is in force.
    """
    return _LEGACY_NAMED_FILLED.get()


def uses_legacy_rendering() -> bool:
    """Intent:
        Whether any rendering of an earlier release is in force.
    """
    return (_LEGACY_QUOTING.get() or _LEGACY_NOT_PARENTHESES.get()
            or _LEGACY_NAMED_FILLED.get())


def string_literal(value: str) -> str:
    """Intent:
        The one spelling of a string value in stored claim text. A value
        holding no double quote is written in double quotes; a value
        holding one is written as Python writes it (`repr`: single
        quotes, a single quote inside escaped as `\\'`). Inside the
        quotes every other character is escaped exactly as `repr`
        escapes it (`\\\\`, `\\n`, `\\t`, `\\x00`, ...), and every printable
        character, unicode included, is written as itself.

    Notes:
        The spelling is a function of the value alone, so one value has
        one stored spelling however its literal was written.
    """
    shown = repr(value)
    return shown if '"' in value else f'"{shown[1:-1]}"'


def _requoted(literal: str) -> str:
    """Intent:
        One quoted literal as `string_literal` spells its value, or the
        literal as written when it is not a complete string literal.
    """
    try:
        value = ast.literal_eval(literal)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return literal
    return string_literal(value) if isinstance(value, str) else literal


def requote_literals(s: str) -> str:
    """Intent:
        `s` with each quoted literal (as `mask_strings` reads them, one
        literal at a time, escapes honoured) written in the spelling
        `string_literal` gives its value. The text outside the literals
        is unchanged, and the quotes of one literal never pair with the
        quotes of another.
    """
    masked, literals = mask_strings(s)
    if not literals:
        return s
    return unmask_strings(masked, [_requoted(lit) for lit in literals])


def _split_commas(s: str) -> list[str]:
    """Split on top-level commas only: a comma nested inside any
    bracket pair (`[]`, `()`, `{}`) or inside a quoted literal stays
    inside its part."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        end = _literal_end(s, i)
        if end is not None:
            cur.append(s[i:end])
            i = end
            continue
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return parts
