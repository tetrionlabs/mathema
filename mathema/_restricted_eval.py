# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An expression evaluated over its syntax tree, in place of `eval`.

Only the node types listed here are evaluated: literals, names, the
arithmetic, comparison and boolean operators, calls, subscripts and
slices, attribute reads, conditional expressions, and tuple, list, set
and dict displays. A name is read from the environment given and from
nowhere else, so no builtin is in reach. A call names a function of the
environment by its bare name; a method of a value is never called. An
attribute whose name begins with an underscore, or that leads to a
frame, code object or a frame's namespace, is never read. Any other node
raises `Refused`, a `ValueError`.
"""
from __future__ import annotations

import ast
import operator
import weakref
from typing import Any, Callable

#: the trees of the code objects `register_tree` was given, kept while
#: each code object lives
_TREES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.MatMult: operator.matmul, ast.LShift: operator.lshift,
           ast.RShift: operator.rshift, ast.BitOr: operator.or_,
           ast.BitAnd: operator.and_, ast.BitXor: operator.xor}
_UNARY: dict[type, Callable[[Any], Any]] = {ast.USub: operator.neg, ast.UAdd: operator.pos,
          ast.Not: operator.not_, ast.Invert: operator.invert}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Is: operator.is_, ast.IsNot: operator.is_not,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
#: attributes that reach an interpreter frame, code or namespace
_UNREAD = frozenset({"gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame",
                     "ag_code", "tb_frame", "tb_next", "f_back", "f_globals",
                     "f_locals", "f_builtins", "f_code", "func_globals",
                     "mro", "format", "format_map"})


class Refused(ValueError):
    """A node or attribute the restricted evaluation does not read."""


def register_tree(code, tree) -> None:
    """Record the tree `code` was compiled from, for `evaluate`."""
    _TREES[code] = tree


def evaluate(expression, env: dict):
    """Intent:
        The value of `expression` (source text, a tree, or a code object
        `register_tree` recorded) with its names read from `env` alone.

    Raises:
        Refused: a node or attribute outside the allowed set, or a code
            object with no recorded tree.
        NameError: a name `env` does not hold.
        Exception: whatever the operations themselves raise.
    """
    if isinstance(expression, str):
        expression = ast.parse(expression, mode="eval")
    elif not isinstance(expression, ast.AST):
        tree = _TREES.get(expression)
        if tree is None:
            raise Refused("no expression tree is recorded for this code")
        expression = tree
    if isinstance(expression, ast.Expression):
        expression = expression.body
    return _value(expression, env)


def _value(node, env: dict):
    kind = type(node)
    if kind is ast.Constant:
        return node.value
    if kind is ast.Name:
        if node.id not in env:
            raise NameError(f"name {node.id!r} is not defined")
        return env[node.id]
    if kind is ast.BinOp and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_value(node.left, env), _value(node.right, env))
    if kind is ast.UnaryOp and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_value(node.operand, env))
    if kind is ast.BoolOp:
        result = None
        for operand in node.values:
            result = _value(operand, env)
            if (not result) if isinstance(node.op, ast.And) else result:
                return result
        return result
    if kind is ast.Compare and all(type(op) in _COMPARE for op in node.ops):
        left = _value(node.left, env)
        for op, right_node in zip(node.ops, node.comparators):
            right = _value(right_node, env)
            if not _COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if kind is ast.IfExp:
        return _value(node.body if _value(node.test, env) else node.orelse, env)
    if kind is ast.Attribute:
        if node.attr.startswith("_") or node.attr in _UNREAD:
            raise Refused(f"the attribute {node.attr!r} is not read")
        return getattr(_value(node.value, env), node.attr)
    if kind is ast.Subscript:
        return _value(node.value, env)[_value(node.slice, env)]
    if kind is ast.Slice:
        return slice(*(None if part is None else _value(part, env)
                       for part in (node.lower, node.upper, node.step)))
    if kind in (ast.Tuple, ast.List, ast.Set):
        items = []
        for item in node.elts:
            if isinstance(item, ast.Starred):
                items.extend(_value(item.value, env))
            else:
                items.append(_value(item, env))
        return {ast.Tuple: tuple, ast.List: list, ast.Set: set}[kind](items)
    if kind is ast.Dict:
        out: dict = {}
        for key, item in zip(node.keys, node.values):
            if key is None:
                out.update(_value(item, env))
            else:
                out[_value(key, env)] = _value(item, env)
        return out
    if kind is ast.Call:
        if not isinstance(node.func, ast.Name):
            raise Refused("only a function named in the environment is called")
        func = _value(node.func, env)
        args: list = []
        for item in node.args:
            if isinstance(item, ast.Starred):
                args.extend(_value(item.value, env))
            else:
                args.append(_value(item, env))
        kwargs: dict = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                kwargs.update(_value(keyword.value, env))
            else:
                kwargs[keyword.arg] = _value(keyword.value, env)
        return func(*args, **kwargs)
    raise Refused(f"{kind.__name__} is not evaluated")
