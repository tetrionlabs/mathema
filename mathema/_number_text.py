# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A number given as text (`3/10`, `sqrt(5)/2 - 1/2`, `pi/2`), read as
a number and nothing else.

The text is read as a Python expression and must be arithmetic only:
numbers, the arithmetic operators, names, and calls of the named
mathematical functions below by their bare names. Only then is it
handed to `sympy.sympify`, which builds the number.
"""
from __future__ import annotations

import ast

#: the functions a number given as text may call
FUNCTIONS = frozenset({
    "sqrt", "cbrt", "root", "exp", "log", "ln", "sin", "cos", "tan", "cot",
    "sec", "csc", "asin", "acos", "atan", "atan2", "acot", "sinh", "cosh",
    "tanh", "asinh", "acosh", "atanh", "Abs", "sign", "floor", "ceiling",
    "gamma", "factorial", "LambertW", "CRootOf", "RootOf", "Rational",
    "Integer", "Float", "re", "im", "Max", "Min", "erf", "erfc"})

#: the largest exponent, and the largest factorial argument, a number
#: given as text may write: past them sympy may not finish building it
LARGEST_EXPONENT = 1000
LARGEST_FACTORIAL = 1000

_NODES = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Name,
          ast.Call, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
          ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd)


def number_text_problem(text) -> "str | None":
    """Why `text` is not a number given as text, or None when it is."""
    if not isinstance(text, str):
        return None
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return "it does not read as an expression"
    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            return f"{type(node).__name__} is not arithmetic"
        if isinstance(node, ast.Constant) and (
                isinstance(node.value, bool)
                or not isinstance(node.value, (int, float))):
            return "a constant that is not a number"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return f"the name {node.id!r}"
        if isinstance(node, ast.Call) and (
                not isinstance(node.func, ast.Name)
                or node.func.id not in FUNCTIONS or node.keywords):
            return "a call of a function that is not a named mathematical one"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            size = _small_constant(node.right)
            if size is None or abs(size) > LARGEST_EXPONENT:
                return (f"an exponent that is not a number of size at most "
                        f"{LARGEST_EXPONENT}")
        if isinstance(node, ast.Call) and node.func.id == "factorial":
            size = _small_constant(node.args[0]) if len(node.args) == 1 else None
            if size is None or abs(size) > LARGEST_FACTORIAL:
                return (f"a factorial of more than {LARGEST_FACTORIAL}")
    return None


def _small_constant(node) -> "float | None":
    """The value of `node` when it is numbers joined by `+`, `-`, `*`
    and `/` alone (`1/3`, `-2`), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _small_constant(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _small_constant(node.left), _small_constant(node.right)
        if left is None or right is None:
            return None
        try:
            return {ast.Add: left + right, ast.Sub: left - right,
                    ast.Mult: left * right}.get(type(node.op)) \
                if not isinstance(node.op, ast.Div) else left / right
        except (ZeroDivisionError, OverflowError):
            return None
    return None


def read_number(text):
    """Intent:
        The sympy number `text` writes (`3/10` is the rational 3/10),
        or `text` passed to sympy as it is when it is not text.

    Raises:
        ValueError: `text` is not a number given as text
            (`number_text_problem`).
    """
    import sympy
    problem = number_text_problem(text)
    if problem is not None:
        raise ValueError(f"{text!r} is not read as a number: {problem}")
    return sympy.sympify(text)
