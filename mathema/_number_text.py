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
