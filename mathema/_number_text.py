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
import math

#: the functions a number given as text may call
FUNCTIONS = frozenset({
    "sqrt", "cbrt", "root", "exp", "log", "ln", "sin", "cos", "tan", "cot",
    "sec", "csc", "asin", "acos", "atan", "atan2", "acot", "sinh", "cosh",
    "tanh", "asinh", "acosh", "atanh", "Abs", "sign", "floor", "ceiling",
    "gamma", "factorial", "LambertW", "CRootOf", "RootOf", "Rational",
    "Integer", "Float", "re", "im", "Max", "Min", "erf", "erfc"})

#: the largest power a number given as text may raise to, the product of
#: the exponents of powers taken of powers included, and the largest
#: argument of a factorial or of gamma: past them sympy may not finish
#: building the number
LARGEST_EXPONENT = 1000
LARGEST_FACTORIAL = 1000

_NODES = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Name,
          ast.Call, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
          ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd)

#: the named constants a size estimate reads, by their sympy names
_CONSTANTS = {"pi": math.pi, "E": math.e}

#: the functions a size estimate reads, each as its float function
_ESTIMATED = {
    "sqrt": math.sqrt, "cbrt": lambda v: math.copysign(abs(v) ** (1 / 3), v),
    "exp": math.exp, "log": math.log, "ln": math.log, "Abs": abs,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "floor": math.floor, "ceiling": math.ceil, "gamma": math.gamma,
    "factorial": lambda v: math.gamma(v + 1), "Integer": float, "Float": float,
    "Rational": lambda a, b=1.0: a / b}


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
            size = _estimate(node.right)
            if size is None or not math.isfinite(size) \
                    or abs(size) > LARGEST_EXPONENT:
                return (f"an exponent that is not a number of size at most "
                        f"{LARGEST_EXPONENT}")
        if isinstance(node, ast.Call) and node.func.id in ("factorial", "gamma"):
            size = _estimate(node.args[0]) if len(node.args) == 1 else None
            if size is None or not math.isfinite(size) \
                    or abs(size) > LARGEST_FACTORIAL:
                return (f"a {node.func.id} of more than {LARGEST_FACTORIAL}")
    if _power_weight(tree.body) > LARGEST_EXPONENT:
        return (f"powers of powers whose exponents multiply past "
                f"{LARGEST_EXPONENT}")
    return None


def _estimate(node) -> "float | None":
    """Intent:
        The float value of `node`, an infinity where it overflows a
        double, or None where it is not a number built from numbers,
        `pi`, `E`, the arithmetic operators and the functions of
        `_ESTIMATED`. Each step is one float operation, so the estimate
        is quick however large the number it estimates.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        try:
            return float(node.value)
        except OverflowError:
            return math.inf if node.value > 0 else -math.inf
    if isinstance(node, ast.Name):
        return _CONSTANTS.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _estimate(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.BinOp):
        left, right = _estimate(node.left), _estimate(node.right)
        if left is None or right is None:
            return None
        return _float_step(type(node.op), left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _ESTIMATED and not node.keywords:
        args = [_estimate(a) for a in node.args]
        if not args or any(a is None for a in args):
            return None
        if any(math.isinf(a) for a in args):
            return math.inf
        try:
            return float(_ESTIMATED[node.func.id](*args))
        except OverflowError:
            return math.inf
        except (ValueError, TypeError, ZeroDivisionError):
            return None
    return None


def _float_step(op, left: float, right: float) -> "float | None":
    """One arithmetic step of `_estimate`: an infinity where it
    overflows, None where it has no real value."""
    try:
        if op is ast.Add:
            return left + right
        if op is ast.Sub:
            return left - right
        if op is ast.Mult:
            return left * right
        if op is ast.Div:
            return left / right
        if op is ast.Mod:
            return math.fmod(left, right)
        if op is ast.FloorDiv:
            return math.floor(left / right)
        if op is ast.Pow:
            return math.pow(left, right)
    except OverflowError:
        return math.inf
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _power_weight(node) -> float:
    """Intent:
        The largest product of exponents along a chain of powers taken
        of powers in `node` (`(a**3)**4` weighs 12), read through the
        other operators and the functions between them; 1 for a number
        with no power. A power whose exponent has no estimate weighs as
        much as any.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        size = _estimate(node.right)
        if size is None or not math.isfinite(size):
            return math.inf
        return max(1.0, abs(size)) * _power_weight(node.left)
    children = [_power_weight(c) for c in ast.iter_child_nodes(node)]
    return max(children, default=1.0)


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
