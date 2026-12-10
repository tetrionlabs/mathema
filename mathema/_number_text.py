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
from typing import Callable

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
#: an integer power may reach as far as a double's own range, binary
#: digits counted (`2**-1074`, the least double)
LARGEST_POWER_BITS = 1100
#: the largest argument a function may be given, by its estimate
LARGEST_ARGUMENT = 1e15
#: the largest degree of a polynomial whose root is taken
LARGEST_DEGREE = 50

_NODES = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Name,
          ast.Call, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
          ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd)

#: the named constants a size estimate reads, by their sympy names
_CONSTANTS = {"pi": math.pi, "E": math.e}

#: the functions a size estimate reads, each as its float function
_ESTIMATED: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt, "cbrt": lambda v: math.copysign(abs(v) ** (1 / 3), v),
    "exp": math.exp, "log": math.log, "ln": math.log, "Abs": abs,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "floor": math.floor, "ceiling": math.ceil, "gamma": math.gamma,
    "factorial": lambda v: math.gamma(v + 1), "Integer": float, "Float": float,
    "Rational": lambda a, b=1.0: a / b, "asin": math.asin,
    "root": lambda a, n: math.copysign(abs(a) ** (1 / n), a), "erf": math.erf,
    "Max": max, "cot": lambda v: 1 / math.tan(v), "erfc": math.erfc,
    "atan2": math.atan2}

#: the functions an argument with no estimate may grow through
_GROWING = frozenset({"exp", "sec", "csc", "cot", "tan", "gamma",
                      "factorial", "sinh", "cosh"})

#: the functions whose arguments are not numbers to estimate
_UNESTIMATED_ARGUMENTS = frozenset({"CRootOf", "RootOf", "Rational"})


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
            if size is None or not math.isfinite(size) or (
                    abs(size) > LARGEST_EXPONENT
                    and not _within_a_double(node.left, size)):
                return (f"an exponent that is not a number of size at most "
                        f"{LARGEST_EXPONENT}")
            if _holds_a_power(node.left) and _power_weight(node) > LARGEST_EXPONENT:
                return (f"powers of powers whose exponents multiply past "
                        f"{LARGEST_EXPONENT}")
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            divisor = _estimate(node.right)
            if divisor is None or divisor == 0 or not math.isfinite(divisor):
                return "a division by a number whose size cannot be bounded"
        if isinstance(node, ast.Call) and node.func.id in ("Float", "Integer") \
                and len(node.args) != 1:
            return f"{node.func.id} given more than its one number"
        if isinstance(node, ast.Call) and node.func.id in ("CRootOf", "RootOf") \
                and (not node.args
                     or _degree(node.args[0]) > LARGEST_DEGREE):
            return f"a root of a polynomial of degree past {LARGEST_DEGREE}"
        if isinstance(node, ast.Call) \
                and node.func.id not in _UNESTIMATED_ARGUMENTS:
            for arg in node.args:
                size = _estimate(arg)
                if size is not None and (not math.isfinite(size)
                                         or abs(size) > LARGEST_ARGUMENT):
                    return (f"an argument of {node.func.id} past "
                            f"{LARGEST_ARGUMENT:g}")
                if size is None and _may_grow(arg):
                    return (f"an argument of {node.func.id} whose size "
                            f"cannot be bounded")
        if isinstance(node, ast.Call) and node.func.id in ("factorial", "gamma"):
            size = _estimate(node.args[0]) if len(node.args) == 1 else None
            if size is None or not math.isfinite(size) \
                    or abs(size) > LARGEST_FACTORIAL:
                return (f"a {node.func.id} of more than {LARGEST_FACTORIAL}")
    return None


def _degree(node) -> float:
    """The degree a polynomial written in `node` has once expanded: a
    product adds the degrees of its factors, a power multiplies its
    base's by the exponent, a sum takes the largest; a name is of degree
    one, a number of degree none. An exponent with no estimate is of
    any degree."""
    if isinstance(node, ast.Name):
        return 1.0
    if isinstance(node, ast.UnaryOp):
        return _degree(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            size = _estimate(node.right)
            if size is None or not math.isfinite(size):
                return math.inf
            return _degree(node.left) * abs(size)
        left, right = _degree(node.left), _degree(node.right)
        if isinstance(node.op, ast.Mult):
            return left + right
        return max(left, right)
    if isinstance(node, ast.Call):
        return max((_degree(a) for a in node.args), default=0.0)
    return 0.0


def _may_grow(node) -> bool:
    """Whether `node` takes a power or calls a function that can grow
    without bound (`exp`, a reciprocal trigonometric function, ...)."""
    return any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
               or isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id in _GROWING for n in ast.walk(node))


def _within_a_double(base, exponent: float) -> bool:
    """Whether `base**exponent`, an integer power of a number, has a size
    a double's own range reaches (`LARGEST_POWER_BITS` binary digits)."""
    value = _estimate(base)
    if value is None or not math.isfinite(value) or value == 0 \
            or exponent != int(exponent):
        return False
    return abs(exponent) * max(1.0, abs(math.log2(abs(value)))) \
        <= LARGEST_POWER_BITS


def _holds_a_power(node) -> bool:
    """Whether a power is taken anywhere inside `node`."""
    return any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
               for n in ast.walk(node))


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
