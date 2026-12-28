# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The reading of a path to a raise when the claim's call passes a
    float that is not a real number (nan, inf, -inf) for a parameter the
    domain does not bind. Real algebra does not hold there:
    `y - y == 0` and `y * 0 == 0` are false at nan and at an infinity,
    and `abs(y) >= 0` is false at nan. Each test that reads such a
    parameter is settled by float semantics or left undecided:

    - a value computed from nan by `+`, `-`, `*`, unary `-` or `+`,
      `abs` or `math.fabs`, with every other operand a number, is nan;
    - an ordered comparison or `==` with nan is false, `!=` is true;
    - `is None` of the parameter is false, `is not None` true;
    - nan is truthy;
    - anything else that reads the parameter, and every test that reads
      an infinity, is undecided.

    A parameter that reads into a form this reading does not follow (a
    call of another function, a conditional expression, an `assert`, a
    loop, a comprehension, a nested function), or that the body
    reassigns, makes the whole reading decline (`refusal`).
"""
from __future__ import annotations

import ast
import contextvars
import math
from dataclasses import dataclass, field

from .._raise_reading import is_original_builtin, is_original_math

#: the value an expression has under float semantics: nan, or a number
#: that is not nan (an int or a float the domain or the call gives)
NAN = "nan"
NUMBER = "number"

_NAN_KEEPING = (ast.Add, ast.Sub, ast.Mult)
_ORDERED = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_UNFOLLOWED = (ast.IfExp, ast.Assert, ast.Lambda, ast.ListComp, ast.SetComp,
               ast.DictComp, ast.GeneratorExp, ast.FunctionDef, ast.AsyncFunctionDef,
               ast.ClassDef, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith,
               ast.Try, ast.Match, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)
_MAX_DEPTH = 32


def non_real_values(constants: dict, domain: dict) -> dict:
    """`{param: value}` for each call constant, of a parameter `domain`
    does not bind, that is a float and not finite."""
    return {p: v for p, v in (constants or {}).items()
            if p not in (domain or {}) and type(v) is float and not math.isfinite(v)}


#: the largest magnitude of a number read as one nan absorbs, far inside
#: the range of a float; an int past the range does not convert to a
#: float (`nan * 10**400` raises OverflowError)
_LARGEST = 1e300


def _finite_number(value) -> bool:
    """Whether `value` is an int or a float of magnitude at most
    `_LARGEST`. An int is compared with the float bound exactly, without
    converting it, so an int of any size is judged without overflow."""
    if type(value) is int:
        return -_LARGEST <= value <= _LARGEST
    return type(value) is float and -_LARGEST <= value <= _LARGEST


def _bounded_interval(bound) -> bool:
    """Whether `bound` is an interval `(lo, hi)` of finite numbers, so
    every value of it is a number nan absorbs."""
    return (isinstance(bound, tuple) and not isinstance(bound, frozenset)
            and len(bound) == 2 and all(_finite_number(end) for end in bound))


def _loaded_names(node: ast.AST) -> set:
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _target_names(target: ast.AST) -> set:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


def _tainted(tree: ast.AST, start: set) -> frozenset:
    """Every name whose value some assignment computes from a name of
    `start`, transitively."""
    tainted = set(start)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                value, targets = node.value, node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None:
                value, targets = node.value, [node.target]
            else:
                continue
            reads = _loaded_names(value)
            if isinstance(node, ast.AugAssign):
                reads |= _target_names(node.target)
            if reads & tainted:
                new = set().union(*(_target_names(t) for t in targets)) - tainted
                if new:
                    tainted |= new
                    changed = True
    return frozenset(tainted)


def _bound_names(node: ast.AST) -> list:
    """The names `node` binds or unbinds in the scope it runs in, other
    than by a plain store into a name: an import, a `def`, a `class`, an
    `except ... as`, a match capture, a `global` or `nonlocal`, and the
    parameters of a nested function or lambda."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [(a.asname or a.name).split(".", 1)[0] for a in node.names]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.ExceptHandler):
        return [node.name] if node.name else []
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        return [node.name] if node.name else []
    if isinstance(node, ast.MatchMapping):
        return [node.rest] if node.rest else []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    if isinstance(node, ast.arguments):
        return [a.arg for a in (*node.posonlyargs, *node.args, *node.kwonlyargs,
                                *(x for x in (node.vararg, node.kwarg) if x))]
    return []


def _assigned(tree: ast.FunctionDef) -> dict:
    """How many times each name is bound or deleted in the body of
    `tree`: once for each store into it or `del` of it, once for each
    other binding form (`_bound_names`). The function's own parameters
    and name are not counted."""
    counts: dict = {}
    for stmt in tree.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names = [node.id]
            else:
                names = _bound_names(node)
            for name in names:
                counts[name] = counts.get(name, 0) + 1
    return counts


def _definitions(tree: ast.FunctionDef, counts: dict) -> dict:
    """`{local: value}` for each local assigned once, by a plain
    `name = value` in the run of assignments that opens the body, so
    every test of the body reads it with that value."""
    found: dict = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if not isinstance(stmt, ast.Assign):
            break
        if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) \
                and counts.get(stmt.targets[0].id) == 1:
            found[stmt.targets[0].id] = stmt.value
    return found


@dataclass(frozen=True)
class FloatReading:
    """Intent:
        What reading a test under float semantics needs: `values`, the
        non-real float each parameter holds; `tainted`, every name whose
        value is computed from one of them; `definitions`, the opening
        assignments of single-assigned locals; `numbers`, the names that
        hold a number nan absorbs; `abs_names` and `math_names`, the
        names that are the built-in `abs` and the `math` module, each the
        original (`is_original_builtin`, `is_original_math`).
    """
    values: dict
    tainted: frozenset
    definitions: dict = field(default_factory=dict)
    numbers: frozenset = frozenset()
    abs_names: frozenset = frozenset()
    math_names: frozenset = frozenset()

    def reads(self, node: ast.AST) -> bool:
        return bool(_loaded_names(node) & self.tainted)

    def value(self, node: ast.AST, depth: int = 0) -> "str | None":
        """NAN, NUMBER or None (not settled) for `node` under float
        semantics."""
        if depth > _MAX_DEPTH:
            return None
        if isinstance(node, ast.Name):
            if node.id in self.values:
                return NAN if math.isnan(self.values[node.id]) else None
            if node.id in self.tainted:
                defined = self.definitions.get(node.id)
                return None if defined is None else self.value(defined, depth + 1)
            return NUMBER if node.id in self.numbers else None
        if isinstance(node, ast.Constant):
            return NUMBER if type(node.value) is not bool and _finite_number(node.value) \
                else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.value(node.operand, depth + 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, _NAN_KEEPING):
            sides = (self.value(node.left, depth + 1), self.value(node.right, depth + 1))
            return NAN if None not in sides and NAN in sides else None
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords \
                and self._keeps_nan(node.func):
            return NAN if self.value(node.args[0], depth + 1) == NAN else None
        return None

    def _keeps_nan(self, func: ast.AST) -> bool:
        if isinstance(func, ast.Name):
            return func.id in self.abs_names
        return (isinstance(func, ast.Attribute) and func.attr == "fabs"
                and isinstance(func.value, ast.Name) and func.value.id in self.math_names)

    def _pair(self, left: ast.AST, op: ast.AST, right: ast.AST) -> "bool | None":
        if isinstance(op, (ast.Is, ast.IsNot)):
            for side, other in ((left, right), (right, left)):
                if isinstance(other, ast.Constant) and other.value is None \
                        and isinstance(side, ast.Name) and side.id in self.values:
                    return isinstance(op, ast.IsNot)
            return None
        if not isinstance(op, _ORDERED):
            return None
        sides = (self.value(left), self.value(right))
        if None in sides or NAN not in sides:
            return None
        return isinstance(op, ast.NotEq)

    def truth(self, test: ast.AST, decide_pair) -> "bool | None":
        """Whether the leaf test `test` (not an `and`, `or` or `not`) is
        true under float semantics; `decide_pair` decides a pair of a
        chained comparison that reads no tainted name."""
        if isinstance(test, ast.Compare):
            results = []
            left = test.left
            for op, right in zip(test.ops, test.comparators):
                pair = ast.Compare(left=left, ops=[op], comparators=[right])
                result = (self._pair(left, op, right) if self.reads(pair)
                          else decide_pair(ast.fix_missing_locations(
                              ast.copy_location(pair, test))))
                if result is False:
                    return False
                results.append(result)
                left = right
            return True if all(r is True for r in results) else None
        return True if self.value(test) == NAN else None


def _uses_outside_the_reading(tree: ast.FunctionDef, reading: FloatReading) -> "str | None":
    """The source of the first place `tree` reads a tainted name in a
    form `FloatReading` does not follow, None when there is none. The
    arguments of a `raise` are the raise reading's own to judge."""
    def visit(node: ast.AST) -> "str | None":
        if isinstance(node, ast.Raise):
            return None
        if isinstance(node, _UNFOLLOWED) and reading.reads(node):
            return ast.unparse(node).split("\n", 1)[0]
        if isinstance(node, ast.Call) and not (
                len(node.args) == 1 and not node.keywords
                and reading._keeps_nan(node.func)) and reading.reads(node):
            return ast.unparse(node)
        for child in ast.iter_child_nodes(node):
            found = visit(child)
            if found is not None:
                return found
        return None
    for stmt in tree.body:
        found = visit(stmt)
        if found is not None:
            return found
    return None


def float_reading(fn, tree: "ast.FunctionDef | None", params: list, constants: dict,
                  domain: dict) -> "FloatReading | str | None":
    """Intent:
        The float reading of `fn`'s body for the call constants
        `constants` over `domain`: None when no constant is a non-real
        float, the reason the reading declines (a string) when the body
        reassigns such a parameter or reads it in a form the reading
        does not follow, the `FloatReading` otherwise.
    """
    values = {p: v for p, v in non_real_values(constants, domain).items() if p in params}
    if not values:
        return None
    try:
        return _reading(fn, tree, params, constants, domain, values)
    except Exception as error:  # the reading declines rather than fails the claim
        return (f"the call passes a value that is not a real number, and the float "  # :draft
                f"reading of the body did not finish ({type(error).__name__})")


def _reading(fn, tree, params: list, constants: dict, domain: dict,
             values: dict) -> "FloatReading | str":
    """`float_reading` for the non-real floats `values` of `constants`."""
    shown = ", ".join(f"{p} = {v!r}" for p, v in values.items())
    if tree is None:
        return f"the call passes {shown}, and the function's source is not read"  # :draft
    counts = _assigned(tree)
    moved = sorted(p for p in values if counts.get(p))
    if moved:
        return (f"the call passes {shown}, and the body assigns "  # :draft
                f"{', '.join(moved)}")
    tainted = _tainted(tree, set(values))
    scope = getattr(fn, "__globals__", None) or {}
    code = getattr(fn, "__code__", None)
    local = set(params) | set(counts) | set(
        () if code is None else (*code.co_varnames, *code.co_cellvars, *code.co_freevars))
    held = getattr(fn, "__builtins__", None)
    built = vars(held) if isinstance(held, type(math)) else (held or {})
    found_abs = scope["abs"] if "abs" in scope else built.get("abs")
    abs_names = frozenset({"abs"} if "abs" not in local
                          and is_original_builtin(found_abs, "abs") else ())
    math_names = frozenset(n for n, v in scope.items() if v is math and n not in local
                           and is_original_math(vars(math).get("fabs"), "fabs"))
    numbers = frozenset(
        [p for p in params if p not in values and not counts.get(p)
         and (_bounded_interval(domain.get(p))
              or (p not in domain and type(constants.get(p)) in (int, float)
                  and _finite_number(constants.get(p))))])
    reading = FloatReading(values=values, tainted=tainted,
                           definitions=_definitions(tree, counts), numbers=numbers,
                           abs_names=abs_names, math_names=math_names)
    unfollowed = _uses_outside_the_reading(tree, reading)
    if unfollowed is not None:
        return (f"the call passes {shown}, which is not a real number, and "  # :draft
                f"`{unfollowed}` reads it in a form the float reading does not follow")
    return reading


#: the float reading the branch tests of the function being pruned are
#: settled under, None outside a raise reading at a non-real float
CURRENT: "contextvars.ContextVar[FloatReading | None]" = contextvars.ContextVar(
    "mathema_float_reading", default=None)
