# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Reading pytest assertions as claims, from the test source alone.

A test file is parsed with `ast` and never imported. Each assertion in a
test function is an event, numbered in source order; an event of a
supported shape becomes a pending claim (the sentence about `f`, and the
dotted name the test calls), and every other event a refusal with its
reason. The pending claims are then resolved: the dotted name to the
function's key, by importing the code under test (never the test module),
and the sentence checked by `conjecture.claim`, which is the oracle that
it parses.

Supported shapes:

- `assert f(lits) == lit` and `!=`, either side, as a ground claim;
- `assert f(lits) == pytest.approx(lit)` as `abs(f(lits) - lit) <= t`,
  `t` the absolute allowance pytest computes at that expected value;
- `<`, `<=`, `>`, `>=` against a literal, and a chain of them running one
  way (`0 <= f(x) <= 1`);
- `with pytest.raises(E): f(lits)` and `pytest.raises(E, f, *lits)` as
  `raises(f(lits), E)`, with or without `match=`;
- a name the test binds once, at the top of its body, to such a call
  or to a literal (`p = 1.0; r = f(p)`, then `assert r == 2`);
- each literal `pytest.mark.parametrize` row, its values put in place of
  the argument names.

Sentences are written call-first (`f(x) > 0` for `0 < f(x)`) and chains
ascending, so an assertion and its mirror are one claim.
"""
from __future__ import annotations

import ast
import builtins
import copy
import importlib.util
import os
import sys
from dataclasses import dataclass, field, replace
from decimal import Decimal

from .claims_from_tests import InferredClaim, Reading, Refusal

_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "site-packages", "venv"})
_RELATIONS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
_FLIPPED = {"==": "==", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}
_NOT_READ_YET = {ast.Is: "is", ast.IsNot: "is not",
                 ast.In: "in", ast.NotIn: "not in"}
_STATEMENT_WIDTH = 80
_APPROX_REL = Decimal("1e-6")
_APPROX_ABS = Decimal("1e-12")


class _NotRead(Exception):
    """An event that cannot be read; the message is the refusal reason."""


class _RowNotRead(Exception):
    """A parametrize row whose value cannot stand in a claim."""


@dataclass(frozen=True)
class _Pending:
    """One event read as a sentence, before its function is resolved.

    `law` is the sentence, or for a raises claim the call alone;
    `callee` is the dotted name the test calls, and `exc` the dotted
    name of the exception a raises claim names (None for any other).
    """

    nodeid: str
    line: int
    test: str
    k: int
    row: int | None
    callee: str
    law: str
    exc: str | None = None
    after: tuple = ()


@dataclass
class _Module:
    """What a test module binds at its top level."""

    imports: dict = field(default_factory=dict)
    defined: set = field(default_factory=set)
    package: str | None = None


def read(paths, root: str = ".") -> Reading:
    """Intent:
        Read every test file under `paths` (each a file, or a folder
        whose `test_*.py` and `*_test.py` files are read) as claims and
        refusals, files in path order and events in source order.
    """
    root = os.path.abspath(root)
    pendings: list = []
    refusals: list = []
    for full in _test_files(paths, root):
        rel = _relative(full, root)
        with open(full, encoding="utf-8") as fh:
            source = fh.read()
        got_pending, got_refused = read_source(source, rel, _package_of(full))
        pendings += got_pending
        refusals += got_refused
    return _assemble(pendings, refusals, root)


def _test_files(paths, root: str) -> list:
    """Intent:
        The test files named by `paths`, relative paths taken from
        `root`: a file as given, a folder walked for `test_*.py` and
        `*_test.py`, skipping hidden and environment folders; sorted by
        path, once each.
    """
    found: set = set()
    for p in paths:
        full = os.path.abspath(os.path.join(root, os.fspath(p)))
        if os.path.isfile(full):
            found.add(full)
            continue
        for here, dirs, files in os.walk(full):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in _SKIPPED_DIRS]
            for name in files:
                if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
                    found.add(os.path.join(here, name))
    return sorted(found, key=lambda f: _relative(f, root))


def _relative(full: str, root: str) -> str:
    """The path of `full` from `root`, with forward slashes."""
    return os.path.relpath(full, root).replace(os.sep, "/")


def _package_of(full: str) -> str | None:
    """Intent:
        The dotted package a test file sits in (its folders with
        `__init__.py`), for its relative imports; None outside a package.
    """
    parts: list = []
    d = os.path.dirname(full)
    while os.path.isfile(os.path.join(d, "__init__.py")):
        parts.insert(0, os.path.basename(d))
        d = os.path.dirname(d)
    return ".".join(parts) or None


def read_source(source: str, rel: str, package: str | None) -> tuple[list, list]:
    """Intent:
        The pending claims and refusals one test file's source gives:
        `rel` is its path as named in node ids, and `package` its
        dotted package for relative imports.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [], [Refusal(rel, e.lineno or 1, f"the file does not parse: {e.msg}")]
    _attach_sources(tree, source)
    module = _Module(imports=_module_imports(tree.body, package), package=package)
    module.defined = {s.name for s in tree.body
                      if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    marks = _module_marks(tree.body, module.imports)
    pendings: list = []
    refusals: list = []
    for test, nodeid, cls in _tests(tree, rel):
        class_reason = None
        if cls is not None:
            class_reason = _decorator_reason(cls.decorator_list, module.imports, on_class=True)
        p, r = _read_test(test, nodeid, module, marks + [class_reason])
        pendings += p
        refusals += r
    return pendings, refusals


def _tests(tree: ast.Module, rel: str):
    """Intent:
        Each test function pytest collects by default: a module-level
        `test*` function, and a `test*` method of a module-level `Test*`
        class without `__init__`; with its node id and class.
    """
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test"):
            yield stmt, f"{rel}::{stmt.name}", None
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            if any(isinstance(s, ast.FunctionDef) and s.name == "__init__" for s in stmt.body):
                continue
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test"):
                    yield sub, f"{rel}::{stmt.name}::{sub.name}", stmt


def _module_imports(body: list, package: str | None) -> dict:
    """Intent:
        Each name an import statement in `body` binds, mapped to the
        dotted name it stands for (`from a.b import c as d` binds `d` to
        `a.b.c`); relative imports resolved against `package`.
    """
    names: dict = {}
    for stmt in body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    top = alias.name.split(".")[0]
                    names[top] = top
        elif isinstance(stmt, ast.ImportFrom):
            base = stmt.module or ""
            if stmt.level:
                if package is None:
                    continue
                parts = package.split(".")
                if stmt.level - 1 > len(parts) - 1:
                    continue
                parts = parts[:len(parts) - (stmt.level - 1)]
                base = ".".join(parts + ([base] if base else []))
            for alias in stmt.names:
                if alias.name != "*":
                    names[alias.asname or alias.name] = f"{base}.{alias.name}"
    return names


def _dotted(node: ast.AST, imports: dict) -> str | None:
    """Intent:
        The dotted name an attribute chain on an imported name stands
        for (`np.testing.assert_allclose` with `import numpy as np` is
        `numpy.testing.assert_allclose`), or None.
    """
    parts: list = []
    while isinstance(node, ast.Attribute):
        parts.insert(0, node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id in imports:
        return ".".join([imports[node.id]] + parts)
    return None


def _chain_text(node: ast.AST) -> str:
    """The source spelling of a name or attribute chain."""
    return ast.unparse(node)


def _mark_name(dec: ast.AST, imports: dict) -> str | None:
    """The `x` of a `pytest.mark.x` decorator or mark, or None."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    dotted = _dotted(target, imports)
    if dotted and dotted.startswith("pytest.mark."):
        return dotted[len("pytest.mark."):]
    return None


def _module_marks(body: list, imports: dict) -> list:
    """Intent:
        The refusal reason a module-level `pytestmark` gives every test
        in the module, as a one-element list (None when it gives none).
    """
    for stmt in body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "pytestmark"):
            value = stmt.value
            marks = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
            return [_decorator_reason(marks, imports, on_class=True)]
    return [None]


def _decorator_reason(decorators: list, imports: dict, *, on_class: bool = False) -> str | None:
    """Intent:
        The reason a test's (or its class's or module's) decorators keep
        its assertions from being read, or None: hypothesis `@given`, an
        xfail or skip mark, `usefixtures`, and, on a class or module, a
        parametrize mark.
    """
    for dec in decorators:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if _dotted(target, imports) in ("hypothesis.given",):
            return "hypothesis @given strategies are not read yet"
        mark = _mark_name(dec, imports)
        if mark in ("xfail", "skip", "skipif"):
            return f"the test is marked {mark}"
        if mark == "usefixtures":
            names = ", ".join(a.value for a in getattr(dec, "args", [])
                              if isinstance(a, ast.Constant) and isinstance(a.value, str))
            return f"the test uses fixtures ({names}); test-backed claims are not read yet"
        if mark == "parametrize" and on_class:
            return "parametrize on a class or module is not read yet"
    return None


def _parametrize(test: ast.FunctionDef, imports: dict) -> tuple:
    """Intent:
        The test's literal parametrize rows: `(names, rows, reason)`,
        `names` the argument names, `rows` a list of
        `(line, {name: node} | None, row_reason)`, and `reason` the
        refusal for the whole test, or None. A test without parametrize
        has one row with no names.

    Notes:
        A row is any `ast` node; whether its values are literals is
        decided where a value is used.
    """
    decs = [d for d in test.decorator_list if _mark_name(d, imports) == "parametrize"]
    if not decs:
        return [], [(test.lineno, {}, None)], None
    if len(decs) > 1:
        return [], [], "stacked parametrize decorators are not read yet"
    dec = decs[0]
    if not isinstance(dec, ast.Call) or len(dec.args) < 2:
        return [], [], "the parametrize arguments are not literal"
    for kw in dec.keywords:
        if kw.arg == "indirect":
            return [], [], "parametrize with indirect= passes the rows through fixtures"
    first, values = dec.args[0], dec.args[1]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        names = [n.strip() for n in first.value.split(",") if n.strip()]
    elif isinstance(first, (ast.List, ast.Tuple)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in first.elts):
        names = [e.value for e in first.elts]
    else:
        return [], [], "the parametrize argument names are not literal"
    if not isinstance(values, (ast.List, ast.Tuple)):
        return names, [], "the parametrize rows are not a literal list"
    whole_row = isinstance(first, ast.Constant) and len(names) == 1
    rows = []
    for row in values.elts:
        reason = None
        items: list | None = None
        if isinstance(row, ast.Call) and _dotted(row.func, imports) == "pytest.param":
            if any(kw.arg == "marks" for kw in row.keywords):
                reason = "the row carries marks"
            items = list(row.args)
        elif whole_row:
            items = [row]
        elif isinstance(row, (ast.List, ast.Tuple)):
            items = list(row.elts)
        if reason is None and (items is None or len(items) != len(names)):
            reason = "the row is not a literal tuple of the argument names' values"
        mapping = dict(zip(names, items)) if reason is None and items is not None else None
        rows.append((row.lineno, mapping, reason))
    return names, rows, None


def _is_literal(node: ast.AST) -> bool:
    """Whether an expression is a Python literal."""
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _local_names(test: ast.FunctionDef) -> set:
    """The names a test binds in its own body (assignments, loops, `as`)."""
    names = set()
    for node in ast.walk(test):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _events(body: list, imports: dict, block: str | None = None):
    """Intent:
        The assertion events in a test body in source order, each as
        `(stmt, enclosing_block)`: an `assert`, a `with pytest.raises`,
        a `pytest.raises(...)` call, and a call to an assertion helper
        (`assert_allclose`, `self.assertEqual`). `enclosing_block` names
        the outermost compound statement the event sits in, or is None.
    """
    for stmt in body:
        if isinstance(stmt, ast.Assert):
            yield stmt, block
        elif isinstance(stmt, ast.With) and _raises_item(stmt, imports) is not None:
            yield stmt, block
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and (
                _dotted(stmt.value.func, imports) == "pytest.raises"
                or _callee_leaf(stmt.value.func).startswith("assert")):
            yield stmt, block
        else:
            kind = _BLOCK_WORDS.get(type(stmt))
            if kind is None:
                continue
            for part in ("body", "orelse", "finalbody"):
                yield from _events(getattr(stmt, part, []) or [], imports, block or kind)
            for handler in getattr(stmt, "handlers", []) or []:
                yield from _events(handler.body, imports, block or kind)


_BLOCK_WORDS = {ast.For: "for", ast.AsyncFor: "for", ast.While: "while", ast.If: "if",
                ast.With: "with", ast.AsyncWith: "with", ast.Try: "try"}


def _callee_leaf(func: ast.AST) -> str:
    """The last name of a called name or attribute chain, or ''."""
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _raises_item(stmt: ast.With, imports: dict) -> ast.Call | None:
    """The `pytest.raises(...)` call a `with` statement enters, or None."""
    for item in stmt.items:
        ctx = item.context_expr
        if isinstance(ctx, ast.Call) and _dotted(ctx.func, imports) == "pytest.raises":
            return ctx
    return None


def _effect_statements(body: list, imports: dict) -> list:
    """Intent:
        The statements of a test body, at any depth, that may change the
        state the code under test reads, as `(line, text)` in source
        order: a call made for its effect or an attribute or item written.
        An assertion helper, a `pytest.raises` block, `print` and
        `pytest.importorskip` are not counted, and neither is a name bound
        to a call.
    """
    found: list = []
    for stmt in body:
        if isinstance(stmt, ast.With) and _raises_item(stmt, imports) is not None:
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            func = stmt.value.func
            if (_dotted(func, imports) not in ("pytest.raises", "pytest.importorskip")
                    and not _callee_leaf(func).startswith("assert")
                    and _chain_text(func) != "print"):
                found.append((stmt.lineno, _short_statement(stmt)))
            continue
        if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in targets):
                found.append((stmt.lineno, _short_statement(stmt)))
            continue
        for part in ("body", "orelse", "finalbody"):
            found += _effect_statements(getattr(stmt, part, []) or [], imports)
        for handler in getattr(stmt, "handlers", []) or []:
            found += _effect_statements(handler.body, imports)
    return sorted(found, key=lambda item: item[0])


class _Abbreviate(ast.NodeTransformer):
    """Writes a dict, list or set display as `{...}` or `[...]`."""

    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        return ast.Name(id="{...}")

    def visit_Set(self, node: ast.Set) -> ast.AST:
        return ast.Name(id="{...}")

    def visit_List(self, node: ast.List) -> ast.AST:
        return ast.Name(id="[...]") if isinstance(node.ctx, ast.Load) else node


def _short_statement(stmt: ast.stmt) -> str:
    """Intent:
        A statement on one short line, the values in its containers left
        out, for naming it beside a claim.
    """
    text = ast.unparse(_Abbreviate().visit(copy.deepcopy(stmt)))
    return text if len(text) <= _STATEMENT_WIDTH else text[:_STATEMENT_WIDTH - 3] + "..."


def _test_reason(test, module: _Module, marks: list, row_names: list, imports: dict) -> str | None:
    """Intent:
        The reason none of a test's assertions can be read, or None, in
        this order: an async test, its decorators, its class's or
        module's marks, and fixtures it takes as arguments.
    """
    if isinstance(test, ast.AsyncFunctionDef):
        return "an async test is not read"
    reason = _decorator_reason(test.decorator_list, imports)
    if reason is not None:
        return reason
    for mark in marks:
        if mark is not None:
            return mark
    params = [a.arg for a in test.args.posonlyargs + test.args.args + test.args.kwonlyargs]
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    fixtures = [p for p in params if p not in row_names]
    if fixtures:
        return f"the test takes fixtures ({', '.join(fixtures)}); test-backed claims are not read yet"
    return None


def _read_test(test, nodeid: str, module: _Module, marks: list) -> tuple[list, list]:
    """Intent:
        The pending claims and refusals of one test function: one per
        assertion event, or per event and parametrize row.
    """
    imports = dict(module.imports)
    imports.update(_module_imports(list(ast.walk(test)), module.package))
    local = _local_names(test)
    names, rows, row_reason = _parametrize(test, imports)
    events = list(_events(test.body, imports))
    reason = row_reason or _test_reason(test, module, marks, names, imports)
    testfunc = test.name[len("test_"):] if test.name.startswith("test_") else test.name
    effects = _effect_statements(test.body, imports)
    bound = _bindings(test, names)
    literals = {name: b for name, b in bound.items()
                if isinstance(b, tuple) and not isinstance(b[1], ast.Call)}
    ctx = _Context(imports, module.defined, local - set(names), bound)
    pendings: list = []
    refusals: list = []
    for k, (stmt, block) in enumerate(events, start=1):
        line = stmt.lineno
        why = reason
        if why is None and block is not None:
            why = f"the assertion is inside a {block} block"
        if why is not None:
            refusals.append(Refusal(nodeid, line, why))
            continue
        many = bool(names)
        earlier = {name: value for name, (at, value) in literals.items() if at < line}
        for j, (row_line, mapping, row_why) in enumerate(rows, start=1):
            prefix = f"parametrize row {j} (line {row_line}): " if many else ""
            if row_why is not None:
                refusals.append(Refusal(nodeid, line, prefix + row_why))
                continue
            try:
                callee, law, exc = _read_event(stmt, replace(ctx, line=line), {**earlier, **(mapping or {})})
            except _RowNotRead as e:
                refusals.append(Refusal(nodeid, line, prefix + str(e)))
                continue
            except _NotRead as e:
                refusals.append(Refusal(nodeid, line, str(e)))
                break
            pendings.append(_Pending(nodeid, line, testfunc, k, j if many else None,
                                     callee, law, exc,
                                     tuple(text for at, text in effects if at < line)))
    return pendings, refusals


@dataclass(frozen=True)
class _Context:
    """The names a test sees: imports, the module's own definitions,
    the names its body binds, what `_bindings` makes of them, and the
    line of the assertion being read."""

    imports: dict
    defined: set
    local: set
    bound: dict
    line: int = 0


def _read_event(stmt: ast.stmt, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `(callee, law, exc)` for one assertion event with the row's
        values in place.

    Raises:
        _NotRead: the event's shape is not read, for every row.
        _RowNotRead: this row's values cannot stand in the claim.
    """
    if isinstance(stmt, ast.Assert):
        return _read_assert(stmt.test, ctx, row)
    if isinstance(stmt, ast.With):
        call = _raises_item(stmt, ctx.imports)
        assert call is not None
        exc = _raises_exception(call, ctx)
        if len(stmt.body) != 1:
            raise _NotRead("pytest.raises around more than one statement")
        inner = stmt.body[0]
        if isinstance(inner, ast.Expr):
            value = inner.value
        elif isinstance(inner, ast.Assign):
            value = inner.value
        else:
            raise _NotRead("the statement pytest.raises wraps is not a call")
        if not isinstance(value, ast.Call):
            raise _NotRead("the statement pytest.raises wraps is not a call")
        callee, text = _call_text(value, ctx, row)
        return callee, text, exc
    assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
    call = stmt.value
    if _dotted(call.func, ctx.imports) != "pytest.raises":
        raise _NotRead(f"`{_chain_text(call.func)}` is an assertion helper; "
                       f"only assert statements are read")
    exc = _raises_exception(call, ctx)
    if len(call.args) < 2:
        raise _NotRead("pytest.raises with no function to call")
    fake = ast.Call(func=call.args[1], args=call.args[2:],
                    keywords=[kw for kw in call.keywords if kw.arg != "match"])
    ast.copy_location(fake, call)
    callee, text = _call_text(fake, ctx, row)
    return callee, text, exc


def _raises_exception(call: ast.Call, ctx: _Context) -> str:
    """Intent:
        The dotted name of the one exception type a `pytest.raises`
        call names (a builtin by its bare name). A `match=` pattern on
        the message is not part of the claim, which states the type.

    Raises:
        _NotRead: a tuple of types, or a type the test module defines
            or does not import.
    """
    exc = call.args[0] if call.args else next(
        (kw.value for kw in call.keywords if kw.arg == "expected_exception"), None)
    if exc is None:
        raise _NotRead("pytest.raises with no exception type")
    if isinstance(exc, (ast.Tuple, ast.List)):
        raise _NotRead("pytest.raises with more than one exception type")
    dotted = _dotted(exc, ctx.imports)
    if dotted is not None:
        return dotted
    if isinstance(exc, ast.Name):
        if exc.id in ctx.defined:
            raise _NotRead(f"`{exc.id}` is defined in the test module")
        found = getattr(builtins, exc.id, None)
        if isinstance(found, type) and issubclass(found, BaseException):
            return exc.id
    raise _NotRead(f"the exception `{_chain_text(exc)}` is not imported by the test module")


def _read_assert(test: ast.expr, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `(callee, law, None)` for an `assert` of a comparison between a
        call to the function and literals: one relation (or
        `pytest.approx` of one literal), or a chain running one way. A
        name the test bound once to a call stands for that call. The
        sentence is written call-first, and a descending chain
        ascending, so an assertion and its mirror read as one sentence.
    """
    if not isinstance(test, ast.Compare):
        raise _NotRead("the assertion is not a comparison")
    for op in test.ops:
        if type(op) in _NOT_READ_YET:
            raise _NotRead(f"`{_NOT_READ_YET[type(op)]}` is not read yet")
    parts = [test.left, *test.comparators]
    relations = [_RELATIONS[type(op)] for op in test.ops]
    if any(_is_approx(p, ctx) for p in parts):
        return _read_approx(parts, relations, ctx, row)
    if len(parts) > 2:
        return _read_chain(parts, relations, ctx, row)
    sides = [_unbind(p, ctx) for p in parts]
    calls = [i for i, (node, _name) in enumerate(sides) if _has_call(node)]
    if len(calls) == 2:
        raise _NotRead("both sides call a function")
    if not calls:
        for node, _name in sides:
            if isinstance(node, ast.Name) and node.id in ctx.local:
                raise _NotRead(f"the asserted value is `{node.id}`, a name the test binds")
        raise _NotRead("neither side calls a function")
    i = calls[0]
    callee, text = _bound_call_text(sides[i], ctx, row)
    expected = _literal(sides[1 - i][0], ctx, row, "the expected value")
    relation = relations[0] if i == 0 else _FLIPPED[relations[0]]
    return callee, f"{text} {relation} {expected}", None


def _read_approx(parts: list, relations: list, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `(callee, law, None)` for `f(lits) == pytest.approx(e, ...)`,
        either side, written `abs(f(lits) - e) <= t` with `t` pytest's
        own allowance at `e`.
    """
    if len(parts) > 2:
        raise _NotRead("a chain with pytest.approx is not read")
    if relations[0] != "==":
        raise _NotRead(f"pytest.approx with `{relations[0]}` is not read")
    left, right = parts
    approx_left, approx_right = _is_approx(left, ctx), _is_approx(right, ctx)
    if approx_left and approx_right:
        raise _NotRead("both sides are pytest.approx")
    call, approx = (right, left) if approx_left else (left, right)
    callee, text = _bound_call_text(_unbind(call, ctx), ctx, row)
    expected, tol = _approx_terms(approx, ctx, row)
    sub = f"({expected})" if expected.startswith("-") else expected
    return callee, f"abs({text} - {sub}) <= {tol}", None


def _read_chain(parts: list, relations: list, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `(callee, law, None)` for a chain of orderings with one call and
        literals elsewhere (`0 <= f(x) <= 1`), written ascending.
    """
    if any(r in ("==", "!=") for r in relations):
        raise _NotRead("a chain with `==` or `!=` is not read")
    ascending = all(r in ("<", "<=") for r in relations)
    if not ascending and not all(r in (">", ">=") for r in relations):
        raise _NotRead("a chain that changes direction is not read")
    sides = [_unbind(p, ctx) for p in parts]
    calls = [i for i, (node, _name) in enumerate(sides) if _has_call(node)]
    if len(calls) > 1:
        raise _NotRead("a chain with more than one call is not read")
    if not calls:
        raise _NotRead("neither side calls a function")
    callee, text = _bound_call_text(sides[calls[0]], ctx, row)
    texts = [text if i == calls[0] else _literal(node, ctx, row, "the bound")
             for i, (node, _name) in enumerate(sides)]
    if not ascending:
        texts.reverse()
        relations = [_FLIPPED[r] for r in reversed(relations)]
    law = texts[0] + "".join(f" {r} {t}" for r, t in zip(relations, texts[1:]))
    return callee, law, None


def _unbind(node: ast.expr, ctx: _Context) -> tuple:
    """Intent:
        `(node, name)`: a name the test bound once, at the top of its
        body and before this assertion, to a call is replaced by that
        call (`name` says which); anything else is returned as it is.

    Raises:
        _NotRead: the name is bound more than once, inside a block, or
            after the assertion.
    """
    if not isinstance(node, ast.Name) or node.id not in ctx.bound:
        return node, None
    binding = ctx.bound[node.id]
    if isinstance(binding, str):
        raise _NotRead(binding)
    line, value = binding
    if line >= ctx.line:
        raise _NotRead(f"`{node.id}` is used before the test binds it")
    if not isinstance(value, ast.Call):
        return node, None
    return value, node.id


def _bound_call_text(side: tuple, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `_call_text` for a call side given as `_unbind` returns it,
        naming the bound name when the call came from one and cannot be
        read.
    """
    call, name = side
    try:
        _require_call_side(call, ctx)
        assert isinstance(call, ast.Call)
        return _call_text(call, ctx, row)
    except _NotRead as e:
        if name is None:
            raise
        raise _NotRead(f"`{name}` is bound to a call that is not read: {e}") from None


def _bindings(test, row_names: list) -> dict:
    """Intent:
        For each name the test's body binds (not a parametrize name):
        `(line, value)` when it is bound exactly once, by a plain
        `name = call(...)` or `name = literal` statement at the top of
        the body; a refusal reason when it is bound more than once or
        inside a block. Names bound once to anything else are left out.
    """
    stores: dict = {}
    for stmt in test.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                stores.setdefault(node.id, []).append(stmt)
    bound: dict = {}
    for name, stmts in stores.items():
        if name in row_names:
            continue
        if len(stmts) > 1:
            bound[name] = f"`{name}` is bound more than once in the test"
            continue
        stmt = stmts[0]
        plain = (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                 and isinstance(stmt.targets[0], ast.Name))
        if plain:
            if isinstance(stmt.value, ast.Call) or _is_literal(stmt.value):
                bound[name] = (stmt.lineno, stmt.value)
            continue
        kind = _BLOCK_WORDS.get(type(stmt))
        if kind is not None:
            article = "an" if kind[0] in "aeiou" else "a"
            bound[name] = f"`{name}` is bound inside {article} {kind} block"
    return bound


def _has_call(node: ast.AST) -> bool:
    """Whether an expression contains a call."""
    return any(isinstance(n, ast.Call) for n in ast.walk(node))


def _require_call_side(call: ast.expr, ctx: _Context) -> None:
    """Intent:
        Refuse a call side that is an expression around the call
        (`len(f(x))`, `math.floor(f(x))`, `f(x)[0]`, `f(x) + 1`) rather
        than the call, and a call whose arguments call a function.
    """
    if not isinstance(call, ast.Call):
        raise _NotRead("the asserted value is an expression around the call")
    inner = [a for a in [*call.args, *(kw.value for kw in call.keywords)] if _has_call(a)]
    if not inner:
        return
    if isinstance(call.func, ast.Name) and call.func.id not in ctx.imports:
        raise _NotRead("the asserted value is an expression around the call")
    dotted = _dotted(call.func, ctx.imports)
    if dotted is not None and dotted.split(".")[0] in sys.stdlib_module_names:
        raise _NotRead("the asserted value is an expression around the call")
    raise _NotRead(f"argument `{ast.unparse(inner[0])}` calls a function")


def _is_approx(node: ast.AST, ctx: _Context) -> bool:
    """Whether `node` is a `pytest.approx(...)` call."""
    return isinstance(node, ast.Call) and _dotted(node.func, ctx.imports) == "pytest.approx"


def _approx_terms(approx: ast.Call, ctx: _Context, row: dict) -> tuple:
    """Intent:
        The expected value's text and pytest's absolute allowance at it
        for `pytest.approx(expected, rel=, abs=)`, pytest's own rule:
        `abs` alone allows `abs`; otherwise the larger of `rel *
        |expected|` (rel 1e-6 when not given) and `abs` (1e-12 when not
        given). At a literal expected value that is one number.

    Raises:
        _NotRead: any other argument, or an expected value that is not
            one real number.
    """
    if len(approx.args) != 1:
        raise _NotRead("pytest.approx with other than one expected value")
    kws = {kw.arg: kw.value for kw in approx.keywords}
    if set(kws) - {"rel", "abs"}:
        raise _NotRead(f"pytest.approx with {', '.join(sorted(k for k in kws if k not in ('rel', 'abs')))}= "
                       f"is not read")
    expected_text = _literal(approx.args[0], ctx, row, "the expected value")
    expected = _real(approx.args[0], row)
    if expected is None:
        raise _NotRead("pytest.approx of a value that is not one real number is not read yet")
    allowance = _APPROX_ABS
    if "abs" in kws:
        given = _real(kws["abs"], row)
        if given is None or given < 0:
            raise _NotRead("pytest.approx with an abs= that is not a non-negative literal")
        if "rel" not in kws:
            return expected_text, _literal(kws["abs"], ctx, row, "abs=")
        allowance = given
    rel = _APPROX_REL
    if "rel" in kws:
        given = _real(kws["rel"], row)
        if given is None or given < 0:
            raise _NotRead("pytest.approx with a rel= that is not a non-negative literal")
        rel = given
    return expected_text, _decimal_text(max(rel * abs(expected), allowance))


def _real(node: ast.AST, row: dict) -> Decimal | None:
    """Intent:
        The exact decimal a real-number literal (or the row value a name
        stands for) is written as, or None.
    """
    if isinstance(node, ast.Name) and node.id in row:
        return _real(row[node.id], {})
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = Decimal(repr(node.value)) if isinstance(node.value, float) else Decimal(node.value)
        if not value.is_finite():
            return None
        return sign * value
    return None


def _decimal_text(value: Decimal) -> str:
    """Intent:
        A short spelling of a non-negative decimal: scientific
        (`1.4142135e-6`) below 1e-4, plain otherwise.
    """
    value = value.normalize()
    if value == 0:
        return "0"
    if value.adjusted() < -4:
        digits = "".join(str(d) for d in value.as_tuple().digits)
        mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        return f"{mantissa}e{value.adjusted()}"
    return format(value, "f")


def _call_text(call: ast.Call, ctx: _Context, row: dict) -> tuple:
    """Intent:
        `(callee, text)`: the dotted name of the function a call names
        and the call written with `f` and literal arguments.

    Raises:
        _NotRead: the callee is not an imported function, or an
            argument is starred or not a literal.
    """
    callee = _callee(call.func, ctx)
    parts = []
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            raise _NotRead("a starred argument is not read")
        parts.append(_literal(arg, ctx, row, "argument"))
    for kw in call.keywords:
        if kw.arg is None:
            raise _NotRead("a starred argument is not read")
        parts.append(f"{kw.arg}={_literal(kw.value, ctx, row, 'argument')}")
    return callee, f"f({', '.join(parts)})"


def _callee(func: ast.AST, ctx: _Context) -> str:
    """Intent:
        The dotted name a called name or attribute chain stands for.

    Raises:
        _NotRead: the name is defined in the test module, bound in the
            test, a builtin, or not imported; or the chain starts from
            a value the test builds.
    """
    dotted = _dotted(func, ctx.imports)
    if dotted is not None:
        return dotted
    base = func
    while isinstance(base, ast.Attribute):
        base = base.value
    text = _chain_text(func)
    if not isinstance(base, ast.Name):
        raise _NotRead(f"`{text}` is a method of a value the test builds")
    if base.id in ctx.defined:
        raise _NotRead(f"`{base.id}` is defined in the test module")
    if base.id in ctx.local:
        raise _NotRead(f"`{text}` is called on `{base.id}`, a name the test binds")
    if func is base and hasattr(builtins, base.id):
        raise _NotRead(f"`{base.id}` is a builtin, not a function of the project")
    raise _NotRead(f"`{base.id}` is not imported by the test module")


def _literal(node: ast.AST, ctx: _Context, row: dict, what: str) -> str:
    """Intent:
        The text of a literal argument or expected value, `row`'s values
        put in place of its names (a parametrize row's names, and the
        names the test bound once to a literal before the assertion):
        the source as written when it is one line and nothing was put in
        place.

    Raises:
        _NotRead: a name the row does not bind, or a value that is not
            a literal.
        _RowNotRead: a row value that is not a literal.
    """
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    for name in used:
        if name in row:
            try:
                ast.literal_eval(row[name])
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                raise _RowNotRead(f"`{ast.unparse(row[name])}` is not a literal") from None
            continue
        binding = ctx.bound.get(name)
        if isinstance(binding, str):
            raise _NotRead(binding)
        if binding is not None and binding[0] >= ctx.line:
            raise _NotRead(f"`{name}` is used before the test binds it")
        if name in ctx.local:
            raise _NotRead(f"{what} `{name}` is a name the test binds")
    text = ast.unparse(node)
    if not used & set(row):
        try:
            ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            raise _NotRead(f"{what} `{text}` is not a literal") from None
        return _written(node)
    if isinstance(node, ast.Name):
        return _written(row[node.id])
    substituted = _Substitute(row).visit(_copy(node))
    try:
        ast.literal_eval(substituted)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise _NotRead(f"{what} `{text}` is not a literal") from None
    return ast.unparse(substituted)


def _copy(node: ast.AST) -> ast.AST:
    """A deep copy of an expression node."""
    return ast.parse(ast.unparse(node), mode="eval").body


class _Substitute(ast.NodeTransformer):
    """Puts each parametrize row value in place of its name."""

    def __init__(self, row: dict):
        self.row = row

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return self.row.get(node.id, node)


def _written(node: ast.AST) -> str:
    """Intent:
        A literal as its source spells it (`1e-3`, not `0.001`), kept
        on one line; the unparsed form when the source is not at hand
        or spans lines.
    """
    text = getattr(node, "_mathema_source", None)
    return ast.unparse(node) if text is None else text


def _attach_sources(tree: ast.AST, source: str) -> None:
    """Intent:
        Record each one-line expression's own source spelling on it, so
        a literal is rendered as the test wrote it.

    Notes:
        `ast` column offsets count UTF-8 bytes, so the slice is taken
        from the encoded line.
    """
    lines = source.encode("utf-8").splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.expr) or node.lineno != node.end_lineno:
            continue
        if node.end_col_offset is None or node.lineno > len(lines):
            continue
        raw = lines[node.lineno - 1][node.col_offset:node.end_col_offset]
        node._mathema_source = raw.decode("utf-8", "replace")  # type: ignore[attr-defined]


def _assemble(pendings: list, refusals: list, root: str) -> Reading:
    """Intent:
        Resolve each pending claim's function and exception, check its
        sentence parses, merge assertions that read as the same
        sentence about the same function, and name the claims; refusals
        for anything that does not resolve or parse.
    """
    from .conjecture import claim

    resolved: dict = {}
    merged: dict = {}
    order: list = []
    taken: dict = {}
    for p in pendings:
        try:
            key, fn = _resolve_callee(p.callee, root, resolved)
            law = p.law
            if p.exc is not None:
                law = f"raises({law}, {_exception_text(p.exc, fn, root)})"
        except _NotRead as e:
            refusals.append(Refusal(p.nodeid, p.line, str(e)))
            continue
        source = f"{p.nodeid}:{p.line}"
        if (key, law) in merged:
            got = merged[(key, law)]
            if source not in got[1]:
                got[1].append(source)
                if p.after:
                    got[2].append((source, p.after))
            continue
        name = f"test_{p.test}_{p.k}" + (f"_r{p.row}" if p.row is not None else "")
        base, n = name, 1
        while name in taken.setdefault(key, set()):
            n += 1
            name = f"{base}_{n}"
        try:
            claim(law, name=name)
        except Exception as e:
            refusals.append(Refusal(p.nodeid, p.line, f"the sentence `{law}` does not parse: {e}"))
            continue
        taken[key].add(name)
        merged[(key, law)] = (name, [source], [(source, p.after)] if p.after else [])
        order.append((key, law))
    claims = tuple(InferredClaim(key, merged[(key, law)][0], law, tuple(merged[(key, law)][1]),
                                 tuple(merged[(key, law)][2]))
                   for key, law in order)
    refusals.sort(key=_refusal_order)
    return Reading(claims, tuple(refusals))


def _refusal_order(r: Refusal) -> tuple:
    """Refusals in file order, then line."""
    return r.nodeid.split("::")[0], r.line


def _resolve_callee(dotted: str, root: str, cache: dict) -> tuple:
    """Intent:
        `(key, fn)` for the function a dotted name stands for: its key
        is `module.qualname` of the module that defines it, as the
        stores key it, found through `targets.resolve_function`.

    Raises:
        _NotRead: nothing resolves, or the function is not under
            `root` (a library the project calls).
    """
    if dotted in cache:
        hit = cache[dotted]
        if isinstance(hit, str):
            raise _NotRead(hit)
        return hit
    try:
        hit = _resolve_uncached(dotted, root)
    except _NotRead as e:
        cache[dotted] = str(e)
        raise
    cache[dotted] = hit
    return hit


def _resolve_uncached(dotted: str, root: str) -> tuple:
    """`_resolve_callee` without its cache."""
    from .targets import TargetError, _inside_root, _root_on_path, resolve_function

    top = dotted.split(".")[0]
    with _root_on_path(root):
        try:
            spec = importlib.util.find_spec(top)
        except (ImportError, ValueError):
            spec = None
    origin = getattr(spec, "origin", None) or next(iter(getattr(spec, "submodule_search_locations", None) or []), None)
    if spec is None or origin is None or not _under(origin, root):
        raise _NotRead(f"`{dotted}` is not a function of the project")
    attempts = [dotted] + [f"{'.'.join(dotted.split('.')[:cut])}:{'.'.join(dotted.split('.')[cut:])}"
                           for cut in range(dotted.count("."), 0, -1)]
    last = None
    for target in attempts:
        try:
            key, fn = resolve_function(target, root)
            break
        except Exception as e:
            last = e
    else:
        raise _NotRead(f"`{dotted}` does not resolve: {last}")
    module, qual = getattr(fn, "__module__", None), getattr(fn, "__qualname__", None)
    if module and qual and "<" not in qual:
        if not _inside_root(module, root):
            raise _NotRead(f"`{dotted}` is not a function of the project")
        canonical = f"{module}.{qual}"
        if canonical != key:
            try:
                again = resolve_function(f"{module}:{qual}", root)[1]
            except TargetError:
                again = None
            if _same_function(again, fn):
                key = canonical
    return key, fn


def _same_function(a, b) -> bool:
    """Whether two resolved callables are one function."""
    return a is b or (getattr(a, "__func__", a) is getattr(b, "__func__", b))


def _under(path: str, root: str) -> bool:
    """Whether a file lies under `root` and outside any installed packages folder."""
    full = os.path.abspath(path)
    return full.startswith(root + os.sep) and "site-packages" not in full.split(os.sep)


def _exception_text(dotted: str, fn, root: str) -> str:
    """Intent:
        How a raises claim names the exception: a builtin, or a name the
        function's own module (or a parent package) binds to the same
        class, by its bare name; anything else by the dotted path of the
        module that defines it.

    Raises:
        _NotRead: the dotted name does not resolve to an exception class.
    """
    from .conjecture import _resolve_exception_type
    from .targets import _prefix_walk, _root_on_path

    if "." not in dotted:
        return dotted
    with _root_on_path(root):
        walked = _prefix_walk(dotted, root)
    obj = walked[2] if walked is not None else None
    if not (isinstance(obj, type) and issubclass(obj, BaseException)):
        raise _NotRead(f"the exception `{dotted}` does not resolve")
    bare = obj.__name__
    if _resolve_exception_type(bare, fn) is obj:
        return bare
    return f"{obj.__module__}.{obj.__qualname__}"
